import numpy as np
import sympy
import torch
from torch import Tensor

from ..common.definitions import idx_rho, idx_rho_theta
from ..geometry.operators import lagrange_poly
from .output_cartesian import OutputCartesian

from ..init.squall_line import squall_line_initial_background_sounding

class OutputCartesianVtu(OutputCartesian):
    def __init__(self, config, geometry, operators, context, metric=None):
        super().__init__(config, geometry, operators, context, metric)

        import vtk
        from vtkmodules.util import numpy_support
        self._vtk = vtk
        self._numpy_support = numpy_support

        # Construct the VTK points and cells for the Lagrange quadrilateral elements
        n_elem_x1, n_elem_x3 = self.geometry.num_elements_x1, self.geometry.num_elements_x3
        n_cells = n_elem_x1 * n_elem_x3
        nodes_per_cell = self.geometry.num_solpts ** 2
        total_points = n_cells * nodes_per_cell

        x1_boundaries = np.linspace(self.config.x0, self.config.x1, n_elem_x1 + 1)
        x3_boundaries = np.linspace(self.config.z0, self.config.z1, n_elem_x3 + 1)

        xi_1d = np.linspace(0.0, 1.0, self.geometry.num_solpts)
        perm = self._vtk_lagrange_quad_permutation(self.geometry.num_solpts - 1)
        xi_local  = xi_1d[perm[:, 0]]
        eta_local = xi_1d[perm[:, 1]]

        points_xyz = np.zeros((total_points, 3), dtype=np.float64)

        for k in range(n_elem_x3):
            z0, z1 = x3_boundaries[k], x3_boundaries[k + 1]
            z_cell = z0 + eta_local * (z1 - z0)

            for i in range(n_elem_x1):
                x0, x1 = x1_boundaries[i], x1_boundaries[i + 1]
                x_cell = x0 + xi_local * (x1 - x0)

                start_idx = (k * n_elem_x1 + i) * nodes_per_cell
                end_idx = start_idx + nodes_per_cell

                points_xyz[start_idx:end_idx, 0] = x_cell
                points_xyz[start_idx:end_idx, 1] = z_cell

        self.n_cells = n_cells
        self.vtk_points = vtk.vtkPoints()
        self.vtk_points.SetData(numpy_support.numpy_to_vtk(points_xyz, deep=True))

        conn = np.empty((n_cells, nodes_per_cell + 1), dtype=np.int64)
        conn[:, 0] = nodes_per_cell
        conn[:, 1:] = np.arange(total_points, dtype=np.int64).reshape(n_cells, nodes_per_cell)

        self.vtk_cells = vtk.vtkCellArray()
        self.vtk_cells.SetCells(n_cells, numpy_support.numpy_to_vtkIdTypeArray(conn.ravel(), deep=True))

        # construct the extrapolation matrix from the solution points to the VTK points
        xi_1d = np.linspace(-1.0, 1.0, self.geometry.num_solpts)
        xi = sympy.symbols("xi")
        lagrange_polys_1d = [lagrange_poly(xi, self.geometry.num_solpts - 1, i, self.geometry.solutionPoints) for i in range(len(xi_1d))]
        vtk_extrap_matrix = torch.zeros((self.geometry.num_solpts**2, self.geometry.num_solpts**2), dtype=torch.float64)
        for vtk_idx, (i, j) in enumerate(perm):
            xi_i = xi_1d[i]
            eta_j = xi_1d[j]
            for sol_idx, (m, n) in enumerate(np.ndindex(self.geometry.num_solpts, self.geometry.num_solpts)):
                lagrange_n = lagrange_polys_1d[n]
                lagrange_m = lagrange_polys_1d[m]
                vtk_extrap_matrix[vtk_idx, sol_idx] = float(lagrange_n.subs(xi, xi_i) * lagrange_m.subs(xi, eta_j))

        self.vtk_extrap_matrix= vtk_extrap_matrix

        self.iteration = 0
        
    def _vtk_lagrange_quad_permutation(self, p: int) -> np.ndarray:
        n_nodes = (p + 1) ** 2
        perm = np.empty((n_nodes, 2), dtype=np.int64)
        for j in range(p + 1):
            for i in range(p + 1):
                vtk_idx = self._vtk.vtkLagrangeQuadrilateral.PointIndexFromIJK(i, j, (p, p))
                perm[vtk_idx] = (i, j)
        return perm

    def _add_scalar_field(self, vtk_grid, name: str, field: Tensor):
        # field_buffer = (self.vtk_extrap_matrix @ field).reshape(-1).numpy()
        field_buffer = (torch.einsum("ij,...j->...i", self.vtk_extrap_matrix, field)).flatten().cpu().numpy().astype(np.float64)
        field_vtk = self._numpy_support.numpy_to_vtk(field_buffer, deep=True)
        field_vtk.SetName(name)
        vtk_grid.GetPointData().AddArray(field_vtk)

    def _flatten_field(self, field: Tensor) -> Tensor:
        """Flatten field of shape (n_vars, E3, E2, E1, n_solpts**3) to shape (n_vars, E3, E1, n_solpts**2) by taking means"""
        given_shape = field.shape
        E3, E2, E1, Ns3 = given_shape[-4:]
        Ns = self.geometry.num_solpts
        field = field.reshape((-1, E3, E2, E1, Ns, Ns, Ns))
        field = field.mean(dim=(-5, -2))
        return field.reshape((-1, E3, E1, Ns**2))

    def __write_result__(self, Q, step_id):
        filename = f"{self.output_dir}/solution_{self.iteration}.vtu"
        self.iteration += 1

        q_xz = self._flatten_field(Q) # type: ignore
        rho = q_xz[idx_rho]
        theta = q_xz[idx_rho_theta] / rho
        u1, _, u3 = (self._flatten_field(wind) for wind in self._physical_winds(Q))

        grid = self._vtk.vtkUnstructuredGrid()
        grid.SetPoints(self.vtk_points)
        grid.SetCells(self._vtk.VTK_LAGRANGE_QUADRILATERAL, self.vtk_cells)

        self._add_scalar_field(grid, "rho", rho)
        self._add_scalar_field(grid, "theta", theta)
        self._add_scalar_field(grid, "u1", u1)
        self._add_scalar_field(grid, "u3", u3)

        if self.config.case_number == 1001:
            rho_qv = q_xz[5]
            rho_qc = q_xz[6]
            rho_qr = q_xz[7]
            qv = rho_qv / rho
            qc = rho_qc / rho
            qr = rho_qr / rho
            theta_b, _, _ = squall_line_initial_background_sounding(self.geometry.X3)
            theta_b = self._flatten_field(theta_b)
            delta_theta = q_xz[idx_rho_theta] / rho - theta_b
            self._add_scalar_field(grid, "qv", qv)
            self._add_scalar_field(grid, "qc", qc)
            self._add_scalar_field(grid, "qr", qr)
            self._add_scalar_field(grid, "delta_theta", delta_theta)

        writer = self._vtk.vtkXMLUnstructuredGridWriter()
        writer.SetFileName(filename)
        writer.SetInputData(grid)
        writer.SetDataModeToBinary()
        # writer.SetDataModeToAppended()
        # writer.EncodeAppendedDataOff()
        writer.Write()

    def __blockstats__(self, Q, step_id):
        rho = Q[idx_rho]
        theta = Q[idx_rho_theta] / rho
        u1, u2, u3 = self._physical_winds(Q)
        if self.comm.rank == 0:
            print("==============================================", flush=True)
            print(f" Blockstats for timestep {step_id}", flush=True)
            for name, f in (("rho", rho), ("u1", u1), ("u2", u2), ("u3", u3), ("theta", theta)):
                print(f"   {name:6s} min {float(torch.min(f)):+.6e}  max {float(torch.max(f)):+.6e}", flush=True)
            if self.config.case_number == 1001:
                qv = Q[5] / rho
                qc = Q[6] / rho
                qr = Q[7] / rho
                for name, f in (("qv", qv), ("qc", qc), ("qr", qr)):
                    print(f"   {name:6s} min {float(torch.min(f)):+.6e}  max {float(torch.max(f)):+.6e}", flush=True)
