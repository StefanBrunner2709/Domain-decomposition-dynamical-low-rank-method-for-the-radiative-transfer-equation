"""
Contains classes and functions to set up low rank structure.
"""

import numpy as np

from DLR_rt.legacy.util import computeD_upwind_1x1d


class LR:
    """
    Low rank class.

    Generate low rank structure using matrices U, S and V.

    Parameters
    ----------
    U
        Low rank matrix depending on space.
    S
        Low rank matrix.
    V
        Low rank matrix depending on angular velocity.
    """

    def __init__(self, U, S, V):
        self.U = U
        self.S = S
        self.V = V


def computeF_b(t: float, f, grid, f_left=None, f_right=None):
    """
    Generate discretization of inflow/outflow boundary.

    Generate the discretization of the full boundary, 
    depending on position of the current subdomain.
    If only one domain is present, we don't need to declare f_left or f_right.
    If the subdomain is the leftmost domain, declare f_right 
    (Values for domain on the right).
    If the subdomain is the rightmost domain, declare f_left 
    (Values for domain on the left).
    If the subdomain is between two other subdomains, declare both.

    Parameters
    ----------
    t : float
        Current time.
    f
        Values of subdomain, given as matrix.
    grid
        Grid class of subdomain.
    f_left
        Values of subdomain on left side, given as matrix.
    f_right
        Values of subdomain on right side, given as matrix.
    """

    F_b = np.zeros((2, len(grid.MU)))

    if f_left is not None and f_right is not None:
        for i in range(len(grid.MU)):  # Middle domain
            if grid.MU[i] > 0:
                F_b[0, i] = f_left[-1, i]  # Here we use inflow from domain on the left
                F_b[1, i] = f[grid.Nx - 1, i] + (f[grid.Nx - 1, i] - f[grid.Nx - 2, i])
            elif grid.MU[i] < 0:
                F_b[1, i] = f_right[0, i]  # Here we use inflow from domain on the right
                F_b[0, i] = f[0, i] - (f[1, i] - f[0, i])
    elif f_left is not None:  # Left sided domain
        for i in range(len(grid.MU)):
            if grid.MU[i] > 0:
                F_b[0, i] = f_left[-1, i]  # Here we use inflow from domain on the left
                F_b[1, i] = f[grid.Nx - 1, i] + (f[grid.Nx - 1, i] - f[grid.Nx - 2, i])
            elif grid.MU[i] < 0:
                F_b[1, i] = np.tanh(t)
                F_b[0, i] = f[0, i] - (f[1, i] - f[0, i])
    elif f_right is not None:  # Right sided domain
        for i in range(len(grid.MU)):
            if grid.MU[i] > 0:
                F_b[0, i] = np.tanh(t)
                F_b[1, i] = f[grid.Nx - 1, i] + (f[grid.Nx - 1, i] - f[grid.Nx - 2, i])
            elif grid.MU[i] < 0:
                F_b[1, i] = f_right[0, i]  # Here we use inflow from domain on the right
                F_b[0, i] = f[0, i] - (f[1, i] - f[0, i])
    else:  # Only one domain
        for i in range(len(grid.MU)):
            if grid.MU[i] > 0:
                F_b[0, i] = np.tanh(t)
                F_b[1, i] = f[grid.Nx - 1, i] + (f[grid.Nx - 1, i] - f[grid.Nx - 2, i])
            elif grid.MU[i] < 0:
                F_b[1, i] = np.tanh(t)
                F_b[0, i] = f[0, i] - (f[1, i] - f[0, i])

    return F_b

def computeF_b_edges(t: float, lr, grid, inflow_left=None, inflow_right=None):
    """  
    Generate discretization of inflow/outflow boundary from the edge values

    Should give the same result as the computeF_b function, but only needs the
    edge rows of the neighbours instead of their full matrices. 
    This will later on be the data that has to be exchanged between subdomains (MPI)

    inflow_left/inflow_right is None, the boundary value tanh(t) is used on that side

    Params:

    t: float
        Current time.
    lr: LR
        Low rank structure.
    grid:
        Grid class of subdomain
    inflow_left: np.ndarray
        Edge values of the left subdomain, shape (nmu,)
    inflow_right: np.ndarray
        Edge values of the right subdomain, shape (nmu,)
    """
    # Only the 4 rows of 4 are needed for the extrapolation, without building full f
    rows = lr.U[[0, 1, -2, -1], :] @ lr.S @ lr.V.T # shape (4, nmu)

    if inflow_left is None:
        # initialize boundary condition tanh(t)
        inflow_left = np.full(grid.Nmu, np.tanh(t)) 
    if inflow_right is None:
        # initialize boundary condition tanh(t)
        inflow_right = np.full(grid.Nmu, np.tanh(t))
    
    # Split the rows into left and right parts
    pos = grid.MU > 0
    neg = grid.MU < 0

    F_b = np.zeros((2, grid.Nmu)) # initialize the boundary matrix
    # Note that entries with mu==0 stay 0 similar to computeF_b function
    F_b[0, pos] = inflow_left[pos] # inflow from the left
    F_b[0, neg] = 2 * rows[0, neg] - rows[1, neg] # outflow extrapolation
    F_b[1, pos] = 2 * rows[3, pos] - rows[2, pos] # outflow extrapolation
    F_b[1, neg] = inflow_right[neg] # inflow from the right

    return F_b

def first_row(lr):
    """ 
    Values of f at the first spatial grid point -> send to left neighbour
    """
    return lr.U[0, :] @ lr.S @ lr.V.T

def last_row(lr):
    """ 
    Values of f at the last spatial grid point -> send to right neighbour
    """
    return lr.U[-1, :] @ lr.S @ lr.V.T


def computeF_b_2x1d_X(f, grid, f_left=None, f_right=None, f_periodic=None,
                      grid_left=None, grid_right=None, option_bc="standard"):
    """
    Generate discretization of 2x1d full X boundary.

    Generate the discretization of the full boundary for the X grid, 
    depending on position of the current subdomain.
    If only one domain is present, 
    we don't need to declare f_left, f_right or f_periodic.
    If the subdomain is the leftmost domain, declare f_right 
    (Values for domain on the right) and f_periodic (values for rightmost domain).
    If the subdomain is the rightmost domain, declare f_left 
    (Values for domain on the left)  and f_periodic (values for leftmost domain).
    If the subdomain is between two other subdomains, declare f_left and f_right.

    Parameters
    ----------
    f
        Values of subdomain, given as matrix.
    grid
        Grid class of subdomain.
    f_left
        Values of subdomain on left side, given as matrix.
    f_right
        Values of subdomain on right side, given as matrix.
    f_periodic
        Values of subdomain on other side of periodic boundary, given as matrix.
    grid_left
        Grid class of left subdomain.
    grid_right
        Grid class of right subdomain.
    option_bc
        Can be chosen "standard", "lattice", "hohlraum" or "pointsource".
    """

    if grid_left is None:
        grid_left = grid
    if grid_right is None:
        grid_right = grid

    ny, nphi = len(grid.Y), len(grid.PHI)
    F_b_X = np.zeros((2 * ny, nphi))

    # --- Masks for angular regions ---
    mask_left = (np.pi / 2 > grid.PHI) | (3 * np.pi / 2 < grid.PHI)
    mask_right = ~mask_left

    # --- Precompute reusable index arrays (as numpy arrays, not Python lists) ---
    idx_left_inflow = np.arange(grid.Nx - 1, grid.Nx * (grid.Ny + 1) - 1, grid.Nx)
    idx_right_inflow = np.arange(0, grid.Nx * grid.Ny, grid.Nx)

    idx_outflow_right_1 = np.arange(grid.Nx - 1, grid.Nx * (grid.Ny + 1) - 1, grid.Nx)
    idx_outflow_right_2 = np.arange(grid.Nx - 2, grid.Nx * (grid.Ny + 1) - 2, grid.Nx)
    idx_outflow_left_0 = np.arange(0, grid.Nx * grid.Ny, grid.Nx)
    idx_outflow_left_1 = np.arange(1, grid.Nx * grid.Ny + 1, grid.Nx)

    # --- Define reusable helper functions ---
    def outflow_right(f):
        return (f[idx_outflow_right_1, :] + (f[idx_outflow_right_1, :] 
                                            - f[idx_outflow_right_2, :]))

    def outflow_left(f):
        return (f[idx_outflow_left_0, :] - (f[idx_outflow_left_1, :] 
                                           - f[idx_outflow_left_0, :]))

    # =====================================================================
    # CASE 1: Periodic boundary domains
    # =====================================================================
    if f_periodic is not None:
        # Leftmost domain
        if f_right is not None:
            if np.any(mask_left):
                F_b_X[:ny, mask_left] = f_periodic[idx_left_inflow[:, None], mask_left]
                F_b_X[ny:, mask_left] = outflow_right(f)[:, mask_left]
            if np.any(mask_right):
                F_b_X[ny:, mask_right] = f_right[idx_right_inflow[:, None], mask_right]
                F_b_X[:ny, mask_right] = outflow_left(f)[:, mask_right]

        # Rightmost domain
        elif f_left is not None:
            if np.any(mask_left):
                F_b_X[:ny, mask_left] = f_left[idx_left_inflow[:, None], mask_left]
                F_b_X[ny:, mask_left] = outflow_right(f)[:, mask_left]
            if np.any(mask_right):
                F_b_X[ny:, mask_right] = f_periodic[idx_right_inflow[:, None],
                                                     mask_right]
                F_b_X[:ny, mask_right] = outflow_left(f)[:, mask_right]

    # =====================================================================
    # CASE 2: Middle domain
    # =====================================================================
    elif f_left is not None and f_right is not None:
        if np.any(mask_left):
            idx_left_mid = np.arange(
                grid_left.Nx - 1,
                grid_left.Nx * (grid_left.Ny + 1) - 1,
                grid_left.Nx,
            )
            F_b_X[:ny, mask_left] = f_left[idx_left_mid[:, None], mask_left]
            F_b_X[ny:, mask_left] = outflow_right(f)[:, mask_left]

        if np.any(mask_right):
            idx_right_mid = np.arange(0, grid_right.Nx * grid_right.Ny, grid_right.Nx)
            F_b_X[ny:, mask_right] = f_right[idx_right_mid[:, None], mask_right]
            F_b_X[:ny, mask_right] = outflow_left(f)[:, mask_right]

    # =====================================================================
    # CASE 3: Single domain (no neighbors)
    # =====================================================================
    else:
        if np.any(mask_left):
            if option_bc == "standard":
                F_b_X[:ny, mask_left] = f[idx_left_inflow[:, None], mask_left]
            elif option_bc == "lattice":
                F_b_X[:ny, mask_left] = 0.0
            elif option_bc == "hohlraum":
                F_b_X[:ny, mask_left] = 1.0
            elif option_bc == "pointsource":
                F_b_X[:ny, mask_left] = 0.0
                value = (1/ (np.sqrt(2 * np.pi)*1e-2) 
                         * np.exp(-((grid.Y - 0.85 - grid.dy/2) ** 2) / (2*(1e-2)**2)))
                F_b_X[:ny, mask_left] = np.tile(value[:, None], np.sum(mask_left))

            F_b_X[ny:, mask_left] = outflow_right(f)[:, mask_left]

        if np.any(mask_right):
            if option_bc == "standard":
                F_b_X[ny:, mask_right] = f[idx_right_inflow[:, None], mask_right]
            elif option_bc in ("lattice", "hohlraum", "pointsource"):
                F_b_X[ny:, mask_right] = 0.0

            F_b_X[:ny, mask_right] = outflow_left(f)[:, mask_right]

    return F_b_X


def computeF_b_2x1d_Y(f, grid, f_bottom=None, f_top=None, f_periodic=None, 
                      grid_bottom=None, grid_top=None, option_bc="standard"):
    """
    Generate discretization of 2x1d full Y boundary.

    Generate the discretization of the full boundary for the Y grid, 
    depending on position of the current subdomain.
    If only one domain is present, 
    we don't need to declare f_bottom, f_top or f_periodic
    If the subdomain is the lowest domain, declare f_top 
    (Values for domain on the top) and f_periodic (values for highest domain).
    If the subdomain is the highest domain, declare f_bottom 
    (Values for domain on the bottom)  and f_periodic (values for lowest domain).
    If the subdomain is between two other subdomains, declare f_bottom and f_top.

    Parameters
    ----------
    f
        Values of subdomain, given as matrix.
    grid
        Grid class of subdomain.
    f_bottom
        Values of subdomain on bottom, given as matrix.
    f_top
        Values of subdomain on top, given as matrix.
    f_periodic
        Values of subdomain on other side of periodic boundary, given as matrix.
    grid_bottom
        Grid class of bottom subdomain.
    grid_top
        Grid class of top subdomain.
    option_bc
        Can be chosen "standard", "lattice", "hohlraum" or "pointsource".
    """

    if grid_bottom is None:
        grid_bottom = grid
    if grid_top is None:
        grid_top = grid

    nx, nphi = len(grid.X), len(grid.PHI)
    F_b_Y = np.zeros((2 * nx, nphi))

    # --- Define masks for phi direction ---
    mask_bottom = np.pi > grid.PHI
    mask_top = ~mask_bottom  # opposite

    # --- Common index slices (rows of f) ---
    # bottom row of current subdomain
    idx_bottom = slice(grid.Nx * (grid.Ny - 1), grid.Nx * grid.Ny)
    # second-from-bottom
    idx_bottom_prev = slice(grid.Nx * (grid.Ny - 2), grid.Nx * (grid.Ny - 1))
    # top row of current subdomain
    idx_top = slice(0, grid.Nx)
    # next-to-top
    idx_top_next = slice(grid.Nx, grid.Nx * 2)

    # --- Helper: outflow and inflow vectorized formulas ---
    def outflow_top(f):
        return f[idx_bottom, :] + (f[idx_bottom, :] - f[idx_bottom_prev, :])

    def outflow_bottom(f):
        return f[idx_top, :] - (f[idx_top_next, :] - f[idx_top, :])

    # =====================================================================
    # CASE 1: Periodic domains (lowest or highest)
    # =====================================================================
    if f_periodic is not None:
        # Lowest domain
        if f_top is not None:
            if np.any(mask_bottom):
                F_b_Y[:nx, mask_bottom] = f_periodic[idx_bottom, :][:, mask_bottom]
                F_b_Y[nx:, mask_bottom] = outflow_top(f)[:, mask_bottom]
            if np.any(mask_top):
                F_b_Y[nx:, mask_top] = f_top[idx_top, :][:, mask_top]
                F_b_Y[:nx, mask_top] = outflow_bottom(f)[:, mask_top]

        # Highest domain
        elif f_bottom is not None:
            if np.any(mask_bottom):
                F_b_Y[:nx, mask_bottom] = f_bottom[idx_bottom, :][:, mask_bottom]
                F_b_Y[nx:, mask_bottom] = outflow_top(f)[:, mask_bottom]
            if np.any(mask_top):
                F_b_Y[nx:, mask_top] = f_periodic[idx_top, :][:, mask_top]
                F_b_Y[:nx, mask_top] = outflow_bottom(f)[:, mask_top]

    # =====================================================================
    # CASE 2: Middle domain
    # =====================================================================
    elif f_bottom is not None and f_top is not None:
        if np.any(mask_bottom):
            F_b_Y[:nx, mask_bottom] = f_bottom[
                grid_bottom.Nx * (grid_bottom.Ny - 1) : grid_bottom.Nx * grid_bottom.Ny,
                :][:, mask_bottom]
            F_b_Y[nx:, mask_bottom] = outflow_top(f)[:, mask_bottom]
        if np.any(mask_top):
            F_b_Y[nx:, mask_top] = f_top[:grid_top.Nx, :][:, mask_top]
            F_b_Y[:nx, mask_top] = outflow_bottom(f)[:, mask_top]

    # =====================================================================
    # CASE 3: Single domain (no neighbors)
    # =====================================================================
    else:
        if np.any(mask_bottom):
            if option_bc == "standard":
                F_b_Y[:nx, mask_bottom] = f[idx_bottom, :][:, mask_bottom]
            elif option_bc in ("lattice", "hohlraum", "pointsource"):
                F_b_Y[:nx, mask_bottom] = 0.0
            F_b_Y[nx:, mask_bottom] = outflow_top(f)[:, mask_bottom]

        if np.any(mask_top):
            if option_bc == "standard":
                F_b_Y[nx:, mask_top] = f[idx_top, :][:, mask_top]
            elif option_bc in ("lattice", "hohlraum", "pointsource"):
                F_b_Y[nx:, mask_top] = 0.0
            F_b_Y[:nx, mask_top] = outflow_bottom(f)[:, mask_top]

    return F_b_Y


def computeK_bdry(lr, grid, F_b):
    """
    Compute boundary values for K.

    Transforms the boundary information given by F_b 
    (discretization of inflow/outflow function) into a boundary information in K.

    @Stefan --> i deleted the loops in here and made this vectorized

    Parameters
    ----------
    lr
        Low rank structure.
    grid
        Grid class.
    F_b
        Boundary values, given as matrix.
    """


    # mu < 0 in the first half of the grid and mu > 0 in the second half of the grid, works only if Nmu is even
    half = grid.Nmu // 2
    V_left, V_right = lr.V[:half], lr.V[half:]
    
    # Integrals from the inflow
    int_exp_left = (F_b[0, half:] @ V_right) * grid.dmu
    int_exp_right = (F_b[1, :half] @ V_left) * grid.dmu

    K = lr.U @ lr.S
    K_extrapol_left = 2 * K[0] - K[1] 
    K_extrapol_right = 2 * K[-1] - K[-2]

    # Add all together to get the boundary vector
    K_bdry_left = int_exp_left + (K_extrapol_left @ (V_left.T @ V_left) * grid.dmu)
    K_bdry_right = int_exp_right + (K_extrapol_right @ (V_right.T @ V_right) * grid.dmu)

    return K_bdry_left, K_bdry_right


#    e_vec_left = np.zeros([len(grid.MU)])
#    e_vec_right = np.zeros([len(grid.MU)])
#
#    # Values from boundary condition:
#    for i in range(len(grid.MU)):  # compute e-vector
#        if grid.MU[i] > 0:
#            e_vec_left[i] = F_b[0, i]
#        elif grid.MU[i] < 0:
#            e_vec_right[i] = F_b[1, i]
#
#    int_exp_left = (
#        (e_vec_left @ lr.V) * grid.dmu
#    )  # compute integral from inflow, contains information from inflow from every K_j
#    int_exp_right = (e_vec_right @ lr.V) * grid.dmu
#
#    K = lr.U @ lr.S
#    K_extrapol_left = np.zeros([grid.r])
#    K_extrapol_right = np.zeros([grid.r])
#    for i in range(grid.r):  # calculate extrapolated values
#        K_extrapol_left[i] = K[0, i] - (K[1, i] - K[0, i])
#        K_extrapol_right[i] = K[grid.Nx - 1, i] + (
#            K[grid.Nx - 1, i] - K[grid.Nx - 2, i]
#        )
#
#    V_indicator_left = np.copy(
#        lr.V
#    )  # generate V*indicator, Note: Only works for Nx even
#    V_indicator_left[int(grid.Nmu / 2) :, :] = 0
#    V_indicator_right = np.copy(lr.V)
#    V_indicator_right[: int(grid.Nmu / 2), :] = 0
#
#    int_V_left = (V_indicator_left.T @ lr.V) * grid.dmu  # compute integrals over V
#    int_V_right = (V_indicator_right.T @ lr.V) * grid.dmu
#
#    sum_vector_left = (
#        K_extrapol_left @ int_V_left
#    )  # compute vector of size r with all the sums inside
#    sum_vector_right = K_extrapol_right @ int_V_right
#
#    K_bdry_left = (
#        int_exp_left + sum_vector_left
#    )  # add all together to get boundary info (vector with info for 1<=j<=r)
#    K_bdry_right = int_exp_right + sum_vector_right
#
#    return K_bdry_left, K_bdry_right


def computeK_bdry_2x1d_X(lr, grid, lr_left, lr_right, grid_left, grid_right):
    """
    Compute X grid boundary values for K in 2x1d.

    Transforms the neigboring low rank information into a boundary information in K.

    Parameters
    ----------
    lr
        Low rank structure on current subdomain.
    grid
        Grid class of current subdomain.
    lr_left
        Low rank structure for left neighboring subdomain.
    lr_right
        Low rank structure for right neighboring subdomain.
    """
    
    # Generate V*indicator, Note: Only works for Nx divisible by 4 even
    V_ind_out_l = np.copy(lr.V)
    V_ind_out_r = np.copy(lr.V)
    V_left_ind = np.copy(lr_left.V)
    V_right_ind = np.copy(lr_right.V)
    V_left_ind[int(grid.Nphi / 4): int(3 * grid.Nphi / 4), :] = 0
    V_right_ind[: int(grid.Nphi / 4), :] = 0
    V_right_ind[int(3 * grid.Nphi / 4) :, :] = 0
    V_ind_out_l[: int(grid.Nphi / 4), :] = 0
    V_ind_out_l[int(3 * grid.Nphi / 4) :, :] = 0
    V_ind_out_r[int(grid.Nphi / 4): int(3 * grid.Nphi / 4), :] = 0

    # Compute integrals for <V, V> and <V_left, V> and <V_right, V>
    int_V_left = (V_left_ind.T @ lr.V) * grid.dphi
    int_V_right = (V_right_ind.T @ lr.V) * grid.dphi
    int_V_out_l = (V_ind_out_l.T @ lr.V) * grid.dphi
    int_V_out_r = (V_ind_out_r.T @ lr.V) * grid.dphi

    # Compute extrapolated values for K at the boundary
    K = lr.U @ lr.S

    # --- Precompute indices once ---
    idx_outflow_left_0 = np.arange(0, grid.Nx * grid.Ny, grid.Nx)
    idx_outflow_left_1 = idx_outflow_left_0 + 1
    idx_outflow_right_1 = np.arange(grid.Nx - 1, grid.Nx * (grid.Ny + 1) - 1, grid.Nx)
    idx_outflow_right_2 = idx_outflow_right_1 - 1

    # --- Vectorized extrapolation for extrapolated values ---
    K_ex_l = 2 * K[idx_outflow_left_0] - K[idx_outflow_left_1]
    K_ex_r = 2 * K[idx_outflow_right_1] - K[idx_outflow_right_2]

    # --- Precompute indices for neigboring flow ---
    idx_left = np.arange(grid_left.Nx - 1, grid_left.Nx * (grid_left.Ny + 1) - 1, 
                         grid_left.Nx)
    idx_right = np.arange(0, grid_right.Nx * grid_right.Ny, grid_right.Nx)

    # Compute boundary values for K
    K_bdry_left = (lr_left.U[idx_left,:] @ lr_left.S @ int_V_left 
                + K_ex_l @ int_V_out_l)
    K_bdry_right = (lr_right.U[idx_right,:] @ lr_right.S @ int_V_right 
                    + K_ex_r @ int_V_out_r)

    return K_bdry_left, K_bdry_right


def computeK_bdry_2x1d_Y(lr, grid, lr_top, lr_bottom, grid_top, grid_bottom):
    """
    Compute Y grid boundary values for K in 2x1d.

    Transforms the neigboring low rank information into a boundary information in K.

    Parameters
    ----------
    lr
        Low rank structure on current subdomain.
    grid
        Grid class of current subdomain.
    lr_top
        Low rank structure for top neighboring subdomain.
    lr_bottom
        Low rank structure for bottom neighboring subdomain.
    """
    
    # Generate V*indicator, Note: Only works for Nx divisible by 4 even
    V_ind_out_t = np.copy(lr.V)
    V_ind_out_b = np.copy(lr.V)
    V_top_ind = np.copy(lr_top.V)
    V_bottom_ind = np.copy(lr_bottom.V)
    V_top_ind[: int(grid.Nphi / 2), :] = 0
    V_bottom_ind[int(grid.Nphi / 2) :, :] = 0
    V_ind_out_t[int(grid.Nphi / 2) :, :] = 0
    V_ind_out_b[: int(grid.Nphi / 2), :] = 0

    # Compute integrals for <V, V> and <V_left, V> and <V_right, V>
    int_V_top = (V_top_ind.T @ lr.V) * grid.dphi
    int_V_bottom = (V_bottom_ind.T @ lr.V) * grid.dphi
    int_V_out_t = (V_ind_out_t.T @ lr.V) * grid.dphi
    int_V_out_b = (V_ind_out_b.T @ lr.V) * grid.dphi

    # Compute extrapolated values for K at the boundary
    K = lr.U @ lr.S

    # --- Vectorized extrapolation ---
    K_ex_b = 2 * K[:grid.Nx, :] - K[grid.Nx : 2*grid.Nx, :]
    K_ex_t = (2 * K[grid.Nx*(grid.Ny-1) : grid.Nx*grid.Ny, :] - 
             K[grid.Nx*(grid.Ny-2) : grid.Nx*(grid.Ny-1), :])

    # Compute boundary values for K
    K_bdry_top = (lr_top.U[:grid_top.Nx,:] @ lr_top.S @ int_V_top 
                + K_ex_t @ int_V_out_t)
    K_bdry_bottom = (lr_bottom.U[-grid_bottom.Nx:,:] @ lr_bottom.S 
                    @ int_V_bottom + K_ex_b @ int_V_out_b)

    return K_bdry_bottom, K_bdry_top

def computedxK(lr, K_bdry_left, K_bdry_right, grid, option_scheme="cendiff", 
               P_0="None", eigvals="None"):
    """
    Compute the derivative of K.

    Compute the first derivative of K in x using a centered difference stencil.

    Parameters
    ----------
    lr
        Low rank structure.
    K_bdry_left
        Boundary values on the left side, given as vector.
    K_bdry_right
        Boundary values on the right side, given as vector.
    grid
        Grid class.
    """
    K = lr.U @ lr.S

    if option_scheme == "cendiff":
        # Centered differences K[i+1] - K[i-1], bit-identical to the dense
        # matrix product below, but O(Nx r) instead of an Nx x Nx matrix every step
        dxK = np.empty_like(K)
        dxK[1:-1] = K[2:] - K[:-2]
        dxK[0] = K[1] # No left neighbour inside the domain
        dxK[-1] = -K[-2] # No right neighbour inside the domain
        dxK /= 2 * grid.dx

        dxK[0, :] -= K_bdry_left / (2 * grid.dx)
        dxK[-1, :] += K_bdry_right / (2 * grid.dx)



#    if option_scheme == "cendiff":
        # TODO: @ Stefan in my option this build dense matrices i think the upper implementation
        # kind of fixed this, but i am not sure if it is correct.

#        Dx = np.zeros((grid.Nx, grid.Nx), dtype=int)
#        np.fill_diagonal(Dx[1:], -1)
#        np.fill_diagonal(Dx[:, 1:], 1)
#
#        dxK = Dx @ K / (2 * grid.dx)
#        dxK[0, :] -= K_bdry_left / (2 * grid.dx)
#        dxK[-1, :] += K_bdry_right / (2 * grid.dx)
    
    elif option_scheme == "upwind":
        DX_0, DX_1 = computeD_upwind_1x1d(grid, option_bc="inflow")

        ### Compute DX

        # Project into eigenbasis
        KP_0 = K @ P_0

        # Set up upwind matrices without boundary information
        dxK_0 = DX_0 @ KP_0
        dxK_1 = DX_1 @ KP_0

        # Add boundary information to those matrices
        dxK_0[0, :] -= K_bdry_left @ P_0 / grid.dx
        dxK_1[-1, :] += K_bdry_right @ P_0 / grid.dx

        # calculate DXK
        dxK = np.zeros((grid.Nx,grid.r))
        for i in range(grid.r):
            if eigvals[i] > 0:
                dxK[:,i] = dxK_0[:,i]
            else:
                dxK[:,i] = dxK_1[:,i]

    return dxK


def computedxK_2x1d(
    lr, K_bdry_left, K_bdry_right, K_bdry_bottom, K_bdry_top, grid, DX, DY
):
    """
    Compute the gradient of K.

    Compute the first derivative of K in x and y using a centered difference stencil.

    Parameters
    ----------
    lr
        Low rank structure.
    K_bdry_left
        Boundary values on the left side, given as vector.
    K_bdry_right
        Boundary values on the right side, given as vector.
    K_bdry_bottom
        Boundary values at the bottom, given as vector.
    K_bdry_top
        Boundary values at the top, given as vector.
    grid
        Grid class.
    DX
        Centered differences matrix in x direction.
    DY
        Centered differences matrix in y direction.
    """
    K = lr.U @ lr.S

    DXK = DX @ K

    # Still need to add boundary information
    indices_1 = list(range(0, grid.Nx * (grid.Ny), grid.Nx))
    DXK[indices_1, :] = DXK[indices_1, :] - K_bdry_left / (2 * grid.dx)
    indices_2 = list(range(grid.Nx - 1, grid.Nx * (grid.Ny + 1) - 1, grid.Nx))
    DXK[indices_2, :] = DXK[indices_2, :] + K_bdry_right / (2 * grid.dx)

    DYK = DY @ K

    # Still need to add boundary information
    DYK[: grid.Nx, :] = DYK[: grid.Nx, :] - K_bdry_bottom / (2 * grid.dy)
    DYK[grid.Nx * (grid.Ny - 1) : grid.Nx * grid.Ny, :] = DYK[
        grid.Nx * (grid.Ny - 1) : grid.Nx * grid.Ny, :
    ] + K_bdry_top / (2 * grid.dy)

    return DXK, DYK

def computedxK_2x1d_upwind(
    lr, K_bdry_left, K_bdry_right, K_bdry_bottom, K_bdry_top, grid, 
    DX_0, DX_1, DY_0, DY_1, eigvals_0, P_0, eigvals_1, P_1
):
    """
    Compute the gradient of K.

    Compute the first derivative of K in x and y using an upwind stencil.

    Parameters
    ----------
    lr
        Low rank structure.
    K_bdry_left
        Boundary values on the left side, given as vector.
    K_bdry_right
        Boundary values on the right side, given as vector.
    K_bdry_bottom
        Boundary values at the bottom, given as vector.
    K_bdry_top
        Boundary values at the top, given as vector.
    grid
        Grid class.
    DX_0
        Upwind matrix in x direction for positive eigenvalues.
    DX_1
        Upwind matrix in x direction for negative eigenvalues.
    DY_0
        Upwind matrix in y direction for positive eigenvalues.
    DY_1
        Upwind matrix in y direction for negative eigenvalues.
    eigvals_0
        Eigenvalues computed from matrix C1 in x direction.
    P_0
        Eigenvectors computed from matrix C1 in x direction.
    eigvals_1
        Eigenvalues computed from matrix C1 in y direction.
    P_1
        Eigenvectors computed from matrix C1 in y direction.
    """
    K = lr.U @ lr.S

    ### Compute DX

    # Project into eigenbasis
    KP_0 = K @ P_0

    # Set up upwind matrices without boundary information
    DXK_0 = DX_0 @ KP_0
    DXK_1 = DX_1 @ KP_0

    # Add boundary information to those matrices
    indices_1 = list(range(0, grid.Nx * (grid.Ny), grid.Nx))
    DXK_0[indices_1, :] = DXK_0[indices_1, :] - (K_bdry_left @ P_0) / (grid.dx)
    indices_2 = list(range(grid.Nx - 1, grid.Nx * (grid.Ny + 1) - 1, grid.Nx))
    DXK_1[indices_2, :] = DXK_1[indices_2, :] + (K_bdry_right @ P_0) / (grid.dx)

    # calculate DXK
    DXK = np.zeros((grid.Nx*grid.Ny,grid.r))
    for i in range(grid.r):
        if eigvals_0[i] > 0:
            DXK[:,i] = DXK_0[:,i]
        else:
            DXK[:,i] = DXK_1[:,i]

    ### Compute DYK

    # Project into eigenbasis
    KP_1 = K @ P_1

    # Set up upwind matrices without boundary information
    DYK_0 = DY_0 @ KP_1
    DYK_1 = DY_1 @ KP_1

    # Add boundary information to those matrices
    DYK_0[: grid.Nx, :] = DYK_0[: grid.Nx, :] - (K_bdry_bottom @ P_1) / (grid.dy)
    DYK_1[grid.Nx * (grid.Ny - 1) : grid.Nx * grid.Ny, :] = DYK_1[
        grid.Nx * (grid.Ny - 1) : grid.Nx * grid.Ny, :
    ] + (K_bdry_top @ P_1) / (grid.dy)    

    # calculate DYK
    DYK = np.zeros((grid.Nx*grid.Ny,grid.r))
    for i in range(grid.r):
        if eigvals_1[i] > 0:
            DYK[:,i] = DYK_0[:,i]
        else:
            DYK[:,i] = DYK_1[:,i]

    return DXK, DYK


def computeC(lr, grid, dimensions="1x1d"):
    """
    Compute C coefficient.

    For higher dimensional simulations set i.e. dimensions = "2x1d"

    Parameters
    ----------
    lr
        Current low rank structure.
    grid
        Grid class.
    dimensions
        Can be chosen "1x1d" or "2x1d".
    """
    if dimensions == "1x1d":
        # V^T diag(mu) V without the dense Nmu x Nmu diagonal matrix, bit-identical
        C1 = ((lr.V.T * grid.MU) @ lr.V) * grid.dmu
        # C1 = (lr.V.T @ np.diag(grid.MU) @ lr.V) * grid.dmu

        C2 = (lr.V.T @ np.ones((grid.Nmu, 1))).T * grid.dmu

        ### Alternative option, faster but harder to understand
        # muV = grid.MU[:, None] * lr.V
        # C1 = lr.V.T @ muV * grid.dmu
        # C2 = lr.V * grid.dmu

    elif dimensions == "2x1d":
        C1_1 = (lr.V.T @ np.diag(np.cos(grid.PHI)) @ lr.V) * grid.dphi
        C1_2 = (lr.V.T @ np.diag(np.sin(grid.PHI)) @ lr.V) * grid.dphi
        C1 = [C1_1, C1_2]

        C2 = (lr.V.T @ np.ones((grid.Nphi, 1))).T * grid.dphi
    return C1, C2


def computeB(L, grid, dimensions="1x1d"):
    """
    Compute B coeffiecient.

    For higher dimensional simulations set i.e. dimensions = "2x1d"

    Parameters
    ----------
    L
        Current matrix L of low rank structure.
    grid
        Grid class.
    dimensions
        Can be chosen "1x1d" or "2x1d".
    """
    if dimensions == "1x1d":
        B1 = (L.T @ np.ones((grid.Nmu, 1))).T * grid.dmu

    elif dimensions == "2x1d":
        B1 = (L.T @ np.ones((grid.Nphi, 1))).T * grid.dphi

    return B1


def computeD(
    lr,
    grid,
    F_b=None,
    F_b_Y=None,
    DX=None,
    DY=None,
    dimensions="1x1d",
    option_dd="no_dd",
    option_coeff="constant",
    lr_left=None,
    lr_right=None,
    lr_top=None,
    lr_bottom=None,
    grid_left=None,
    grid_right=None,
    grid_top=None,
    grid_bottom=None
):
    """
    Compute D coeffiecient.

    For 1x1d simulations, to compute D coefficient for periodic simulations, 
    leave the standard value F_b = None.
    For 1x1d simulations, to compute D coefficient for inflow simulations, set F_b.
    For higher dimensional simulations set i.e. dimensions = "2x1d".
    For higher dimensional simulation with domain decomp (and thus inflow values) 
    set option_dd = "dd" and set F_b(F_b_X) and F_b_Y.

    Parameters
    ----------
    lr
        Current low rank structure.
    grid
        Grid class.
    F_b
        Boundary values for 1x1d or boundary values in x for 2x1d, given as matrix.
    F_b_Y
        Boundary values in y for 2x1d, given as matrix.
    DX
        Centered differences matrix in x direction for 2x1d.
    DY
        Centered differences matrix in y direction for 2x1d.
    dimensions
        Can be chosen "1x1d" or "2x1d".
    option_dd
        Can be chosen "no_dd" or "dd".
    option_coeff
        Can be chosen "constant" or "space_dep".
    """
    if dimensions == "1x1d":
        if F_b is not None:
            K_bdry_left, K_bdry_right = computeK_bdry(lr, grid, F_b)
            dxK = computedxK(lr, K_bdry_left, K_bdry_right, grid)
            D1 = lr.U.T @ dxK * grid.dx

        else:
            dxU = 0.5 * (np.roll(lr.U, -1, axis=0) - np.roll(lr.U, 1, axis=0)) / grid.dx
            D1 = lr.U.T @ dxU * grid.dx

    elif dimensions == "2x1d":
        if option_dd == "no_dd":
            if option_coeff == "constant":
                D1X = lr.U.T @ DX @ lr.U * grid.dx * grid.dy
                D1Y = lr.U.T @ DY @ lr.U * grid.dy * grid.dx
                D1 = [D1X, D1Y]
            
            elif option_coeff == "space_dep":
                D1X = lr.U.T @ grid.coeff[0] @ DX @ lr.U * grid.dx * grid.dy
                D1Y = lr.U.T @ grid.coeff[0] @ DY @ lr.U * grid.dy * grid.dx
                D1 = [D1X, D1Y]

        elif option_dd == "dd":
            K_bdry_left, K_bdry_right = computeK_bdry_2x1d_X(lr, grid,  
                                                             lr_left, lr_right, 
                                                             grid_left, grid_right)
            K_bdry_bottom, K_bdry_top = computeK_bdry_2x1d_Y(lr, grid, 
                                                             lr_top, lr_bottom, 
                                                             grid_top, grid_bottom)
            DXK, DYK = computedxK_2x1d(
                lr, K_bdry_left, K_bdry_right, K_bdry_bottom, K_bdry_top, grid, DX, DY
            )
            if option_coeff == "constant":
                D1X = lr.U.T @ DXK * grid.dx * grid.dy

                D1Y = lr.U.T @ DYK * grid.dy * grid.dx

                D1 = [D1X, D1Y]
            
            elif option_coeff == "space_dep":
                D1X = lr.U.T @ grid.coeff[0] @ DXK * grid.dx * grid.dy

                D1Y = lr.U.T @ grid.coeff[0] @ DYK * grid.dy * grid.dx

                D1 = [D1X, D1Y]

    return D1

def computeE(lr, grid):
    """
    Compute E coeffiecient.

    Parameters
    ----------
    lr
        Current low rank structure.
    grid
        Grid class.
    """

    E1_1 = lr.U.T @ grid.coeff[1] @ lr.U * grid.dx * grid.dy
    E1_2 = lr.U.T @ grid.coeff[2] @ lr.U * grid.dx * grid.dy
    E1 = [E1_1, E1_2]

    return E1


def Kstep(
    K,
    C1,
    C2,
    grid,
    lr=None,
    F_b=None,
    DX=None,
    DY=None,
    inflow=False,
    dimensions="1x1d",
    option_coeff="constant",
    source=None,
    option_scheme="cendiff",
    DX_0=None,
    DX_1=None,
    DY_0=None,
    DY_1=None,
    option_bc="standard", 
    lr_left=None,
    lr_right=None,
    lr_top=None,
    lr_bottom=None,
    grid_left=None,
    grid_right=None,
    grid_top=None,
    grid_bottom=None
):
    """
    K step of radiative transfer equation.

    In 1x1d, for K step for periodic simulations, leave standard value inflow = False.
    In 1x1d, for K step for inflow simulations, set inflow = True.
    For higher dimensional simulations set i.e. dimensions = "2x1d".

    Parameters
    ----------
    K
        Current matrix K of low rank structure.
    C1
        C1 coefficient.
    C2
        C2 coefficient.
    grid
        Grid class.
    lr
        Current low rank structure.
    F_b
        Boundary values for 1x1d.
    DX
        Centered differences matrix in x direction for 2x1d.
    DY
        Centered differences matrix in y direction for 2x1d.
    inflow
        Can be chosen True or False (for 1x1d simulations).
    dimensions
        Can be chosen "1x1d" or "2x1d".
    option_coeff
        Can be chosen "constant" or "space_dep".
    source
        Source term for space dependent coefficient in 2x1d.
    option_scheme
        Can be chosen "cendiff" or "upwind".
    DX_0
        Upwind matrix in x direction for positive eigenvalues.
    DX_1
        Upwind matrix in x direction for negative eigenvalues.
    DY_0
        Upwind matrix in y direction for positive eigenvalues.
    DY_1
        Upwind matrix in y direction for negative eigenvalues.
    option_bc
        Can be chosen "standard", "lattice", "hohlraum" or "pointsource".
    F_b_X
        Boundary values in x for 2x1d, given as matrix.
    F_b_Y
        Boundary values in y for 2x1d, given as matrix.
    """
    if dimensions == "1x1d":
        if inflow:
            if option_scheme == "cendiff":
                K_bdry_left, K_bdry_right = computeK_bdry(lr, grid, F_b)
                dxK = computedxK(lr, K_bdry_left, K_bdry_right, grid)
                rhs = (
                    -(grid.coeff) * dxK @ C1
                    + 0.5 * (grid.coeff) ** 2 * K @ C2.T @ C2
                    - (grid.coeff) ** 2 * K
                )
            elif option_scheme == "upwind":
                K_bdry_left, K_bdry_right = computeK_bdry(lr, grid, F_b)

                ### Diagonalize matrix C
                # Eigen-decomposition
                eigvals, P_0 = np.linalg.eigh(C1)
                # Construct diagonal matrix of eigenvalues
                T1_0 = np.diag(eigvals)

                dxK = computedxK(lr, K_bdry_left, K_bdry_right, grid, 
                                 option_scheme="upwind", P_0=P_0, eigvals=eigvals)
                rhs = (
                    -(grid.coeff) * dxK @ T1_0 @ P_0.T
                    + 0.5 * (grid.coeff) ** 2 * K @ C2.T @ C2
                    - (grid.coeff) ** 2 * K
                )

        else:
            dxK = 0.5 * (np.roll(K, -1, axis=0) - np.roll(K, 1, axis=0)) / grid.dx
            rhs = (
                -(grid.coeff) * dxK @ C1
                + 0.5 * (grid.coeff) ** 2 * K @ C2.T @ C2
                - (grid.coeff) ** 2 * K
            )

    elif dimensions == "2x1d":
        if option_scheme=="cendiff":

            if option_coeff == "constant":
                rhs = (
                    -(grid.coeff[0]) * DX @ K @ C1[0]
                    - (grid.coeff[0]) * DY @ K @ C1[1]
                    + 0.5 / (np.pi) * (grid.coeff[1]) * K @ C2.T @ C2
                    - (grid.coeff[2]) * K
                )

            elif option_coeff == "space_dep":

                rhs = (
                    -grid.coeff[0] @ DX @ K @ C1[0]
                    - grid.coeff[0] @ DY @ K @ C1[1]
                    + 0.5 / (np.pi) * grid.coeff[1] @ K @ C2.T @ C2
                    - grid.coeff[2] @ K
                    + 0.5 / (np.pi) * source @ C2
                )
        
        elif option_scheme=="upwind":

            ### Diagonalize matrix C
            # Eigen-decomposition
            eigvals_0, P_0 = np.linalg.eigh(C1[0])  # matrix C1 is symmetric
            eigvals_1, P_1 = np.linalg.eigh(C1[1])  

            # Construct diagonal matrix of eigenvalues
            T1_0 = np.diag(eigvals_0)
            T1_1 = np.diag(eigvals_1)

            if (option_bc == "lattice" or option_bc == "hohlraum" 
                or option_bc == "pointsource" or option_bc == "linesource"):
                K_bdry_left, K_bdry_right = computeK_bdry_2x1d_X(lr, grid,  
                                                             lr_left, lr_right, 
                                                             grid_left, grid_right)
                K_bdry_bottom, K_bdry_top = computeK_bdry_2x1d_Y(lr, grid, 
                                                             lr_top, lr_bottom, 
                                                             grid_top, grid_bottom)

            if option_bc == "standard":

                ### Obtain matrices from upwind
                # Project into eigenbasis
                KP_0 = K @ P_0
                KP_1 = K @ P_1

                # Set up upwind matrices
                DXK_0 = DX_0 @ KP_0
                DXK_1 = DX_1 @ KP_0
                DYK_0 = DY_0 @ KP_1
                DYK_1 = DY_1 @ KP_1

                # calculate DXK and DYK
                DXK = np.zeros((grid.Nx*grid.Ny,grid.r))
                DYK = np.zeros((grid.Nx*grid.Ny,grid.r))
                for i in range(grid.r):

                    if eigvals_0[i] > 0:
                        DXK[:,i] = DXK_0[:,i]
                    else:
                        DXK[:,i] = DXK_1[:,i]

                    if eigvals_1[i] > 0:
                        DYK[:,i] = DYK_0[:,i]
                    else:
                        DYK[:,i] = DYK_1[:,i]

            elif (option_bc == "lattice" or option_bc == "hohlraum" 
                  or option_bc == "pointsource" or option_bc == "linesource"):
                
                DXK, DYK = computedxK_2x1d_upwind(
                    lr, K_bdry_left, K_bdry_right, K_bdry_bottom, K_bdry_top, grid, 
                    DX_0, DX_1, DY_0, DY_1, eigvals_0, P_0, eigvals_1, P_1
                )

            if option_coeff == "constant":
                rhs = (
                    -(grid.coeff[0]) * DXK @ T1_0 @ P_0.T   # P is orthogonal
                    - (grid.coeff[0]) * DYK @ T1_1 @ P_1.T
                    + 0.5 / (np.pi) * (grid.coeff[1]) * K @ C2.T @ C2
                    - (grid.coeff[2]) * K
                )

            elif option_coeff == "space_dep":

                rhs = (
                    -grid.coeff[0] @ DXK @ T1_0 @ P_0.T
                    - grid.coeff[0] @ DYK @ T1_1 @ P_1.T
                    + 0.5 / (np.pi) * grid.coeff[1] @ K @ C2.T @ C2
                    - grid.coeff[2] @ K
                    + 0.5 / (np.pi) * source @ C2
                )

    return rhs


def Sstep(S, C1, C2, D1, grid, inflow=False, 
          dimensions="1x1d", option_coeff="constant", E1=None, source=None, lr=None, 
          option_bc="standard"):
    """
    S step of radiative transfer equation.

    In 1x1d, for S step for periodic simulations, leave standard values inflow = False.
    In 1x1d, for S step for inflow simulations, set inflow = True.
    For higher dimensional simulations set i.e. dimensions = "2x1d"

    Parameters
    ----------
    S
        Current matrix S of low rank structure.
    C1
        C1 coefficient.
    C2
        C2 coefficient.
    D1
        D1 coefficient.
    grid
        Grid class.
    inflow
        Can be chosen True or False (for 1x1d simulations).
    dimensions
        Can be chosen "1x1d" or "2x1d".
    option_coeff
        Can be chosen "constant" or "space_dep".
    E1
        E1 coefficient in 2x1d.
    source
        Source term for space dependent coefficient in 2x1d.
    lr
        Current low rank structure.
    option_bc
        Can be chosen "standard", "lattice", "hohlraum" or "pointsource".
    """
    if dimensions == "1x1d":
        if not inflow:
            rhs = (
                (grid.coeff) * D1 @ S @ C1
                - 0.5 * (grid.coeff) ** 2 * S @ C2.T @ C2
                + (grid.coeff) ** 2 * S
            )

        elif inflow:
            rhs = (
                (grid.coeff) * D1 @ C1
                - 0.5 * (grid.coeff) ** 2 * S @ C2.T @ C2
                + (grid.coeff) ** 2 * S
            )

    elif dimensions == "2x1d":
        if option_coeff == "constant":
            rhs = (
                (grid.coeff[0]) * D1[0] @ S @ C1[0]
                + (grid.coeff[0]) * D1[1] @ S @ C1[1]
                - 0.5 / (np.pi) * (grid.coeff[1]) * S @ C2.T @ C2
                + (grid.coeff[2]) * S
            )

        elif option_coeff == "space_dep":

            if option_bc == "standard":

                rhs = (
                    D1[0] @ S @ C1[0]
                    + D1[1] @ S @ C1[1]
                    - 0.5 / (np.pi) * E1[0] @ S @ C2.T @ C2
                    + E1[1] @ S
                    - 0.5 / (np.pi) * lr.U.T @ source @ C2 * grid.dx * grid.dy
                )
            
            elif (option_bc == "lattice" or option_bc == "hohlraum" 
                  or option_bc == "pointsource" or option_bc == "linesource"):

                rhs = (
                    D1[0] @ C1[0]
                    + D1[1] @ C1[1]
                    - 0.5 / (np.pi) * E1[0] @ S @ C2.T @ C2
                    + E1[1] @ S
                    - 0.5 / (np.pi) * lr.U.T @ source @ C2 * grid.dx * grid.dy
                )
    return rhs


def Lstep(L, D1, B1, grid, lr=None, inflow=False, 
          dimensions="1x1d", option_coeff="constant", E1=None, source=None, 
          option_bc="standard"):
    """
    L step of radiative transfer equation.

    In 1x1d, for L step for periodic simulations, leave standard values inflow = False.
    In 1x1d, for L step for inflow simulations, set inflow = True.
    For higher dimensional simulations set i.e. dimensions = "2x1d".

    Parameters
    ----------
    L
        Current matrix L of low rank structure.
    D1
        D1 coefficient.
    B1
        B1 coefficient.
    grid
        Grid class.
    lr
        Current low rank structure.
    inflow
        Can be chosen True or False (for 1x1d simulations).
    dimensions
        Can be chosen "1x1d" or "2x1d".
    option_coeff
        Can be chosen "constant" or "space_dep".
    E1
        E1 coefficient in 2x1d.
    source
        Source term for space dependent coefficient in 2x1d.
    option_bc
        Can be chosen "standard", "lattice", "hohlraum" or "pointsource".
    """
    if dimensions == "1x1d":
        if inflow:
            rhs = (
                # diag(-coeff mu) @ V without the dense Nmu x Nmu matrix, bit-identical
                ((-(grid.coeff) * grid.MU)[:, None] * lr.V) @ D1.T
                # -(grid.coeff) * np.diag(grid.MU) @ lr.V @ D1.T
                + 0.5 * (grid.coeff) ** 2 * np.ones((grid.Nmu, 1)) @ B1
                - (grid.coeff) ** 2 * L
            )
        else:
            rhs = (
                ((-(grid.coeff) * grid.MU)[:, None] * L) @ D1.T
                # -(grid.coeff) * np.diag(grid.MU) @ L @ D1.T
                + 0.5 * (grid.coeff) ** 2 * np.ones((grid.Nmu, 1)) @ B1
                - (grid.coeff) ** 2 * L
            )

    elif dimensions == "2x1d":
        if option_coeff == "constant":
            rhs = (
                -(grid.coeff[0]) * np.diag(np.cos(grid.PHI)) @ L @ D1[0].T
                - (grid.coeff[0]) * np.diag(np.sin(grid.PHI)) @ L @ D1[1].T
                + 0.5 / (np.pi) * (grid.coeff[1]) * np.ones((grid.Nphi, 1)) @ B1
                - (grid.coeff[2]) * L
            )
        
        elif option_coeff == "space_dep":

            M = np.ones((1, grid.Nphi))

            if option_bc == "standard":

                rhs = (
                    -np.diag(np.cos(grid.PHI)) @ L @ D1[0].T
                    - np.diag(np.sin(grid.PHI)) @ L @ D1[1].T
                    + 0.5 / (np.pi) * np.ones((grid.Nphi, 1)) @ B1 @ E1[0]
                    - L @ E1[1]
                    + 0.5 / (np.pi) * ((lr.U.T @ source) @ M).T * grid.dx * grid.dy
                )

            elif (option_bc == "lattice" or option_bc == "hohlraum" 
                  or option_bc == "pointsource" or option_bc == "linesource"):

                rhs = (
                    -np.diag(np.cos(grid.PHI)) @ lr.V @ D1[0].T
                    - np.diag(np.sin(grid.PHI)) @ lr.V @ D1[1].T
                    + 0.5 / (np.pi) * np.ones((grid.Nphi, 1)) @ B1 @ E1[0]
                    - L @ E1[1]
                    + 0.5 / (np.pi) * ((lr.U.T @ source) @ M).T * grid.dx * grid.dy
                )

    return rhs


def Kstep1(C1, grid, lr, DX, DY, option_scheme="cendiff", 
           DX_0=None, DX_1=None, DY_0=None, DY_1=None,
           lr_left=None, lr_right=None, lr_top=None, lr_bottom=None,
           grid_left=None, grid_right=None, grid_top=None, grid_bottom=None):
    """
    K step of radiative transfer equation with equation splitting.

    Part of the K step associated to the x advection 
    after splitting the full equation in 2x1d.

    Parameters
    ----------
    C1
        C1 coefficient.
    grid
        Grid class.
    lr
        Current low rank structure.
    DX
        Centered differences matrix in x direction.
    DY
        Centered differences matrix in y direction.
    option_scheme
        Can be chosen "cendiff" or "upwind".
    DX_0
        Upwind matrix in x direction for positive eigenvalues.
    DX_1
        Upwind matrix in x direction for negative eigenvalues.
    DY_0
        Upwind matrix in y direction for positive eigenvalues.
    DY_1
        Upwind matrix in y direction for negative eigenvalues.
    """

    K_bdry_left, K_bdry_right = computeK_bdry_2x1d_X(lr, grid,  
                                                    lr_left, lr_right, 
                                                    grid_left, grid_right)
    K_bdry_bottom, K_bdry_top = computeK_bdry_2x1d_Y(lr, grid, 
                                                    lr_top, lr_bottom, 
                                                    grid_top, grid_bottom)

    if option_scheme=="cendiff":
        DXK = computedxK_2x1d(
            lr, K_bdry_left, K_bdry_right, K_bdry_bottom, K_bdry_top, grid, DX, DY
        )[0]
        rhs = -(grid.coeff[0]) * DXK @ C1[0]

    elif option_scheme=="upwind":

        ### Diagonalize matrix C
        # Eigen-decomposition
        eigvals_0, P_0 = np.linalg.eigh(C1[0])  # matrix C1 is symmetric
        eigvals_1, P_1 = np.linalg.eigh(C1[1])  

        # Construct diagonal matrix of eigenvalues
        T1_0 = np.diag(eigvals_0)

        ### Obtain matrix from upwind (multiplied with P_0 already)
        DXK = computedxK_2x1d_upwind(
            lr, K_bdry_left, K_bdry_right, K_bdry_bottom, K_bdry_top, grid, 
            DX_0, DX_1, DY_0, DY_1, eigvals_0, P_0, eigvals_1, P_1
        )[0]

        ### Calculate rhs
        rhs = -(grid.coeff[0]) * DXK @ T1_0 @ P_0.T   # P is orthogonal

    return rhs


def Kstep2(C1, grid, lr, DX, DY, option_scheme="cendiff", 
           DX_0=None, DX_1=None, DY_0=None, DY_1=None,
           lr_left=None, lr_right=None, lr_top=None, lr_bottom=None,
           grid_left=None, grid_right=None, grid_top=None, grid_bottom=None):
    """
    K step of radiative transfer equation with equation splitting.

    Part of the K step associated to the y advection 
    after splitting the full equation in 2x1d.

    Parameters
    ----------
    C1
        C1 coefficient.
    grid
        Grid class.
    lr
        Current low rank structure.
    DX
        Centered differences matrix in x direction.
    DY
        Centered differences matrix in y direction.
    option_scheme
        Can be chosen "cendiff" or "upwind".
    DX_0
        Upwind matrix in x direction for positive eigenvalues.
    DX_1
        Upwind matrix in x direction for negative eigenvalues.
    DY_0
        Upwind matrix in y direction for positive eigenvalues.
    DY_1
        Upwind matrix in y direction for negative eigenvalues.
    """

    K_bdry_left, K_bdry_right = computeK_bdry_2x1d_X(lr, grid,  
                                                    lr_left, lr_right, 
                                                    grid_left, grid_right)
    K_bdry_bottom, K_bdry_top = computeK_bdry_2x1d_Y(lr, grid, 
                                                    lr_top, lr_bottom, 
                                                    grid_top, grid_bottom)

    if option_scheme=="cendiff":
        DYK = computedxK_2x1d(
            lr, K_bdry_left, K_bdry_right, K_bdry_bottom, K_bdry_top, grid, DX, DY
        )[1]
        rhs = -(grid.coeff[0]) * DYK @ C1[1]
    
    elif option_scheme=="upwind":

        ### Diagonalize matrix C
        # Eigen-decomposition
        eigvals_0, P_0 = np.linalg.eigh(C1[0])  # matrix C1 is symmetric
        eigvals_1, P_1 = np.linalg.eigh(C1[1])  

        # Construct diagonal matrix of eigenvalues
        T1_1 = np.diag(eigvals_1)

        ### Obtain matrix from upwind (multiplied with P_1 already)
        DYK = computedxK_2x1d_upwind(
            lr, K_bdry_left, K_bdry_right, K_bdry_bottom, K_bdry_top, grid, 
            DX_0, DX_1, DY_0, DY_1, eigvals_0, P_0, eigvals_1, P_1
        )[1]

        ### Calculate rhs
        rhs = -(grid.coeff[0]) * DYK @ T1_1 @ P_1.T   # P is orthogonal

    return rhs


def Kstep3(K, C2, grid, lr, source=None):
    """
    K step of radiative transfer equation with equation splitting.

    Part of the K step associated to the collision term 
    after splitting the full equation in 2x1d.

    Parameters
    ----------
    K
        Current matrix K of low rank structure.
    C2
        C2 coefficient.
    grid
        Grid class.
    lr
        Current low rank structure.
    source
        Source term for domain decomposition simulations.
    """

    if source is None:
        rhs = 0.5 / (np.pi) * (grid.coeff[1]) * K @ C2.T @ C2 - (grid.coeff[2]) * K
    else:
        rhs = (0.5 / (np.pi) * (grid.coeff[1]) * K @ C2.T @ C2 - (grid.coeff[2]) * K 
               + 0.5 / (np.pi) * source @ C2)

    return rhs


def Sstep1(C1, D1, grid):
    """
    S step of radiative transfer equation with equation splitting.

    Part of the S step associated to the x advection 
    after splitting the full equation in 2x1d.

    Parameters
    ----------
    C1
        C1 coefficient.
    D1
        D1 coefficient.
    grid
        Grid class. 
    """

    rhs = (grid.coeff[0]) * D1[0] @ C1[0]

    return rhs


def Sstep2(C1, D1, grid):
    """
    S step of radiative transfer equation with equation splitting.

    Part of the S step associated to the y advection 
    after splitting the full equation in 2x1d.

    Parameters
    ----------
    C1
        C1 coefficient.
    D1
        D1 coefficient.
    grid
        Grid class.
    """
    rhs = (grid.coeff[0]) * D1[1] @ C1[1]

    return rhs


def Sstep3(S, C2, grid, lr, source=None):
    """
    S step of radiative transfer equation with equation splitting.

    Part of the S step associated to the collision term 
    after splitting the full equation in 2x1d.

    Parameters
    ----------
    S
        Current matrix S of low rank structure.
    C2
        C2 coefficient.
    grid
        Grid class.
    lr
        Current low rank structure.
    source
        Source term for domain decomposition simulations.
    """

    if source is None:
        rhs = -0.5 / (np.pi) * (grid.coeff[1]) * S @ C2.T @ C2 + (grid.coeff[2]) * S
    else:
        rhs = (-0.5 / (np.pi) * (grid.coeff[1]) * S @ C2.T @ C2 + (grid.coeff[2]) * S 
               - 0.5 / (np.pi) * lr.U.T @ source @ C2 * grid.dx * grid.dy)

    return rhs


def Lstep1(lr, D1, grid):
    """
    L step of radiative transfer equation with equation splitting.

    Part of the L step associated to the x advection 
    after splitting the full equation in 2x1d.

    Parameters
    ----------
    lr
        Current low rank structure.
    D1
        D1 coefficient.
    grid
        Grid class.
    """

    rhs = -(grid.coeff[0]) * np.diag(np.cos(grid.PHI)) @ lr.V @ D1[0].T

    return rhs


def Lstep2(lr, D1, grid):
    """
    L step of radiative transfer equation with equation splitting.

    Part of the L step associated to the y advection 
    after splitting the full equation in 2x1d.

    Parameters
    ----------
    lr
        Current low rank structure.
    D1
        D1 coefficient.
    grid
        Grid class.
    """

    rhs = -(grid.coeff[0]) * np.diag(np.sin(grid.PHI)) @ lr.V @ D1[1].T

    return rhs


def Lstep3(L, B1, grid, lr, source=None):
    """
    L step of radiative transfer equation with equation splitting.

    Part of the L step associated to the collision term 
    after splitting the full equation in 2x1d.

    Parameters
    ----------
    L
        Current matrix L of low rank structure.
    B1
        B1 coefficient.
    grid
        Grid class.
    lr
        Current low rank structure.
    source
        Source term for domain decomposition simulations.
    """

    if source is None:
        rhs = (0.5 / (np.pi) * (grid.coeff[1]) * np.ones((grid.Nphi, 1)) @ B1 
               - (grid.coeff[2]) * L)
    else:
        M = np.ones((1, grid.Nphi))
        rhs = (0.5 / (np.pi) * (grid.coeff[1]) * np.ones((grid.Nphi, 1)) @ B1 
               - (grid.coeff[2]) * L 
               + 0.5 / (np.pi) * ((lr.U.T @ source) @ M).T * grid.dx * grid.dy)

    return rhs


def _orthonormal_new_columns(B, X, w):
    """
    New columns X made orthonormal to the basis B and among themselves.

    B is already orthonormal in the w-weighted inner product (B^T B w = I), so
    only the few new columns are orthogonalised against it: classical
    Gram-Schmidt twice (once loses orthogonality), then a small QR of the
    n x r_new block instead of a QR of the whole basis. Returns the new columns
    with the same weighting as B.
    """
    sw = np.sqrt(w)
    X = np.array(X, dtype=float)
    for _ in range(2):
        X -= B @ (B.T @ X * w)
    Q, _ = np.linalg.qr(X * sw, mode="reduced")
    return Q / sw


def _random(rng, shape):
    """Uniform random numbers from rng, or from the global np.random if None."""
    return rng.random(shape) if rng is not None else np.random.rand(*shape)


def add_basis_functions_1x1d(lr, grid, F_b, tol_sing_val, rng=None):
    """
    Add up to 2 basis functions from the inflow (1x1d, F_b has 2 rows).

    U and V are already orthonormal, only the new columns are orthogonalised
    against them (_orthonormal_new_columns). S only gets zero padding: the old
    QR of all columns did not change S either.

    Parameters
    ----------
    lr
        Current low rank structure.
    grid
        Grid_1x1d.
    F_b
        Boundary values, relevant for adding basis functions.
    tol_sing_val
        Tolerance for singular values.
    rng
        np.random.Generator for the random basis functions X_h. If None, the
        global np.random state is used. Give every subdomain its own generator,
        so that serial and MPI runs draw the same numbers per subdomain.
    """
    _, sing_val, QT = np.linalg.svd(F_b, full_matrices=False)
    sing_val *= np.sqrt(grid.dx * grid.dmu)
    thr = tol_sing_val * np.sqrt(grid.Nx * grid.Nmu * grid.dx * grid.dmu)
    r_b = min(int(np.sum(sing_val > thr)), grid.Nmu - grid.r)
    if r_b == 0:
        return lr, grid

    # V: new directions from the boundary (V^T V dmu = I)
    Q = _orthonormal_new_columns(lr.V, QT[:r_b].T / np.sqrt(grid.dmu), grid.dmu)
    # U: random directions (U^T U dx = I)
    X_h = _orthonormal_new_columns(lr.U, _random(rng, (grid.Nx, r_b)), grid.dx)

    lr.U = np.hstack((lr.U, X_h))
    lr.V = np.hstack((lr.V, Q))
    S = np.zeros((grid.r + r_b, grid.r + r_b))
    S[:grid.r, :grid.r] = lr.S
    lr.S = S
    grid.r += r_b
    return lr, grid


def add_basis_functions_2x1d(lr, grid, F_b, tol_sing_val, rng=None):
    """
    Add basis functions from the boundary values F_b (2x1d).

    The same as add_basis_functions_1x1d with the 2x1d grid: U lives on the
    Nx * Ny space points (U^T U dx dy = I), V on the Nphi angles
    (V^T V dphi = I). The rank is at most Nphi.

    Parameters
    ----------
    lr
        Current low rank structure.
    grid
        Grid_2x1d.
    F_b
        Boundary values, relevant for adding basis functions.
    tol_sing_val
        Tolerance for singular values.
    rng
        np.random.Generator for the random basis functions X_h, None uses the
        global np.random state.
    """
    w_x = grid.dx * grid.dy
    _, sing_val, QT = np.linalg.svd(F_b, full_matrices=False)
    sing_val *= np.sqrt(w_x * grid.dphi)
    thr = tol_sing_val * np.sqrt(grid.Nx * grid.Ny * grid.Nphi * w_x * grid.dphi)
    r_b = min(int(np.sum(sing_val > thr)), grid.Nphi - grid.r)
    if r_b == 0:
        return lr, grid

    # V: new directions from the boundary (V^T V dphi = I)
    Q = _orthonormal_new_columns(lr.V, QT[:r_b].T / np.sqrt(grid.dphi), grid.dphi)
    # U: random directions (U^T U dx dy = I)
    X_h = _orthonormal_new_columns(lr.U, _random(rng, (grid.Nx * grid.Ny, r_b)), w_x)

    lr.U = np.hstack((lr.U, X_h))
    lr.V = np.hstack((lr.V, Q))
    S = np.zeros((grid.r + r_b, grid.r + r_b))
    S[:grid.r, :grid.r] = lr.S
    lr.S = S
    grid.r += r_b
    return lr, grid


def add_basis_functions(
    lr, grid, F_b, tol_sing_val, dimensions="1x1d", rng=None
):
    """
    Add basis functions according to the inflow of the current subdomain.

    Dispatches to add_basis_functions_1x1d or add_basis_functions_2x1d,
    see there. dimensions: "1x1d" or "2x1d".
    """
    if dimensions == "1x1d":
        return add_basis_functions_1x1d(lr, grid, F_b, tol_sing_val, rng=rng)
    if dimensions == "2x1d":
        return add_basis_functions_2x1d(lr, grid, F_b, tol_sing_val, rng=rng)
    raise ValueError(f"Unknown dimensions {dimensions}")

#    # ToDo: Check if scaling here is correct
#    # (not checked yet because I mainly use v2 now)
#
#    # Compute SVD and drop singular values
#    X, sing_val, QT = np.linalg.svd(F_b, full_matrices=False)
#    if dimensions == "1x1d":
#        X /= np.sqrt(grid.dx)
#        sing_val *= np.sqrt(grid.dx * grid.dmu)
#        QT /= np.sqrt(grid.dmu)
#    elif dimensions == "2x1d":
#        X /= (np.sqrt(grid.dx) * np.sqrt(grid.dy))
#        sing_val *= np.sqrt(grid.dx * grid.dy * grid.dphi)
#        QT /= np.sqrt(grid.dphi)
#
#    if dimensions == "1x1d":
#        r_b = np.sum(sing_val > tol_sing_val * np.sqrt(grid.Nx*grid.Nmu*
#                                                (grid.dx*grid.dmu)))
#    elif dimensions == "2x1d":
#        r_b = np.sum(sing_val > tol_sing_val * np.sqrt(grid.Nx*grid.Ny*grid.Nphi*
#                                                    (grid.dx*grid.dy*grid.dphi)))
#    
#    if dimensions == "1x1d" and (
#        grid.r + r_b
#    ) > grid.Nmu:  # because rank cannot be bigger than our amount of gridpoints
#        r_b = grid.Nmu - grid.r
#    elif dimensions == "2x1d" and (
#        grid.r + r_b
#    ) > grid.Nphi:  # because rank cannot be bigger than our amount of gridpoints
#        r_b = grid.Nphi - grid.r
#    Sigma = np.zeros((F_b.shape[0], r_b))
#    np.fill_diagonal(Sigma, sing_val[:r_b])
#    Q = QT.T[:, :r_b]
#
#    # Concatenate
#    if dimensions == "1x1d":
#        n_rows = grid.Nx
#    elif dimensions == "2x1d":
#        n_rows = grid.Nx * grid.Ny
#    if rng is None:
#        X_h = np.random.rand(n_rows, r_b)
#    else:
#        X_h = rng.random((n_rows, r_b))
#    lr.U = np.concatenate((lr.U, X_h), axis=1)
#    lr.V = np.concatenate((lr.V, Q), axis=1)
#    S_extended = np.zeros((grid.r + r_b, grid.r + r_b))
#    S_extended[: grid.r, : grid.r] = lr.S
#    lr.S = S_extended
#
#    # QR-decomp
#    lr.U, R_U = np.linalg.qr(lr.U, mode="reduced")
#    if dimensions == "1x1d":
#        lr.U /= np.sqrt(grid.dx)
#        R_U *= np.sqrt(grid.dx)
#    elif dimensions == "2x1d":
#        lr.U /= (np.sqrt(grid.dx) * np.sqrt(grid.dy))
#        R_U *= (np.sqrt(grid.dx) * np.sqrt(grid.dy))
#    lr.V, R_V = np.linalg.qr(lr.V, mode="reduced")
#    if dimensions == "1x1d":
#        lr.V /= np.sqrt(grid.dmu)
#        R_V *= np.sqrt(grid.dmu)
#    elif dimensions == "2x1d":
#        lr.V /= np.sqrt(grid.dphi)
#        R_V *= np.sqrt(grid.dphi)
#    lr.S = R_U @ lr.S @ R_V.T
#
#    grid.r += r_b
#
#    return lr, grid
#

def add_basis_functions_v2(
    lr, grid, tol_int, lr_1=None, lr_2=None, option = "left_right",
    lr_left = None, lr_right = None, lr_top = None, lr_bottom = None,
    grid_1 = None, grid_2 = None, rng = None
):
    """
    Add basis functions.

    Add basis functions according to the inflow condition of current subdomain
    and a tolarance for singular values.
    The truncation is done after adding basis function in V.
    V comes orthonormal out of the SVD, so only the new U columns are
    orthogonalised (no QR of the whole U and V). rng: np.random.Generator for
    the new U columns, None uses the global np.random state.

    Parameters
    ----------
    lr
        Current low rank structure.
    grid
        Grid class.
    F_b
        Boundary values, relevant for adding basis functions.
    tol_int
        Tolerance for singular values.
    """

    if grid_1 is None:
        grid_1 = grid
    if grid_2 is None:
        grid_2 = grid
    
    if option == "left_right":
        # Left side
        idx_right = np.arange(grid_1.Nx - 1, grid_1.Nx * (grid_1.Ny + 1) - 1, grid_1.Nx)
        _, Sigma = np.linalg.qr(lr_1.U[idx_right, :] @ lr_1.S, mode="reduced")
        Sigma *= (np.sqrt(grid_1.dy))
        L_1 = lr_1.V @ Sigma.T

        #Right side
        idx_left = np.arange(0, grid_2.Nx * grid_2.Ny, grid_2.Nx)
        _, Sigma = np.linalg.qr(lr_2.U[idx_left, :] @ lr_2.S, mode="reduced")
        Sigma *= (np.sqrt(grid_2.dy))
        L_2 = lr_2.V @ Sigma.T

    elif option == "top_bottom":
        # Top side
        _, Sigma = np.linalg.qr(lr_1.U[:grid_1.Nx, :] @ lr_1.S, mode="reduced")
        Sigma *= (np.sqrt(grid_1.dx))
        L_1 = lr_1.V @ Sigma.T

        # Bottom side
        _, Sigma = np.linalg.qr(lr_2.U[-grid_2.Nx:, :] @ lr_2.S, mode="reduced")
        Sigma *= (np.sqrt(grid_2.dx))
        L_2 = lr_2.V @ Sigma.T

    # STEP 1: Set L:
    if option == "left_right" or option == "top_bottom":
        L = np.hstack((lr.V @ lr.S.T, L_1, L_2))
    elif option == "1domain":
        L = np.hstack((lr.V @ lr.S.T, 
                       lr_left.V @ lr_left.S.T, lr_right.V @ lr_right.S.T,
                       lr_top.V @ lr_top.S.T, lr_bottom.V @ lr_bottom.S.T))

    # STEP 2: Perform SVD on L:
    V_tilde, sing_val_tilde, _ = np.linalg.svd(L, full_matrices=False)
    V_tilde /= np.sqrt(grid.dphi)
    sing_val_tilde *= np.sqrt(grid.dphi)

    # STEP 3: Calculate a truncated rank r_t based on tol
    r_t = len(sing_val_tilde)
    sum_drop = (sing_val_tilde[-1]**2)
    while sum_drop < (tol_int * np.sqrt(grid.Nx*grid.Ny*grid.Nphi*
                                        (grid.dx*grid.dy*grid.dphi)))**2 and r_t > 0:
        r_t -= 1
        sum_drop += (sing_val_tilde[r_t-1]**2)

    if r_t < grid.r:
        r_t = grid.r
    if r_t > grid.Nphi:
        r_t = grid.Nphi

    # STEP 4: V_tilde is already dphi-orthonormal after the division above,
    # no rescaling and no QR needed
    V_new = V_tilde[:, :r_t]

    # STEP 5: project S onto the new basis, new rows stay zero
    S_extended = np.zeros((r_t, r_t))
    S_extended[:grid.r, :] = lr.S @ (lr.V.T @ V_new * grid.dphi)
    lr.S = S_extended
    lr.V = V_new

    # STEP 6: only the new U columns, orthogonal to the old U
    r_new = r_t - grid.r
    if r_new > 0:
        X_h = _random(rng, (grid.Nx * grid.Ny, r_new))
        lr.U = np.hstack((lr.U, _orthonormal_new_columns(lr.U, X_h,
                                                         grid.dx * grid.dy)))

    grid.r = r_t
    # Do I also need to add r_int variable here as in interpol code?

    return lr, grid


def drop_basis_functions(lr, grid, drop_tol, min_rank : int = 5, dimensions="1x1d"):
    """
    Drop basis functions.

    Drop basis functions according to some drop tolerance, 
    such that the rank does not grow drastically.

    Parameters
    ----------
    lr
        Current low rank structure.
    grid
        Grid class.
    drop_tol
        Tolerance for dropping singular values.
    min_rank
        Minimum rank for the low rank structure.
    dimensions
        Can be chosen "1x1d" or "2x1d".
    """
    U, sing_val, QT = np.linalg.svd(lr.S, full_matrices=False)

    # I do not need to rescale after this SVD

    r_prime = len(sing_val)
    sum_drop = (sing_val[-1]**2)
    if dimensions == "1x1d":
        while sum_drop < (drop_tol * np.sqrt(grid.Nx*grid.Nmu*
                                       (grid.dx*grid.dmu)))**2 and r_prime > 0:
            r_prime -= 1
            sum_drop += (sing_val[r_prime-1]**2)
    elif dimensions == "2x1d":
        while sum_drop < (drop_tol * np.sqrt(grid.Nx*grid.Ny*grid.Nphi*
                                    (grid.dx*grid.dy*grid.dphi)))**2 and r_prime > 0:
            r_prime -= 1
            sum_drop += (sing_val[r_prime-1]**2)
    
    if r_prime < min_rank:
        r_prime = min_rank
    lr.S = np.zeros((r_prime, r_prime))
    np.fill_diagonal(lr.S, sing_val[:r_prime])
    U = U[:, :r_prime]
    Q = QT.T[:, :r_prime]
    lr.U = lr.U @ U
    lr.V = lr.V @ Q
    grid.r = r_prime

    return lr, grid

def rank_adaptivity_PSI(lr, grid, tol, min_rank : int = 5):
    """
    Adaptive rank strategy.

    Rank adaptivity for PSI, when no inflow condition is given.

    Parameters
    ----------
    lr
        Current low rank structure.
    grid
        Grid class.
    tol
        Tolerance for singular values (add basis functions).
    min_rank
        Minimum rank for the low rank structure.
    """
    tol =  tol * np.sqrt(grid.Nx*grid.Ny*grid.Nphi*
                        (grid.dx*grid.dy*grid.dphi))
    tol_drop = 0.1*tol

    U, sing_val, QT = np.linalg.svd(lr.S, full_matrices=False)

    # I do not need to rescale after this SVD

    r_prime_drop = np.sum(sing_val > tol_drop)
    r_prime_add = np.sum(sing_val > tol)

    if r_prime_drop < min_rank:
        r_prime_drop = min_rank

    if r_prime_drop < grid.r:   # Remove basis functions
        lr.S = np.zeros((r_prime_drop, r_prime_drop))
        np.fill_diagonal(lr.S, sing_val[:r_prime_drop])
        U = U[:, :r_prime_drop]
        Q = QT.T[:, :r_prime_drop]
        lr.U = lr.U @ U
        lr.V = lr.V @ Q
        grid.r = r_prime_drop

    elif r_prime_add == grid.r and r_prime_add < grid.Nphi: # Add basis functions
        r_prime_add += 1

        S_extended = np.zeros((r_prime_add, r_prime_add))
        S_extended[: grid.r, : grid.r] = lr.S
        lr.S = S_extended

        lr.U = np.concatenate((lr.U, np.random.rand(grid.Nx * grid.Ny, 1)), axis=1)
        lr.V = np.concatenate((lr.V, np.random.rand(grid.Nphi, 1)), axis=1)

        lr.U, R_U = np.linalg.qr(lr.U, mode="reduced")
        lr.U /= (np.sqrt(grid.dx) * np.sqrt(grid.dy))
        R_U *= (np.sqrt(grid.dx) * np.sqrt(grid.dy))
        lr.V, R_V = np.linalg.qr(lr.V, mode="reduced")
        lr.V /= np.sqrt(grid.dphi)
        R_V *= np.sqrt(grid.dphi)
        lr.S = R_U @ lr.S @ R_V.T

        grid.r = r_prime_add

    # If both conditions are not satisfied, we leave basis as it was

    return lr, grid
