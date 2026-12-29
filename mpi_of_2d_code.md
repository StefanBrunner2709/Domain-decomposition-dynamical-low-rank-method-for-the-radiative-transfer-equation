# Some notes

Each block stores its own low rank state $f \approx U S V^T$

+ $U$ holds the space part with size $Nx\cdot Ny \times r$
+ $V$ holds the angle part witz size $Nphi \times r$
+ $S$ is a small $r \times r$ matrix the rank differs per block

There are two nested splittings

![alt text](image.png)

One time step solves three problems in a row

1. $x$ advection $\partial_t f = - \cos(\varphi)\partial_x f$ giving $f^*$
2. $y$ advection $\partial_t f = - \sin(\varphi)\partial_y f$ starting from $f^*$ going to $f^**$
3. Scattering, absorption and source term, starting from $f^**$ gives $f^{n+1}$

The inner loop is the projector splitting $(K,S,L)$ within each of this

+ K: set K = U S, advance it in space, then QR gives the new U.
+ S: advance S with the opposite sign, because K and L both contain that part.
+ L: set L = V Sᵀ, advance it in angle, then QR gives the new V and S.


Around each Advection step `add_basis` first extends `V` with the neighbours directions, otherwise the block cannot represent the inflow. `drop_basis` then truncates this again.