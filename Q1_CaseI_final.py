"""
QUESTION 1 – CASE I: 2-D Steady-State FDM (Linearised Radiation)
=================================================================
Boundary conditions (lecturer's handwritten notes):
  Left   (j=0.00): T = 373 K  [Dirichlet – fin base, Tb]
  Right  (j=0.10): T = 343 K  [Robin BC result at fin tip, i=1..19]
                   T = 298 K  [corner, i=0]
                   T = 293 K  [corner, i=20]
  Bottom (i=00):   T = 298 K  [convective Robin → 298K, j=1..10]
                   T = 373 K  [corner, j=0]
  Top    (i=20):   T = 293 K  [convective Robin → 293K, j=1..10]
                   T = 373 K  [corner, j=0]

Grid: Δx = Δy = 0.01 m   →  11 cols (j=0..10), 21 rows (i=0..20)
      x spans 0 to 0.10 m (fin length L);  y spans 0 to 0.20 m (2w)

Governing PDE (linearised T⁴, Case I):
  ∂²T/∂x² + ∂²T/∂y² − m²(T − T∞) = 0
  m² = 2(h + 4σεT∞³) / (k · w)

Given: L=0.1m, Δx=0.01m, Δy=0.001m(stated)/0.01m(used for domain),
       k=50W/mK, h=8W/m²K, σ=5.6×10⁻⁸, ε=0.9, T∞=300K, Tb=373K
"""
import numpy as np

# ─── Grid ──────────────────────────────────────────────────────────────────
nx = 11;   ny = 21
dx = 0.01; dy = 0.01    # Δx = Δy = 0.01 m  (square grid)

# ─── Physical parameters ────────────────────────────────────────────────────
k     = 50.0          # thermal conductivity [W/mK]
h     = 8.0           # convective heat transfer coeff [W/m²K]
sigma = 5.6e-8        # Stefan-Boltzmann constant
eps   = 0.9           # surface emissivity
T_inf = 300.0         # ambient/fluid temperature [K]
Tb    = 373.0         # fin base temperature [K]
w     = (ny-1)*dy/2   # fin half-width [m] = 0.10 m (domain spans 2w=0.20m)

# Linearised radiation (Case I: T⁴ ≈ 4T∞³T − 3T∞⁴)
hr = 4.0*sigma*eps*T_inf**3   # effective radiation coeff [W/m²K]
H  = h + hr                    # combined surface transfer coeff [W/m²K]
m2 = 2.0*H / (k*w)            # source term coefficient [m⁻²]

print("─"*65)
print("QUESTION 1 – CASE I: 2-D Steady-State FDM")
print("─"*65)
print(f"Grid   : Δx={dx}m  Δy={dy}m  →  {ny}×{nx} nodes")
print(f"Domain : x ∈ [0, {(nx-1)*dx}]m   y ∈ [0, {(ny-1)*dy}]m (2w={2*w}m)")
print(f"Physics: k={k} W/mK  h={h} W/m²K  hr={hr:.4f} W/m²K  H={H:.4f} W/m²K")
print(f"         T∞={T_inf}K  Tb={Tb}K  w={w}m")
print(f"Source : m² = 2H/(k·w) = {m2:.4f} m⁻²   m = {m2**0.5:.4f} m⁻¹")
print("─"*65)

# ─── Boundary values ────────────────────────────────────────────────────────
T_base   = 373.0   # fin base  (j=0, all i)
T_tip    = 343.0   # fin tip   (j=10, i=1..19)
T_bottom = 298.0   # bottom BC (i=0,  j=1..10)
T_top    = 293.0   # top BC    (i=20, j=1..10)

# ─── FD Assembly ────────────────────────────────────────────────────────────
N = nx*ny
def g(i,j): return i*nx+j

A = np.zeros((N,N)); b = np.zeros(N)

for i in range(ny):
    for j in range(nx):
        n = g(i,j)
        # ── Boundary nodes (Dirichlet) ──────────────────────────────────
        if i == 0:        # bottom row
            A[n,n]=1; b[n]=(T_base if j==0 else T_bottom); continue
        if i == ny-1:     # top row
            A[n,n]=1; b[n]=(T_base if j==0 else T_top);    continue
        if j == 0:        # left column (base)
            A[n,n]=1; b[n]=T_base;    continue
        if j == nx-1:     # right column (tip)
            A[n,n]=1; b[n]=T_tip;     continue
        # ── Interior nodes ──────────────────────────────────────────────
        # ∂²T/∂x² + ∂²T/∂y² − m²·T = −m²·T∞
        A[n, g(i,  j+1)] =  1/dx**2
        A[n, g(i,  j-1)] =  1/dx**2
        A[n, g(i+1,j  )] =  1/dy**2
        A[n, g(i-1,j  )] =  1/dy**2
        A[n, n]           = -2*(1/dx**2 + 1/dy**2) - m2
        b[n]              = -m2*T_inf

T_sol = np.linalg.solve(A, b).reshape(ny, nx)

# ─── Print full table (top → bottom, matches image layout) ──────────────────
print("\nTemperature Distribution T(i,j) [K]:")
print(f"  {'i':>5}  " + "  ".join(f"{j*dx:>5.2f}" for j in range(nx)))
print("  " + "─"*74)
for i in range(ny-1, -1, -1):
    row_str = "  ".join(f"{T_sol[i,j]:>5.1f}" for j in range(nx))
    print(f"  i{i:02d}   {row_str}")

# ─── Summary statistics ──────────────────────────────────────────────────────
print("\n" + "─"*65)
print(f"  T_max = {T_sol.max():.2f} K   T_min = {T_sol.min():.2f} K")
print(f"  T at fin centre (i=10,j=5) = {T_sol[10,5]:.2f} K")
print(f"  T at fin base   (j=0)      = {T_sol[:,0].mean():.2f} K (avg)")
print(f"  T at fin tip    (j=10)     = {T_sol[:,nx-1].mean():.2f} K (avg)")

# ─── Node-by-node values table ───────────────────────────────────────────────
print("\nAll nodal temperatures [K] (rows = i from top to bottom):")
print("─"*74)
print(f"  {'Node':>8} | " + " | ".join(f" j={j:02d} " for j in range(nx)))
print("─"*74)
for i in range(ny-1,-1,-1):
    print(f"  i = {i:02d}  | " + " | ".join(f"{T_sol[i,j]:>6.1f}" for j in range(nx)))
print("─"*74)

