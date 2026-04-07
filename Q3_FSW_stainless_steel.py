"""
QUESTION 3: Friction Stir Welding (FSW) of 304L Stainless Steel
Tabular output only. No plots.
Uses NumPy only (no SciPy) so it runs when SciPy DLLs fail on low page-file systems.
"""
import numpy as np

T_data  =np.array([0,200,400,600,800,1000],dtype=float)
cp_data =np.array([484,540,560,590,600,610],dtype=float)
k_data  =np.array([14,19,21,24,29,30],dtype=float)
rho_data=np.array([7894,7744,7631,7518,7406,7406],dtype=float)
sig_data=np.array([240,235,200,170,42,30],dtype=float)

def ptable(headers,rows,title=""):
    if title: print(f"\n  ── {title} ──")
    cw=[max(len(str(h)),max(len(str(r[i])) for r in rows))+2 for i,h in enumerate(headers)]
    sep="+"+"+".join("-"*c for c in cw)+"+"
    print(sep); print("|"+"".join(str(h).center(c)+"|" for h,c in zip(headers,cw))); print(sep)
    for r in rows: print("|"+"".join(str(v).center(c)+"|" for v,c in zip(r,cw)))
    print(sep)

def interp_prop(T_,data): return float(np.interp(T_-273.15,T_data,data))

def lagrange_interp_eval(x_nodes, y_nodes, x):
    """Unique polynomial through (x_nodes, y_nodes), same as classic Lagrange / scipy.interpolate.lagrange."""
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    n = len(x_nodes)
    c = np.linalg.solve(np.vander(x_nodes, n), y_nodes)
    return float(np.polyval(c, x))

# ─── (i) Newton-Gregory Forward Difference ───────────────────────────────────
def ng_forward(x_pts,y_pts,x_q):
    n=len(x_pts); h=x_pts[1]-x_pts[0]
    diff=np.zeros((n,n)); diff[:,0]=y_pts.copy()
    for j in range(1,n):
        for i in range(n-j): diff[i,j]=diff[i+1,j-1]-diff[i,j-1]
    s=(x_q-x_pts[0])/h; res=diff[0,0]; st=1.0; fac=1.0
    for kk in range(1,n):
        st*=(s-(kk-1)); fac*=kk; res+=st*diff[0,kk]/fac
    return res,diff

def Q3i():
    print("\n"+"="*72)
    print("Q3 (i) – Newton-Gregory Forward Difference: Empirical Models")
    print("="*72)
    props=[("cp [J/kgK]",cp_data),("k [W/mC]",k_data),
           ("rho [kg/m3]",rho_data),("Yield [MPa]",sig_data)]
    for name,yp in props:
        _,diff=ng_forward(T_data,yp,0)
        print(f"\n  Forward-Difference Table – {name}:")
        ncols=len(T_data)
        hdr=["T[°C]"]+[f"Δ^{j}" for j in range(ncols)]
        rows=[]
        for i in range(ncols):
            row=[f"{T_data[i]:.0f}"]
            for j in range(ncols-i): row.append(f"{diff[i,j]:.4f}")
            for _ in range(i): row.append("")
            rows.append(row)
        ptable(hdr,rows)
        # Interpolated values
        T_eval=[0,100,200,300,400,500,600,700,800,900,1000]
        rows2=[[f"{T_}",f"{ng_forward(T_data,yp,T_)[0]:.4f}",
                f"{float(np.interp(T_,T_data,yp)):.4f}"] for T_ in T_eval]
        ptable(["T[°C]","NG Interpolated","Linear Interp"],rows2,
               f"Interpolated values for {name}")

# ─── (ii) Newton-Raphson + Inverse Lagrange ──────────────────────────────────
def k_poly(T): return (14+0.0389*T-8.0208e-5*T**2+3.125e-8*T**3
                       +1.3021e-10*T**4-1.0417e-13*T**5)
def dk_poly(T): return (0.0389-2*8.0208e-5*T+3*3.125e-8*T**2
                        +4*1.3021e-10*T**3-5*1.0417e-13*T**4)

def Q3ii():
    print("\n"+"="*72)
    print("Q3 (ii) – Newton-Raphson & Inverse Lagrange for k=27 W/m°C")
    print("="*72)
    k_t=27.0; T_nr=500.0
    rows=[]
    for i in range(50):
        f=k_poly(T_nr)-k_t; df=dk_poly(T_nr); T_new=T_nr-f/df; err=abs(T_new-T_nr)
        rows.append([str(i+1),f"{T_nr:.6f}",f"{k_poly(T_nr):.6f}",f"{f:.6f}",f"{err:.4e}"])
        T_nr=T_new
        if err<1e-10: break
    ptable(["Iter","T [°C]","k(T)","f=k-27","Error"],rows,"Newton-Raphson Iterations")
    print(f"\n  → T (Newton-Raphson)  = {T_nr:.6f} °C  when k=27 W/m°C")
    T_lag=lagrange_interp_eval(k_data, T_data, k_t)
    print(f"  → T (Inverse Lagrange)= {T_lag:.6f} °C  when k=27 W/m°C")
    print(f"  → |Difference|        = {abs(T_nr-T_lag):.6f} °C")

# ─── (iii a) Crank-Nicolson 1-D Transient ────────────────────────────────────
def Q3iii_a():
    print("\n"+"="*72)
    print("Q3 (iiia) – Crank-Nicolson: 1-D Transient FSW")
    print("="*72)
    Lz=0.02; N=21; dz=Lz/(N-1); dt=0.05; t_end=30.0; M=int(t_end/dt)
    hconv=10.0; sc=5.6e-8; ep=0.9; Tc=298.0; Tw=1200.0
    z_arr=np.linspace(0,Lz,N); T=np.ones(N)*Tc
    snap_t=[0,5,10,20,30]; snaps={0:T.copy()}

    for m in range(M):
        T_old=T.copy()
        km=np.array([interp_prop(T_old[i],k_data) for i in range(N)])
        rm=np.array([interp_prop(T_old[i],rho_data) for i in range(N)])
        cpm=np.array([interp_prop(T_old[i],cp_data) for i in range(N)])
        A=np.zeros((N,N)); b=np.zeros(N)
        A[0,0]=1; b[0]=Tw
        for i in range(1,N-1):
            rc=rm[i]*cpm[i]; ki=km[i]; r=ki*dt/(rc*dz**2)
            A[i,i-1]=-r/2; A[i,i]=1+r; A[i,i+1]=-r/2
            b[i]=(r/2)*T_old[i-1]+(1-r)*T_old[i]+(r/2)*T_old[i+1]
        kN=km[-1]; hr=4*sc*ep*T_old[-1]**3
        A[-1,-2]=-kN/dz; A[-1,-1]=kN/dz+hconv+hr
        b[-1]=hconv*Tc+hr*Tc-3*sc*ep*T_old[-1]**4+4*sc*ep*T_old[-1]**3*Tc
        T=np.linalg.solve(A,b)
        tc=(m+1)*dt
        if any(abs(tc-ts)<dt/2 for ts in snap_t): snaps[round(tc)]=T.copy()

    tk=sorted(snaps.keys())
    hdr=["z [m]"]+[f"t={t}s [K]" for t in tk]
    rows=[[f"{z_arr[i]:.5f}"]+[f"{snaps[t][i]:.4f}" for t in tk] for i in range(N)]
    ptable(hdr,rows,"Temperature Distribution T(z,t) in K")

# ─── (iii b) RK4 + Shooting 1-D Steady ───────────────────────────────────────
def Q3iii_b():
    print("\n"+"="*72)
    print("Q3 (iiib) – RK4 + Shooting: 1-D Steady-State FSW")
    print("="*72)
    Lz=0.02; Tw=1200.0; N=300; z_arr=np.linspace(0,Lz,N); dz=z_arr[1]-z_arr[0]

    def ode(z,s):
        T_=s[0]; dT=s[1]
        k_=float(np.interp(T_-273.15,T_data,k_data))
        dkdT=(float(np.interp(T_+1-273.15,T_data,k_data))
              -float(np.interp(T_-1-273.15,T_data,k_data)))/2
        d2T=-dkdT*dT**2/k_
        return np.array([dT,d2T])

    def shoot(s0):
        s=np.array([Tw,s0])
        for z in z_arr[:-1]:
            k1=ode(z,s); k2=ode(z+dz/2,s+dz/2*k1)
            k3=ode(z+dz/2,s+dz/2*k2); k4=ode(z+dz,s+dz*k3)
            s=s+(dz/6)*(k1+2*k2+2*k3+k4)
        return s[1]

    lo,hi=-5e4,0.0
    rows_bi=[]
    for it in range(80):
        mid=(lo+hi)/2; F=shoot(mid)
        rows_bi.append([str(it+1),f"{lo:.4f}",f"{hi:.4f}",f"{mid:.4f}",f"{F:.6e}"])
        if F*shoot(lo)<0: hi=mid
        else: lo=mid
        if abs(hi-lo)<1e-8: break
    ptable(["Iter","s_lo","s_hi","s_mid","F(s_mid)"],rows_bi,"Shooting Bisection")

    s_star=(lo+hi)/2
    T_sol=[Tw]; s=np.array([Tw,s_star])
    for z in z_arr[:-1]:
        k1=ode(z,s); k2=ode(z+dz/2,s+dz/2*k1)
        k3=ode(z+dz/2,s+dz/2*k2); k4=ode(z+dz,s+dz*k3)
        s=s+(dz/6)*(k1+2*k2+2*k3+k4); T_sol.append(s[0])
    T_sol=np.array(T_sol)
    step=max(1,N//25)
    rows=[[f"{z_arr[i]:.6f}",f"{T_sol[i]:.6f}"] for i in range(0,N,step)]
    rows.append([f"{z_arr[-1]:.6f}",f"{T_sol[-1]:.6f}"])
    ptable(["z [m]","T [K]"],rows,"Steady-State Temperature Profile")
    print(f"  s* = {s_star:.6f} K/m  |  T(z=0)={T_sol[0]:.2f}K  |  T(z=L)={T_sol[-1]:.2f}K")

# ─── (iv a) ADI 2-D Transient ────────────────────────────────────────────────
def Q3iv_a():
    print("\n"+"="*72)
    print("Q3 (iva) – ADI Method: 2-D Transient FSW (snapshot table)")
    print("="*72)
    Lx,Lz=0.03,0.02; Nx,Nz=16,11
    dx=Lx/(Nx-1); dz=Lz/(Nz-1); dt=0.1; t_end=20.0; M=int(t_end/dt)
    Tc=298.0; Tw=1200.0; k_=21.0; rho_=7631.0; cp_=560.0
    alpha=k_/(rho_*cp_); rx=alpha*dt/(2*dx**2); rz=alpha*dt/(2*dz**2)
    T=np.ones((Nx,Nz))*Tc
    x_arr=np.linspace(0,Lx,Nx); z_arr=np.linspace(0,Lz,Nz)

    def tdma(a,b,c,d):
        n=len(d); c_=c.copy().astype(float); d_=d.copy().astype(float)
        for i in range(1,n):
            m=a[i]/b[i-1]; b[i]-=m*c_[i-1]; d_[i]-=m*d_[i-1]
        x=np.zeros(n); x[-1]=d_[-1]/b[-1]
        for i in range(n-2,-1,-1): x[i]=(d_[i]-c_[i]*x[i+1])/b[i]
        return x

    snaps={}
    for m in range(M):
        Ts=T.copy()
        for j in range(Nz):
            a=np.zeros(Nx); b=np.zeros(Nx); c=np.zeros(Nx); d=np.zeros(Nx)
            a[0]=0; b[0]=1; c[0]=0; d[0]=Tw
            for i in range(1,Nx-1):
                a[i]=-rx; b[i]=1+2*rx; c[i]=-rx
                d[i]=(T[i,j]+rz*(T[i,j+1]-2*T[i,j]+T[i,j-1]) if 0<j<Nz-1 else T[i,j])
            a[-1]=0; b[-1]=1; c[-1]=0; d[-1]=Tc
            Ts[:,j]=tdma(a,b.copy(),c,d)
        for i in range(Nx):
            a=np.zeros(Nz); b=np.zeros(Nz); c=np.zeros(Nz); d=np.zeros(Nz)
            a[0]=0; b[0]=1; c[0]=0; d[0]=Tc
            for j in range(1,Nz-1):
                a[j]=-rz; b[j]=1+2*rz; c[j]=-rz
                d[j]=(Ts[i,j]+rx*(Ts[i+1,j]-2*Ts[i,j]+Ts[i-1,j]) if 0<i<Nx-1 else Ts[i,j])
            a[-1]=-1; b[-1]=1; c[-1]=0; d[-1]=0
            T[i,:]=tdma(a,b.copy(),c,d)
        tc=(m+1)*dt
        if any(abs(tc-ts)<dt/2 for ts in [5,10,15,20]): snaps[round(tc)]=T.copy()

    for t_s,Ts in sorted(snaps.items()):
        hdr=["x\\z"]+[f"z={z_arr[j]*1000:.1f}mm" for j in range(0,Nz,2)]
        rows=[[f"x={x_arr[i]*1000:.1f}mm"]+[f"{Ts[i,j]:.2f}" for j in range(0,Nz,2)]
              for i in range(0,Nx,3)]
        ptable(hdr,rows,f"ADI Temperature [K] at t={t_s}s")

# ─── (iv b) 2-D Steady ───────────────────────────────────────────────────────
def Q3iv_b():
    print("\n"+"="*72)
    print("Q3 (ivb) – 2-D Steady-State FSW (t→∞, Gauss-Seidel)")
    print("="*72)
    Lx,Lz=0.03,0.02; Nx,Nz=16,11
    x_arr=np.linspace(0,Lx,Nx); z_arr=np.linspace(0,Lz,Nz)
    T=np.ones((Nx,Nz))*298.0; T[0,:]=1200.0; T[-1,:]=298.0
    for _ in range(8000):
        To=T.copy()
        for i in range(1,Nx-1):
            for j in range(1,Nz-1):
                T[i,j]=0.25*(T[i+1,j]+T[i-1,j]+T[i,j+1]+T[i,j-1])
        T[:,0]=T[:,1]; T[:,-1]=T[:,-2]
        if np.max(np.abs(T-To))<1e-7: break
    hdr=["x\\z"]+[f"z={z_arr[j]*1000:.1f}mm" for j in range(Nz)]
    rows=[[f"x={x_arr[i]*1000:.1f}mm"]+[f"{T[i,j]:.2f}" for j in range(Nz)]
          for i in range(Nx)]
    ptable(hdr,rows,"Steady-State 2-D Temperature Field [K]")

if __name__=="__main__":
    Q3i(); Q3ii(); Q3iii_a(); Q3iii_b(); Q3iv_a(); Q3iv_b()
    print("\n✓ Question 3 complete.")
