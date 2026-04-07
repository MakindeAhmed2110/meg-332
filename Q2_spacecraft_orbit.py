"""
QUESTION 2: Apollo Spacecraft Orbital Mechanics
RK4 and Finite Difference – tabular output only.
"""
import numpy as np

G=6.67259e-11; M=5.974e24; m=7.348e22
D=3.844e8; d=4.669e6; Omega=2.661e-6
mu=m/(m+M); mu_st=M/(m+M)
x0=4.613e8; y0=0.0; xd0=0.0; yd0=-1074.0

def ptable(headers,rows,title=""):
    if title: print(f"\n  ── {title} ──")
    cw=[max(len(str(h)),max(len(str(r[i])) for r in rows))+2 for i,h in enumerate(headers)]
    sep="+"+"+".join("-"*c for c in cw)+"+"
    print(sep); print("|"+"".join(str(h).center(c)+"|" for h,c in zip(headers,cw))); print(sep)
    for r in rows: print("|"+"".join(str(v).center(c)+"|" for v,c in zip(r,cw)))
    print(sep)

def r1(x,y): return np.sqrt((x+d)**2+y**2)
def r2(x,y): return np.sqrt((D-d-x)**2+y**2)

def derivs(t,s):
    x,y,xd,yd=s
    r1v=r1(x,y); r2v=r2(x,y)
    xdd=-G*(M*(x+mu*D)/r1v**3+m*(x-mu_st*D)/r2v**3)+Omega**2*x+2*Omega*yd
    ydd=-G*(M*y/r1v**3+m*y/r2v**3)+Omega**2*y-2*Omega*xd
    return np.array([xd,yd,xdd,ydd])

def rk4_orbit(dt,t_end):
    t=0.0; s=np.array([x0,y0,xd0,yd0])
    out=[(0.0,x0,y0,xd0,yd0)]
    while t<t_end:
        k1=derivs(t,s); k2=derivs(t+dt/2,s+dt/2*k1)
        k3=derivs(t+dt/2,s+dt/2*k2); k4=derivs(t+dt,s+dt*k3)
        s=s+(dt/6)*(k1+2*k2+2*k3+k4); t+=dt
        out.append((t,s[0],s[1],s[2],s[3]))
    return out

def fd_orbit(dt,t_end):
    N=int(t_end/dt)+1
    t_a=np.linspace(0,t_end,N)
    x_a=np.zeros(N); y_a=np.zeros(N); xd_a=np.zeros(N); yd_a=np.zeros(N)
    x_a[0]=x0; y_a[0]=y0; xd_a[0]=xd0; yd_a[0]=yd0
    d0=derivs(0,np.array([x0,y0,xd0,yd0]))
    x_a[1]=x0+dt*xd0+0.5*dt**2*d0[2]; y_a[1]=y0+dt*yd0+0.5*dt**2*d0[3]
    xd_a[1]=xd0+dt*d0[2]; yd_a[1]=yd0+dt*d0[3]
    for n in range(1,N-1):
        dn=derivs(t_a[n],np.array([x_a[n],y_a[n],xd_a[n],yd_a[n]]))
        x_a[n+1]=2*x_a[n]-x_a[n-1]+dt**2*dn[2]
        y_a[n+1]=2*y_a[n]-y_a[n-1]+dt**2*dn[3]
        xd_a[n+1]=(x_a[n+1]-x_a[n-1])/(2*dt)
        yd_a[n+1]=(y_a[n+1]-y_a[n-1])/(2*dt)
    return t_a,x_a,y_a,xd_a,yd_a

if __name__=="__main__":
    print("="*72)
    print("QUESTION 2: Apollo Spacecraft – Earth-Moon Orbital Mechanics")
    print("="*72)
    dt=100.0; t_end=86400.0*3  # 3 days

    print("\n  Solving with RK4...")
    rk=rk4_orbit(dt,t_end)
    print(f"  Total RK4 steps: {len(rk)-1}")

    print("\n  Solving with Finite Difference (Leapfrog)...")
    t_fd,x_fd,y_fd,xd_fd,yd_fd=fd_orbit(dt,t_end)

    # Sample every ~4 hours
    step=max(1,int(4*3600/dt))
    rk_s=rk[::step]; fd_idx=list(range(0,len(t_fd),step))

    # RK4 table
    rows=[]
    for t_,x_,y_,xd_,yd_ in rk_s:
        rows.append([f"{t_/3600:.3f}",f"{x_/1e8:.8f}",f"{y_/1e8:.8f}",
                     f"{xd_:.4f}",f"{yd_:.4f}"])
    ptable(["t [hr]","x [×10⁸m]","y [×10⁸m]","x' [m/s]","y' [m/s]"],
           rows, "RK4 Solution: x(t), y(t), velocities")

    # FD table
    rows2=[]
    for n in fd_idx:
        rows2.append([f"{t_fd[n]/3600:.3f}",f"{x_fd[n]/1e8:.8f}",f"{y_fd[n]/1e8:.8f}",
                      f"{xd_fd[n]:.4f}",f"{yd_fd[n]:.4f}"])
    ptable(["t [hr]","x [×10⁸m]","y [×10⁸m]","x' [m/s]","y' [m/s]"],
           rows2, "Finite Difference Solution: x(t), y(t), velocities")

    # Comparison table
    rows3=[]
    for i,(t_,x_rk,y_rk,_,__) in enumerate(rk_s):
        j=fd_idx[i] if i<len(fd_idx) else -1
        dx_=abs(x_rk-x_fd[j]); dy_=abs(y_rk-y_fd[j])
        rows3.append([f"{t_/3600:.3f}",
                      f"{x_rk/1e8:.8f}",f"{x_fd[j]/1e8:.8f}",f"{dx_/1e4:.4f}",
                      f"{y_rk/1e8:.8f}",f"{y_fd[j]/1e8:.8f}",f"{dy_/1e4:.4f}"])
    ptable(["t[hr]","x_RK4","x_FD","|Δx|[×10⁴m]","y_RK4","y_FD","|Δy|[×10⁴m]"],
           rows3, "RK4 vs FDM Comparison Table (positions in ×10⁸m)")

    print("\n✓ Question 2 complete.")
