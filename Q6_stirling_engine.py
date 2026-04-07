"""
QUESTION 6: Free-Piston Stirling Engine – RK4 + FDM + Exact
Tabular output only. No plots.
"""
import numpy as np

def ptable(headers,rows,title=""):
    if title: print(f"\n  ── {title} ──")
    cw=[max(len(str(h)),max(len(str(r[i])) for r in rows))+2 for i,h in enumerate(headers)]
    sep="+"+"+".join("-"*c for c in cw)+"+"
    print(sep); print("|"+"".join(str(h).center(c)+"|" for h,c in zip(headers,cw))); print(sep)
    for r in rows: print("|"+"".join(str(v).center(c)+"|" for v,c in zip(r,cw)))
    print(sep)


md=1.5; cd=10.0; kd=10000.0; ye=60e-3
mp=6.0; cp_=80.0; kp=34832.0; xe=264e-3
Ak=3e-4; Ap=20e-4; pw=1525262.0/2; pb=1525262.0

def main():
    print("\n"+"="*72); print("QUESTION 6: Free-Piston Stirling Engine (t=0–2s)"); print("="*72)
    dp=pw-pb

    def odes(t,s):
        y,yd,x,xd=s
        ydd=(Ak*dp-cd*yd-kd*(y-ye))/md
        xdd=((Ap-Ak)*dp-cp_*xd-kp*(x-xe))/mp
        return np.array([yd,ydd,xd,xdd])

    # RK4
    dt=0.001; t_end=2.0; t_arr=np.arange(0,t_end+dt,dt)
    s=np.array([ye,0.0,xe,0.0]); y_rk=[ye]; x_rk=[xe]
    for t_ in t_arr[:-1]:
        k1=odes(t_,s); k2=odes(t_+dt/2,s+dt/2*k1)
        k3=odes(t_+dt/2,s+dt/2*k2); k4=odes(t_+dt,s+dt*k3)
        s=s+(dt/6)*(k1+2*k2+2*k3+k4); y_rk.append(s[0]); x_rk.append(s[2])

    # FDM
    N=len(t_arr); y_fd=np.zeros(N); x_fd=np.zeros(N)
    yd_fd=np.zeros(N); xd_fd=np.zeros(N)
    y_fd[0]=ye; x_fd[0]=xe
    d0=odes(0,np.array([ye,0,xe,0]))
    y_fd[1]=ye+0.5*dt**2*d0[1]; x_fd[1]=xe+0.5*dt**2*d0[3]
    yd_fd[1]=dt*d0[1]; xd_fd[1]=dt*d0[3]
    for n in range(1,N-1):
        dn=odes(t_arr[n],np.array([y_fd[n],yd_fd[n],x_fd[n],xd_fd[n]]))
        y_fd[n+1]=2*y_fd[n]-y_fd[n-1]+dt**2*dn[1]
        x_fd[n+1]=2*x_fd[n]-x_fd[n-1]+dt**2*dn[3]
        yd_fd[n+1]=(y_fd[n+1]-y_fd[n-1])/(2*dt)
        xd_fd[n+1]=(x_fd[n+1]-x_fd[n-1])/(2*dt)

    # Exact
    A_d=Ak*dp/kd; A_p=(Ap-Ak)*dp/kp
    omd=np.sqrt(abs(kd/md-(cd/(2*md))**2))
    omp=np.sqrt(abs(kp/mp-(cp_/(2*mp))**2))
    Phd=np.arctan2(omd,cd/(2*md)); Php=np.arctan2(omp,cp_/(2*mp))
    y_ex=(ye+A_d+(ye-ye-A_d)*np.exp(-cd/(2*md)*t_arr)
          *(1+omd*np.sin(omd*t_arr+Phd)/omd))
    x_ex=(xe+A_p+(xe-xe-A_p)*np.exp(-cp_/(2*mp)*t_arr)
          *(1+omp*np.sin(omp*t_arr+Php)/omp))

    step=max(1,int(0.1/dt))
    rows=[]
    for i in range(0,len(t_arr),step):
        yrk=y_rk[i]; xrk=x_rk[i]
        rows.append([f"{t_arr[i]:.3f}",
                     f"{yrk*1000:.6f}",f"{y_fd[i]*1000:.6f}",f"{y_ex[i]*1000:.6f}",
                     f"{abs(yrk-y_ex[i])*1000:.6e}",f"{abs(y_fd[i]-y_ex[i])*1000:.6e}",
                     f"{xrk*1000:.6f}",f"{x_fd[i]*1000:.6f}",f"{x_ex[i]*1000:.6f}",
                     f"{abs(xrk-x_ex[i])*1000:.6e}",f"{abs(x_fd[i]-x_ex[i])*1000:.6e}"])
    ptable(["t[s]","y_RK[mm]","y_FD[mm]","y_ex[mm]","ey_RK[mm]","ey_FD[mm]",
            "x_RK[mm]","x_FD[mm]","x_ex[mm]","ex_RK[mm]","ex_FD[mm]"],rows,
           "Displacer y(t) and Piston x(t): RK4 vs FDM vs Exact")

    y_rk=np.array(y_rk); x_rk=np.array(x_rk)
    print(f"\n  Max |y error| RK4={np.max(np.abs(y_rk-y_ex))*1000:.6e}mm  "
          f"FDM={np.max(np.abs(y_fd-y_ex))*1000:.6e}mm")
    print(f"  Max |x error| RK4={np.max(np.abs(x_rk-x_ex))*1000:.6e}mm  "
          f"FDM={np.max(np.abs(x_fd-x_ex))*1000:.6e}mm")

if __name__=="__main__":
    main()
    print("\n✓ Question 6 complete.")
