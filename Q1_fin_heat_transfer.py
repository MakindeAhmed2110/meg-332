"""
QUESTION 1: Heat Transfer in a Fin (1-D cases)
All results printed as numerical tables. No plots.
Parameters: L=0.1m, w=0.01m, T_inf=300K, sigma=5.6e-8, k=50 W/mK,
            h=8 W/m2K, rho=7800 kg/m3, cp=2800 J/kgK, Tb=500K, eps=0.9
"""
import numpy as np

L=0.1; w=0.01; T_inf=300.0
sigma=5.6e-8; k=50.0; h=8.0
rho=7800.0; cp=2800.0; Tb=500.0; eps=0.9

def ptable(headers, rows, title=""):
    if title: print(f"\n  ── {title} ──")
    cw=[max(len(str(h)),max(len(str(r[i])) for r in rows))+2 for i,h in enumerate(headers)]
    sep="+"+"+".join("-"*c for c in cw)+"+"
    print(sep)
    print("|"+"".join(str(h).center(c)+"|" for h,c in zip(headers,cw)))
    print(sep)
    for r in rows:
        print("|"+"".join(str(v).center(c)+"|" for v,c in zip(r,cw)))
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# CASE II – 1-D Steady, RK4 + Shooting
# ══════════════════════════════════════════════════════════════════════════════
def rk4_step(f,x,y,h_):
    k1=f(x,y); k2=f(x+h_/2,y+h_/2*k1)
    k3=f(x+h_/2,y+h_/2*k2); k4=f(x+h_,y+h_*k3)
    return y+(h_/6)*(k1+2*k2+2*k3+k4)

def case_II():
    print("\n"+"="*72)
    print("CASE II: 1-D Steady ODE – RK4 + Shooting Method")
    print("="*72)
    N=200; x_arr=np.linspace(0,L,N); dx=x_arr[1]-x_arr[0]

    def ode(x,s):
        d2T=(2*h/(w*k))*(s[0]-T_inf)+(2*sigma*eps/(w*k))*(s[0]**4-T_inf**4)
        return np.array([s[1],d2T])

    def shoot(s0):
        s=np.array([Tb,s0])
        for x in x_arr[:-1]: s=rk4_step(ode,x,s,dx)
        return s[1]

    # Bisection
    lo,hi=-2000.0,0.0
    print("\n  Shooting bisection iterations:")
    print(f"  {'Iter':>5}  {'s_lo':>14}  {'s_hi':>14}  {'s_mid':>14}  {'F(s_mid)':>14}")
    for it in range(60):
        mid=(lo+hi)/2.0; F=shoot(mid)
        if it<15 or it%10==0:
            print(f"  {it+1:>5}  {lo:>14.6f}  {hi:>14.6f}  {mid:>14.6f}  {F:>14.6e}")
        if F*shoot(lo)<0: hi=mid
        else: lo=mid
        if abs(hi-lo)<1e-10: break
    s_star=(lo+hi)/2.0
    print(f"\n  → Converged: s* = {s_star:.8f} K/m")

    # Reconstruct
    T_sol=[Tb]; G_sol=[s_star]; s=np.array([Tb,s_star])
    for x in x_arr[:-1]:
        s=rk4_step(ode,x,s,dx); T_sol.append(s[0]); G_sol.append(s[1])
    T_sol=np.array(T_sol); G_sol=np.array(G_sol)

    rows=[]; step=max(1,N//25)
    for i in range(0,N,step):
        rows.append([f"{x_arr[i]:.5f}",f"{T_sol[i]:.6f}",f"{G_sol[i]:.6f}"])
    rows.append([f"{x_arr[-1]:.5f}",f"{T_sol[-1]:.6f}",f"{G_sol[-1]:.6f}"])
    ptable(["x [m]","T [K]","dT/dx [K/m]"], rows,
           "Temperature and Gradient Profile (RK4+Shooting)")

    print(f"\n  Summary:")
    print(f"  T(x=0)   = {T_sol[0]:.4f} K  (BC check, should = {Tb} K)")
    print(f"  T(x=L)   = {T_sol[-1]:.4f} K")
    print(f"  dT/dx(L) = {G_sol[-1]:.6f} K/m  (BC check, should ≈ 0)")


# ══════════════════════════════════════════════════════════════════════════════
# CASE III – 1-D Transient, Crank-Nicolson
# ══════════════════════════════════════════════════════════════════════════════
def case_III():
    print("\n"+"="*72)
    print("CASE III: 1-D Transient – Crank-Nicolson (dt=0.5s, N=21 nodes)")
    print("="*72)
    N=21; dx=L/(N-1); dt=0.5; t_end=200.0; M=int(t_end/dt)
    x_arr=np.linspace(0,L,N)
    T=np.ones(N)*T_inf
    alpha=k/(rho*cp); r=alpha*dt/dx**2
    snap_t=[0,25,50,75,100,150,200]
    snaps={0:T.copy()}

    for m in range(M):
        T_old=T.copy(); A=np.zeros((N,N)); b=np.zeros(N)
        A[0,0]=1.0; b[0]=Tb
        cc=(2*h/w)*dt/(2*rho*cp)
        for i in range(1,N-1):
            src=(2*sigma*eps/w)*(T_old[i]**4-T_inf**4)/(rho*cp)
            A[i,i-1]=-r/2; A[i,i]=1+r+cc; A[i,i+1]=-r/2
            b[i]=(r/2)*T_old[i-1]+(1-r-cc)*T_old[i]+(r/2)*T_old[i+1]\
                 +(2*h/w)*dt*T_inf/(2*rho*cp)-dt*src
        A[-1,-2]=-k/dx; A[-1,-1]=k/dx+h+4*sigma*eps*T_old[-1]**3
        b[-1]=h*T_inf-3*sigma*eps*T_old[-1]**4+4*sigma*eps*T_old[-1]**3*T_old[-1]
        T=np.linalg.solve(A,b)
        t_c=(m+1)*dt
        if any(abs(t_c-ts)<dt/2 for ts in snap_t): snaps[round(t_c)]=T.copy()

    tk=sorted(snaps.keys())
    hdr=["x [m]"]+[f"t={t}s [K]" for t in tk]
    rows=[[f"{x_arr[i]:.5f}"]+[f"{snaps[t][i]:.4f}" for t in tk] for i in range(N)]
    ptable(hdr, rows, "Temperature Distribution T(x,t) in K")

    print("\n  Tip (x=L) temperature evolution:")
    ptable(["Time [s]","T_tip [K]","T_base [K]","T_mid [K]"],
           [[str(t),f"{snaps[t][-1]:.4f}",f"{snaps[t][0]:.4f}",
             f"{snaps[t][N//2]:.4f}"] for t in tk])


if __name__=="__main__":
    case_II(); case_III()
    print("\n✓ Question 1 complete.")
