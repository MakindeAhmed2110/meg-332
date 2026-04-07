"""
QUESTION 5: Dimensionless Composite Fin
Mc=1,Md=2,λc=0.2,λd=0.1,Qoc=0.3,Qod=0.2,Pe=0.5,KRdc=0.5625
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


Mc2=1.0; Md2=4.0; lam_c=0.2; lam_d=0.1; Qoc=0.3; Qod=0.2; Pe=0.5; KRdc=0.5625
N5=21; dX=1.0/(N5-1); X_arr=np.linspace(0,1,N5)

def Q5a():
    print("\n"+"="*72); print("Q5 (a) – Crank-Nicolson (dimensionless)"); print("="*72)
    dtau=0.01; tau_end=2.0; M=int(tau_end/dtau); xci=N5//2
    tc=np.zeros(N5); td=np.zeros(N5)
    r=dtau/dX**2; adv=Pe*dtau/(2*dX)
    snap_t=[0.5,1.0,2.0]; snaps={0.0:(tc.copy(),td.copy())}

    def build(th,Mc2_,lam_,Qo_):
        A=np.zeros((N5,N5)); b=np.zeros(N5)
        A[0,0]=1; b[0]=1
        for i in range(1,N5-1):
            A[i,i-1]=-r/2+adv/2; A[i,i]=1+r+Mc2_*dtau/2; A[i,i+1]=-r/2-adv/2
            b[i]=((r/2-adv/2)*th[i-1]+(1-r-Mc2_*dtau/2)*th[i]+(r/2+adv/2)*th[i+1]
                  +Qo_*(1+lam_*th[i])*dtau)
        A[-1,-2]=-1; A[-1,-1]=1; b[-1]=0
        return A,b

    for m in range(M):
        Ac,bc=build(tc,Mc2,lam_c,Qoc); Ad,bd=build(td,Md2,lam_d,Qod)
        tcn=np.linalg.solve(Ac,bc); tdn=np.linalg.solve(Ad,bd)
        Ti=(tcn[xci]+KRdc*tdn[xci])/(1+KRdc)
        tcn[xci]=Ti; tdn[xci]=Ti; tc,td=tcn,tdn
        tau=(m+1)*dtau
        if any(abs(tau-ts)<dtau/2 for ts in snap_t): snaps[round(tau,1)]=(tc.copy(),td.copy())

    tks=sorted(snaps.keys())
    hdr=["X"]+[f"θc(τ={t})" for t in tks]+[f"θd(τ={t})" for t in tks]
    rows=[[f"{X_arr[i]:.4f}"]+[f"{snaps[t][0][i]:.6f}" for t in tks]
          +[f"{snaps[t][1][i]:.6f}" for t in tks] for i in range(N5)]
    ptable(hdr,rows,"CN: θc and θd at different τ")
    return tc,td

def Q5b():
    print("\n"+"="*72); print("Q5 (b) – Galerkin FEM (steady-state)"); print("="*72)
    xci=N5//2
    def assemble(n,dx_,coeff,rhs_):
        K=np.zeros((n,n)); F=np.zeros(n)
        for e in range(n-1):
            Ke=(1/dx_)*np.array([[1,-1],[-1,1]])+(dx_*coeff/6)*np.array([[2,1],[1,2]])
            Fe=(dx_*rhs_/2)*np.array([1,1])
            K[e:e+2,e:e+2]+=Ke; F[e:e+2]+=Fe
        return K,F
    Kc,Fc=assemble(xci+1,dX,Mc2-Qoc*lam_c,Qoc)
    Kd,Fd=assemble(N5-xci,dX,Md2-Qod*lam_d,Qod)
    Kg=np.zeros((N5,N5)); Fg=np.zeros(N5)
    Kg[:xci+1,:xci+1]+=Kc; Fg[:xci+1]+=Fc
    Kg[xci:,xci:]+=Kd; Fg[xci:]+=Fd
    Kg[0,:]=0; Kg[0,0]=1; Fg[0]=1.0
    th=np.linalg.solve(Kg,Fg)
    rows=[[f"{X_arr[i]:.4f}",f"{th[i]:.8f}"] for i in range(N5)]
    ptable(["X","θ (Galerkin FEM)"],rows,"Galerkin FEM Steady-State")
    return th

def Q5c():
    print("\n"+"="*72); print("Q5 (c) – Finite Volume Method (steady-state)"); print("="*72)
    xci=N5//2
    A=np.zeros((N5,N5)); b=np.zeros(N5); A[0,0]=1; b[0]=1
    for i in range(1,N5-1):
        cm,src=(Mc2-Qoc*lam_c,Qoc) if i<=xci else (Md2-Qod*lam_d,Qod)
        A[i,i-1]=1/dX**2; A[i,i]=-2/dX**2-cm; A[i,i+1]=1/dX**2; b[i]=-src
    A[-1,-2]=-1; A[-1,-1]=1; b[-1]=0
    th=np.linalg.solve(A,b)
    rows=[[f"{X_arr[i]:.4f}",f"{th[i]:.8f}"] for i in range(N5)]
    ptable(["X","θ (FVM)"],rows,"Finite Volume Steady-State")
    return th

def Q5d(tc_CN,th_FEM,th_FVM):
    print("\n"+"="*72); print("Q5 (d) – Three-Method Comparison Table"); print("="*72)
    rows=[[f"{X_arr[i]:.4f}",f"{tc_CN[i]:.8f}",f"{th_FEM[i]:.8f}",f"{th_FVM[i]:.8f}",
           f"{abs(tc_CN[i]-th_FEM[i]):.4e}",f"{abs(tc_CN[i]-th_FVM[i]):.4e}",
           f"{abs(th_FEM[i]-th_FVM[i]):.4e}"] for i in range(N5)]
    ptable(["X","CN","Galerkin","FVM","|CN-FEM|","|CN-FVM|","|FEM-FVM|"],rows,
           "Steady-State θ(X): CN vs Galerkin FEM vs FVM")
    print("\n  Observations:")
    maxd=max(abs(tc_CN[i]-th_FEM[i]) for i in range(N5))
    print(f"  • Max |CN–FEM| difference : {maxd:.6e}")
    maxd2=max(abs(tc_CN[i]-th_FVM[i]) for i in range(N5))
    print(f"  • Max |CN–FVM| difference : {maxd2:.6e}")
    maxd3=max(abs(th_FEM[i]-th_FVM[i]) for i in range(N5))
    print(f"  • Max |FEM–FVM| difference: {maxd3:.6e}")

def main():
    print("\n"+"="*72); print("QUESTION 5: Dimensionless Composite Fin"); print("="*72)
    tc_CN,_=Q5a(); th_FEM=Q5b(); th_FVM=Q5c(); Q5d(tc_CN,th_FEM,th_FVM)

if __name__=="__main__":
    main()
    print("\n✓ Question 5 complete.")
