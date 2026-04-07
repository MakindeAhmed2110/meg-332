"""
QUESTION 7: Rolling Sheet Heat Transfer – FVM + Galerkin FEM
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


beta_r=0.4; T_a=300.0; h_r=10.0; L_r=0.1; delta_r=0.008
eps_r=0.1; q_r=1e6; ko_r=50.0; P_r=0.1; Tb_r=500.0

def main():
    print("\n"+"="*72); print("QUESTION 7: Rolling Sheet Heat Transfer"); print("="*72)
    N=31; dx=L_r/(N-1); x_arr=np.linspace(0,L_r,N)

    # FVM (Picard iteration)
    T=np.ones(N)*T_a; T[0]=Tb_r
    for _ in range(300):
        To=T.copy(); A=np.zeros((N,N)); b=np.zeros(N)
        A[0,0]=1; b[0]=Tb_r
        for i in range(1,N-1):
            Ti=To[i]; ke=ko_r*(1+beta_r*(Ti-T_a))
            sc=h_r*P_r/(ko_r*delta_r)
            A[i,i-1]=ke/dx**2; A[i,i]=-2*ke/dx**2-sc; A[i,i+1]=ke/dx**2
            b[i]=-sc*T_a-q_r/ko_r*(1+0.1*(Ti-T_a))
        A[-1,-2]=-ko_r/dx; A[-1,-1]=ko_r/dx+h_r; b[-1]=h_r*T_a
        Tn=np.linalg.solve(A,b)
        if np.max(np.abs(Tn-To))<1e-6: break
        T=0.5*Tn+0.5*To
    T_fvm=T.copy()

    # Galerkin FEM (Picard)
    T=np.ones(N)*T_a; T[0]=Tb_r
    for _ in range(300):
        To=T.copy(); K=np.zeros((N,N)); F=np.zeros(N)
        for e in range(N-1):
            Te=0.5*(To[e]+To[e+1]); ke=ko_r*(1+beta_r*(Te-T_a))
            sc=h_r*P_r/(ko_r*delta_r)
            Ke=(ke/dx)*np.array([[1,-1],[-1,1]])+(sc*dx/6)*np.array([[2,1],[1,2]])
            Fe=(sc*T_a+q_r/ko_r)*dx/2*np.array([1,1])
            K[e:e+2,e:e+2]+=Ke; F[e:e+2]+=Fe
        K[0,:]=0; K[0,0]=1; F[0]=Tb_r
        K[-1,-1]+=h_r; F[-1]+=h_r*T_a
        Tn=np.linalg.solve(K,F)
        if np.max(np.abs(Tn-To))<1e-6: break
        T=0.5*Tn+0.5*To
    T_fem=T.copy()

    rows=[[f"{x_arr[i]:.5f}",f"{T_fvm[i]:.6f}",f"{T_fem[i]:.6f}",
           f"{abs(T_fvm[i]-T_fem[i]):.6e}"] for i in range(N)]
    ptable(["x [m]","T_FVM [K]","T_FEM [K]","|FVM-FEM| [K]"],rows,
           "Rolling Sheet Temperature Distribution")
    print(f"\n  FVM: T(0)={T_fvm[0]:.4f}K  T(L)={T_fvm[-1]:.4f}K")
    print(f"  FEM: T(0)={T_fem[0]:.4f}K  T(L)={T_fem[-1]:.4f}K")
    print(f"  Max |FVM-FEM| = {np.max(np.abs(T_fvm-T_fem)):.6e} K")

if __name__=="__main__":
    main()
    print("\n✓ Question 7 complete.")
