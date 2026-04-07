"""
QUESTION 4: Composite Longitudinal Fin (Cases a & b) – Crank-Nicolson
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


L_fin=0.1; T_inf=300.0; T_base=600.0; T0=300.0
k_c=380.0; rho_c=8900.0; cp_c=385.0; h_c=8.0; P_c=0.04; A_c=0.001; gam_c=0.002; q_c=1e4
k_d=170.0; rho_d=2790.0; cp_d=880.0; h_d=8.0; P_d=0.04; A_d=0.001; gam_d=0.001; q_d=1e4
N_fin=21; dx=L_fin/(N_fin-1); x_arr=np.linspace(0,L_fin,N_fin)

def build_layer(N,dx,dt,k_,rho_,cp_,h_,P_,A_,gam_,q_o,T_old):
    A=np.zeros((N,N)); b=np.zeros(N)
    al=k_/(rho_*cp_); r=al*dt/dx**2
    src=q_o/(rho_*cp_); conv=h_*P_/(A_*rho_*cp_)
    A[0,0]=1; b[0]=T_base
    for i in range(1,N-1):
        Ti=T_old[i]
        A[i,i-1]=-r/2; A[i,i]=1+r+conv*dt/2; A[i,i+1]=-r/2
        b[i]=((r/2)*T_old[i-1]+(1-r-conv*dt/2)*T_old[i]+(r/2)*T_old[i+1]
              +conv*dt*T_inf+src*dt*(1+gam_*(Ti-T_inf)))
    A[-1,-2]=-1; A[-1,-1]=1; b[-1]=0
    return A,b

def Q4_case(label):
    print(f"\n  → Q4 Case {label}: Crank-Nicolson")
    dt=0.5; t_end=100.0; M=int(t_end/dt)
    Tc=np.ones(N_fin)*T0; Td=np.ones(N_fin)*T0
    xci=N_fin//2
    snap_t=[0,25,50,100]; snaps={0:(Tc.copy(),Td.copy())}
    for m in range(M):
        Ac,bc=build_layer(N_fin,dx,dt,k_c,rho_c,cp_c,h_c,P_c,A_c,gam_c,q_c,Tc)
        Ad,bd=build_layer(N_fin,dx,dt,k_d,rho_d,cp_d,h_d,P_d,A_d,gam_d,q_d,Td)
        Tcn=np.linalg.solve(Ac,bc); Tdn=np.linalg.solve(Ad,bd)
        Ti=(k_c*Tcn[xci]+k_d*Tdn[xci])/(k_c+k_d)
        Tcn[xci]=Ti; Tdn[xci]=Ti; Tc,Td=Tcn,Tdn
        tc=(m+1)*dt
        if any(abs(tc-ts)<dt/2 for ts in snap_t): snaps[round(tc)]=(Tc.copy(),Td.copy())
    tks=sorted(snaps.keys())
    hdr=["x[m]"]+[f"Tc(t={t}s)" for t in tks]+[f"Td(t={t}s)" for t in tks]
    rows=[[f"{x_arr[i]:.5f}"]+[f"{snaps[t][0][i]:.4f}" for t in tks]
          +[f"{snaps[t][1][i]:.4f}" for t in tks] for i in range(N_fin)]
    ptable(hdr,rows,f"Case {label}: Copper(Tc) & Dural(Td) temperatures [K]")

def main():
    print("\n"+"="*72); print("QUESTION 4: Composite Longitudinal Fin – Crank-Nicolson"); print("="*72)
    Q4_case('a'); Q4_case('b')

if __name__=="__main__":
    main()
    print("\n✓ Question 4 complete.")
