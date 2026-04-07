"""
QUESTION 8: Biomass Pyrolysis – Tabular output only. No plots.
"""
import numpy as np

L_bm=0.3; H_bm=0.1; To=303.0; sigma_cm=5.6e-12; k_bm=12.56e-4
A_arr=3000.0; qr=150.0; hc=8.4e-4; rho_bm=0.55; cp_bm=1.67
Tb=573.0; eps_bm=0.95; E_act=6.9e-4; R_univ=8.314; Tf=780.0
T_inf_bm=303.0; rho_inf=0.0; n_ord=1

def ptable(headers,rows,title=""):
    if title: print(f"\n  ── {title} ──")
    cw=[max(len(str(h)),max(len(str(r[i])) for r in rows))+2 for i,h in enumerate(headers)]
    sep="+"+"+".join("-"*c for c in cw)+"+"
    print(sep); print("|"+"".join(str(h).center(c)+"|" for h,c in zip(headers,cw))); print(sep)
    for r in rows: print("|"+"".join(str(v).center(c)+"|" for v,c in zip(r,cw)))
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# (Qi) Steady-State FDM, Q=0 – Rectangular & Cylindrical
# ══════════════════════════════════════════════════════════════════════════════
def Q8_Qi():
    print("\n"+"="*72)
    print("Q8 (Qi) – FDM Steady-State (Q=0): Rectangular & Cylindrical")
    print("="*72)
    dh=0.01; dz=0.01
    Nh=int(L_bm/dh)+1; Nz=int(H_bm/dz)+1
    h_arr=np.linspace(0,L_bm,Nh); z_arr=np.linspace(0,H_bm,Nz)

    for label,delta in [("Rectangular",1),("Cylindrical",2)]:
        N=Nh*Nz
        def gidx(i,j): return i*Nz+j
        A=np.zeros((N,N)); b=np.zeros(N)

        for i in range(Nh):
            for j in range(Nz):
                n=gidx(i,j); hi=h_arr[i]
                if i==0:
                    A[n,n]=1; b[n]=Tf; continue
                if j==0:
                    T_e=To
                    A[n,n]=k_bm/dz+hc+4*sigma_cm*eps_bm*T_e**3
                    A[n,gidx(i,1)]=-k_bm/dz
                    b[n]=hc*T_inf_bm+3*sigma_cm*eps_bm*T_e**4-sigma_cm*eps_bm*T_inf_bm**4; continue
                if j==Nz-1:
                    T_e=To
                    A[n,n]=k_bm/dz+hc+4*sigma_cm*eps_bm*T_e**3
                    A[n,gidx(i,Nz-2)]=-k_bm/dz
                    b[n]=hc*T_inf_bm+3*sigma_cm*eps_bm*T_e**4-sigma_cm*eps_bm*T_inf_bm**4; continue
                if i==Nh-1:
                    T_e=To
                    A[n,n]=k_bm/dh+hc+4*sigma_cm*eps_bm*T_e**3
                    A[n,gidx(Nh-2,j)]=-k_bm/dh
                    b[n]=hc*T_inf_bm+3*sigma_cm*eps_bm*T_e**4-sigma_cm*eps_bm*T_inf_bm**4; continue
                if hi>0:
                    fm=1/dh**2-(delta-1)/(2*hi*dh); fp=1/dh**2+(delta-1)/(2*hi*dh)
                else:
                    fm=delta/dh**2; fp=delta/dh**2
                A[n,gidx(i-1,j)]=fm; A[n,gidx(i+1,j)]=fp
                A[n,gidx(i,j-1)]=1/dz**2; A[n,gidx(i,j+1)]=1/dz**2
                A[n,n]=-(fm+fp+2/dz**2); b[n]=0

        T_vec=np.linalg.solve(A,b); T2=T_vec.reshape(Nh,Nz)

        # Print nodal table (every 2nd h, every 2nd z)
        hi_idx=list(range(0,Nh,2)); zj_idx=list(range(0,Nz,2))
        hdr=["h[cm]\\ z[cm]"]+[f"{z_arr[j]:.2f}" for j in zj_idx]
        rows=[[f"{h_arr[i]:.2f}"]+[f"{T2[i,j]:.4f}" for j in zj_idx] for i in hi_idx]
        ptable(hdr,rows,f"{label}: Steady-State T(h,z) [K]  (Q=0, Δh=Δz=0.01 cm)")

        print(f"  {label}: T_min={T2.min():.4f}K  T_max={T2.max():.4f}K  "
              f"T_centre={T2[Nh//2,Nz//2]:.4f}K")


# ══════════════════════════════════════════════════════════════════════════════
# (Qii) Crank-Nicolson, Q=-210 J/cm³s (time-invariant)
# ══════════════════════════════════════════════════════════════════════════════
def Q8_Qii():
    print("\n"+"="*72)
    print("Q8 (Qii) – Crank-Nicolson: Q=-210 J/cm³s, Δh=0.01cm, Δz=0.02m")
    print("="*72)
    Q_fix=-210.0; dh=0.01; Nh=int(L_bm/dh)+1
    h_arr=np.linspace(0,L_bm,Nh); dt=0.001; t_end=0.5; M=int(t_end/dt)
    alpha=k_bm/(rho_bm*cp_bm)
    T=np.ones(Nh)*To; T[0]=Tf
    snap_t=[0.1,0.25,0.5]; snaps={0.0:T.copy()}

    for m in range(M):
        To_=T.copy(); rh=alpha*dt/(2*dh**2)
        A=np.zeros((Nh,Nh)); b=np.zeros(Nh)
        A[0,0]=1; b[0]=Tf
        src=Q_fix*dt/(rho_bm*cp_bm)
        for i in range(1,Nh-1):
            A[i,i-1]=-rh; A[i,i]=1+2*rh; A[i,i+1]=-rh
            b[i]=rh*To_[i-1]+(1-2*rh)*To_[i]+rh*To_[i+1]+src
        A[-1,-2]=-k_bm/dh; A[-1,-1]=k_bm/dh+hc; b[-1]=hc*T_inf_bm
        T=np.linalg.solve(A,b)
        tc=(m+1)*dt
        if any(abs(tc-ts)<dt/2 for ts in snap_t): snaps[round(tc,2)]=T.copy()

    tks=sorted(snaps.keys())
    hdr=["h [cm]"]+[f"t={t}s [K]" for t in tks]
    rows=[[f"{h_arr[i]:.4f}"]+[f"{snaps[t][i]:.6f}" for t in tks] for i in range(Nh)]
    ptable(hdr,rows,"1-D Biomass Temperature T(h,t) [K]")


# ══════════════════════════════════════════════════════════════════════════════
# (Qiii) RK4 Lumped model with Arrhenius kinetics
# ══════════════════════════════════════════════════════════════════════════════
def Q8_Qiii():
    print("\n"+"="*72)
    print("Q8 (Qiii) – RK4 Lumped Model with Arrhenius Kinetics T(0)=To")
    print("="*72)
    h_char=L_bm; delta=1

    def odes(t_,s):
        T_=s[0]; rho_=max(s[1],0)
        Q_=qr*A_arr*np.exp(-E_act/(R_univ*T_))*max(rho_-rho_inf,0)**n_ord
        dT=((delta/h_char)*(hc*(Tf-T_)-sigma_cm*eps_bm*(T_**4-T_inf_bm**4))-Q_)/(rho_bm*cp_bm)
        drho=-A_arr*np.exp(-E_act/(R_univ*T_))*max(rho_-rho_inf,0)**n_ord
        return np.array([dT,drho])

    dt=1e-4; t_end=2.0; t_arr=np.arange(0,t_end+dt,dt)
    s=np.array([To,rho_bm]); T_h=[To]; rh=[rho_bm]
    for t_ in t_arr[:-1]:
        k1=odes(t_,s); k2=odes(t_+dt/2,s+dt/2*k1)
        k3=odes(t_+dt/2,s+dt/2*k2); k4=odes(t_+dt,s+dt*k3)
        s=s+(dt/6)*(k1+2*k2+2*k3+k4); T_h.append(s[0]); rh.append(s[1])
    T_h=np.array(T_h); rh=np.array(rh)

    step=max(1,int(0.1/dt))
    rows=[[f"{t_arr[i]:.3f}",f"{T_h[i]:.6f}",f"{rh[i]:.8f}",
           f"{qr*A_arr*np.exp(-E_act/(R_univ*T_h[i]))*max(rh[i]-rho_inf,0)**n_ord:.6e}"]
          for i in range(0,len(t_arr),step)]
    ptable(["t [s]","T [K]","ρ [g/cm³]","Q [J/cm³s]"],rows,
           "RK4 Lumped: T(t), ρ(t), Q(t)")
    print(f"\n  T_final={T_h[-1]:.4f}K   ρ_final={rh[-1]:.8f} g/cm³")


# ══════════════════════════════════════════════════════════════════════════════
# (Qiv) Crank-Nicolson 1-D transient, Q=-180 J/cm³s, Bi≤0.1
# ══════════════════════════════════════════════════════════════════════════════
def Q8_Qiv():
    print("\n"+"="*72)
    print("Q8 (Qiv) – CN 1-D Transient (Bi≤0.1), Q=-180 J/cm³s")
    print("="*72)
    Q_fix=-180.0; dh=0.01; Nh=int(L_bm/dh)+1
    h_arr=np.linspace(0,L_bm,Nh); dt=1e-3; t_end=0.5; M=int(t_end/dt)
    alpha=k_bm/(rho_bm*cp_bm)
    snap_t=[0.1,0.25,0.5]

    for label,delta in [("Rectangular",1),("Cylindrical",2)]:
        T=np.ones(Nh)*To; T[0]=Tf; snaps={0.0:T.copy()}
        for m in range(M):
            To_=T.copy()
            A=np.zeros((Nh,Nh)); b=np.zeros(Nh)
            A[0,0]=1; b[0]=Tf
            for i in range(1,Nh-1):
                hi=h_arr[i]; rh=alpha*dt/(2*dh**2)
                fac=0 if (delta==1 or hi==0) else alpha*(delta-1)*dt/(4*hi*dh)
                A[i,i-1]=-rh+fac; A[i,i]=1+2*rh; A[i,i+1]=-rh-fac
                src=Q_fix*dt/(rho_bm*cp_bm)
                b[i]=(rh-fac)*To_[i-1]+(1-2*rh)*To_[i]+(rh+fac)*To_[i+1]+src
            A[-1,-2]=-k_bm/dh
            A[-1,-1]=k_bm/dh+hc+4*sigma_cm*eps_bm*To_[-1]**3
            b[-1]=hc*T_inf_bm+3*sigma_cm*eps_bm*To_[-1]**4-sigma_cm*eps_bm*T_inf_bm**4
            T=np.linalg.solve(A,b)
            tc=(m+1)*dt
            if any(abs(tc-ts)<dt/2 for ts in snap_t): snaps[round(tc,2)]=T.copy()

        tks=sorted(snaps.keys())
        hdr=["h [cm]"]+[f"t={t}s [K]" for t in tks]
        rows=[[f"{h_arr[i]:.4f}"]+[f"{snaps[t][i]:.6f}" for t in tks] for i in range(Nh)]
        ptable(hdr,rows,f"{label}: CN T(h,t) [K]  Q=-180 J/cm³s")
        print(f"  {label}: T(h=L,t_end)={T[-1]:.6f}K")


if __name__=="__main__":
    Q8_Qi(); Q8_Qii(); Q8_Qiii(); Q8_Qiv()
    print("\n✓ Question 8 complete.")
