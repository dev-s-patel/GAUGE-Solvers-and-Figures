import numpy as np
from scipy.integrate import solve_bvp
import matplotlib.pyplot as plt

trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

# 1. Bosonic baseline on [1e-3, 25]
def skyrme_ode(xi, y):
    F, Fp = y
    sinF, sin2F = np.sin(F), np.sin(2.0 * F)
    Fpp = (-2.0 * xi * Fp - sin2F * (Fp ** 2 - 1.0 - sinF ** 2 / xi ** 2)) / (xi ** 2 + 2.0 * sinF ** 2)
    return np.vstack((Fp, Fpp))

xi_min, xi_max = 1e-3, 25.0
def skyrme_bc(ya, yb):
    # F(xi) = pi - a*xi + O(xi^3) => F(xi_min) - xi_min * F'(xi_min) = pi
    return np.array([ya[0] - xi_min * ya[1] - np.pi, yb[0]])

xi_grid = np.linspace(xi_min, xi_max, 500)
F_guess = 2.0 * np.arctan((1.42 / xi_grid) ** 2)
sol = solve_bvp(
    skyrme_ode, skyrme_bc, xi_grid,
    np.vstack((F_guess, np.gradient(F_guess, xi_grid))),
    tol=1e-8, max_nodes=30000,
)
assert sol.success, sol.message

xi = np.linspace(xi_min, xi_max, 12000)
F, Fp = sol.sol(xi)
a_origin = float(-Fp[0])

xi_full = np.concatenate(([0.0], xi))
F_full = np.concatenate(([np.pi], F))
Fp_full = np.concatenate(([-a_origin], Fp))

# 2. Electrostatics, tails, radii, and bosonic g-factor
Q_enc = (np.pi - F_full + 0.5 * np.sin(2.0 * F_full)) / np.pi
E_tilde = np.zeros_like(xi_full)
E_tilde[1:] = Q_enc[1:] / (xi_full[1:] ** 2)

Phi_tilde = np.zeros_like(xi_full)
for i in range(len(xi_full) - 2, -1, -1):
    Phi_tilde[i] = Phi_tilde[i + 1] + 0.5 * (E_tilde[i] + E_tilde[i + 1]) * (xi_full[i + 1] - xi_full[i])
Phi_tilde += 1.0 / xi_max

I2 = float(trapz((xi_full ** 2) * (Fp_full ** 2) + 2.0 * (np.sin(F_full) ** 2), xi_full))
I4_dens = np.zeros_like(xi_full)
I4_dens[1:] = 2.0 * (np.sin(F_full[1:]) ** 2) * (Fp_full[1:] ** 2) + (np.sin(F_full[1:]) ** 4) / (xi_full[1:] ** 2)
I4 = float(trapz(I4_dens, xi_full))
E_dimless = 0.5 * (I2 + I4)

I_em_dens = np.zeros_like(xi_full)
I_em_dens[1:] = (Q_enc[1:] ** 2) / (xi_full[1:] ** 2)
I_em = float(trapz(I_em_dens, xi_full) + 1.0 / xi_max)
I_U = 0.5 * I_em

alpha_em = 1.0 / 137.035999084
coeff_em = (alpha_em * I_U) / (4.0 * np.pi * E_dimless)

p_IS = -(2.0 / np.pi) * (np.sin(F_full) ** 2) * Fp_full
r2_IS = float(trapz((xi_full ** 2) * p_IS, xi_full))

w_IV = np.zeros_like(xi_full)
w_IV[1:] = (xi_full[1:] ** 2) * (np.sin(F_full[1:]) ** 2) * (1.0 + Fp_full[1:] ** 2 + (np.sin(F_full[1:]) ** 2) / (xi_full[1:] ** 2))
I_L = float(trapz(w_IV, xi_full))
Lambda_tilde = (8.0 * np.pi / 3.0) * I_L
r2_IV = float(trapz((xi_full ** 2) * (w_IV / I_L), xi_full))
r2_Q = 0.5 * (r2_IS + r2_IV)
r2_nu = 0.5 * (r2_IV - r2_IS)

c1_g = (8.0 * np.pi * E_dimless * Lambda_tilde) / 3.0
c2_g = (4.0 * np.pi * E_dimless * r2_IS) / (3.0 * Lambda_tilde)
g_qed = 2.0 + alpha_em / np.pi
e_S_star = (c1_g / (g_qed - c2_g)) ** 0.25
g_bos_545 = c1_g / (5.45 ** 4) + c2_g

print("=== BOSONIC BASELINE [1e-3, 25] ===")
print(f"a = -F'(0)             = {a_origin:.4f} (rho_IS(0) = {a_origin**3 / (2*np.pi**2):.4f})")
print(f"I2/I4                  = {I2 / I4:.5f}, E_dimless = {E_dimless:.5f}")
print(f"Phi~(0)                = {Phi_tilde[0]:.5f}")
print(f"I_em                   = {I_em:.5f}, I_U = {I_U:.5f}")
print(f"U_EM / M_sol           = {coeff_em:.3e} * e_S^2 ({coeff_em * 5.45**2 * 100:.3f}% at e_S=5.45)")
print(f"I_L                    = {I_L:.4f}, Lambda~ = {Lambda_tilde:.4f}")
print(f"<xi^2>_IS, IV, Q, nu   = {r2_IS:.5f}, {r2_IV:.5f}, {r2_Q:.5f}, {r2_nu:.5f}")
print(f"g_bos(e_S)             = {c1_g:.2f} / e_S^4 + {c2_g:.5f}")
print(f"e_S* = {e_S_star:.2f}, g_bos(5.45) = {g_bos_545:.4f}")

# 3. CHORD unquenched comparison on [1e-3, 18]
xc_min, xc_max = 1e-3, 18.0
def bc_c0(ya, yb):
    return np.array([ya[0] - xc_min * ya[1] - np.pi, yb[0]])

xc0 = np.linspace(xc_min, xc_max, 500)
Fgc = 2.0 * np.arctan((1.42 / xc0) ** 2)
sol_c0 = solve_bvp(skyrme_ode, bc_c0, xc0, np.vstack((Fgc, np.gradient(Fgc, xc0))), tol=1e-8, max_nodes=25000)

def solve_chord(alpha_br, M_tilde=1.2, prev=None):
    def ode(x, y, p):
        Fv, Fpv, g, f, _ = y
        E = p[0]
        sF, cF, s2F = np.sin(Fv), np.cos(Fv), np.sin(2.0 * Fv)
        src = alpha_br * M_tilde * (x ** 2) * (-(g ** 2 - f ** 2) * sF + 2.0 * g * f * cF)
        Fppv = (-2.0 * x * Fpv - s2F * (Fpv ** 2 - 1.0 - sF ** 2 / x ** 2) + src) / (x ** 2 + 2.0 * sF ** 2)
        gp = -M_tilde * sF * g + (E + M_tilde * cF) * f
        fp = -(2.0 / x) * f + M_tilde * sF * f - (E - M_tilde * cF) * g
        Np = (x ** 2) * (g ** 2 + f ** 2)
        return np.vstack((Fpv, Fppv, gp, fp, Np))

    def bc(ya, yb, p):
        E = p[0]
        kap = np.sqrt(max(M_tilde ** 2 - E ** 2, 1e-10))
        return np.array([
            ya[0] - xc_min * ya[1] - np.pi,
            yb[0],
            ya[3] - (1.0 / 3.0) * (E + M_tilde) * xc_min * ya[2],
            yb[3] + ((M_tilde - E) / kap) * yb[2],
            ya[4],
            yb[4] - 1.0,
        ])

    if prev is None:
        x = np.linspace(xc_min, xc_max, 400)
        F0, Fp0 = sol_c0.sol(x)
        g0 = np.exp(-0.8 * x)
        f0 = -0.4 * x * np.exp(-0.8 * x)
        n0 = trapz((x ** 2) * (g0 ** 2 + f0 ** 2), x)
        g0 /= np.sqrt(n0)
        f0 /= np.sqrt(n0)
        dens = (x ** 2) * (g0 ** 2 + f0 ** 2)
        N0 = np.concatenate(([0.0], np.cumsum(0.5 * (dens[:-1] + dens[1:]) * np.diff(x))))
        return solve_bvp(ode, bc, x, np.vstack((F0, Fp0, g0, f0, N0)), p=[0.25 * M_tilde], tol=1e-7, max_nodes=30000)
    return solve_bvp(ode, bc, prev.x, prev.y, p=prev.p, tol=1e-7, max_nodes=30000)

s0 = solve_chord(0.0)
s1 = solve_chord(1.0, prev=s0)
s_210 = solve_chord(2.10, prev=s1)
s_215 = solve_chord(2.15, prev=s_210)
abr_crit = 2.10 + 0.05 * (s_210.p[0] / (s_210.p[0] - s_215.p[0]))
s2 = solve_chord(5.45 ** 2 / (4.0 * np.pi), prev=s_215)

mu_nu_545 = 0.5 * (c1_g / (5.45 ** 4) - c2_g)
print(f"\nmu_nu_bos(5.45)        = {mu_nu_545:.4f} * e_0/(2 M_sol)")
print(f"alpha_br_crit (E_0=0)  = {abr_crit:.4f}")

print("\n=== CHORD SPECTRAL-FLOW & VALENCE BENCHMARK [1e-3, 18] ===")
xc = np.linspace(xc_min, xc_max, 6000)
for abr, sc in [(0.0, s0), (1.0, s1), (5.45 ** 2 / (4.0 * np.pi), s2)]:
    Fc, Fpc, gc, fc, _ = sc.sol(xc)
    Ec = sc.p[0]
    i2c = float(trapz((xc ** 2) * (Fpc ** 2) + 2.0 * (np.sin(Fc) ** 2), xc))
    i4c = float(trapz(2.0 * (np.sin(Fc) ** 2) * (Fpc ** 2) + (np.sin(Fc) ** 4) / (xc ** 2), xc))
    eyuk = 1.2 * float(trapz((xc ** 2) * (np.cos(Fc) * (gc ** 2 - fc ** 2) + 2.0 * np.sin(Fc) * gc * fc), xc))
    vgen = i2c / (i4c + 2.0 * abr * (Ec - eyuk))
    qenc = (np.pi - Fc + 0.5 * np.sin(2.0 * Fc)) / np.pi
    phi0 = float(trapz(qenc / (xc ** 2), xc) + 1.0 / xc_max)
    iu = 0.5 * float(trapz((qenc ** 2) / (xc ** 2), xc) + 1.0 / xc_max)
    r2is = float(trapz((xc ** 2) * (-(2.0 / np.pi) * (np.sin(Fc) ** 2) * Fpc), xc))

    dens_v = (xc ** 2) * (gc ** 2 + fc ** 2)
    Q_val = np.concatenate(([0.0], np.cumsum(0.5 * (dens_v[:-1] + dens_v[1:]) * np.diff(xc))))
    Q_val /= Q_val[-1]
    phi0_v = float(trapz(Q_val / (xc ** 2), xc) + 1.0 / xc_max)
    iu_v = 0.5 * float(trapz((Q_val ** 2) / (xc ** 2), xc) + 1.0 / xc_max)
    r2_v = float(trapz((xc ** 2) * dens_v, xc))
    int_gf_dirac = float(-trapz((xc ** 3) * gc * fc, xc))
    mu_val_core = (4.0 / 9.0) * 0.25 * int_gf_dirac
    print(
        f"abr={abr:.3f} | E0/M={Ec/1.2:+.5f} | V_gen={vgen:.5f} | "
        f"Phi~={phi0:.3f}/{phi0_v:.3f} | I_U={iu:.3f}/{iu_v:.3f} | "
        f"<xi^2>={r2is:.3f}/{r2_v:.3f} | int_gf_D={int_gf_dirac:+.4f} | "
        f"|mu_val|={mu_val_core:.5f}"
    )

    w_iv_c = (xc ** 2) * (np.sin(Fc) ** 2) * (1.0 + Fpc ** 2 + (np.sin(Fc) ** 2) / (xc ** 2))
    r2_iv_c = float(trapz((xc ** 2) * (w_iv_c / float(trapz(w_iv_c, xc))), xc))
    r2_q_c = 0.5 * (r2is + r2_iv_c)
    r2_nu_c = 0.5 * (r2_iv_c - r2is)
    print(f"  IV={r2_iv_c:.3f}, Q={r2_q_c:.3f}, nu={r2_nu_c:.3f}, cR_l/e0={-r2_q_c/6:.3f}, cR_nu/e0={+r2_nu_c/6:.3f}")

# 4. Generate 3-panel Figure 1 (Gauged_Skyrme_Maxwell.png)
mask_ref = xi_full >= 1e-2
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.4))

ax1.plot(xi_full, Q_enc, color="#0f4c81", lw=2.2, label=r"Enclosed Charge $Q_{\mathrm{enc}}(\xi)$")
ax1.plot(xi_full, E_tilde, color="#d95f02", lw=2.2, label=r"Regularized Field $\tilde{E}_r(\xi) = Q_{\mathrm{enc}}/\xi^2$")
ax1.plot(xi_full[mask_ref], 1.0 / (xi_full[mask_ref] ** 2), color="gray", ls="--", lw=1.5, label=r"Singular Coulomb $1/\xi^2$")
ax1.set_xlim(0, 5.0)
ax1.set_ylim(0, 1.15)
ax1.set_xlabel(r"Dimensionless Radius $\xi = e_S f_{\mathrm{frame}} r$")
ax1.set_ylabel("Dimensionless Amplitude")
ax1.set_title("(a) Point-Charge Singularity Removal")
ax1.legend(fontsize=8.2, loc="upper right")
ax1.grid(True, alpha=0.3)

ax2.plot(xi_full, Phi_tilde, color="#1b7837", lw=2.2, label=rf"Soliton Potential $\tilde{{\Phi}}(\xi)$ ($\tilde{{\Phi}}(0)={Phi_tilde[0]:.4f}$)")
ax2.plot(xi_full[mask_ref], 1.0 / xi_full[mask_ref], color="gray", ls="--", lw=1.5, label=r"Point-Charge $1/\xi$")
ax2.scatter([0.0], [Phi_tilde[0]], color="#b22222", zorder=5, s=40)
ax2.set_xlim(0, 5.0)
ax2.set_ylim(0, 2.5)
ax2.set_xlabel(r"Dimensionless Radius $\xi = e_S f_{\mathrm{frame}} r$")
ax2.set_ylabel(r"Electrostatic Potential $\tilde{\Phi}(\xi)$")
ax2.set_title("(b) Finite Core Electrostatic Potential")
ax2.legend(fontsize=8.2, loc="upper right")
ax2.grid(True, alpha=0.3)

eS_grid = np.linspace(4.5, 9.0, 400)
ax3.plot(eS_grid, c1_g / (eS_grid ** 4) + c2_g, color="#0f4c81", lw=2.2, label=rf"Bosonic Rotor $\frac{{{c1_g:.2f}}}{{e_S^4}} + {c2_g:.4f}$")
ax3.axhline(g_qed, color="#b22222", ls="--", lw=1.8, label=r"IR Dirac EFT + Schwinger $g_\ell = 2 + \frac{\alpha_{\mathrm{em}}}{\pi}$")
ax3.scatter([e_S_star], [g_qed], color="#d95f02", zorder=5, s=45, label=rf"Bosonic Match $e_S^* = {e_S_star:.2f}$")
ax3.axvline(5.45, color="#1b7837", ls=":", lw=1.6, label=r"Canonical $e_S = 5.45$ ($96.87\%$ Dirac core)")
ax3.set_xlim(4.5, 9.0)
ax3.set_ylim(0.5, 5.5)
ax3.set_xlabel(r"Quartic Axial-Torsion Coupling $e_S$")
ax3.set_ylabel(r"Lepton Gyromagnetic Ratio $g_\ell$")
ax3.set_title(r"(c) Lepton Gyromagnetic Ratio ($g \approx 2$)")
ax3.legend(fontsize=8.0, loc="upper right")
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("Gauged_Skyrme_Maxwell.png", dpi=300)
plt.close(fig)
print("Saved: Gauged_Skyrme_Maxwell.png")

# 5. Relativistic Levinson spectral-flow check & 1-loop toy-EFT kappa_M
def levinson_check(F_func, M_tilde=1.2, r_min=1e-4, r_max=20.0, n_steps=6000):
    xs = np.linspace(r_min, r_max, n_steps)
    h = xs[1] - xs[0]
    Fv = F_func(xs)
    sF, cF = np.sin(Fv), np.cos(Fv)
    k_grid = np.geomspace(15.0, 1e-3, 40)
    res = {}
    for sign in (+1, -1):
        raw = []
        for k in k_grid:
            E = sign * np.sqrt(k ** 2 + M_tilde ** 2)
            g, f = 1.0, -(1.0 / 3.0) * (E + M_tilde) * r_min
            for i in range(n_steps - 1):
                x0, s0_i, c0_i = xs[i], sF[i], cF[i]
                x1, s1_i, c1_i = xs[i + 1], sF[i + 1], cF[i + 1]
                xm, sm_i, cm_i = 0.5 * (x0 + x1), 0.5 * (s0_i + s1_i), 0.5 * (c0_i + c1_i)
                k1g = -M_tilde * s0_i * g + (E + M_tilde * c0_i) * f
                k1f = -(2.0 / x0) * f + M_tilde * s0_i * f - (E - M_tilde * c0_i) * g
                gm, fm = g + 0.5 * h * k1g, f + 0.5 * h * k1f
                k2g = -M_tilde * sm_i * gm + (E + M_tilde * cm_i) * fm
                k2f = -(2.0 / xm) * fm + M_tilde * sm_i * fm - (E - M_tilde * cm_i) * gm
                gm, fm = g + 0.5 * h * k2g, f + 0.5 * h * k2f
                k3g = -M_tilde * sm_i * gm + (E + M_tilde * cm_i) * fm
                k3f = -(2.0 / xm) * fm + M_tilde * sm_i * fm - (E - M_tilde * cm_i) * gm
                ge, fe = g + h * k3g, f + h * k3f
                k4g = -M_tilde * s1_i * ge + (E + M_tilde * c1_i) * fe
                k4f = -(2.0 / x1) * fe + M_tilde * s1_i * fe - (E - M_tilde * c1_i) * ge
                g += (h / 6.0) * (k1g + 2 * k2g + 2 * k3g + k4g)
                f += (h / 6.0) * (k1f + 2 * k2f + 2 * k3f + k4f)
                norm = np.hypot(g, f)
                g /= norm
                f /= norm
            kr = k * r_max
            j0, n0 = np.sin(kr) / kr, -np.cos(kr) / kr
            j1, n1 = np.sin(kr) / (kr ** 2) - np.cos(kr) / kr, -np.cos(kr) / (kr ** 2) - np.sin(kr) / kr
            C = -(E - M_tilde) / k
            R = f / g
            raw.append(np.arctan((R * j0 - C * j1) / (R * n0 - C * n1)))
        uw = np.unwrap(raw, period=np.pi)
        res[sign] = (uw[-1] - uw[0]) / np.pi
    return res

F_sol_fn = lambda x: sol.sol(np.clip(x, xi_min, xi_max))[0]
print("\n=== LEVINSON SPECTRAL FLOW & 1-LOOP TOY KAPPA_M ===")
for label, mt in [("Subcritical (M=0.3) ", 0.3), ("Supercritical (M=1.2)", 1.2)]:
    lv = levinson_check(F_sol_fn, M_tilde=mt)
    print(f"{label} | d+(0)/pi={lv[+1]:+.4f} | d-(0)/pi={lv[-1]:+.4f} | (d+-d-)/pi={lv[+1]-lv[-1]:+.4f}")

M_t = 1.2
I_core_12 = (2*M_t**6 + 3*M_t**4 - 6*M_t**2 + 1 - 12*M_t**4 * np.log(M_t)) / (3*(M_t**2 - 1)**4)
kappa_toy_12 = ((M_t * 5.45) ** 2 / (16.0 * np.pi ** 2)) * I_core_12
Lambda_mu_toy = 0.1056583755 * np.sqrt(kappa_toy_12 / 1e-9)
print(f"I_core(1.2) = {I_core_12:.5f}, kappa_M_toy = {kappa_toy_12:.5f}, Lambda_mu_toy = {Lambda_mu_toy:.1f} GeV")