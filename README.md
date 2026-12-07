# Gauged Skyrme–Maxwell Chiral Solitons (GAUGE) — Numerical Solver & Verification Suite

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24942528.svg)](https://doi.org/10.5281/zenodo.24942528)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)

Official computational reproduction suite, radial boundary-value solver, spectral-flow benchmark, and figure generator for the preprint:

> **Gauged Skyrme–Maxwell Chiral Solitons: Point-Charge Singularity Removal and Lepton Gyromagnetic Ratio**  
> Author: Dev S. Patel (Version 1.0, December 2026)  
> DOI: [10.5281/zenodo.24942528](https://doi.org/10.5281/zenodo.24942528)

## Overview & Key Physical Results

This repository contains the standalone verification and plotting script for **Gauged Skyrme–Maxwell Chiral Solitons (GAUGE)** within the teleparallel chiral-frame program (`CAST`–`SCALE`–`STEMS`–`TWIST`–`CHORD`).

- **Charge partition without double counting:** With weak hypercharge input $Y = -1$ ($\hat{Q}_{\mathrm{em}} = I_3 + \frac{1}{2}Y = I_3 - \frac{1}{2}L$), $q_\nu = 0$ ($I_3 = +1/2$) and $q_\ell = -e_0$ ($I_3 = -1/2$). Spectral flow keeps $L_{\mathrm{val}} + L_{\mathrm{sea}} = 1$; the $K=0$ level crosses zero at $\alpha_{\mathrm{br}}^{\mathrm{crit}} = 2.1478$ ($E_0/\tilde{M} = -0.02013$ at $\alpha_{\mathrm{br}} = 2.364$).
- **Singularity removal ($\xi \equiv e_S f_{\mathrm{frame}} r \in [10^{-3}, 25]$, $1/\xi_{\max}$ tails):** $Q_{\mathrm{enc}}(\xi) = \frac{1}{\pi}[\pi - F(\xi) + \frac{1}{2}\sin(2F(\xi))] \approx 1.7181\,\xi^3$ near $\xi = 0$ ($a = 2.0080$, $\rho_{\mathrm{IS}}(0) \approx 0.4102$), giving $E_r(0) = 0$, $\tilde{\Phi}(0) = 1.41663$, $I_U = 0.48416$ ($U_{\mathrm{EM}}/M_{\mathrm{sol}} = 4.845 \times 10^{-5} e_S^2$, or $0.144\%$ at $e_S = 5.45$), and $0.28\%$ Coulomb agreement at $\xi = 3$.
- **Unquenched `CHORD` core convergence ($\tilde{M} = 1.2$, $\alpha_{\mathrm{br}} = 2.364$, $\xi \in [10^{-3}, 18]$):** Valence $K=0$ electrostatics ($\tilde{\Phi}_{\mathrm{val}}(0) = 0.996$, $I_{U,\mathrm{val}} = 0.343$, $\langle\xi^2\rangle_{\mathrm{val}} = 2.173$) track the isoscalar core ($\tilde{\Phi}_{\mathrm{IS}}(0) = 0.977$, $I_{U,\mathrm{IS}} = 0.339$, $\langle\xi^2\rangle_{\mathrm{IS}} = 2.236$) within $1\text{--}3\%$.
- **Hedgehog no-go & IR EFT matching:** At $e_S = 5.45$, bosonic cranking gives $g_\ell^{\mathrm{bos}} = 3.3239$ ($e_S^* = 6.40$) and $\mu_\nu^{\mathrm{bos}} = 1.1242\,\frac{e_0}{2 M_{\mathrm{sol}}}$, while the cranked $K=0$ spinor has zero $\mathcal{O}(\Omega^0)$ isoscalar moment and pure isovector $|\mu_3^{\mathrm{val,IV}}| = 0.06073\,\frac{e_0}{\Lambda_{\mathrm{core}}}$. Lepton $g_\ell = 2 + \alpha_{\mathrm{em}}/\pi$ enters after matching onto an IR Dirac field $\Psi_\ell$ below $\Lambda_{\mathrm{core}} \equiv e_S f_{\mathrm{frame}}$, with chirality-flipped $\Delta a_\ell^{\mathrm{core}} = \kappa_M (m_\ell/\Lambda_{\mathrm{core}})^2$ ($\Lambda_{\mathrm{core}} \gtrsim 3.34\;\mathrm{TeV}$ for $\kappa_M = 1$).

## Terminal Execution Commands

### 0. Clone and Install Dependencies

```bash
git clone https://github.com/dev-s-patel/GAUGE-Solvers-and-Figures.git
cd GAUGE-Solvers-and-Figures
pip install -r requirements.txt
```

### 1. Appendix A: Gauged Skyrme–Maxwell & Spectral-Flow Solver

```bash
python run_gauged_skyrme_maxwell_chiral_soliton.py
```

- **Script:** `run_gauged_skyrme_maxwell_chiral_soliton.py`
- **Method:** Solves the static $Q=1$ radial BVP on $\xi \in [10^{-3}, 25]$ via `scipy.integrate.solve_bvp` (`tol=1e-8`, `max_nodes=30000`) with $F(\xi_{\min}) - \xi_{\min} F'(\xi_{\min}) = \pi$ and $F(\xi_{\max}) = 0$, then continues the coupled Skyrme–Dirac system on $\xi \in [10^{-3}, 18]$ (`tol=1e-7`) across $\alpha_{\mathrm{br}} \in \{0, 1.0, 2.10, 2.15, 2.364\}$.
- **Output:** Prints all bosonic baseline invariants, Tables 1–2 benchmarks, and saves `Gauged_Skyrme_Maxwell.png` (300 DPI).

## Verified Benchmarks

### Bosonic Baseline ($\xi \in [10^{-3}, 25]$, $1/\xi_{\max}$ tails)

| Quantity | Value |
| :--- | :--- |
| $a = -F'(0)$ / $\rho_{\mathrm{IS}}(0)$ | `2.0080` / `0.4102` |
| $I_2 / I_4$ / $\tilde{E}_{\mathrm{sol}}$ | `0.99954` / `5.80350` |
| $\tilde{\Phi}(0)$ | `1.41663` |
| $I_{\mathrm{em}}$ / $I_U$ | `0.96832` / `0.48416` |
| $U_{\mathrm{EM}} / M_{\mathrm{sol}}$ | `4.845e-05 * e_S^2` (`0.144%` at $e_S = 5.45$) |
| $I_L$ / $\tilde{\Lambda}$ | `6.0348` / `50.5567` |
| $\langle\xi^2\rangle_{\mathrm{IS}}, \langle\xi^2\rangle_{\mathrm{IV}}, \langle\xi^2\rangle_Q, \langle\xi^2\rangle_\nu$ | `1.11845`, `11.89760`, `6.50803`, `5.38957` ($\langle\xi^2\rangle_{\mathrm{IV}}$ depends on $\xi_{\max}$) |
| $g_\ell^{\mathrm{bos}}(e_S)$ | `2458.03 / e_S^4 + 0.53780` ($e_S^* = 6.40$, $g_\ell^{\mathrm{bos}}(5.45) = 3.3239$) |
| $\mu_\nu^{\mathrm{bos}}(5.45)$ | `1.1242 * e_0 / (2 M_sol)` |

### Coupled `CHORD` Background ($\tilde{M} = 1.2$, $\xi \in [10^{-3}, 18]$)

Zero-crossing: $\alpha_{\mathrm{br}}^{\mathrm{crit}} = 2.1478$.

| $\alpha_{\mathrm{br}}$ | $E_0 / \tilde{M}$ | $\mathcal{V}_{\mathrm{gen}}$ | $\tilde{\Phi}_{\mathrm{IS}} / \tilde{\Phi}_{\mathrm{val}}$ | $I_{U,\mathrm{IS}} / I_{U,\mathrm{val}}$ | $\langle\xi^2\rangle_{\mathrm{IS}} / \langle\xi^2\rangle_{\mathrm{val}}$ | $\|\mu_3^{\mathrm{val,IV}}\|$ ($e_0/\Lambda_{\mathrm{core}}$) | $c_R^{(\ell)}/e_0$ | $c_R^{(\nu)}/e_0$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0.000` | `+0.26317` | `0.99876` | `1.417` / `1.209` | `0.484` / `0.409` | `1.117` / `1.596` | `0.05119` | `-0.810` | `+0.624` |
| `1.000` | `+0.12512` | `0.99800` | `1.195` / `1.112` | `0.410` / `0.379` | `1.551` / `1.814` | `0.05501` | `-1.070` | `+0.812` |
| `2.364` | `-0.02013` | `0.99672` | `0.977` / `0.996` | `0.339` / `0.343` | `2.236` / `2.173` | `0.06073` | `-1.404` | `+1.032` |

## Requirements

- Python $\ge 3.8$
- `numpy >= 1.24.0`
- `scipy >= 1.10.0`
- `matplotlib >= 3.7.0`

Install all dependencies via `pip`:

```bash
pip install numpy scipy matplotlib
```

## Citation

If you use or verify this computational solver in your research, please cite the `GAUGE` preprint:

```bibtex
@article{patel2026gauge,
  title   = {Gauged Skyrme--Maxwell Chiral Solitons: Point-Charge Singularity Removal and Lepton Gyromagnetic Ratio},
  author  = {Patel, Dev S.},
  year    = {2026},
  month   = {dec},
  doi     = {10.5281/zenodo.24942528},
  url     = {https://doi.org/10.5281/zenodo.24942528}
}
```

## License

This project is open-source and distributed under the [MIT License](LICENSE).