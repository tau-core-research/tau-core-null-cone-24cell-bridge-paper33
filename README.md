# Paper 33 (`v1.1.0`) — Null-Cone Quantum Gravity Beyond the Vacuum

**English Title:** *Null-Cone Quantum Gravity Beyond the Vacuum: Raychaudhuri Phase-Space Obstructions, Matter-Dressed Horizon Entropy, and the Lorentzian 24-Cell*  
**Hungarian Title:** *Fénykúpos kvantumgravitáció a vákuumon túl: Raychaudhuri-féle fázistér-akadályok, anyaggal öltöztetett horizont-entrópia és a Lorentz-féle 24-cella*

**Author:** Jozsef Olcsak (ORCID: `0009-0003-7311-6522`)  
**Date:** 27 November 2026  
**Zenodo DOI (`v1.1.0`):** [`10.5281/zenodo.24588544`](https://doi.org/10.5281/zenodo.24588544) · **Concept DOI:** [`10.5281/zenodo.24587907`](https://doi.org/10.5281/zenodo.24587907) (`v1.0.0`: [`10.5281/zenodo.24587908`](https://doi.org/10.5281/zenodo.24587908))  
**GitHub Release:** [`v1.1.0`](https://github.com/tau-core-research/tau-core-null-cone-24cell-bridge-paper33/releases/tag/v1.1.0)  
**Epistemic Closure Status:** `NATURE_LEVEL_CLOSURE = false` (strict 4-tier `PROVEN` / `PROVEN NO-GO` / `CONDITIONAL` / `OPEN` separation)

## Overview

This repository provides a deterministic, single-command-verified (`python3 -W error -B`, `rc = 0`) mathematical audit testing the exact relationship between continuum pure-vacuum null-cone quantization (`V. Chandrasekaran, arXiv:2611.34924`, November 2026) and the coupled **Tau Core** architecture (`Papers 21–30`), across four pillars:

1. **Pillar I (`PROVEN`) — Lorentzian 24-Cell ($D_4$) Light-Cone Split & Causal-Diamond Area Law:**
   - Under $\eta = \mathrm{diag}(-1,1,1,1)$, the $24$ roots of $D_4$ (`|W(D_4)| = 192`, `|O_h| = 48`) split identically into $6$ future-null + $6$ past-null + $12$ equal-time spacelike + $0$ timelike vectors ($M_{\mathrm{fut}}^{\mu\nu} = \mathrm{diag}(6,2,2,2)$).
   - Unique continuum-matching wave stencil weights $(w_{\mathrm{null}}, w_{\mathrm{space}}) = (-1/6, +1/3)$ for $-\Box_{D_4}$ (explicitly distinguishing its $\mathcal{O}(a^2 k^4)$ equal-time spacelike dispersion shift from the pure null-root kinematic cone).
   - Exact symbolic causal-diamond polynomials: $|\partial\mathcal{B}_{D_4}(T)| = 4T^2 + 2$ ($T \ge 1$), $|\mathcal{B}_{D_4}(T)| = \frac{2}{3}T^3 + 2T^2 + \frac{7}{3}T + 1$, and $|\mathcal{D}_{D_4}(T)| = \frac{1}{3}(T+1)^2[(T+1)^2+2]$.
2. **Pillar II (`PROVEN` / `PROVEN NO-GO`) — Curved Vacuum Subset Theorem & Complete 9-Term Real-$K_B$ Palatini Obstruction:**
   - *Theorem 3.1:* On any curved double-null spacetime prior to geodesic caustics, synchronous $A_\mu = -\partial_\mu T_s(u,v)$, $\phi = \mathrm{const}$, and $\mathcal{F}(0,0)=0$ yield $T_{vv}^{\mathrm{AeST}} \equiv 0$, recovering the vacuum Sachs–Raychaudhuri constraint $R_{vv}=0$ as an exact zero-excitation subsector.
   - *Theorem 3.2:* Full 4D Euler–Lagrange variation on the unit-norm surface (`Method A == Method B` for arbitrary $\mathcal{F}(\mathcal{Y},\mathcal{Q})$ and $A_A \neq 0$) uncovers **9 linear second-derivative Palatini terms** in $8\pi G_N T_{vv}^{\mathrm{AeST}}$ (`4` scalar terms $\propto (2-K_B)$ + `5` vector terms $\propto K_B$), with $\sqrt{(2-K_B)^2 + K_B^2} \ge \sqrt{2} > 0$ for all $K_B \in \mathbb{R}$.
3. **Pillar III (`PROVEN` / `PROVEN NO-GO` / `CONDITIONAL`) — First-Principles Seeley–DeWitt $a_4(x)$ 4D Schwarzschild Logarithmic Entropy Ladder:**
   - Exact reproduction of Christensen–Duff (`1978`) and Sen (`2013, arXiv:1205.0971`) numerators $N_{90} = (+2, +7, -26, -24_{\mathrm{Proca}}, +424)$ across all three rotational ensembles (`summed-J`, fixed $J_z=0$, and $SO(3)$ singlet $j=0$).
   - Proof that curved-bundle Stueckelberg/Proca spin-1 modes yield $\Delta N_{90} = -24$ (pulling $C(\ln A_H)$ downward to $+253/120$ or $+763/360$, opposite in sign to naive 3-scalar $+6$ counting), alongside astrophysical SM ($+803/360$ or $+199/90$), gapped-aether Scalar–Helmholtz ($+811/360$), UV $\mathrm{SM}+3\nu_R$ ($+8/5$), and Branch II Split-SUSY ($+136/45$).
4. **Pillar IV (`PROVEN` / `CONDITIONAL`) — 4D Reciprocal-24-Cell Directional Null Brillouin Cutoff vs. Raychaudhuri Damping:**
   - Exact directional Wigner–Seitz null cutoff $\omega_{\mathrm{BZ}}(\hat{n}) = \frac{2\pi}{a(1+|\hat{n}_x|+|\hat{n}_y|+|\hat{n}_z|)} \in [(\sqrt{3}-1)\frac{\pi}{a}, \frac{\pi}{a}] = [0.2649, 0.3618]\,M_{\mathrm{Pl}}$ at $a = \ell_* = \sqrt{24\pi}\,\ell_P$, comparing $c_{\mathrm{Raych}}=1$ vs. $c_{\mathrm{Raych}}=8\pi$ and verifying super-exponential $a/\ell_P \to 0$ continuum convergence.

## Single-Command Verification

```bash
python3 -W error -B scripts/verify_paper33_null_cone_24cell_aest_bridge.py
python3 -W error -B scripts/generate_paper33_figures.py
```

## Repository Contents

- `Tau_Core_Paper_33_Beyond_Vacuum_Null_Cone_EN.pdf` / `.tex` — English manuscript (`9` pages, `0` overfull boxes, `0` warnings)
- `Tau_Core_Paper_33_Beyond_Vacuum_Null_Cone_HU.pdf` / `.tex` — Hungarian manuscript (`9` pages, `0` overfull boxes, `0` warnings)
- `scripts/verify_paper33_null_cone_24cell_aest_bridge.py` — 4-Gate Stage-A symbolic & numerical verification suite
- `scripts/generate_paper33_figures.py` — Bilingual 4-panel vector PDF figure generator
- `data/paper33_null_cone_24cell_aest_bridge.json` — Certified machine-readable output dictionary
- `figures/fig_paper33_null_cone_24cell_bridge_{en,hu}.pdf` — Bilingual vector figures
