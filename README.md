# Paper 33 — Null-cone quantum gravity beyond the vacuum

**English title:** *Null-cone quantum gravity beyond the vacuum: D4 null kinematics, aether–scalar–tensor constraint couplings, and matter-dressed logarithmic entropy*
**Hungarian title:** *Fénykúpos kvantumgravitáció a vákuumon túl: D4 null-kinematika, éter–skalár–tenzor kényszercsatolások és anyaggal dúsított logaritmikus entrópia*

**Author:** Jozsef Olcsak (ORCID [0009-0003-7311-6522](https://orcid.org/0009-0003-7311-6522))
**Working version:** 1.2 (27 November 2026, not yet released)
**Last archived release:** v1.1.0, Zenodo DOI [10.5281/zenodo.24588544](https://doi.org/10.5281/zenodo.24588544) · concept DOI [10.5281/zenodo.24587907](https://doi.org/10.5281/zenodo.24587907)

## What the paper does

The paper examines how Chandrasekaran's algebraic quantization of vacuum gravity on intersecting null cones (arXiv:2611.34924) meets three kinds of structure beyond the vacuum:

1. **Lorentzian D4 kinematics.** The 24 roots split into 6 + 6 null and 12 spacelike vectors. The null roots generate causal diamonds with |∂B(T)| = 4T² + 2 boundary sites, and the unique all-root wave stencil (weights −1/6, 1/3) has a superluminal, cubic-anisotropic O(a²) dispersion.
2. **AeST on a null cone.** The vacuum constraint holds exactly on the sector with hypersurface-orthogonal, geodesic aether and constant scalar. Off that sector, T_vv contains two transverse second-derivative terms, with coefficients 2 − K_B and K_B. Whether they can be removed on shell is stated as an open problem.
3. **Matter-dressed log entropy.** Sen's coefficient is tabulated for several field contents and all three ensembles, including the gravitino, which v1.1 omitted.
4. **Lattice truncation of the graviton-pair sum.** At a Planck-scale D4 Brillouin cutoff the sum stays perturbative and recovers about one half of the non-perturbative ln s coefficient.

## Changes from v1.1.0

- The time-preserving subgroup of W(D4) has order 24 and spatial action T_d. O_h (order 48) appears only together with time reversal.
- The O(a²) dispersion is now stated as anisotropic and superluminal, with a frame-dependent Lorentzian split.
- The proof of the diamond polynomials is included. The area law is presented as site counting; the entropy reading needs an assumed d_loc.
- The AeST action is written in the standard Skordis–Złośnik form, and the λ_s rewriting is stated explicitly.
- The nine-term "Palatini obstruction" is reclassified as seven on-cone terms plus two transverse terms. The trivial norm bound is dropped, and the on-shell question is left open.
- The a4 bookkeeping is corrected: the graviton value 212 = 190 − 2(−11); the v1.1 decomposition into −58/45 plus Killing-vector zero modes was wrong.
- Gravitino rows are added to the supersymmetric entry: 2.699 (Majorana) or 2.375 (Dirac-type normalization).
- Section 5 is rewritten. v1.1 attributed a Gaussian factor exp(−c G ω²) to Chandrasekaran; that factor is not in the cited work. The section now analyses his actual pair sum, Li₂(e^(−2i/s))/(2s²).
- Bibliography corrections: AeST stability and Hamiltonian papers, Reisenberger title, Celmaster (1982), Conway–Sloane.

## Verification

```bash
python3 -W error -B scripts/verify_paper33_null_cone_24cell_aest_bridge.py   # Sections 2–4 (v1.1 suite)
python3 -W error -B scripts/verify_paper33_v12_addenda.py                    # all v1.2 additions and corrections
python3 -W error -B scripts/generate_paper33_figures.py                      # Figure 1 (EN and HU)
```

The Gaussian-damping block of the v1.1 suite refers to the v1.1 toy model and is not used in v1.2.

## Contents

- `Tau_Core_Paper_33_Beyond_Vacuum_Null_Cone_EN.tex` / `.pdf`: English manuscript
- `Tau_Core_Paper_33_Beyond_Vacuum_Null_Cone_HU.tex` / `.pdf`: Hungarian manuscript
- `scripts/`: the three scripts above
- `data/paper33_null_cone_24cell_aest_bridge.json`: v1.1 suite output
- `data/paper33_v12_addenda.json`: written by the addenda script when it runs
- `figures/fig_paper33_null_cone_24cell_bridge_{en,hu}.pdf`: Figure 1
