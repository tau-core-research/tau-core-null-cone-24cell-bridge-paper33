# Paper 33 — Null-cone quantum gravity beyond the vacuum

**English title:** *Null-cone quantum gravity beyond the vacuum: D4 null kinematics, aether–scalar–tensor constraint couplings, and matter-dressed logarithmic entropy*
**Hungarian title:** *Fénykúpos kvantumgravitáció a vákuumon túl: D4 null-kinematika, éter–skalár–tenzor kényszercsatolások és anyaggal dúsított logaritmikus entrópia*

**Author:** Jozsef Olcsak (ORCID [0009-0003-7311-6522](https://orcid.org/0009-0003-7311-6522))
**Current archived release:** v1.3.0 (28 November 2026), Zenodo DOI [10.5281/zenodo.24633955](https://doi.org/10.5281/zenodo.24633955) · concept DOI [10.5281/zenodo.24587907](https://doi.org/10.5281/zenodo.24587907) (earlier releases: v1.2.0 [10.5281/zenodo.24606740](https://doi.org/10.5281/zenodo.24606740), v1.1.0 [10.5281/zenodo.24588544](https://doi.org/10.5281/zenodo.24588544))

## What the paper does

The paper examines how Chandrasekaran's algebraic quantization of vacuum gravity on intersecting null cones (arXiv:2611.34924) meets three kinds of structure beyond the vacuum:

1. **Lorentzian D4 kinematics.** The 24 roots split into 6 + 6 null and 12 spacelike vectors. The null roots generate causal diamonds with |∂B(T)| = 4T² + 2 boundary sites, and the unique all-root wave stencil (weights −1/6, 1/3) has a superluminal, cubic-anisotropic O(a²) dispersion.
2. **AeST on intersecting null cones.** The vacuum constraint holds exactly on the sector with hypersurface-orthogonal, geodesic aether and constant scalar. Off that sector, T_vv contains two transverse second-derivative terms, with coefficients 2 − K_B and K_B. Using the 4D field equations on two intersecting cones (Section 3.4), we show that for c_s² ≠ 1 eliminating them couples T_vv to an infinite ∂_u^k jet tower; on clock backgrounds (Q₀ ≠ 0) explicit C^∞ solutions exist that vanish identically on both cones yet source T_vv ≠ 0; and around Q₀ = 0 outgoing waves decouple from the O(ε²) radiative flux if and only if c_s = 1.
3. **Matter-dressed log entropy.** Sen's coefficient is tabulated for several field contents and all three ensembles, including the gravitino, which v1.1 omitted.
4. **Lattice truncation, focused packets, and continuum refinement.** At a fixed Planck-scale D4 Brillouin cutoff the global (ℓ = 0) pair sum stays perturbative and recovers 1/2 of the non-perturbative ln s coefficient (invariant under active boosts and local stencils). Angularly focused mesa-supertranslation packets recover 100% kinematically on a single cone for 1/2 < α < 2/3 at the cost of large 4D bulk −□_{D4} dispersion, while under continuum refinement a → 0 the global sum converges to 100% as O(a²).

## Changes in v1.3 (from v1.2)

- **Section 3.4 (On-shell characteristic structure on intersecting cones):** Resolves Open Problem #1 of v1.2. Proves the 3-cone principal-symbol factorization of 4D AeST, the non-vanishing ∂_u² jet obstruction det M_{uu}^{(2×2)} = 8 K_B(2 − K_B)K₂ c_v²(1 − c_s²) for c_s² ≠ 1, an explicit C^∞ null-cone-invisible counterexample on N_+ ∪ N_- at Q₀ ≠ 0, and exact O(ε²) colliding-wave fluxes around Q₀ = 0 with conditional closure at c_s = 1.
- **Section 5.3 (Focused supertranslations, bulk dispersion, and continuum refinement):** Proves boost and local-stencil invariance of the fixed-lattice global 1/2 ceiling, kinematic 100% single-cone recovery for mesa-supertranslation wavepackets on 1/2 < α < 2/3 versus the bulk −□_{D4} dispersion phase O((R/a)^{4−6α}), and exact Abel-by-parts O(a²) convergence under continuum refinement a → 0.
- **Figure 2 & verification suites:** Adds bilingual Figure 2 (`fig2_paper33_onshell_and_refinement_{en,hu}.pdf`) and two standalone verification scripts (`verify_paper33_double_null_onshell_closure.py` and `verify_paper33_half_phase_resolution.py`).

## Changes in v1.2 (from v1.1.0)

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
python3 -W error -B scripts/verify_paper33_double_null_onshell_closure.py    # Section 3.4 on-shell intersecting cones (v1.3)
python3 -W error -B scripts/verify_paper33_half_phase_resolution.py          # Section 5.3 focused packets & a -> 0 (v1.3)
python3 -W error -B scripts/generate_paper33_figures.py                      # Figures 1 and 2 (EN and HU)
```

The Gaussian-damping block of the v1.1 suite refers to the v1.1 toy model and is not used in v1.2/v1.3.

## Contents

- `Tau_Core_Paper_33_Beyond_Vacuum_Null_Cone_EN.tex` / `.pdf`: English manuscript (v1.3)
- `Tau_Core_Paper_33_Beyond_Vacuum_Null_Cone_HU.tex` / `.pdf`: Hungarian manuscript (v1.3)
- `scripts/`: the five scripts above
- `data/paper33_null_cone_24cell_aest_bridge.json`: v1.1 suite output
- `data/paper33_v12_addenda.json`: v1.2 addenda output
- `data/paper33_double_null_onshell_closure.json`: v1.3 on-shell double-null closure output
- `data/paper33_half_phase_resolution.json`: v1.3 half-phase & continuum-refinement output
- `figures/fig_paper33_null_cone_24cell_bridge_{en,hu}.pdf`: Figure 1
- `figures/fig2_paper33_onshell_and_refinement_{en,hu}.pdf`: Figure 2
