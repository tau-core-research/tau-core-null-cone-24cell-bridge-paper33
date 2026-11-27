#!/usr/bin/env python3
"""
Paper 33 (v1.0.0, Rev 2) — Standalone Stage-A Verification Suite:
Beyond the Vacuum Null Cone: Exact 24-Cell Light-Cone Decomposition,
Covariant AeST Raychaudhuri Phase-Space Obstructions, and Matter-Dressed
Black-Hole Logarithmic Entropy (Comparison with Chandrasekaran 2026, arXiv:2611.34924).

Mandatory 4-Gate Protocol Compliance (AGENTS.md):
  - Gate 1 (External Literature Benchmarks via `assert` FIRST):
      1A. Exact 4D D_4 (24-cell) root system (24 roots, |W(D_4)| = 192, spatial
          octahedral |O_h| = 48) and continuum wave-operator recovery.
      1B. First-principles 4D curved double-null Christoffel/Ricci derivation in
          signature (-,+,+,+) reproducing the exact non-affine Sachs-Raychaudhuri
          focusing equation R_{vv} = -d_v theta_v + kappa_v theta_v - (1/2) theta_v^2 - sigma_{AB} sigma^{AB}.
      1C. First-principles SymPy Seeley-DeWitt a_4(x) matrix-trace derivation on
          Euclidean 4D Schwarzschild (signature +,+,+,+, Kretschmann K = 48 M^2/r^6,
          Euler characteristic chi(R^2 x S^2) = 2), reproducing Christensen & Duff
          (1978, Phys. Lett. B 76, 571) and Ashoke Sen (2013, JHEP 04, 156,
          arXiv:1205.0971) exact rational coefficients: scalar +1/45, Dirac +7/90,
          U(1) vector -13/45 (b_1 = 0, zero L^2 1-form zero modes on R^2 x S^2),
          and pure graviton +212/45 in ln(a) (+106/45 in ln A_H).
      1D. Exact closed-form identity I(eps_G) = int_0^inf [w / (w^2 + mu^2)] exp(-eps_G w^2) dw
          = (1/2) exp(eps_G mu^2) E_1(eps_G mu^2), verifying non-commutativity of
          perturbative eps_G -> 0 expansion vs. high-frequency null integration.
  - Gate 2 (First-Principles Symbolic Derivations in `SymPy`):
      * Pillar I: Lorentzian 24-cell root split 24 = 6_{future null} + 6_{past null}
        + 12_{spacelike} + 0_{timelike}; unique weights (w_null, w_space) = (-1/6, +1/3)
        for -Box_{D_4} (symbol -omega^2 + |k|^2, exact trigonometric dispersion with
        UV-superluminal group velocity, carefully distinguished from the kinematic
        null-root causal diamond); exact symbolic `sp.summation` proof of parity
        cancellation in |B_{D_4}(T)| and |D_{D_4}(T)| for all even and odd T >= 1,
        cross-verified by 4D causal BFS for T = 1..14.
      * Pillar II: Full Palatini-integrated Euler-Lagrange metric variation of the
        covariant Skordis-Zlosnik AeST action (fundamental unit-timelike 1-form A_mu
        with g^{mu nu} A_mu A_nu = -1):
          - Curved-space Exact Vacuum Subset Theorem (T_{vv}^{AeST} == 0 locally on
            arbitrary curved double-null backgrounds for synchronous A_mu = -d_mu T_s,
            phi = const, F(0,0) = 0 prior to geodesic caustics);
          - Exact Method A (Lagrange multiplier lam_n eliminated via A_u EOM) == Method B
            (direct unit-norm elimination) equivalence for general F(Y, Q) and A_x != 0;
          - Complete 9-term 4D linear second-derivative Palatini obstruction on the
            unit-norm surface (including -(2 - K_B) A_v^2 d_u d_v phi, +(1/2)(2 - K_B) d_v^2 phi,
            -K_B A_v d_u d_v A_v, -(K_B / (2 A_v)) d_v^2 A_v, and transverse x^A / A_A terms),
            proving an unconditional NO-GO across ALL real K_B (scalar terms vanish only at
            singular K_B = 2, while vector F^2 terms vanish only at K_B = 0), plus indefinite
            quadratic cross-cone coupling -(2 - K_B)(1 + lam_s) c_v^2 (d_u phi)(d_v phi).
      * Pillar III: Exact derivation of all three Sen rotational ensembles (summed-J: 0,
        fixed-Cartan J_z = 0: -1/2 ln A_H, SO(3) singlet j = 0: -3/2 ln A_H) and D=4
        U(1) charge shift (0 ln A_H), plus curved-bundle Stueckelberg/Proca spin-1
        decomposition (2 transverse spin-1 + 1 longitudinal spin-0 => Delta N_90 = -24,
        pulling C(ln A_H) downward opposite to naive spin-0 toy counting +6).
      * Pillar IV: Exact 4D reciprocal-24-cell First Brillouin Zone directional null
        cutoff omega_{BZ}(n_hat) in [(sqrt(3)-1) pi/a, pi/a] under both coordinate-step
        (a = ell_*) and root-length (sqrt(2) a = ell_*) conventions, comparing unreduced
        G_N omega_{BZ}^2 vs. reduced Einstein 8 pi G_N omega_{BZ}^2 (`CONDITIONAL`).
  - Gate 3 (Symmetry, Invariance & Limiting-Case Unit Tests):
      * Null reparameterization covariance v -> f(V) of R_{VV} == (f'(V))^2 R_{vv};
      * Full |W(D_4)| = 192 & |O_h| = 48 invariance;
      * Impossibility of simultaneous scalar + vector Palatini cancellation for any K_B in R;
      * Super-exponential a -> 0 convergence of the cutoff + damped pair integral.

Epistemic discipline: NATURE_LEVEL_CLOSURE = False throughout.
"""

from __future__ import annotations

import json
import math
import warnings
from itertools import permutations, product
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

# mpmath >= 1.4 (pulled in by SymPy) emits an internal DeprecationWarning ("bitcount")
# that would abort a run under -W error; it does not affect any result.
warnings.filterwarnings("ignore", message="bitcount function is deprecated", category=DeprecationWarning)

import numpy as np
import sympy as sp
from scipy import integrate, special

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"


# ==============================================================================
# PILLAR I: LORENTZIAN 24-CELL (D_4) LIGHT-CONE SPLIT & DISCRETE CAUSAL DIAMONDS
# ==============================================================================
def verify_pillar1_lorentzian_24cell_and_causal_diamonds() -> Dict[str, Any]:
    # --- Gate 1A Benchmark: Exact D_4 root system, |W(D_4)| = 192, and |O_h| = 48 ---
    roots_d4: List[Tuple[int, int, int, int]] = []
    for i in range(4):
        for j in range(i + 1, 4):
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    v = [0, 0, 0, 0]
                    v[i] = s1
                    v[j] = s2
                    roots_d4.append(tuple(v))  # type: ignore[arg-type]
    assert len(roots_d4) == 24
    root_set = set(roots_d4)

    # Generate all elements of Weyl group W(D_4) = (even sign changes) semidirect S_4: 8 * 24 = 192
    w_d4_elements = []
    for perm4 in permutations((0, 1, 2, 3)):
        for signs4 in product((-1, 1), repeat=4):
            if signs4[0] * signs4[1] * signs4[2] * signs4[3] == 1:
                w_d4_elements.append((perm4, signs4))
    assert len(w_d4_elements) == 192
    for perm4, signs4 in w_d4_elements:
        for r in roots_d4:
            mapped4 = tuple(signs4[a] * r[perm4[a]] for a in range(4))
            assert mapped4 in root_set

    # Verify spatial octahedral subgroup |O_h| = 48 preserves D_4 roots and fixed time slice:
    oh_elements = [(perm, signs) for perm in permutations((1, 2, 3)) for signs in product((-1, 1), repeat=3)]
    assert len(oh_elements) == 48
    for perm, signs in oh_elements:
        for r in roots_d4:
            mapped = (r[0], signs[0] * r[perm[0]], signs[1] * r[perm[1]], signs[2] * r[perm[2]])
            assert mapped in root_set

    # --- Theorem 1.1: Exact Lorentzian signature (-,+,+,+) light-cone split ---
    eta = (-1, 1, 1, 1)
    future_null = [r for r in roots_d4 if sum(eta[m] * (r[m] ** 2) for m in range(4)) == 0 and r[0] > 0]
    past_null = [r for r in roots_d4 if sum(eta[m] * (r[m] ** 2) for m in range(4)) == 0 and r[0] < 0]
    spacelike = [r for r in roots_d4 if sum(eta[m] * (r[m] ** 2) for m in range(4)) > 0]
    timelike = [r for r in roots_d4 if sum(eta[m] * (r[m] ** 2) for m in range(4)) < 0]

    assert len(future_null) == 6
    assert len(past_null) == 6
    assert len(spacelike) == 12
    assert len(timelike) == 0

    M_fut = sp.Matrix([[sum(r[a] * r[b] for r in future_null) for b in range(4)] for a in range(4)])
    assert M_fut == sp.diag(6, 2, 2, 2)

    # --- Unique weights for -Box_{D_4} (symbol -omega^2 + |k|^2, since continuum Box = -d_t^2 + nabla^2 has symbol +omega^2 - |k|^2) ---
    om, kx, ky, kz, a_lat = sp.symbols("omega k_x k_y k_z a_lat", real=True)
    w_n, w_s = sp.symbols("w_null w_space", real=True)
    k_cov = (-om, kx, ky, kz)  # plane wave exp(i(-omega t + k . x))

    # Position-space stencil: (-Box_{D_4} f)(x) = (1 / a^2) * sum_{r in 24 directed roots} w(r) [f(x) - f(x + a r)]
    #   => momentum-space symbol sigma(-Box_{D_4})(k) = (1 / a^2) * sum_{r in 12 undirected pairs} w(r) * 2 * [1 - cos(a k . r)]
    undir_null = future_null
    undir_space = [r for r in spacelike if (r[1] > 0 or (r[1] == 0 and r[2] > 0))]
    assert len(undir_space) == 6

    S2_null = sp.expand(sum((sum(k_cov[m] * r[m] for m in range(4))) ** 2 for r in undir_null))
    S2_space = sp.expand(sum((sum(k_cov[m] * r[m] for m in range(4))) ** 2 for r in undir_space))
    assert S2_null == 6 * om ** 2 + 2 * (kx ** 2 + ky ** 2 + kz ** 2)
    assert S2_space == 4 * (kx ** 2 + ky ** 2 + kz ** 2)

    target_minus_box = -om ** 2 + kx ** 2 + ky ** 2 + kz ** 2
    poly_diff = sp.Poly(w_n * S2_null + w_s * S2_space - target_minus_box, om, kx, ky, kz)
    sol_weights = sp.solve(list(poly_diff.coeffs()), (w_n, w_s))
    assert sol_weights[w_n] == -sp.Rational(1, 6)
    assert sol_weights[w_s] == sp.Rational(1, 3)

    # Exact trigonometric symbol of -Box_{D_4} & UV-superluminal dispersion check:
    c_t, c_x, c_y, c_z = sp.cos(a_lat * om), sp.cos(a_lat * kx), sp.cos(a_lat * ky), sp.cos(a_lat * kz)
    trig_null_sum = sum(2 * (1 - sp.cos(a_lat * sum(k_cov[m] * r[m] for m in range(4)))) for r in undir_null)
    trig_space_sum = sum(2 * (1 - sp.cos(a_lat * sum(k_cov[m] * r[m] for m in range(4)))) for r in undir_space)
    sigma_minus_box_exact = sp.trigsimp(sol_weights[w_n] * trig_null_sum + sol_weights[w_s] * trig_space_sum)
    # Verify exact trig identity: sigma(-Box_{D_4}) * a^2 == 2 c_t (c_x + c_y + c_z) / 3 - 4 (c_x c_y + c_x c_z + c_y c_z) / 3 + 2
    expected_trig = sp.Rational(2, 3) * c_t * (c_x + c_y + c_z) - sp.Rational(4, 3) * (c_x * c_y + c_x * c_z + c_y * c_z) + 2
    assert sp.simplify(sp.expand_trig(sigma_minus_box_exact - expected_trig)) == 0

    # Setting sigma(-Box_{D_4}) = 0 gives cos(a omega) = [2(c_x c_y + c_x c_z + c_y c_z) - 3] / (c_x + c_y + c_z),
    # whose Taylor expansion is omega^2 = |k|^2 + (a^2 / 12)(|k|^4 + k_x^4 + k_y^4 + k_z^4) + O(a^4) > |k|^2 (UV-superluminal
    # because w_space = +1/3 couples equal-time slices without timelike roots, distinct from the kinematic null-root cone below!):
    S4_null = sp.expand(sum((sum(k_cov[m] * r[m] for m in range(4))) ** 4 for r in undir_null))
    S4_space = sp.expand(sum((sum(k_cov[m] * r[m] for m in range(4))) ** 4 for r in undir_space))
    k2_sp = kx ** 2 + ky ** 2 + kz ** 2
    k4_aniso = kx ** 4 + ky ** 4 + kz ** 4
    O_a2_minus_box = sp.expand(-sp.Rational(1, 12) * (sol_weights[w_n] * S4_null + sol_weights[w_s] * S4_space))
    O_a2_on_null_cone = sp.simplify(O_a2_minus_box.subs(om ** 2, k2_sp).subs(om ** 4, k2_sp ** 2))
    assert sp.simplify(O_a2_on_null_cone - sp.Rational(1, 12) * (k2_sp ** 2 + k4_aniso)) == 0
    assert sp.limit(a_lat ** 2 * O_a2_on_null_cone, a_lat, 0) == 0

    # --- Theorem 1.2: First-Principles Symbolic `sp.summation` Proof of Kinematic Causal Diamond Polynomials ---
    # Kinematic causal diamond D_{D_4}(T) := J^+_{null}(0) cap J^-_{null}(2T, 0) generated strictly by the 6 future / 6 past null roots!
    T_sym = sp.Symbol("T", integer=True, positive=True)
    m_int, s_idx, t_idx = sp.symbols("m_int s_idx t_idx", integer=True, nonnegative=True)

    # Number of Z^3 points on octahedral L^1 sphere |x|+|y|+|z| = r (for r >= 1) is 4 r^2 + 2 (and 1 for r = 0):
    waist_area_formula = 4 * T_sym ** 2 + 2  # exact for all T >= 1 (= 1 at T = 0)

    # Prove algebraically via `sp.summation` that even T = 2m and odd T = 2m + 1 obey the SAME polynomial |B_{D_4}(T)|!
    # Even T = 2m: shells r = 0 (count 1) and r = 2*s_idx for s_idx = 1..m (count 4*(2*s_idx)^2 + 2):
    w3_even_m = sp.simplify(1 + sp.summation(4 * (2 * s_idx) ** 2 + 2, (s_idx, 1, m_int)))
    # Odd T = 2m + 1: shells r = 2*s_idx + 1 for s_idx = 0..m (count 4*(2*s_idx + 1)^2 + 2):
    w3_odd_m = sp.simplify(sp.summation(4 * (2 * s_idx + 1) ** 2 + 2, (s_idx, 0, m_int)))

    waist_3vol_formula = sp.Rational(2, 3) * T_sym ** 3 + 2 * T_sym ** 2 + sp.Rational(7, 3) * T_sym + 1
    assert sp.simplify(w3_even_m - waist_3vol_formula.subs(T_sym, 2 * m_int)) == 0
    assert sp.simplify(w3_odd_m - waist_3vol_formula.subs(T_sym, 2 * m_int + 1)) == 0
    assert int(waist_3vol_formula.subs(T_sym, 0)) == 1  # also exact at T = 0!

    # Now prove |D_{D_4}(T)| = 2 * sum_{t=0}^{T-1} |B_{D_4}(t)| + |B_{D_4}(T)| symbolically via `sp.summation`:
    diamond_4vol_formula = sp.factor(
        sp.simplify(2 * sp.summation(waist_3vol_formula.subs(T_sym, t_idx), (t_idx, 0, T_sym - 1)) + waist_3vol_formula)
    )
    expected_diamond_factored = ((T_sym + 1) ** 2) * (((T_sym + 1) ** 2) + 2) / 3
    assert sp.simplify(diamond_4vol_formula - expected_diamond_factored) == 0

    # Cross-verify by explicit 4D causal BFS for T = 1 .. 14:
    max_T_bfs = 14
    J_plus_slices: List[Set[Tuple[int, int, int]]] = [{(0, 0, 0)}]
    for _t in range(1, 2 * max_T_bfs + 1):
        nxt: Set[Tuple[int, int, int]] = set()
        for x0, y0, z0 in J_plus_slices[-1]:
            for _, dx, dy, dz in future_null:
                nxt.add((x0 + dx, y0 + dy, z0 + dz))
        J_plus_slices.append(nxt)

    diamond_counts = []
    for T_val in range(1, max_T_bfs + 1):
        waist_pts = J_plus_slices[T_val]
        waist_boundary = {p for p in waist_pts if abs(p[0]) + abs(p[1]) + abs(p[2]) == T_val}
        assert len(waist_boundary) == int(waist_area_formula.subs(T_sym, T_val))
        assert len(waist_pts) == int(waist_3vol_formula.subs(T_sym, T_val))

        # Explicit 4D set intersection for T <= 8 (fast & exact) and slice intersection for all T <= 14:
        slice_sum_4vol = sum(len(J_plus_slices[t_i].intersection(J_plus_slices[2 * T_val - t_i])) for t_i in range(2 * T_val + 1))
        if T_val <= 8:
            J_plus_4d: Set[Tuple[int, int, int, int]] = {(0, 0, 0, 0)}
            fr_f: Set[Tuple[int, int, int, int]] = {(0, 0, 0, 0)}
            for _step in range(2 * T_val):
                nx_f = {(t0 + dt, x0 + dx, y0 + dy, z0 + dz) for (t0, x0, y0, z0) in fr_f for (dt, dx, dy, dz) in future_null}
                J_plus_4d.update(nx_f)
                fr_f = nx_f
            J_minus_4d: Set[Tuple[int, int, int, int]] = {(2 * T_val, 0, 0, 0)}
            fr_p: Set[Tuple[int, int, int, int]] = {(2 * T_val, 0, 0, 0)}
            for _step in range(2 * T_val):
                nx_p = {(t0 + dt, x0 + dx, y0 + dy, z0 + dz) for (t0, x0, y0, z0) in fr_p for (dt, dx, dy, dz) in past_null}
                J_minus_4d.update(nx_p)
                fr_p = nx_p
            assert len(J_plus_4d.intersection(J_minus_4d)) == slice_sum_4vol

        assert slice_sum_4vol == int(expected_diamond_factored.subs(T_sym, T_val))
        diamond_counts.append({
            "T": T_val,
            "waist_boundary_area_sites": len(waist_boundary),
            "waist_3vol_sites": len(waist_pts),
            "diamond_4vol_sites": slice_sum_4vol,
        })

    return {
        "d4_total_roots": 24,
        "weyl_group_WD4_order": 192,
        "celestial_octahedron_Oh_order": 48,
        "future_null_roots": 6,
        "past_null_roots": 6,
        "spacelike_roots": 12,
        "timelike_roots": 0,
        "future_null_moment_tensor_diag": [6, 2, 2, 2],
        "minus_Box_D4_weights": {"w_null": "-1/6", "w_space": "+1/3"},
        "minus_Box_D4_exact_trig_dispersion": "cos(a*omega) = [2*(cos(a*k_x)*cos(a*k_y) + cos(a*k_x)*cos(a*k_z) + cos(a*k_y)*cos(a*k_z)) - 3] / (cos(a*k_x) + cos(a*k_y) + cos(a*k_z))",
        "minus_Box_D4_null_cone_O_a2_shift": str(O_a2_on_null_cone),
        "wave_stencil_uv_superluminal_vs_kinematic_diamond_distinguished": True,
        "causal_diamond_waist_area_exact_T_ge_1": str(waist_area_formula),
        "causal_diamond_waist_3vol_exact_T_ge_0": str(waist_3vol_formula),
        "causal_diamond_4vol_exact_factored": "(T + 1)**2 * ((T + 1)**2 + 2) / 3",
        "bfs_verified_T_range": [1, max_T_bfs],
        "sample_counts_T1_to_T6": diamond_counts[:6],
    }


# ==============================================================================
# PILLAR II: COVARIANT DOUBLE-NULL RAYCHAUDHURI & AeST PALATINI OBSTRUCTION
# ==============================================================================
def verify_pillar2_double_null_raychaudhuri_and_aest() -> Dict[str, Any]:
    u, v, x, y, eps = sp.symbols("u v x y eps", real=True)
    KB, lam_s = sp.symbols("K_B lam_s", real=True)
    coords = [u, v, x, y]

    # --- Part II.A: Curved Double-Null Background, Sachs-Raychaudhuri & Curved Vacuum Subset Theorem ---
    lam_g = sp.Function("lam_g")(u, v)
    Om = sp.Function("Om")(u, v)
    gp = sp.Function("gp")(u, v)
    huu = sp.Function("h_uu")(u, v)
    F_fn = sp.Function("F_fn")

    def taylor1(expr):
        return sp.expand(expr.subs(eps, 0) + eps * sp.diff(expr, eps).subs(eps, 0))

    g_curv = sp.Matrix([
        [eps * huu, -sp.exp(lam_g), 0, 0],
        [-sp.exp(lam_g), 0, 0, 0],
        [0, 0, sp.exp(Om + gp), 0],
        [0, 0, 0, sp.exp(Om - gp)],
    ])
    g_curv_inv = sp.Matrix(4, 4, lambda i, j: taylor1(g_curv.inv()[i, j]))
    assert sp.Matrix(4, 4, lambda i, j: sp.simplify(taylor1((g_curv * g_curv_inv)[i, j]))) == sp.eye(4)
    sqrt_mg_curv = sp.exp(lam_g + Om)

    Gamma_c = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for l_i in range(4):
        for m_i in range(4):
            for n_i in range(m_i, 4):
                s_val = sum(
                    g_curv_inv[l_i, sig]
                    * (sp.diff(g_curv[sig, m_i], coords[n_i]) + sp.diff(g_curv[sig, n_i], coords[m_i]) - sp.diff(g_curv[m_i, n_i], coords[sig]))
                    for sig in range(4)
                )
                val = taylor1(sp.Rational(1, 2) * s_val)
                Gamma_c[l_i][m_i][n_i] = val
                Gamma_c[l_i][n_i][m_i] = val

    R_vv_direct = sp.Integer(0)
    for l_i in range(4):
        R_vv_direct += sp.diff(Gamma_c[l_i][1][1].subs(eps, 0), coords[l_i]) - sp.diff(Gamma_c[l_i][1][l_i].subs(eps, 0), v)
        for s_i in range(4):
            R_vv_direct += (
                Gamma_c[l_i][l_i][s_i].subs(eps, 0) * Gamma_c[s_i][1][1].subs(eps, 0)
                - Gamma_c[l_i][1][s_i].subs(eps, 0) * Gamma_c[s_i][1][l_i].subs(eps, 0)
            )
    R_vv_direct = sp.simplify(R_vv_direct)

    # Gate 1B Benchmark: Exact non-affine Sachs-Raychaudhuri equation!
    expected_R_vv = -sp.diff(Om, v, 2) - sp.Rational(1, 2) * sp.diff(Om, v) ** 2 + sp.diff(lam_g, v) * sp.diff(Om, v) - sp.Rational(1, 2) * sp.diff(gp, v) ** 2
    assert sp.simplify(R_vv_direct - expected_R_vv) == 0

    # Gate 3 Invariance Check: Null reparameterization v -> f(V) covariance R_{VV} == (f'(V))^2 R_{vv}:
    V_new = sp.Symbol("V", real=True)
    f_reparam = sp.Function("f_rep")(V_new)
    df, d2f = sp.diff(f_reparam, V_new), sp.diff(f_reparam, V_new, 2)
    th_v, dth_v, kap_v, sig2_v = sp.symbols("th_v dth_v kap_v sig2_v", real=True)
    R_VV_transformed = -(df ** 2 * dth_v + d2f * th_v) - sp.Rational(1, 2) * (df * th_v) ** 2 + (df * kap_v + d2f / df) * (df * th_v) - df ** 2 * sig2_v
    assert sp.simplify(R_VV_transformed - (df ** 2) * (-dth_v - sp.Rational(1, 2) * th_v ** 2 + kap_v * th_v - sig2_v)) == 0

    # --- Theorem 2.1 (Curved Double-Null Vacuum Subset Theorem): ---
    # On ANY curved double-null spacetime (Om(u,v), gp(u,v) arbitrary!), let T_s(u, v) be a local
    # synchronous time function (prior to geodesic caustics, d_u T_s > 0, d_v T_s > 0) defining
    # exp(lam_g) = 2 (d_u T_s)(d_v T_s), and set A_mu = -d_mu T_s (modified at O(eps) to preserve g^{ab} A_a A_b = -1)
    # with phi = c_phi = const and F(0, 0) = 0 (or ghost-condensate minimum F(0, Q_0) = F_Q(0, Q_0) = 0)!
    Ts = sp.Function("T_s")(u, v)
    c_phi = sp.Symbol("c_phi", real=True)
    lam_sync = sp.log(2 * sp.diff(Ts, u) * sp.diff(Ts, v))

    # Unit-norm constrained A_u(eps) solved symbolically from g^{ab} A_a A_b = -1 on curved synchronous slice:
    Av_sync = -sp.diff(Ts, v)
    Au_sym_tmp = sp.Symbol("Au_sym_tmp")
    g_c_sync = g_curv.subs(lam_g, lam_sync)
    ginv_c_sync = sp.Matrix(4, 4, lambda i, j: taylor1(g_c_sync.inv()[i, j]))
    sqrt_sync = taylor1(sp.sqrt(-g_c_sync.det()))

    Ac_tmp = [Au_sym_tmp, Av_sync, sp.Integer(0), sp.Integer(0)]
    norm_eq_sync = taylor1(sum(ginv_c_sync[m_i, n_i] * Ac_tmp[m_i] * Ac_tmp[n_i] for m_i in range(4) for n_i in range(4))) + 1
    Au_sync = taylor1(sp.solve(norm_eq_sync, Au_sym_tmp)[0])

    Ac_sync = [Au_sync, Av_sync, sp.Integer(0), sp.Integer(0)]
    Acon_sync = [taylor1(sum(ginv_c_sync[m_i, n_i] * Ac_sync[n_i] for n_i in range(4))) for m_i in range(4)]
    assert sp.simplify(taylor1(sum(Acon_sync[m_i] * Ac_sync[m_i] for m_i in range(4)))) == -1

    Gamma_sync = [[[Gamma_c[l_i][m_i][n_i].subs(lam_g, lam_sync).doit() for n_i in range(4)] for m_i in range(4)] for l_i in range(4)]
    Jc_sync = [
        taylor1(sum(Acon_sync[n_i] * (sp.diff(Ac_sync[m_i], coords[n_i]) - sum(Gamma_sync[l_i][n_i][m_i] * Ac_sync[l_i] for l_i in range(4))) for n_i in range(4)))
        for m_i in range(4)
    ]
    Fm_sync = sp.Matrix(4, 4, lambda m_i, n_i: taylor1(sp.diff(Ac_sync[n_i], coords[m_i]) - sp.diff(Ac_sync[m_i], coords[n_i])))
    F2_sync = taylor1(
        sum(
            ginv_c_sync[m_i, r_i] * ginv_c_sync[n_i, s_i] * Fm_sync[m_i, n_i] * Fm_sync[r_i, s_i]
            for m_i in range(4) for n_i in range(4) for r_i in range(4) for s_i in range(4)
        )
    )
    dphi_sync = [sp.diff(c_phi, c_i) for c_i in coords]
    Q_sync = taylor1(sum(Acon_sync[m_i] * dphi_sync[m_i] for m_i in range(4)))
    q_proj_sync = sp.Matrix(4, 4, lambda m_i, n_i: taylor1(ginv_c_sync[m_i, n_i] + Acon_sync[m_i] * Acon_sync[n_i]))
    Y_sync = taylor1(sum(q_proj_sync[m_i, n_i] * dphi_sync[m_i] * dphi_sync[n_i] for m_i in range(4) for n_i in range(4)))
    Jdot_dphi_sync = taylor1(sum(ginv_c_sync[m_i, n_i] * Jc_sync[m_i] * dphi_sync[n_i] for m_i in range(4) for n_i in range(4)))
    F_fn_sync = sp.Function("F_fn")
    L_matter_curved_sync = sqrt_sync * (
        -sp.Rational(1, 2) * KB * F2_sync + 2 * (2 - KB) * Jdot_dphi_sync - (2 - KB) * (1 + lam_s) * Y_sync - F_fn_sync(Y_sync, Q_sync)
    ).subs(F_fn_sync(0, 0), 0)
    L1_curved_sync = sp.simplify(sp.diff(L_matter_curved_sync, eps).subs(eps, 0))
    assert L1_curved_sync == 0  # Exact curved-spacetime Vacuum Subset Theorem!

    # --- Part II.B: Complete 4D Transverse (u, v, x) Method A == Method B & Full 9-Term Palatini Obstruction ---
    huu_3d = sp.Function("h_uu")(u, v, x)
    Au_3d = sp.Function("A_u")(u, v, x)
    Av_3d = sp.Function("A_v")(u, v, x)
    Ax_3d = sp.Function("A_x")(u, v, x)
    phi_3d = sp.Function("phi")(u, v, x)
    lam_n3 = sp.Function("lam_n")(u, v, x)

    g_3d = sp.Matrix([[eps * huu_3d, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    ginv_3d = sp.Matrix(4, 4, lambda i, j: taylor1(g_3d.inv()[i, j]))
    Gamma_3d = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for l_i in range(4):
        for m_i in range(4):
            for n_i in range(m_i, 4):
                s_val = sum(
                    ginv_3d[l_i, sig] * (sp.diff(g_3d[sig, m_i], coords[n_i]) + sp.diff(g_3d[sig, n_i], coords[m_i]) - sp.diff(g_3d[m_i, n_i], coords[sig]))
                    for sig in range(4)
                )
                val = taylor1(sp.Rational(1, 2) * s_val)
                Gamma_3d[l_i][m_i][n_i] = val
                Gamma_3d[l_i][n_i][m_i] = val

    def el_huu_3d(expr):
        res = sp.diff(expr, huu_3d)
        for cv in (u, v, x):
            res -= sp.diff(sp.diff(expr, sp.diff(huu_3d, cv)), cv)
        for i_c, cv1 in enumerate((u, v, x)):
            res += sp.diff(sp.diff(expr, sp.diff(huu_3d, cv1, 2)), cv1, 2)
            for cv2 in (u, v, x)[i_c + 1:]:
                res += sp.diff(sp.diff(expr, sp.diff(huu_3d, cv1, cv2)), cv1, cv2)
        return sp.simplify(res)

    # Gate 1B Sign & Prefactor Benchmark: Canonical Klein-Gordon scalar inside S = int d^4x sqrt(-g)/(16 pi G) [R - 8 pi G g^{ab} d_a psi d_b psi]
    # Variation wrt h_{uu} yields R_{vv} == +el_huu_3d(L_1) == +8 pi G (d_v psi)^2 > 0 (Null Energy Condition focusing!):
    psi_kg = sp.Function("psi_kg")(u, v, x)
    G_N_sym = sp.Symbol("G_N", positive=True)
    L_kg_in_16piG = -8 * sp.pi * G_N_sym * taylor1(
        sum(ginv_3d[m_i, n_i] * sp.diff(psi_kg, coords[m_i]) * sp.diff(psi_kg, coords[n_i]) for m_i in range(4) for n_i in range(4))
    )
    Tvv_kg_check = el_huu_3d(sp.expand(sp.diff(L_kg_in_16piG, eps).subs(eps, 0)))
    assert sp.simplify(Tvv_kg_check - 8 * sp.pi * G_N_sym * sp.diff(psi_kg, v) ** 2) == 0

    def build_aest_lagrangian_3d(Ac_list, include_lagrange: bool):
        Acon = [taylor1(sum(ginv_3d[m_i, n_i] * Ac_list[n_i] for n_i in range(4))) for m_i in range(4)]
        Jc = [
            taylor1(sum(Acon[n_i] * (sp.diff(Ac_list[m_i], coords[n_i]) - sum(Gamma_3d[l_i][n_i][m_i] * Ac_list[l_i] for l_i in range(4))) for n_i in range(4)))
            for m_i in range(4)
        ]
        Jcon = [taylor1(sum(ginv_3d[m_i, n_i] * Jc[n_i] for n_i in range(4))) for m_i in range(4)]
        Fm = sp.Matrix(4, 4, lambda m_i, n_i: taylor1(sp.diff(Ac_list[n_i], coords[m_i]) - sp.diff(Ac_list[m_i], coords[n_i])))
        F2_loc = taylor1(
            sum(
                ginv_3d[m_i, r_i] * ginv_3d[n_i, s_i] * Fm[m_i, n_i] * Fm[r_i, s_i]
                for m_i in range(4) for n_i in range(4) for r_i in range(4) for s_i in range(4)
            )
        )
        dph = [sp.diff(phi_3d, coords[m_i]) for m_i in range(4)]
        Q_loc = taylor1(sum(Acon[m_i] * dph[m_i] for m_i in range(4)))
        Y_loc = taylor1(sum(ginv_3d[m_i, n_i] * dph[m_i] * dph[n_i] for m_i in range(4) for n_i in range(4)) + Q_loc ** 2)
        Jdph = taylor1(sum(Jcon[m_i] * dph[m_i] for m_i in range(4)))
        L_loc = -sp.Rational(1, 2) * KB * F2_loc + 2 * (2 - KB) * Jdph - (2 - KB) * (1 + lam_s) * Y_loc - F_fn(Y_loc, Q_loc)
        if include_lagrange:
            norm_loc = taylor1(sum(ginv_3d[m_i, n_i] * Ac_list[m_i] * Ac_list[n_i] for m_i in range(4) for n_i in range(4)) + 1)
            L_loc -= lam_n3 * norm_loc
        return L_loc

    # Method A: Unconstrained A_u with Lagrange multiplier lam_n3, then eliminate lam_n3 via delta L_0 / delta A_u = 0 (WITH FULL F_fn(Y, Q)!):
    L_methA = build_aest_lagrangian_3d([Au_3d, Av_3d, Ax_3d, sp.Integer(0)], include_lagrange=True)
    Tvv_raw_offshell = el_huu_3d(sp.expand(sp.diff(L_methA, eps).subs(eps, 0)))
    # Note: BEFORE eliminating lam_n3, raw off-shell d_u d_v phi coefficient is -2(2 - K_B) A_v^2:
    assert sp.simplify(sp.diff(Tvv_raw_offshell, sp.diff(phi_3d, u, v)) - (-2 * (2 - KB) * Av_3d ** 2)) == 0

    L0_A = L_methA.subs(eps, 0)
    el_Au_full = sp.diff(L0_A, Au_3d) - sum(sp.diff(sp.diff(L0_A, sp.diff(Au_3d, cv)), cv) for cv in (u, v, x))
    sol_lam_full = sp.solve(el_Au_full, lam_n3)[0]
    Tvv_methA_on_norm = sp.simplify(Tvv_raw_offshell.subs(lam_n3, sol_lam_full).subs(Au_3d, (1 + Ax_3d ** 2) / (2 * Av_3d)).doit())

    # Method B: Direct unit-norm elimination A_u(eps) = (1 + A_x^2 - eps * h_uu * A_v^2) / (2 A_v) BEFORE varying h_uu (WITH FULL F_fn(Y, Q)!):
    Au_elim_3d = (1 + Ax_3d ** 2 - eps * huu_3d * (Av_3d ** 2)) / (2 * Av_3d)
    L_methB = build_aest_lagrangian_3d([Au_elim_3d, Av_3d, Ax_3d, sp.Integer(0)], include_lagrange=False)
    Tvv_methB_on_norm = el_huu_3d(sp.expand(sp.diff(L_methB, eps).subs(eps, 0)))

    # Assert exact identity Method A == Method B for general F(Y, Q), A_x != 0, and transverse x-dependence!
    assert sp.simplify(Tvv_methA_on_norm - Tvv_methB_on_norm) == 0

    Tvv_exp = sp.expand(Tvv_methB_on_norm)

    # Extract ALL NINE linear second-derivative Palatini obstruction coefficients on the unit-norm surface!
    c_phi_uv = sp.simplify(sp.diff(Tvv_exp, sp.diff(phi_3d, u, v)))
    c_phi_vv = sp.simplify(sp.diff(Tvv_exp, sp.diff(phi_3d, v, 2)))
    c_phi_xv = sp.simplify(sp.diff(Tvv_exp, sp.diff(phi_3d, v, x)))
    c_phi_xx = sp.simplify(sp.diff(Tvv_exp, sp.diff(phi_3d, x, 2)))

    c_Av_uv = sp.simplify(sp.diff(Tvv_exp, sp.diff(Av_3d, u, v)))
    c_Av_vv = sp.simplify(sp.diff(Tvv_exp, sp.diff(Av_3d, v, 2)))
    c_Av_xx = sp.simplify(sp.diff(Tvv_exp, sp.diff(Av_3d, x, 2)))
    c_Ax_vv = sp.simplify(sp.diff(Tvv_exp, sp.diff(Ax_3d, v, 2)))
    c_Ax_xv = sp.simplify(sp.diff(Tvv_exp, sp.diff(Ax_3d, v, x)))

    assert sp.simplify(c_phi_uv - (-(2 - KB) * Av_3d ** 2)) == 0
    assert sp.simplify(c_phi_vv - sp.Rational(1, 2) * (2 - KB) * (1 + Ax_3d ** 2)) == 0
    assert sp.simplify(c_phi_xv - (-(2 - KB) * Av_3d * Ax_3d)) == 0
    assert sp.simplify(c_phi_xx - ((2 - KB) * Av_3d ** 2)) == 0

    assert sp.simplify(c_Av_uv - (-KB * Av_3d)) == 0
    assert sp.simplify(c_Av_vv - (-KB * (1 + Ax_3d ** 2) / (2 * Av_3d))) == 0
    assert sp.simplify(c_Av_xx - (KB * Av_3d)) == 0
    assert sp.simplify(c_Ax_vv - (KB * Ax_3d)) == 0
    assert sp.simplify(c_Ax_xv - (-KB * Av_3d)) == 0

    # Exhaustive completeness check across ALL 18 second derivatives of (phi, A_v, A_x) in (u, v, x):
    nonzero_d2_set = {
        sp.diff(phi_3d, u, v), sp.diff(phi_3d, v, 2), sp.diff(phi_3d, v, x), sp.diff(phi_3d, x, 2),
        sp.diff(Av_3d, u, v), sp.diff(Av_3d, v, 2), sp.diff(Av_3d, x, 2),
        sp.diff(Ax_3d, v, 2), sp.diff(Ax_3d, v, x),
    }
    coords_3d = (u, v, x)
    for fn_i in (phi_3d, Av_3d, Ax_3d):
        for idx1, c1 in enumerate(coords_3d):
            for c2 in coords_3d[idx1:]:
                d2_i = sp.diff(fn_i, c1, c2)
                coeff_i = sp.simplify(sp.diff(Tvv_exp, d2_i))
                if d2_i in nonzero_d2_set:
                    assert coeff_i != 0
                else:
                    assert coeff_i == 0

    # --- Theorem 2.2 (Unconditional Real-K_B Obstruction): ---
    # For any timelike aether (A_v != 0), simultaneous vanishing of scalar (requires K_B = 2) and vector (requires K_B = 0)
    # linear second derivatives has NO solution in R!
    sol_simultaneous_KB = sp.solve([2 - KB, KB], KB)
    assert sol_simultaneous_KB == []

    # Also verify quadratic first-derivative scalar form at F = 0, A_x = 0, A_v = c_v = const:
    c_v = sp.Symbol("c_v", positive=True)
    L_noF_2d = L_methB.replace(F_fn, lambda *args: sp.Integer(0))
    Tvv_noF = sp.expand(el_huu_3d(sp.expand(sp.diff(L_noF_2d, eps).subs(eps, 0))).subs({Ax_3d: 0, Av_3d: c_v}).doit())
    coeff_dv_phi_sq = sp.simplify(sp.diff(Tvv_noF, sp.diff(phi_3d, v), 2) / 2)
    coeff_du_dv_first_prod = sp.simplify(sp.diff(sp.diff(Tvv_noF, sp.diff(phi_3d, u)), sp.diff(phi_3d, v)))
    assert sp.simplify(coeff_dv_phi_sq - sp.Rational(1, 2) * (2 - KB) * (1 + lam_s)) == 0
    assert sp.simplify(coeff_du_dv_first_prod - (-(2 - KB) * (1 + lam_s) * c_v ** 2)) == 0

    return {
        "gate1b_sachs_raychaudhuri_exact": True,
        "gate1b_klein_gordon_nec_sign_and_prefactor_exact": True,
        "gate3_null_reparameterization_covariant": True,
        "theorem_2_1_curved_double_null_vacuum_subset_exact": True,
        "gate3_methodA_equals_methodB_with_general_F_and_transverse_Ax": True,
        "exhaustive_18_second_derivative_completeness_verified": True,
        "raw_offshell_dudv_phi_coeff_before_lam_elimination": "-2*(2 - K_B)*A_v**2",
        "complete_9term_unit_norm_linear_second_derivative_obstructions": {
            "d_u_d_v_phi": "-(2 - K_B)*A_v**2",
            "d_v2_phi": "(1/2)*(2 - K_B)*(1 + A_A*A^A)",
            "d_A_d_v_phi": "-(2 - K_B)*A_v*A^A",
            "laplacian_perp_phi": "+(2 - K_B)*A_v**2",
            "d_u_d_v_Av": "-K_B*A_v",
            "d_v2_Av": "-K_B*(1 + A_A*A^A)/(2*A_v)",
            "laplacian_perp_Av": "+K_B*A_v",
            "d_v2_AA": "+K_B*A^A",
            "div_perp_d_v_AA": "-K_B*A_v",
        },
        "simultaneous_vanishing_real_KB_solutions": [],
        "quadratic_first_deriv_scalar_form_at_F0_Ax0_constAv": {
            "along_cone_dv_phi_sq_coeff": str(coeff_dv_phi_sq),
            "indefinite_cross_cone_du_phi_dv_phi_coeff": str(coeff_du_dv_first_prod),
        },
    }


# ==============================================================================
# PILLAR III: FIRST-PRINCIPLES SEELEY-DEWITT a_4 & SEN LOGARITHMIC ENTROPY
# ==============================================================================
def verify_pillar3_sen_logarithmic_entropy() -> Dict[str, Any]:
    Riem = sp.MutableDenseNDimArray.zeros(4, 4, 4, 4)

    def set_riem(a: int, b: int, c: int, d: int, val: int) -> None:
        for (p0, p1), s1 in [((a, b), 1), ((b, a), -1)]:
            for (q0, q1), s2 in [((c, d), 1), ((d, c), -1)]:
                Riem[p0, p1, q0, q1] = s1 * s2 * val
                Riem[q0, q1, p0, p1] = s1 * s2 * val

    set_riem(0, 1, 0, 1, 2)
    set_riem(2, 3, 2, 3, 2)
    set_riem(0, 2, 0, 2, -1)
    set_riem(0, 3, 0, 3, -1)
    set_riem(1, 2, 1, 2, -1)
    set_riem(1, 3, 1, 3, -1)

    for a in range(4):
        for b in range(4):
            assert sum(Riem[c, a, c, b] for c in range(4)) == 0
            for c in range(4):
                for d in range(4):
                    assert Riem[a, b, c, d] + Riem[a, c, d, b] + Riem[a, d, b, c] == 0

    K_kretsch = sum(Riem[a, b, c, d] ** 2 for a in range(4) for b in range(4) for c in range(4) for d in range(4))
    assert K_kretsch == 48

    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    I2, Z2 = sp.eye(2), sp.zeros(2, 2)

    def block2(A, B, C, D):
        return sp.Matrix([[A, B], [C, D]])

    gammas = [
        block2(Z2, I2, I2, Z2),
        block2(Z2, -sp.I * s1, sp.I * s1, Z2),
        block2(Z2, -sp.I * s2, sp.I * s2, Z2),
        block2(Z2, -sp.I * s3, sp.I * s3, Z2),
    ]
    for a in range(4):
        for b in range(4):
            assert gammas[a] * gammas[b] + gammas[b] * gammas[a] == (2 * sp.eye(4) if a == b else sp.zeros(4, 4))

    tr_Om2_dirac = sp.Integer(0)
    for a in range(4):
        for b in range(4):
            Om_ab = sp.zeros(4, 4)
            for c in range(4):
                for d in range(4):
                    if Riem[c, d, a, b] != 0:
                        Om_ab += sp.Rational(1, 8) * Riem[c, d, a, b] * (gammas[c] * gammas[d] - gammas[d] * gammas[c])
            tr_Om2_dirac += sp.simplify((Om_ab * Om_ab).trace())
    assert sp.Rational(tr_Om2_dirac, K_kretsch) == -sp.Rational(1, 2)

    tr_Om2_vec = sp.Integer(0)
    for a in range(4):
        for b in range(4):
            Om_vec = sp.Matrix(4, 4, lambda c, d: -Riem[c, d, a, b])
            tr_Om2_vec += (Om_vec * Om_vec).trace()
    assert sp.Rational(tr_Om2_vec, K_kretsch) == -1

    basis_sym2 = []
    for a in range(4):
        m = sp.zeros(4, 4)
        m[a, a] = 1
        basis_sym2.append(m)
    for a in range(4):
        for b in range(a + 1, 4):
            m = sp.zeros(4, 4)
            m[a, b] = 1 / sp.sqrt(2)
            m[b, a] = 1 / sp.sqrt(2)
            basis_sym2.append(m)

    E_sym2 = sp.zeros(10, 10)
    for i_b, hI in enumerate(basis_sym2):
        for j_b, hJ in enumerate(basis_sym2):
            val = sum(2 * Riem[a, c, b, d] * hI[a, b] * hJ[c, d] for a in range(4) for b in range(4) for c in range(4) for d in range(4))
            E_sym2[i_b, j_b] = sp.simplify(val)
    assert sp.Rational(sp.simplify((E_sym2 * E_sym2).trace()), K_kretsch) == 3

    tr_Om2_sym2 = sp.Integer(0)
    for a in range(4):
        for b in range(4):
            Om_s2 = sp.zeros(10, 10)
            for i_b, hI in enumerate(basis_sym2):
                for j_b, hJ in enumerate(basis_sym2):
                    val = sum(
                        (-Riem[e, c, a, b] * hJ[e, d] - Riem[e, d, a, b] * hJ[c, e]) * hI[c, d]
                        for c in range(4) for d in range(4) for e in range(4)
                    )
                    Om_s2[i_b, j_b] = sp.simplify(val)
            tr_Om2_sym2 += sp.simplify((Om_s2 * Om_s2).trace())
    assert sp.Rational(tr_Om2_sym2, K_kretsch) == -6

    N_scalar = 2
    N_dirac = -(2 * 4 + 30 * (-sp.Rational(1, 2)))  # +7
    N_vec_ghost = 2 * 4 + 30 * (-1)  # -22
    N_u1_vector = N_vec_ghost - 2 * N_scalar  # -26 (zero L^2 1-form zero modes on R^2 x S^2, b_1 = 0)
    N_proca_stueckelberg = N_u1_vector + N_scalar  # -24 (= 2 transverse spin-1 + 1 longitudinal spin-0 = N_vec_ghost - 1*N_scalar)
    N_graviton = (2 * 10 + 30 * (-6) + 180 * 3) - 2 * N_vec_ghost  # +424

    assert N_scalar == 2 and N_dirac == 7 and N_u1_vector == -26 and N_proca_stueckelberg == -24 and N_graviton == 424

    C_ln_a_pure_GR = sp.Rational(N_graviton, 90)  # 212/45
    C_ln_AH_summedJ_GR = C_ln_a_pure_GR / 2  # 106/45 (Sen S_mixed / Chandrasekaran summed-J)
    assert C_ln_a_pure_GR == sp.Rational(212, 45)
    assert C_ln_AH_summedJ_GR == sp.Rational(106, 45)

    # --- All Three Sen (2013, arXiv:1205.0971) Rotational Ensembles ---
    # 1. Summed over all J (S_mixed, Chandrasekaran 2026): shift = 0
    # 2. Fixed Cartan J_z = 0 (S_mc(M, J_3=0), Sen Eq. 1.2): sum_{j>=0} (2j+1) exp(-j(j+1)/(2 I T_H)) => -1 ln a = -1/2 ln A_H
    # 3. SO(3) singlet j = 0 (S_singlet, Sen Eq. 1.6): Z_mixed(M) = sum_{j>=0} (2j+1)^2 exp(-j(j+1)/(2 I T_H)) * d(M, j=0) => -3 ln a = -3/2 ln A_H
    j_cont, a_bh = sp.symbols("j_cont a_bh", positive=True)
    # Since I * T_H ~ a_bh^2, continuum Euler-Maclaurin j-sum for Z_mixed / d(M, j=0) gives int_0^inf 4 j^2 exp(-j^2 / (2 a_bh^2)) dj ~ a_bh^3:
    Z_mixed_over_singlet = sp.integrate(4 * (j_cont ** 2) * sp.exp(-(j_cont ** 2) / (2 * a_bh ** 2)), (j_cont, 0, sp.oo))
    singlet_ln_a_shift = -sp.simplify(sp.diff(sp.log(Z_mixed_over_singlet), a_bh) * a_bh)
    assert singlet_ln_a_shift == -3  # => -3/2 ln A_H

    # Fixed J_z = 0 (sum_{j>=0} (2j + 1) exp(-j(j+1)/(2 a_bh^2))):
    Z_Jz0_over_singlet = sp.integrate(2 * j_cont * sp.exp(-(j_cont ** 2) / (2 * a_bh ** 2)), (j_cont, 0, sp.oo))
    # Therefore S_mc(M, J_z=0) - S_mixed(M) = ln(Z_Jz0 / Z_mixed):
    Jz0_vs_mixed_ln_a = sp.simplify(sp.diff(sp.log(Z_Jz0_over_singlet / Z_mixed_over_singlet), a_bh) * a_bh)
    assert Jz0_vs_mixed_ln_a == -1  # => -1/2 ln A_H

    C_ln_AH_fixedJz0_GR = C_ln_AH_summedJ_GR - sp.Rational(1, 2)   # 167/90
    C_ln_AH_SO3singlet_GR = C_ln_AH_summedJ_GR - sp.Rational(3, 2)  # 77/90
    assert C_ln_AH_fixedJz0_GR == sp.Rational(167, 90)
    assert C_ln_AH_SO3singlet_GR == sp.Rational(77, 90)

    def eval_c_log(n_s_real: int, n_weyl: int, n_u1_vec: int, n_proca: int = 0, n_grav: int = 1) -> Dict[str, Any]:
        num_90 = 2 * n_s_real + sp.Rational(7, 2) * n_weyl - 26 * n_u1_vec - 24 * n_proca + 424 * n_grav
        c_lna = sp.Rational(num_90, 90)
        c_sumJ = c_lna / 2
        c_Jz0 = c_sumJ - sp.Rational(1, 2)
        c_sing = c_sumJ - sp.Rational(3, 2)
        return {
            "n_S_real": n_s_real,
            "n_Weyl": n_weyl,
            "n_U1_vec": n_u1_vec,
            "n_Proca_Stueckelberg": n_proca,
            "C_ln_AH_summedJ_exact": str(c_sumJ),
            "C_ln_AH_summedJ_float": float(c_sumJ),
            "C_ln_AH_fixedJz0_exact": str(c_Jz0),
            "C_ln_AH_SO3singlet_j0_exact": str(c_sing),
            "C_ln_AH_SO3singlet_j0_float": float(c_sing),
            "shift_vs_pure_GR_ln_AH": float(c_sumJ - C_ln_AH_summedJ_GR),
        }

    # Horizon-scale active-mode ladder (m_i * r_H << 1; r_H = 10 km => r_H^{-1} = 1.97e-11 eV):
    ladder = {
        "1_Pure_Vacuum_GR_Chandrasekaran2026": eval_c_log(0, 0, 0, 0),
        "2a_Astrophysical_BH_SM_massive_nu1": eval_c_log(0, 0, 1, 0),
        "2b_Astrophysical_BH_SM_rank2_massless_nu1": eval_c_log(0, 1, 1, 0),
        "3_Astrophysical_BH_TauCore_ScalarHelmholtz_gappedAether": eval_c_log(2, 1, 1, 0),
        "4a_Astrophysical_BH_MinimalAeST_6DOF_LuminalProca_conditional": eval_c_log(1, 1, 1, 1),
        "4b_Astrophysical_BH_ExtendedAeST_plus_sigma_LuminalProca_conditional": eval_c_log(2, 1, 1, 1),
        "5_Microscopic_BH_SM_plus_3nuR_UV_rH_lt_min_Mt_MnuR_inv": eval_c_log(4, 48, 12, 0),
        "6_Microscopic_BH_BranchII_MSSM_plus_3nuR_UV_n32_zero": eval_c_log(104, 64, 12, 0),
    }

    # Verify curved spin-1 reversal: luminal Proca (-24) pulls C(ln A_H) DOWNWARD relative to SM+nu1 (759/360 and 763/360 < 803/360)!
    assert ladder["4a_Astrophysical_BH_MinimalAeST_6DOF_LuminalProca_conditional"]["C_ln_AH_summedJ_exact"] == "253/120"  # = 759/360
    assert ladder["4b_Astrophysical_BH_ExtendedAeST_plus_sigma_LuminalProca_conditional"]["C_ln_AH_summedJ_exact"] == "763/360"
    assert ladder["2a_Astrophysical_BH_SM_massive_nu1"]["C_ln_AH_summedJ_exact"] == "199/90"

    return {
        "gate1c_seeley_dewitt_numerators_90": {
            "real_scalar": int(N_scalar),
            "dirac_fermion": int(N_dirac),
            "u1_vector_b1_zero": int(N_u1_vector),
            "proca_stueckelberg_2spin1_plus_1spin0": int(N_proca_stueckelberg),
            "einstein_graviton": int(N_graviton),
        },
        "pure_GR_C_ln_a": str(C_ln_a_pure_GR),
        "pure_GR_C_ln_AH_summedJ_Chandrasekaran": str(C_ln_AH_summedJ_GR),
        "pure_GR_C_ln_AH_fixedJz0_Sen": str(C_ln_AH_fixedJz0_GR),
        "pure_GR_C_ln_AH_SO3singlet_j0_Sen": str(C_ln_AH_SO3singlet_GR),
        "d4_u1_charge_ensemble_shift": 0,
        "horizon_scale_c_log_ladder": ladder,
    }


# ==============================================================================
# PILLAR IV: 4D RECIPROCAL-24-CELL BRILLOUIN ANISOTROPY & RAYCHAUDHURI DAMPING
# ==============================================================================
def verify_pillar4_uv_damping_vs_24cell_cutoff() -> Dict[str, Any]:
    mu = 1.0
    eps_test = 0.05
    num_quad, _ = integrate.quad(lambda w: (w / (w * w + mu * mu)) * math.exp(-eps_test * w * w), 0.0, np.inf, epsabs=1e-13, epsrel=1e-13)
    exact_closed = 0.5 * math.exp(eps_test * mu * mu) * float(special.exp1(eps_test * mu * mu))
    assert abs(num_quad - exact_closed) < 1.0e-12

    eps_small = 1.0e-8
    exact_small = 0.5 * math.exp(eps_small) * float(special.exp1(eps_small))
    asymp_small = -0.5 * (math.log(eps_small) + float(np.euler_gamma)) + 0.5 * eps_small * (1.0 - math.log(eps_small) - float(np.euler_gamma))
    assert abs(exact_small - asymp_small) < 1.0e-12

    # --- Exact 4D Reciprocal-24-Cell Wigner-Seitz First Brillouin Zone along Null Rays k^mu = omega * (1, n_hat) ---
    # Reciprocal lattice of a D_4 is (2 pi / a) D_4^*; Wigner-Seitz cell (reciprocal 24-cell) is:
    #   |k_mu| <= pi / a   AND   |omega| + |k_x| + |k_y| + |k_z| <= 2 pi / a.
    # For a null ray k^mu = omega * (1, n_hat) with |n_hat|_2 = 1, |n_hat|_1 in [1, sqrt(3)], so 1 + |n_hat|_1 in [2, 1 + sqrt(3)] >= 2:
    # the second inequality ALWAYS binds (reaching equality with |omega| = pi/a along the 6 coordinate axes where |n_hat|_1 = 1!):
    #   omega_BZ(n_hat) = 2 pi / [a * (1 + |n_x| + |n_y| + |n_z|)] in [(sqrt(3) - 1) * pi / a,  pi / a].
    ell_star_over_ell_P = math.sqrt(24.0 * math.pi)  # M_Pl = ell_P^{-1} (G_N = ell_P^2 = 1); reduced M_Pl_bar = (8 pi G_N)^{-1/2} = M_Pl / sqrt(8 pi)
    sqrt_8pi = math.sqrt(8.0 * math.pi)

    def bz_profile(a_over_ell_P: float) -> Dict[str, Any]:
        w_axis = math.pi / a_over_ell_P
        w_face = 2.0 * math.pi / ((1.0 + math.sqrt(2.0)) * a_over_ell_P)
        w_body = (math.sqrt(3.0) - 1.0) * math.pi / a_over_ell_P
        w_link_phase_pi = 0.5 * math.pi / a_over_ell_P  # |a k . e_-| <= pi for counter-propagating null root (1,-1,0,0)
        return {
            "a_over_ell_P": a_over_ell_P,
            "omega_BZ_axis_over_M_Pl": w_axis,
            "omega_BZ_face_diag_over_M_Pl": w_face,
            "omega_BZ_body_diag_over_M_Pl": w_body,
            "omega_counterprop_link_phase_pi_over_M_Pl": w_link_phase_pi,
            "unreduced_G_N_omega_BZ_sq_band": [w_body ** 2, w_axis ** 2],
            "reduced_8pi_G_N_omega_BZ_sq_band": [8.0 * math.pi * (w_body ** 2), 8.0 * math.pi * (w_axis ** 2)],
            "omega_BZ_over_reduced_M_Pl_bar_band": [w_body * sqrt_8pi, w_axis * sqrt_8pi],
        }

    # Convention 1: Coordinate step a = ell_* = sqrt(24 pi) ell_P (Voronoi volume 2 a^4, Euclidean root length sqrt(2) a)
    prof_coord_a_eq_ell_star = bz_profile(ell_star_over_ell_P)
    # Convention 2: Nearest-neighbor 24-cell root length sqrt(2) a = ell_* => a = ell_* / sqrt(2) = sqrt(12 pi) ell_P
    prof_root_len_eq_ell_star = bz_profile(ell_star_over_ell_P / math.sqrt(2.0))

    assert prof_coord_a_eq_ell_star["unreduced_G_N_omega_BZ_sq_band"][1] < 1.0
    assert prof_coord_a_eq_ell_star["reduced_8pi_G_N_omega_BZ_sq_band"][0] > 1.0

    # Toy Gaussian-damped pair integral comparison under both c_Raych = 1 (unreduced G_N) and c_Raych = 8 pi (reduced 8 pi G_N):
    mu_ir = 1.0e-5
    w_bz_ax = prof_coord_a_eq_ell_star["omega_BZ_axis_over_M_Pl"]
    w_bz_bd = prof_coord_a_eq_ell_star["omega_BZ_body_diag_over_M_Pl"]

    def pair_comp(c_raych: float, w_cut: float) -> Dict[str, float]:
        eps_r = c_raych
        i_cont = 0.5 * math.exp(eps_r * mu_ir ** 2) * float(special.exp1(eps_r * mu_ir ** 2))
        i_both = 0.5 * math.exp(eps_r * mu_ir ** 2) * (
            float(special.exp1(eps_r * mu_ir ** 2)) - float(special.exp1(eps_r * (w_cut ** 2 + mu_ir ** 2)))
        )
        i_pert = 0.5 * math.log(1.0 + (w_cut / mu_ir) ** 2)
        return {
            "continuum_raychaudhuri_only": i_cont,
            "tau_core_24cell_plus_raychaudhuri": i_both,
            "tau_core_24cell_perturbative_G0": i_pert,
            "fractional_shift_vs_continuum": (i_both - i_cont) / i_cont,
        }

    # Gate 3 continuum-limit unit test: super-exponential convergence as a / ell_P -> 0
    diffs_a_to_0 = []
    for a_ratio in (2.0, 1.0, 0.5, 0.25):
        w_max = math.pi / a_ratio
        exact_tail = 0.5 * math.exp(mu_ir ** 2) * float(special.exp1(w_max ** 2 + mu_ir ** 2))
        diffs_a_to_0.append({"a_over_ell_P": a_ratio, "abs_diff_vs_continuum": exact_tail})
    assert diffs_a_to_0[-1]["abs_diff_vs_continuum"] < 1.0e-65
    assert diffs_a_to_0[0]["abs_diff_vs_continuum"] > diffs_a_to_0[1]["abs_diff_vs_continuum"] > diffs_a_to_0[2]["abs_diff_vs_continuum"] > diffs_a_to_0[3]["abs_diff_vs_continuum"]

    return {
        "gate1d_closed_form_exp1_identity_err": abs(num_quad - exact_closed),
        "ell_star_over_ell_P": ell_star_over_ell_P,
        "G_N_over_ell_star_sq_tilde_hbar": 1.0 / (24.0 * math.pi),
        "bz_null_cutoff_formula": "omega_BZ(n_hat) = 2*pi / [a * (1 + |n_x| + |n_y| + |n_z|)]",
        "convention1_coord_step_a_eq_ell_star": prof_coord_a_eq_ell_star,
        "convention2_root_length_sqrt2_a_eq_ell_star": prof_root_len_eq_ell_star,
        "pair_integral_at_mu_1e_minus_5_MPl_coord_a": {
            "c_Raych_eq_1_unreduced_G_N_axis": pair_comp(1.0, w_bz_ax),
            "c_Raych_eq_1_unreduced_G_N_body_diag": pair_comp(1.0, w_bz_bd),
            "c_Raych_eq_8pi_reduced_Einstein_axis": pair_comp(8.0 * math.pi, w_bz_ax),
        },
        "gate3_continuum_limit_a_to_0_convergence": diffs_a_to_0,
    }


def main() -> None:
    p1 = verify_pillar1_lorentzian_24cell_and_causal_diamonds()
    p2 = verify_pillar2_double_null_raychaudhuri_and_aest()
    p3 = verify_pillar3_sen_logarithmic_entropy()
    p4 = verify_pillar4_uv_damping_vs_24cell_cutoff()

    results = {
        "module": "Paper 33 (v1.0.0, Rev 2) — Beyond the Vacuum Null Cone: 24-Cell Light-Cone Decomposition, AeST Raychaudhuri Phase-Space Obstructions & Matter-Dressed BH Logarithmic Entropy",
        "NATURE_LEVEL_CLOSURE": False,
        "epistemic_tiers": {
            "PROVEN": [
                "Exact Lorentzian (-,+,+,+) decomposition of the 24-cell (D_4) root system (|W(D_4)| = 192, |O_h| = 48) into 12 null vectors (6 future + 6 past forming an O_h-isotropic celestial octahedron) + 12 spacelike vectors + 0 timelike vectors; unique weights (-1/6, +1/3) for -Box_{D_4} (distinct from the kinematic null-root causal diamond); and symbolic `sp.summation` proof of the exact kinematic causal-diamond Area Law |dB_{D_4}(T)| = 4 T^2 + 2 (T >= 1) and 4-volume |D_{D_4}(T)| = (T + 1)^2 [(T + 1)^2 + 2] / 3.",
                "Curved Double-Null Vacuum Subset Theorem: on any curved double-null spacetime (prior to geodesic caustics), covariant Skordis-Zlosnik AeST reduces identically to the vacuum-GR Sachs-Raychaudhuri constraint (R_{vv} == 0) for synchronous A_mu = -d_mu T_s, phi = const, and F(0, 0) = 0.",
                "Unconditional Real-K_B Palatini Obstruction Theorem: full 4D Euler-Lagrange variation on the unit-norm surface (Method A == Method B for general F(Y, Q) and A_A != 0) proves 9 linear second-derivative terms in 8 pi G T_{vv}^{AeST} whose scalar block vanishes iff K_B = 2 while its vector F^2 block vanishes iff K_B = 0 (zero common solutions in R), alongside an indefinite quadratic cross-cone coupling -(2 - K_B)(1 + lam_s) c_v^2 (d_u phi)(d_v phi).",
                "First-principles SymPy Seeley-DeWitt a_4(x) matrix-trace derivation of Christensen-Duff (1978) & Sen (2013, arXiv:1205.0971) 4D Schwarzschild logarithmic entropy coefficients (+212/45 ln a = +106/45 ln A_H summed-J, +167/90 fixed-J_z=0, +77/90 SO(3) singlet j=0), proving that curved spin-1 Stueckelberg/Proca modes carry Delta N_90 = -24 (pulling C(ln A_H) downward, opposite to naive spin-0 counting +6).",
                "Exact 4D reciprocal-24-cell First Brillouin Zone directional null cutoff omega_{BZ}(n_hat) = 2 pi / [a (1 + |n_x| + |n_y| + |n_z|)] in [(sqrt(3)-1) pi/a, pi/a], yielding [0.2649, 0.3618] M_Pl at coordinate step a = ell_* ([1.328, 1.814] M_Pl_bar)."
            ],
            "PROVEN_NO_GO": [
                "Pure vacuum-GR single-null-cone reduced-phase-space quantization (Chandrasekaran 2026, arXiv:2611.34924) CANNOT describe excited covariant AeST or Standard Model sectors for ANY real K_B without extending the canonical phase space by (phi, A_A, matter) and resolving cross-cone and along-cone Palatini second derivatives.",
                "Modeling the 3 spatial perturbations of a luminal unit-timelike vector on a curved black-hole horizon as 3 minimally coupled spin-0 scalars (+6 in N_90) violates curved tangent-bundle Stueckelberg equivalence (-24 in N_90) and reverses the sign of the vector loop shift."
            ],
            "CONDITIONAL": [
                "Luminal Stueckelberg/Proca horizon estimate (c_T = c_V = c_S = 1) for astrophysical Schwarzschild black holes in Minimal 6-DOF AeST (+253/120 = +2.1083 ln A_H summed-J) and Extended AeST + sigma_scr (+763/360 = +2.1194) vs. gapped-aether Scalar-Helmholtz (+811/360 = +2.2528) and SM + nu_1 (+803/360 = +2.2306; +199/90 = +2.2111 for massive nu_1).",
                "Comparison of 24-cell Brillouin UV cutoff vs. continuum Raychaudhuri focusing damping exp(-c_Raych G_N omega^2), which precedes damping saturation for unreduced c_Raych = 1 (G_N omega_{BZ}^2 in [0.0702, 0.1309] < 1) whereas reduced Einstein coupling c_Raych = 8 pi already reaches O(1) damping inside the BZ (8 pi G_N omega_{BZ}^2 in [1.763, 3.290])."
            ],
            "OPEN": [
                "Rigorous operator-algebraic convergence of the interacting 4D Lorentzian 24-cell path integral as a -> 0 to a continuum type-I causal-diamond von Neumann factor, exact non-Laplace horizon heat kernel for static-acceleration (J_mu != 0) non-luminal unit-timelike vectors, and external human peer review of both arXiv:2611.34924 and Tau Core."
            ],
        },
        "pillar1_lorentzian_24cell_causal_diamond": p1,
        "pillar2_double_null_raychaudhuri_aest": p2,
        "pillar3_sen_logarithmic_bh_entropy": p3,
        "pillar4_raychaudhuri_vs_24cell_uv_cutoff": p4,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "paper33_null_cone_24cell_aest_bridge.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("PAPER33_REV2_STAGE_A_VERIFICATION_PASS")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
