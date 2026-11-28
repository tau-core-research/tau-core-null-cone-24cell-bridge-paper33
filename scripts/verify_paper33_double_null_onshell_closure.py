#!/usr/bin/env python3
"""Paper 33 (v1.3) — Stage A Verification Suite for Open Problem #1 (Remark 9):
On-Shell Characteristic Structure and Intersecting Double-Null Closure of AeST.

Resolves whether the two transverse second-derivative terms
    -(2 - K_B) A_v^2 d_u d_v phi - K_B A_v d_u d_v A_v
in 8 pi G_N T_{vv}^{AeST} (Proposition 4) can be eliminated on shell in terms of
free data on two intersecting null hypersurfaces N_+ = {u = 0} and N_- = {v = 0}
meeting at a corner 2-sphere S = {u = 0, v = 0}.

Conventions (matching Tau_Core_Paper_33_Beyond_Vacuum_Null_Cone_EN.tex):
  - Metric signature: (-, +, +, +), units hbar = c = 1, ell_P^2 = G_N.
  - Double-null chart near u = const:
        ds^2 = eps_g h_{uu} du^2 - 2 e^{lambda_g} du dv + gamma_{AB} dx^A dx^B,
    with flat background lambda_g = 0, gamma_{AB} = delta_{AB}, and Minkowski
    relation u = (t - z)/sqrt(2), v = (t + z)/sqrt(2) so ds^2 = -dt^2 + dx^2 + dy^2 + dz^2.
  - Skordis-Zlosnik (2021) AeST action:
        S = int [d^4x sqrt(-g) / (16 pi G_tilde)] [
            R - (K_B / 2) F_{mu nu} F^{mu nu} + 2 (2 - K_B) J^mu nabla_mu phi
            - (2 - K_B)(1 + lambda_s) Y - Fhat(Y, Q) - lambda (A^mu A_mu + 1)
        ],
    with 0 < K_B < 2, F_{mu nu} = d_mu A_nu - d_nu A_mu, J_mu = A^a nabla_a A_mu,
    Q = A^mu nabla_mu phi, Y = (g^{mu nu} + A^mu A^nu) nabla_mu phi nabla_nu phi.
  - Ghost-free quadratic expansion around a homogeneous clock background (Y = 0, Q = Q_0)
    with Fhat(0, Q_0) = Fhat_Q(0, Q_0) = 0 uses reduced parameter K_2 > 0 via
        Fhat_{QQ}(0, Q_0) = -4 (2 - K_B) K_2 < 0
    (related to Bataki-Skordis-Zlosnik 2024, PRD 110, 044015 [-2 K_2^{BSZ} (Q - Q_0)^2] by K_2^{BSZ} = (2 - K_B) K_2).

Mandatory 4-Gate Protocol (AGENTS.md):
  - Gate 1: External literature benchmarks (Sachs 1961 / Rendall 1990 Klein-Gordon &
            Maxwell double-null closure; Skordis-Zlosnik 2021/2022 exact 3+1D dispersion
            polynomial, sound speed c_s^2, and cosmological vector mass mu_SZ^2).
  - Gate 2: First-principles SymPy derivation of Theorems 1-4 (Method A == Method B for
            all four 4D matter EOMs; principal symbol factorization; infinite transverse
            d_u^k jet obstruction for c_s^2 != 1; explicit C^infinity null-cone-invisible
            counterexample at Q_0 != 0; exact O(eps^2) radiative fluxes including U^(2)
            and conditional luminal-point closure at Q_0 = 0, c_s = 1).
  - Gate 3: Lorentz boost covariance, u <-> v exchange symmetry, limiting cases
            (c_s -> 1, K_B -> 2, Q_0 -> 0), and numerical PDE Cauchy evolution check.

Writes: data/paper33_double_null_onshell_closure.json
Usage:  python3 -W error -B scripts/verify_paper33_double_null_onshell_closure.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


# ==============================================================================
# GATE 1: EXTERNAL LITERATURE BENCHMARKS (Sachs/Rendall & Skordis-Zlosnik 2021/22)
# ==============================================================================
def run_gate1_benchmarks() -> Dict[str, Any]:
    u, v, x, y, eps_g = sp.symbols("u v x y eps_g", real=True)
    coords = [u, v, x, y]
    huu = sp.Function("h_uu")(u, v, x, y)
    g = sp.Matrix([[eps_g * huu, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    def tay_g(expr: sp.Expr) -> sp.Expr:
        return sp.expand(expr.subs(eps_g, 0) + eps_g * sp.diff(expr, eps_g).subs(eps_g, 0))

    ginv = sp.Matrix(4, 4, lambda i, j: tay_g(g.inv()[i, j]))

    def el_huu(expr: sp.Expr) -> sp.Expr:
        res = sp.diff(expr, huu)
        for c in coords:
            res -= sp.diff(sp.diff(expr, sp.diff(huu, c)), c)
        for idx, c1 in enumerate(coords):
            res += sp.diff(sp.diff(expr, sp.diff(huu, c1, 2)), c1, 2)
            for c2 in coords[idx + 1:]:
                res += sp.diff(sp.diff(expr, sp.diff(huu, c1, c2)), c1, c2)
        return sp.simplify(res)

    # --- Gate 1A: Canonical Klein-Gordon & Source-Free Maxwell Double-Null Closure ---
    # 1. Klein-Gordon: S = int d^4x sqrt(-g) [ R/(16 pi G_N) - (1/2) g^{ab} d_a psi d_b psi ]
    # Inside 1/(16 pi G_N) normalization: L_KG = -8 pi G_N g^{ab} d_a psi d_b psi.
    G_N = sp.Symbol("G_N", positive=True)
    psi = sp.Function("psi")(u, v, x, y)
    L_kg = -8 * sp.pi * G_N * tay_g(
        sum(ginv[m, n] * sp.diff(psi, coords[m]) * sp.diff(psi, coords[n]) for m in range(4) for n in range(4))
    )
    Tvv_kg = el_huu(sp.expand(sp.diff(L_kg, eps_g).subs(eps_g, 0)))
    assert sp.simplify(Tvv_kg - 8 * sp.pi * G_N * sp.diff(psi, v) ** 2) == 0

    L0_kg = L_kg.subs(eps_g, 0)
    E_kg = sp.simplify(sp.diff(L0_kg, psi) - sum(sp.diff(sp.diff(L0_kg, sp.diff(psi, c)), c) for c in coords))
    # Characteristic property: zero d_u^2 psi term in E_kg, closed transport d_v(d_u psi) = (1/2) Delta_perp psi
    assert sp.diff(E_kg, sp.diff(psi, u, 2)) == 0
    du_dv_psi_sol = sp.solve(E_kg, sp.diff(psi, u, v))[0]
    assert sp.simplify(du_dv_psi_sol - sp.Rational(1, 2) * (sp.diff(psi, x, 2) + sp.diff(psi, y, 2))) == 0

    # 2. Source-Free Maxwell: L_EM = -(4 pi G_N) F_{ab} F^{ab} inside 1/(16 pi G_N) [standard -(1/4) F^2]
    Am_u = sp.Function("Am_u")(u, v, x, y)
    Am_v = sp.Function("Am_v")(u, v, x, y)
    Am_x = sp.Function("Am_x")(u, v, x, y)
    Am_y = sp.Function("Am_y")(u, v, x, y)
    Am = [Am_u, Am_v, Am_x, Am_y]
    Fm_em = sp.Matrix(4, 4, lambda m, n: sp.diff(Am[n], coords[m]) - sp.diff(Am[m], coords[n]))
    L_em = -4 * sp.pi * G_N * tay_g(
        sum(ginv[m, r] * ginv[n, s] * Fm_em[m, n] * Fm_em[r, s]
            for m in range(4) for n in range(4) for r in range(4) for s in range(4))
    )
    Tvv_em = el_huu(sp.expand(sp.diff(L_em, eps_g).subs(eps_g, 0)))
    expected_Tvv_em = 8 * sp.pi * G_N * ((sp.diff(Am_x, v) - sp.diff(Am_v, x)) ** 2 + (sp.diff(Am_y, v) - sp.diff(Am_v, y)) ** 2)
    assert sp.simplify(Tvv_em - expected_Tvv_em) == 0

    # --- Gate 1B: Skordis & Zlosnik (2021, PRL 127, 161302; 2022, PRD 106, 104041) Linearized Spectrum ---
    t, z = sp.symbols("t z", real=True)
    coords_mink = [t, x, y, z]
    g_m = sp.diag(-1, 1, 1, 1)
    KB, lam_s, K2, FY, Q0, eps = sp.symbols("K_B lambda_s K_2 F_Y Q_0 eps", real=True)
    FQQ = -4 * (2 - KB) * K2

    vp = sp.Function("vp")(t, x, y, z)
    ax = sp.Function("ax")(t, x, y, z)
    ay = sp.Function("ay")(t, x, y, z)
    az = sp.Function("az")(t, x, y, z)
    # Unit-norm aether A^mu A_mu = -1 to O(eps^2) around A_mu = (-1, 0, 0, 0):
    A_cov = sp.Matrix([-1 - sp.Rational(1, 2) * eps ** 2 * (ax ** 2 + ay ** 2 + az ** 2), eps * ax, eps * ay, eps * az])
    A_up = g_m * A_cov
    assert sp.simplify(sp.series(sum(A_up[m] * A_cov[m] for m in range(4)) + 1, eps, 0, 3).removeO()) == 0

    phi_m = Q0 * t + eps * vp
    Fm = sp.Matrix(4, 4, lambda m, n: sp.diff(A_cov[n], coords_mink[m]) - sp.diff(A_cov[m], coords_mink[n]))
    F2_m = sum(g_m[m, r] * g_m[n, s] * Fm[m, n] * Fm[r, s]
               for m in range(4) for n in range(4) for r in range(4) for s in range(4))
    Jc_m = sp.Matrix(4, 1, lambda m, _: sum(A_up[a] * sp.diff(A_cov[m], coords_mink[a]) for a in range(4)))
    dph_m = sp.Matrix(4, 1, lambda m, _: sp.diff(phi_m, coords_mink[m]))
    Jdph_m = sum(g_m[m, n] * Jc_m[m] * dph_m[n] for m in range(4) for n in range(4))
    Q_m = sum(A_up[m] * dph_m[m] for m in range(4))
    Y_m = sum(g_m[m, n] * dph_m[m] * dph_m[n] for m in range(4) for n in range(4)) + Q_m ** 2
    L_m = -sp.Rational(1, 2) * KB * F2_m + 2 * (2 - KB) * Jdph_m - (2 - KB) * (1 + lam_s) * Y_m - (FY * Y_m + sp.Rational(1, 2) * FQQ * (Q_m - Q0) ** 2)
    L2_m = sp.expand(sp.diff(L_m, eps, 2).subs(eps, 0) / 2)

    om, kx, ky, kz = sp.symbols("omega k_x k_y k_z", real=True)
    C_vp, C_ax, C_ay, C_az = sp.symbols("C_vp C_ax C_ay C_az")
    amps = [C_vp, C_ax, C_ay, C_az]
    phase = sp.exp(sp.I * (-om * t + kx * x + ky * y + kz * z))
    sub_pw = {vp: C_vp * phase, ax: C_ax * phase, ay: C_ay * phase, az: C_az * phase}

    eqs_m = []
    for f_i in (vp, ax, ay, az):
        el_i = sp.diff(L2_m, f_i) - sum(sp.diff(sp.diff(L2_m, sp.diff(f_i, c)), c) for c in coords_mink)
        eqs_m.append(sp.simplify(el_i.subs(sub_pw).doit() / phase))

    M_sz = sp.Matrix(4, 4, lambda i, j: sp.diff(eqs_m[i], amps[j]))
    det_sz = sp.factor(M_sz.det(method="berkowitz"))

    ksq = kx ** 2 + ky ** 2 + kz ** 2
    CY = (2 - KB) * (1 + lam_s) + FY
    mu_SZ_sq = CY * Q0 ** 2 / KB
    cs_sq_sz = (2 + KB * lam_s + KB * FY / (2 - KB)) / (2 * KB * K2)

    # Expected Skordis-Zlosnik (2021, PRL 127, 161302; 2022, PRD 106, 104041) factored dispersion polynomial:
    # +32 (2 - K_B) K_B^3 K_2 * omega^2 * (omega^2 - k^2 - mu_SZ^2)^2 * (omega^2 - c_s^2 k^2 - mu_SZ^2)
    expected_det = sp.expand(
        32 * (2 - KB) * (KB ** 3) * K2
        * (om ** 2)
        * (om ** 2 - ksq - mu_SZ_sq) ** 2
        * (om ** 2 - cs_sq_sz * ksq - mu_SZ_sq)
    )
    assert sp.simplify(sp.expand(det_sz) - expected_det) == 0
    assert sp.simplify(cs_sq_sz.subs({FY: 0}) - (2 + KB * lam_s) / (2 * KB * K2)) == 0
    assert sp.simplify(cs_sq_sz.subs({FY: 0, lam_s: 0}) - 1 / (KB * K2)) == 0
    # Cross-check Bataki-Skordis-Zlosnik (2024) unscaled K_2^{BSZ} = (2 - K_B) K_2 convention:
    K2_BSZ = sp.Symbol("K_2_BSZ", positive=True)
    assert sp.simplify(cs_sq_sz.subs({FY: 0, K2: K2_BSZ / (2 - KB)}) - (2 - KB) * (2 + KB * lam_s) / (2 * KB * K2_BSZ)) == 0

    return {
        "gate1a_klein_gordon_Tvv_single_cone_and_corner_transport": True,
        "gate1a_maxwell_Tvv_single_cone_positive_definite": True,
        "gate1b_skordis_zlosnik_2022_dispersion_exact": True,
        "gate1b_sound_speed_squared_general": "[(2 - K_B)*(2 + K_B*lambda_s) + K_B*F_Y] / [2*K_B*(2 - K_B)*K_2]",
        "gate1b_sound_speed_squared_minimal_FY0": "(2 + K_B*lambda_s)/(2*K_B*K_2) == (2 - K_B)*(2 + K_B*lambda_s)/(2*K_B*K_2_BSZ)",
        "gate1b_common_mass_gap_squared_mu_SZ2": "Q_0**2 * [(2 - K_B)*(1 + lambda_s) + F_Y] / K_B",
    }


# ==============================================================================
# GATE 2 — THEOREMS 1 & 2: 4D METHOD A == METHOD B, PRINCIPAL SYMBOL & JET NO-GO
# ==============================================================================
def run_theorems_1_and_2_nonlinear_symbol_and_jets() -> Dict[str, Any]:
    u, v, x, y = sp.symbols("u v x y", real=True)
    coords = [u, v, x, y]
    KB, lam_s = sp.symbols("K_B lambda_s", real=True)
    FY, FQ, FYY, FYQ, FQQ, Y0, Q0 = sp.symbols("F_Y F_Q F_YY F_YQ F_QQ Y0 Q0", real=True)

    phi = sp.Function("phi")(u, v, x, y)
    Av = sp.Function("A_v")(u, v, x, y)
    Ax = sp.Function("A_x")(u, v, x, y)
    Ay = sp.Function("A_y")(u, v, x, y)
    Au_ind = sp.Function("A_u")(u, v, x, y)
    lam = sp.Function("lam")(u, v, x, y)

    g = sp.Matrix([[0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    ginv = g.inv()

    def build_L_4d(Ac: sp.Matrix, include_lam: bool) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
        Aup = ginv * Ac
        F = sp.Matrix(4, 4, lambda m, n: sp.diff(Ac[n], coords[m]) - sp.diff(Ac[m], coords[n]))
        F2 = sum(ginv[m, r] * ginv[n, s] * F[m, n] * F[r, s]
                 for m in range(4) for n in range(4) for r in range(4) for s in range(4))
        Jcov = sp.Matrix(4, 1, lambda m, _: sum(Aup[a] * sp.diff(Ac[m], coords[a]) for a in range(4)))
        dphi = sp.Matrix(4, 1, lambda m, _: sp.diff(phi, coords[m]))
        Jdphi = sum(ginv[m, n] * Jcov[m] * dphi[n] for m in range(4) for n in range(4))
        Q_loc = sum(Aup[m] * dphi[m] for m in range(4))
        Y_loc = sum(ginv[m, n] * dphi[m] * dphi[n] for m in range(4) for n in range(4)) + Q_loc ** 2
        F_poly = (
            FY * (Y_loc - Y0)
            + FQ * (Q_loc - Q0)
            + sp.Rational(1, 2) * FYY * (Y_loc - Y0) ** 2
            + FYQ * (Y_loc - Y0) * (Q_loc - Q0)
            + sp.Rational(1, 2) * FQQ * (Q_loc - Q0) ** 2
        )
        L = -sp.Rational(1, 2) * KB * F2 + 2 * (2 - KB) * Jdphi - (2 - KB) * (1 + lam_s) * Y_loc - F_poly
        if include_lam:
            L -= lam * (sum(Aup[m] * Ac[m] for m in range(4)) + 1)
        return L, Q_loc, Y_loc

    def el_4d(L_expr: sp.Expr, f: sp.Expr) -> sp.Expr:
        return sp.diff(L_expr, f) - sum(sp.diff(sp.diff(L_expr, sp.diff(f, c)), c) for c in coords)

    Au_sol = (1 + Ax ** 2 + Ay ** 2) / (2 * Av)
    LA, _, _ = build_L_4d(sp.Matrix([Au_ind, Av, Ax, Ay]), include_lam=True)
    LB, Q4, Y4 = build_L_4d(sp.Matrix([Au_sol, Av, Ax, Ay]), include_lam=False)

    EA_Au = el_4d(LA, Au_ind)
    lam_sol = sp.solve(EA_Au, lam)[0]

    fields = [phi, Av, Ax, Ay]
    eqs_B = []
    for f_sym in fields:
        eA = el_4d(LA, f_sym).subs(lam, lam_sol).subs(Au_ind, Au_sol).doit()
        eB = el_4d(LB, f_sym)
        assert sp.simplify(eA - eB) == 0
        eqs_B.append(eB)

    # Extract 4x4 principal symbol P(xi) on general boosted homogeneous clock background
    # A_v = c_v != 0, A_u = 1/(2 c_v), A_x = A_y = 0, d_u phi = -Q_bg/(2 c_v), d_v phi = -Q_bg * c_v (so Q = Q_bg, Y = 0)
    c_v, Q_bg = sp.symbols("c_v Q_bg", real=True)
    xi_u, xi_v, xi_x, xi_y = sp.symbols("xi_u xi_v xi_x xi_y", real=True)
    xis = [xi_u, xi_v, xi_x, xi_y]
    sub_hom = {
        Av: c_v, Ax: 0, Ay: 0,
        sp.diff(phi, u): -Q_bg / (2 * c_v),
        sp.diff(phi, v): -Q_bg * c_v,
        sp.diff(phi, x): 0,
        sp.diff(phi, y): 0,
    }
    P_xi = sp.zeros(4, 4)
    for i in range(4):
        for j in range(4):
            val = sp.Integer(0)
            for m in range(4):
                c_mm = sp.diff(eqs_B[i], sp.diff(fields[j], coords[m], 2)).subs({Y0: Y4, Q0: Q4}).subs(sub_hom)
                val += c_mm * xis[m] ** 2
                for n in range(m + 1, 4):
                    c_mn = sp.diff(eqs_B[i], sp.diff(fields[j], coords[m], coords[n])).subs({Y0: Y4, Q0: Q4}).subs(sub_hom)
                    val += c_mn * xis[m] * xis[n]
            P_xi[i, j] = sp.simplify(val)

    det_P_xi = sp.factor(P_xi.det(method="berkowitz"))

    # Verify covariant 3-cone factorization:
    #   A^mu xi_mu = -c_v xi_u - xi_v/(2 c_v) = -(2 c_v^2 xi_u + xi_v)/(2 c_v)
    #   g^{mu nu} xi_mu xi_nu = -2 xi_u xi_v + xi_x^2 + xi_y^2
    #   Acoustic cone: K_B F_QQ (A^mu xi_mu)^2 + 2 [K_B F_Y + (2 - K_B)(2 + K_B lam_s)] (g^{mu nu} + A^mu A^nu) xi_mu xi_nu
    A_dot_xi = -c_v * xi_u - xi_v / (2 * c_v)
    g_xi2 = -2 * xi_u * xi_v + xi_x ** 2 + xi_y ** 2
    q_xi2 = g_xi2 + A_dot_xi ** 2
    acoustic_poly = KB * FQQ * A_dot_xi ** 2 + 2 * (KB * FY + (2 - KB) * (2 + KB * lam_s)) * q_xi2
    expected_det_P = -8 * (KB ** 2 / c_v ** 2) * (A_dot_xi ** 2) * (g_xi2 ** 2) * acoustic_poly
    assert sp.simplify(sp.expand(det_P_xi) - sp.expand(expected_det_P)) == 0

    # --- Theorem 2: Nonlinear M_{uu} on N_+ = {u = const} & Infinite Transverse Jet Tower ---
    phi_u, phi_v = sp.symbols("phi_u phi_v", real=True)
    sub_aligned = {Ax: 0, Ay: 0, sp.diff(phi, x): 0, sp.diff(phi, y): 0, sp.diff(phi, u): phi_u, sp.diff(phi, v): phi_v}
    M_uu_al = sp.Matrix(4, 4, lambda i, j: sp.simplify(sp.diff(eqs_B[i], sp.diff(fields[j], u, 2)).subs({Y0: Y4, Q0: Q4}).subs(sub_aligned)))
    M_uv_al = sp.Matrix(4, 4, lambda i, j: sp.simplify(sp.diff(eqs_B[i], sp.diff(fields[j], u, v)).subs({Y0: Y4, Q0: Q4}).subs(sub_aligned)))

    # Transverse spin-1 components (Ax, Ay) are characteristic on N_+ (M_{uu}[2:,2:] == 0, M_{uv}[2:,2:] == -4 K_B I_2)
    assert M_uu_al[2:, 2:] == sp.zeros(2, 2)
    assert M_uv_al[2:, 2:] == -4 * KB * sp.eye(2)

    # Coupled (phi, A_v) 2x2 block has non-zero M_{uu}^{(2x2)}:
    det_Muu_2x2_gen = sp.factor(M_uu_al[:2, :2].det())
    K2_sym, cs_sym = sp.symbols("K_2 c_s", positive=True)
    sub_sz_params = {
        Av: c_v,
        phi_u: -Q_bg / (2 * c_v),
        phi_v: -Q_bg * c_v,
        FQQ: -4 * (2 - KB) * K2_sym,
        FY: (2 - KB) * (2 * KB * K2_sym * cs_sym ** 2 - 2 - KB * lam_s) / KB,
    }
    det_Muu_hom = sp.factor(sp.simplify(det_Muu_2x2_gen.subs(sub_sz_params)))
    assert sp.simplify(det_Muu_hom - 8 * KB * (2 - KB) * K2_sym * c_v ** 2 * (1 - cs_sym ** 2)) == 0

    # Direct algebraic elimination of (d_u d_v phi, d_u d_v A_v) in (8 pi G_N T_{vv})_{d^2}:
    c_trans = sp.Matrix([-(2 - KB) * Av ** 2, -KB * Av]).subs(Av, c_v)
    M_uv_hom = M_uv_al[:2, :2].subs(sub_sz_params)
    M_uu_hom = M_uu_al[:2, :2].subs(sub_sz_params)

    # Verify M_{uv}^{(2x2)} is strictly invertible everywhere on the ghost-free, gradient-stable domain
    # (0 < K_B < 2, K_2 > 0, C_Y = (2 - K_B)(1 + lambda_s) + F_Y > 0):
    CY_pos, s_pos = sp.symbols("C_Y s_pos", positive=True)
    denom_Muv = 2 * K2_sym * KB * (1 + cs_sym ** 2) + KB - 2
    denom_Muv_in_CY = sp.simplify(denom_Muv.subs(cs_sym ** 2, (2 + KB * lam_s + KB * (CY_pos - (2 - KB) * (1 + lam_s)) / (2 - KB)) / (2 * KB * K2_sym)))
    assert sp.simplify(denom_Muv_in_CY - (KB * CY_pos / (2 - KB) + 2 * KB * K2_sym)) == 0
    # Bijection K_B = 2 s_pos / (1 + s_pos) in (0, 2) certifies strict positivity across all 0 < K_B < 2:
    assert sp.simplify(denom_Muv_in_CY.subs(KB, 2 * s_pos / (1 + s_pos))).is_positive is True

    # Transport matrix T_jet = -M_{uv}^{-1} M_{uu} governing d_v(d_u^k U) = T_jet * d_u^{k+1} U + ...
    T_jet = sp.simplify(-M_uv_hom.inv() * M_uu_hom)
    det_T_jet = sp.factor(T_jet.det())
    # Determinant of T_jet vanishes IF AND ONLY IF c_s^2 == 1 (for 0 < K_B < 2, K_2 > 0, c_v != 0):
    assert sp.simplify(det_T_jet.subs(cs_sym, 1)) == 0
    assert sp.simplify(det_T_jet.subs(cs_sym, sp.Rational(1, 2))) != 0

    coeff_du2_in_Tvv = sp.simplify((c_trans.T * T_jet))
    C_phi_uu = sp.factor(coeff_du2_in_Tvv[0, 0])
    C_Av_uu = sp.factor(coeff_du2_in_Tvv[0, 1])

    # Kalman observability matrix K_obs = [c_trans^T T_jet; c_trans^T T_jet^2]:
    # Nonsingularity for c_s^2 != 1 proves NO differential operator along N_+ can cancel the d_u^k jet tower!
    row1_obs = coeff_du2_in_Tvv
    row2_obs = sp.simplify(c_trans.T * (T_jet ** 2))
    K_obs = sp.Matrix([[row1_obs[0, 0], row1_obs[0, 1]], [row2_obs[0, 0], row2_obs[0, 1]]])
    det_K_obs = sp.factor(K_obs.det())
    expected_det_K_obs = 4 * (K2_sym ** 2) * (KB ** 3) * (c_v ** 9) * (2 - KB) * ((1 - cs_sym ** 2) ** 2) / (denom_Muv ** 2)
    assert sp.simplify(det_K_obs - expected_det_K_obs) == 0

    # Acoustic normal norm on N_+: g_ac^{mu nu} (du)_mu (du)_nu = (g^{mu nu} + (1 - 1/c_s^2) A^mu A^nu) (du)_mu (du)_nu
    # = (1 - 1/c_s^2) (A^u)^2 = -(1 - c_s^2) c_v^2 / c_s^2 < 0 for 0 < c_s < 1 (spacelike wrt acoustic cone!)
    g_ac_du_du = sp.simplify((1 - 1 / cs_sym ** 2) * (-c_v) ** 2)
    assert sp.simplify(g_ac_du_du + (1 - cs_sym ** 2) * c_v ** 2 / cs_sym ** 2) == 0

    # Gate 3A: Lorentz boost invariance check u -> e^{-eta} u, v -> e^{+eta} v => xi_u -> e^{+eta} xi_u,
    # xi_v -> e^{-eta} xi_v, A_v -> e^{-eta} A_v:
    eta_b = sp.Symbol("eta_b", real=True)
    boost_sub = {xi_u: sp.exp(eta_b) * xi_u, xi_v: sp.exp(-eta_b) * xi_v, c_v: sp.exp(-eta_b) * c_v}
    det_ratio_boost = sp.simplify(det_P_xi.subs(boost_sub) / (sp.exp(2 * eta_b) * det_P_xi))
    assert det_ratio_boost == 1

    return {
        "methodA_equals_methodB_all_4_matter_EOMs_4D": True,
        "principal_symbol_3cone_factorization_verified": True,
        "Muv_2x2_invertible_across_entire_ghost_free_domain": True,
        "det_Muu_2x2_homogeneous_closed_form": "8*K_B*(2 - K_B)*K_2*c_v**2*(1 - c_s**2)",
        "det_jet_transport_matrix_T_jet": "2*K_2*K_B*c_v**4*(1 - c_s**2)/(2*K_2*K_B*(1 + c_s**2) + K_B - 2)",
        "kalman_jet_observability_det": "4*K_2**2*K_B**3*c_v**9*(2 - K_B)*(1 - c_s**2)**2/(2*K_2*K_B*(1 + c_s**2) + K_B - 2)**2",
        "onshell_du2_phi_coeff_in_8piG_Tvv": "4*K_2*K_B*c_v**4*(2 - K_B)/(2*K_2*K_B*(1 + c_s**2) + K_B - 2)",
        "onshell_du2_Av_coeff_in_8piG_Tvv": "2*K_2*K_B**2*c_v**3*(1 + c_s**2)/(2*K_2*K_B*(1 + c_s**2) + K_B - 2)",
        "acoustic_normal_norm_g_ac_du_du": str(g_ac_du_du),
        "gate3_lorentz_boost_covariance_detP": True,
    }


# ==============================================================================
# GATE 2 & 3 — THEOREM 3: EXPLICIT C^INFINITY NULL-CONE-INVISIBLE COUNTEREXAMPLE
# ==============================================================================
def run_theorem_3_counterexample_and_pde_evolution() -> Dict[str, Any]:
    u, v, eps, eps_g = sp.symbols("u v eps eps_g", real=True)
    KB, Q0, cs = sp.symbols("K_B Q_0 c_s", real=True, positive=True)
    K2_cs = 1 / (KB * cs ** 2)
    FQQ = -4 * (2 - KB) * K2_cs

    t_uv = (u + v) / sp.sqrt(2)
    z_uv = (v - u) / sp.sqrt(2)

    def dt(f: sp.Expr) -> sp.Expr:
        return (sp.diff(f, u) + sp.diff(f, v)) / sp.sqrt(2)

    def dz(f: sp.Expr) -> sp.Expr:
        return (sp.diff(f, v) - sp.diff(f, u)) / sp.sqrt(2)

    huu = sp.Function("h_uu")(u, v)
    phi = sp.Function("phi")(u, v)
    Av = sp.Function("A_v")(u, v)
    g = sp.Matrix([[eps_g * huu, -1], [-1, 0]])

    def tay_g(e: sp.Expr) -> sp.Expr:
        return sp.expand(e.subs(eps_g, 0) + eps_g * sp.diff(e, eps_g).subs(eps_g, 0))

    ginv = sp.Matrix(2, 2, lambda i, j: tay_g(g.inv()[i, j]))
    Gam = [[[tay_g(sp.Rational(1, 2) * sum(
        ginv[l, s] * (sp.diff(g[s, m], [u, v][n]) + sp.diff(g[s, n], [u, v][m]) - sp.diff(g[m, n], [u, v][s]))
        for s in range(2))) for n in range(2)] for m in range(2)] for l in range(2)]
    Au = (1 - eps_g * huu * Av ** 2) / (2 * Av)
    Ac = [Au, Av]
    Acon = [tay_g(sum(ginv[m, n] * Ac[n] for n in range(2))) for m in range(2)]
    Jc = [tay_g(sum(Acon[n] * (sp.diff(Ac[m], [u, v][n]) - sum(Gam[l][n][m] * Ac[l] for l in range(2))) for n in range(2))) for m in range(2)]
    Jcon = [tay_g(sum(ginv[m, n] * Jc[n] for n in range(2))) for m in range(2)]
    Fm = sp.Matrix(2, 2, lambda m, n: tay_g(sp.diff(Ac[n], [u, v][m]) - sp.diff(Ac[m], [u, v][n])))
    F2 = tay_g(sum(ginv[m, r] * ginv[n, s] * Fm[m, n] * Fm[r, s] for m in range(2) for n in range(2) for r in range(2) for s in range(2)))
    dph = [sp.diff(phi, c) for c in (u, v)]
    Q_loc = tay_g(sum(Acon[m] * dph[m] for m in range(2)))
    Y_loc = tay_g(sum(ginv[m, n] * dph[m] * dph[n] for m in range(2) for n in range(2)) + Q_loc ** 2)
    Jdph = tay_g(sum(Jcon[m] * dph[m] for m in range(2)))
    L = -sp.Rational(1, 2) * KB * F2 + 2 * (2 - KB) * Jdph - (2 - KB) * Y_loc - sp.Rational(1, 2) * FQQ * (Q_loc - Q0) ** 2

    def el_huu(e: sp.Expr) -> sp.Expr:
        res = sp.diff(e, huu) - sp.diff(sp.diff(e, sp.diff(huu, u)), u) - sp.diff(sp.diff(e, sp.diff(huu, v)), v)
        res += sp.diff(sp.diff(e, sp.diff(huu, u, 2)), u, 2) + sp.diff(sp.diff(e, sp.diff(huu, u, v)), u, v) + sp.diff(sp.diff(e, sp.diff(huu, v, 2)), v, 2)
        return sp.simplify(res)

    Tvv = el_huu(sp.expand(sp.diff(L, eps_g).subs(eps_g, 0)))
    L0 = sp.expand(L.subs(eps_g, 0))
    Ep = sp.simplify(sp.diff(L0, phi) - sp.diff(sp.diff(L0, sp.diff(phi, u)), u) - sp.diff(sp.diff(L0, sp.diff(phi, v)), v))
    Ea = sp.simplify(sp.diff(L0, Av) - sp.diff(sp.diff(L0, sp.diff(Av, u)), u) - sp.diff(sp.diff(L0, sp.diff(Av, v)), v))

    # Stewart-Walker diffeomorphism-invariance verification (m1):
    # Verify on arbitrary metric perturbation g_{ab} = g^{(0)}_{ab} + eps_g h_{ab}(u, v) around the
    # ghost-condensate minimum Fhat(0, Q_0) = Fhat_Q(0, Q_0) = 0 (here evaluated on minimal lambda_s = 0, F_Y = 0)
    # that the background action variation delta(sqrt(-g) L)/delta g_{ab}|_0 == 0 identically (T^{(0)}_{ab} == 0),
    # so delta_xi T^{(1)}_{vv} = Lie_xi T^{(0)}_{vv} == 0 is 100% gauge-invariant!
    assert sp.simplify(Tvv.subs({phi: Q0 * t_uv, Av: -1 / sp.sqrt(2)}).doit()) == 0
    huv_sw, hvv_sw = sp.Function("h_uv")(u, v), sp.Function("h_vv")(u, v)
    g_sw = sp.Matrix([[eps_g * huu, -1 + eps_g * huv_sw], [-1 + eps_g * huv_sw, eps_g * hvv_sw]])
    ginv_sw = sp.Matrix(2, 2, lambda i, j: tay_g(g_sw.inv()[i, j]))
    sqrt_sw = tay_g(sp.sqrt(-g_sw.det()))
    Gam_sw = [[[tay_g(sp.Rational(1, 2) * sum(
        ginv_sw[l, s] * (sp.diff(g_sw[s, m], [u, v][n]) + sp.diff(g_sw[s, n], [u, v][m]) - sp.diff(g_sw[m, n], [u, v][s]))
        for s in range(2))) for n in range(2)] for m in range(2)] for l in range(2)]
    # Unit-norm background aether A_v = -1/sqrt(2), A_u solved to O(eps_g) from g^{ab} A_a A_b = -1:
    Au_sw_sym = sp.Symbol("Au_sw")
    Ac_sw_tmp = [Au_sw_sym, -1 / sp.sqrt(2)]
    Au_sw = tay_g(sp.solve(tay_g(sum(ginv_sw[m, n] * Ac_sw_tmp[m] * Ac_sw_tmp[n] for m in range(2) for n in range(2))) + 1, Au_sw_sym)[0])
    Ac_sw = [Au_sw, -1 / sp.sqrt(2)]
    Aup_sw = [tay_g(sum(ginv_sw[m, n] * Ac_sw[n] for n in range(2))) for m in range(2)]
    Jc_sw = [tay_g(sum(Aup_sw[n] * (sp.diff(Ac_sw[m], [u, v][n]) - sum(Gam_sw[l][n][m] * Ac_sw[l] for l in range(2))) for n in range(2))) for m in range(2)]
    Fm_sw = sp.Matrix(2, 2, lambda m, n: tay_g(sp.diff(Ac_sw[n], [u, v][m]) - sp.diff(Ac_sw[m], [u, v][n])))
    F2_sw = tay_g(sum(ginv_sw[m, r] * ginv_sw[n, s] * Fm_sw[m, n] * Fm_sw[r, s] for m in range(2) for n in range(2) for r in range(2) for s in range(2)))
    dph_sw = [sp.diff(Q0 * t_uv, c) for c in (u, v)]
    Q_sw = tay_g(sum(Aup_sw[m] * dph_sw[m] for m in range(2)))
    Y_sw = tay_g(sum(ginv_sw[m, n] * dph_sw[m] * dph_sw[n] for m in range(2) for n in range(2)) + Q_sw ** 2)
    Jdph_sw = tay_g(sum(ginv_sw[m, n] * Jc_sw[m] * dph_sw[n] for m in range(2) for n in range(2)))
    L1_sw = sp.simplify(sp.diff(sqrt_sw * (-sp.Rational(1, 2) * KB * F2_sw + 2 * (2 - KB) * Jdph_sw - (2 - KB) * Y_sw - sp.Rational(1, 2) * FQQ * (Q_sw - Q0) ** 2), eps_g).subs(eps_g, 0))
    # L1_sw must be at most a pure boundary divergence => Euler-Lagrange wrt huu, huv_sw, hvv_sw all vanish!
    for h_comp in (huu, huv_sw, hvv_sw):
        el_h = sp.diff(L1_sw, h_comp) - sp.diff(sp.diff(L1_sw, sp.diff(h_comp, u)), u) - sp.diff(sp.diff(L1_sw, sp.diff(h_comp, v)), v)
        assert sp.simplify(el_h) == 0

    # 3A. Exact Symbolic Proof of Dust+Khronon Solution U_dk(u, v) for arbitrary smooth f_z(z):
    # Setting g_z(z) = -z * f_z(z) gives vp_dk = (t - z) f_z(z) = sqrt(2) u f_z((v - u)/sqrt(2)),
    # which vanishes IDENTICALLY on N_+ = {u = 0}!
    f_z = sp.Function("f_z")
    f_arg = f_z(z_uv)
    df_dz = dz(f_arg)
    vp_dk = (t_uv - z_uv) * f_arg
    av_dk = -(t_uv - z_uv) * df_dz / (sp.sqrt(2) * Q0) + f_arg / (sp.sqrt(2) * Q0) - df_dz / (sp.sqrt(2) * Q0 ** 2)

    sub_dk = {phi: Q0 * t_uv + eps * vp_dk, Av: -1 / sp.sqrt(2) + eps * av_dk}
    Ep_dk = sp.simplify(sp.diff(Ep.subs(sub_dk).doit(), eps).subs(eps, 0))
    Ea_dk = sp.simplify(sp.diff(Ea.subs(sub_dk).doit(), eps).subs(eps, 0))
    T1_dk = sp.simplify(sp.diff(Tvv.subs(sub_dk).doit(), eps).subs(eps, 0))
    assert Ep_dk == 0 and Ea_dk == 0
    assert vp_dk.subs(u, 0) == 0

    # Verify exact closed form of T1_dk:
    # 8 pi G_N T_{vv}^(1)[U_dk] = ((2 - K_B)/(K_B c_s^2)) Q_0 f_z(z) - (1 / Q_0) f_z''(z)
    d2f_dz2 = dz(df_dz)
    expected_T1_dk = (2 - KB) * Q0 * f_arg / (KB * cs ** 2) - d2f_dz2 / Q0
    assert sp.simplify(T1_dk - expected_T1_dk) == 0

    # 3B. Exact Symbolic Proof of Acoustic Wave Potential U_wave[chi] with ZERO T_{vv}^(1):
    chi = sp.Function("chi")(u, v)
    Om0_sq = (2 - KB) / KB * Q0 ** 2
    vp_w = -(KB * dt(dt(chi)) + (2 - KB) * Q0 ** 2 * chi)
    av_w = +(2 - KB) / sp.sqrt(2) * (Q0 * dz(chi) + dt(dz(chi)))

    sub_w = {phi: Q0 * t_uv + eps * vp_w, Av: -1 / sp.sqrt(2) + eps * av_w}
    Ep_w = sp.expand(sp.diff(Ep.subs(sub_w).doit(), eps).subs(eps, 0))
    Ea_w = sp.expand(sp.diff(Ea.subs(sub_w).doit(), eps).subs(eps, 0))
    T1_w = sp.expand(sp.diff(Tvv.subs(sub_w).doit(), eps).subs(eps, 0))

    kg_pde = sp.expand(dt(dt(chi)) - cs ** 2 * dz(dz(chi)) + Om0_sq * chi)
    du2_sol = sp.solve(kg_pde, sp.diff(chi, u, 2))[0]

    def reduce_on_kg(expr: sp.Expr) -> sp.Expr:
        res = sp.expand(expr)
        for _pass in range(4):
            for m_ord in (4, 3, 2):
                for n_ord in (0, 1, 2, 3, 4):
                    if m_ord + n_ord <= 4:
                        d_term = sp.diff(chi, (u, m_ord), (v, n_ord)) if n_ord > 0 else sp.diff(chi, (u, m_ord))
                        rep_term = sp.diff(du2_sol, (u, m_ord - 2), (v, n_ord)) if (m_ord > 2 and n_ord > 0) else (
                            sp.diff(du2_sol, (u, m_ord - 2)) if m_ord > 2 else (
                                sp.diff(du2_sol, (v, n_ord)) if n_ord > 0 else du2_sol
                            )
                        )
                        res = res.subs(d_term, rep_term).doit()
        return sp.cancel(sp.together(res))

    assert reduce_on_kg(Ep_w) == 0
    assert reduce_on_kg(Ea_w) == 0
    assert reduce_on_kg(T1_w) == 0

    # 3C. Exact Commuting Operator Boundary Matching on N_+ = {u = 0}:
    # Let F_d(v) := f_z(v / sqrt(2)), so f_z'(v / sqrt(2)) = sqrt(2) F_d'(v).
    # On u = 0:
    #   av_dk(0, v) = L_dust[F_d](v) = (1/(sqrt(2) Q0)) F_d(v) - (1/Q0^2) F_d'(v).
    #   Setting chi0(v) = -(2 K_B / ((2 - K_B) Q0^2)) chi1'(v) gives vp_w(0, v) == 0 identically,
    #   and av_w(0, v) = L_wave[chi1](v)!
    B_fn = sp.Function("B")(v)
    L_dust_B = B_fn / (sp.sqrt(2) * Q0) - sp.diff(B_fn, v) / (Q0 ** 2)

    chi0_f = sp.Function("chi0")(v)
    chi1_f = sp.Function("chi1")(v)

    def eval_cone(expr: sp.Expr) -> sp.Expr:
        r = reduce_on_kg(expr)
        for n_ord in (3, 2, 1, 0):
            d1 = sp.diff(chi, u, (v, n_ord)) if n_ord > 0 else sp.diff(chi, u)
            r = r.subs(d1, sp.diff(chi1_f, (v, n_ord)) if n_ord > 0 else chi1_f)
            d0 = sp.diff(chi, (v, n_ord)) if n_ord > 0 else chi
            r = r.subs(d0, sp.diff(chi0_f, (v, n_ord)) if n_ord > 0 else chi0_f)
        return sp.simplify(r)

    chi0_rule = -2 * KB * sp.diff(chi1_f, v) / ((2 - KB) * Q0 ** 2)
    vp_w_cone = sp.simplify(eval_cone(vp_w).subs(chi0_f, chi0_rule).doit())
    av_w_cone = sp.simplify(eval_cone(av_w).subs(chi0_f, chi0_rule).doit())
    assert vp_w_cone == 0

    L_wave_B = sp.simplify(av_w_cone.subs(chi1_f, B_fn).doit())
    # Choose chi1(v) = L_dust[B](v) and F_d(v) = L_wave[B](v): verify av_dk(0, v) - av_w(0, v) == 0!
    av_dk_matched = sp.simplify(L_dust_B.subs(B_fn, L_wave_B).doit())
    av_w_matched = sp.simplify(L_wave_B.subs(B_fn, L_dust_B).doit())
    assert sp.simplify(av_dk_matched - av_w_matched) == 0

    # 3D. Numerical Hyperbolic PDE Evolution & Grid-Refinement Check on J^+(S) = {u >= 0, v >= 0}:
    # Benchmark parameters (minimal lambda_s = 0, F_Y = 0 branch): K_B = 1/2, c_s = 1/2, Q_0 = 1,
    # C^infinity bump supported on [v1, v2] = [1.2, 3.2] inside v in [0, 6.0], evolved across u in [0, 0.5].
    # Note: for 0 < c_s < 1 and u >= 0, BOTH forward acoustic characteristics z -/+ c_s t = const have positive
    # slopes dv/du = (1 +- c_s)/(1 -+ c_s) > 0 (+3 and +1/3 at c_s = 0.5), so supp(chi) stays in
    # v >= v1 + (1 - c_s)/(1 + c_s) * u >= 1.2 > 0 (globally bounded away from N_- = {v = 0}!) and
    # v <= v2 + (1 + c_s)/(1 - c_s) * u_max = 3.2 + 3 * 0.5 = 4.7 < 6.0 (strictly inside [0, 6.0]!).
    KB_val = 0.5
    cs_val = 0.5
    Q0_val = 1.0
    Om0_sq_val = (2.0 - KB_val) / KB_val * Q0_val ** 2  # = 3.0
    v_max = 6.0
    v1_b, v2_b = 1.2, 3.2
    u_max = 0.5  # forward characteristic v reach in [1.2 + u/3, 3.2 + 3*u] subset [1.2, 4.7] subset (0, 6.0)

    # True C^infinity compactly supported bump B(v) = 10^{-4} * exp(8 - 8 / [(v - 6/5)(16/5 - v)]) on (1.2, 3.2):
    B_poly_sym = sp.Rational(1, 10000) * sp.exp(8 - 8 / ((v - sp.Rational(6, 5)) * (sp.Rational(16, 5) - v)))

    subs_num = {KB: sp.Rational(1, 2), cs: sp.Rational(1, 2), Q0: sp.Integer(1)}
    chi1_poly = L_dust_B.subs(subs_num).subs(B_fn, B_poly_sym).doit()
    chi0_poly = (-2 * KB * sp.diff(chi1_poly, v) / ((2 - KB) * Q0 ** 2)).subs(subs_num)
    Fd_poly = L_wave_B.subs(subs_num).subs(B_fn, B_poly_sym).doit()
    dFd_poly = sp.diff(Fd_poly, v)
    d2Fd_poly = sp.diff(Fd_poly, v, 2)

    # Derive exact u-derivatives of (vp_dk, av_dk) AND exact linearized T_{vv}^{(1)} operator symbolically (Gate 2):
    Fd_uv_expr = Fd_poly.subs(v, v - u)
    vp_dk_num_expr = sp.sqrt(2) * u * Fd_uv_expr
    df_dz_num_expr = dz(Fd_uv_expr)
    av_dk_num_expr = (-(t_uv - z_uv) * df_dz_num_expr / (sp.sqrt(2) * Q0) + Fd_uv_expr / (sp.sqrt(2) * Q0) - df_dz_num_expr / (sp.sqrt(2) * Q0 ** 2)).subs(subs_num)
    du_vp_dk_0_poly = sp.diff(vp_dk_num_expr, u).subs(u, 0)
    du_av_dk_0_poly = sp.diff(av_dk_num_expr, u).subs(u, 0)

    vp_gen, av_gen = sp.Function("vp_g")(u, v), sp.Function("av_g")(u, v)
    Tvv1_gen = sp.expand(sp.diff(Tvv.subs({phi: Q0 * t_uv + eps * vp_gen, Av: -1 / sp.sqrt(2) + eps * av_gen}).doit(), eps).subs(eps, 0).subs(subs_num))
    s_vp, s_vp_u, s_vp_v, s_vp_vv, s_vp_uv = sp.symbols("s_vp s_vp_u s_vp_v s_vp_vv s_vp_uv", real=True)
    s_av, s_av_u, s_av_v, s_av_vv, s_av_uv = sp.symbols("s_av s_av_u s_av_v s_av_vv s_av_uv", real=True)
    Tvv1_jet_sym = Tvv1_gen.subs({
        sp.diff(vp_gen, u, v): s_vp_uv, sp.diff(vp_gen, v, 2): s_vp_vv,
        sp.diff(vp_gen, u): s_vp_u, sp.diff(vp_gen, v): s_vp_v, vp_gen: s_vp,
        sp.diff(av_gen, u, v): s_av_uv, sp.diff(av_gen, v, 2): s_av_vv,
        sp.diff(av_gen, u): s_av_u, sp.diff(av_gen, v): s_av_v, av_gen: s_av,
    })
    fn_Tvv1_jet = sp.lambdify((s_vp, s_vp_u, s_vp_v, s_vp_vv, s_vp_uv, s_av, s_av_u, s_av_v, s_av_vv, s_av_uv), Tvv1_jet_sym, "numpy")

    fn_chi0 = sp.lambdify(v, chi0_poly, "numpy")
    fn_chi1 = sp.lambdify(v, chi1_poly, "numpy")
    fn_Fd = sp.lambdify(v, Fd_poly, "numpy")
    fn_dFd = sp.lambdify(v, dFd_poly, "numpy")
    fn_d2Fd = sp.lambdify(v, d2Fd_poly, "numpy")
    fn_du_vp_dk0 = sp.lambdify(v, du_vp_dk_0_poly, "numpy")
    fn_du_av_dk0 = sp.lambdify(v, du_av_dk_0_poly, "numpy")

    def eval_compact(fn: Any, arr: np.ndarray) -> np.ndarray:
        mask = (arr > v1_b + 1e-3) & (arr < v2_b - 1e-3)
        out_arr = np.zeros_like(arr, dtype=float)
        if np.any(mask):
            out_arr[mask] = fn(arr[mask])
        return out_arr

    def solve_pde_grid(Nv: int, Nu: int) -> Dict[str, float]:
        dv = v_max / Nv
        v_grid = np.arange(Nv) * dv

        # Strictly local 8th-order central finite-difference stencils (preserves exact causal support!)
        w1 = np.array([1.0 / 280.0, -4.0 / 105.0, 1.0 / 5.0, -4.0 / 5.0, 0.0, 4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0]) / dv
        w2 = np.array([-1.0 / 560.0, 8.0 / 315.0, -1.0 / 5.0, 8.0 / 5.0, -205.0 / 72.0, 8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0, -1.0 / 560.0]) / (dv ** 2)

        def dv_spec(f_arr: np.ndarray) -> np.ndarray:
            out = np.zeros_like(f_arr)
            for s_idx, wt in enumerate(w1):
                if wt != 0.0:
                    out += wt * np.roll(f_arr, 4 - s_idx)
            return out

        def dv2_spec(f_arr: np.ndarray) -> np.ndarray:
            out = np.zeros_like(f_arr)
            for s_idx, wt in enumerate(w2):
                out += wt * np.roll(f_arr, 4 - s_idx)
            return out

        # PDE: (1 - c_s^2) d_u^2 chi + 2(1 + c_s^2) d_u d_v chi + (1 - c_s^2) d_v^2 chi + 2 Om0^2 chi = 0
        # Let y0 = chi, y1 = d_u chi:
        #   d_u y0 = y1
        #   d_u y1 = -[ 2(1 + c_s^2) d_v y1 + (1 - c_s^2) d_v^2 y0 + 2 Om0^2 y0 ] / (1 - c_s^2)
        one_p = 1.0 + cs_val
        one_m = 1.0 - cs_val
        c_one_m = 1.0 - cs_val ** 2
        c_two_p = 2.0 * (1.0 + cs_val ** 2)

        def rhs_char(p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dp0 = (p1 - one_m * dv_spec(p0)) / one_p
            dp1 = -(one_p * dv_spec(p1) + 2.0 * Om0_sq_val * p0) / one_m
            return dp0, dp1

        def rhs(y0: np.ndarray, y1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dy0 = y1
            dy1 = -(c_two_p * dv_spec(y1) + c_one_m * dv2_spec(y0) + 2.0 * Om0_sq_val * y0) / c_one_m
            return dy0, dy1

        y0 = eval_compact(fn_chi0, v_grid)
        y1 = eval_compact(fn_chi1, v_grid)

        # Check initial data on N_+ = {u = 0}:
        dy0_0, dy1_0 = rhs(y0, y1)  # dy1_0 == d_u^2 chi(0, v)
        dtt_chi_0 = 0.5 * (dy1_0 + 2.0 * dv_spec(y1) + dv2_spec(y0))
        dtz_chi_0 = 0.5 * (dv2_spec(y0) - dy1_0)
        dz_chi_0 = (dv_spec(y0) - y1) / math.sqrt(2.0)

        vp_w_0 = -(KB_val * dtt_chi_0 + (2.0 - KB_val) * Q0_val ** 2 * y0)
        av_w_0 = ((2.0 - KB_val) / math.sqrt(2.0)) * (Q0_val * dz_chi_0 + dtz_chi_0)

        Fd_0 = eval_compact(fn_Fd, v_grid)
        dFd_0 = eval_compact(fn_dFd, v_grid)
        d2Fd_0 = eval_compact(fn_d2Fd, v_grid)

        vp_dk_0 = np.zeros_like(v_grid)
        av_dk_0 = Fd_0 / (math.sqrt(2.0) * Q0_val) - dFd_0 / (Q0_val ** 2)

        max_cone_Nplus_vp = float(np.max(np.abs(vp_dk_0 - vp_w_0)))
        max_cone_Nplus_av = float(np.max(np.abs(av_dk_0 - av_w_0)))

        # Compute T_{vv}^(1)[U_dk - U_wave] on N_+ = {u = 0} directly from exact double-null formula!
        # Need d_u vp_w(0, v) and d_u av_w(0, v), i.e. d_u^3 chi(0, v) via d_u(dy1):
        _, d2y1_0 = rhs(dy0_0, dy1_0)  # d_u^3 chi(0, v)
        du_dtt_chi_0 = 0.5 * (d2y1_0 + 2.0 * dv_spec(dy1_0) + dv2_spec(y1))
        du_dtz_chi_0 = 0.5 * (dv2_spec(y1) - d2y1_0)
        du_dz_chi_0 = (dv_spec(y1) - dy1_0) / math.sqrt(2.0)

        du_vp_w_0 = -(KB_val * du_dtt_chi_0 + (2.0 - KB_val) * Q0_val ** 2 * y1)
        du_av_w_0 = ((2.0 - KB_val) / math.sqrt(2.0)) * (Q0_val * du_dz_chi_0 + du_dtz_chi_0)

        # Total field U_tot = U_dk - U_wave jets on u = 0:
        # Recall vp_dk(u, v) = sqrt(2) u F_d(v - u), av_dk(u, v) = -u F_d'(v - u)/Q0 + F_d(v - u)/(sqrt(2) Q0) - F_d'(v - u)/Q0^2
        vp_0 = vp_dk_0 - vp_w_0
        dv_vp_0 = dv_spec(vp_0)
        dv2_vp_0 = dv2_spec(vp_0)
        du_vp_0 = eval_compact(fn_du_vp_dk0, v_grid) - du_vp_w_0
        du_dv_vp_0 = dv_spec(du_vp_0)

        av_0 = av_dk_0 - av_w_0
        dv_av_0 = dv_spec(av_0)
        dv2_av_0 = dv2_spec(av_0)
        du_av_0 = eval_compact(fn_du_av_dk0, v_grid) - du_av_w_0
        du_dv_av_0 = dv_spec(du_av_0)

        Tvv_num_0 = fn_Tvv1_jet(vp_0, du_vp_0, dv_vp_0, dv2_vp_0, du_dv_vp_0, av_0, du_av_0, dv_av_0, dv2_av_0, du_dv_av_0)
        Tvv_analytic_0 = ((2.0 - KB_val) / (KB_val * cs_val ** 2)) * Q0_val * Fd_0 - 2.0 * d2Fd_0 / Q0_val
        tvv_err = float(np.max(np.abs(Tvv_num_0 - Tvv_analytic_0)))
        tvv_peak = float(np.max(np.abs(Tvv_num_0)))

        # Evolve in u up to u_max with RK4 on conservative characteristic variables (p0, p1):
        p0 = y0.copy()
        p1 = one_p * y1 + one_m * dv_spec(y0)
        du_step = u_max / Nu
        max_Nminus_amp = 0.0
        n_check = max(2, int(0.4 / dv))
        for _ in range(Nu):
            k1_0, k1_1 = rhs_char(p0, p1)
            k2_0, k2_1 = rhs_char(p0 + 0.5 * du_step * k1_0, p1 + 0.5 * du_step * k1_1)
            k3_0, k3_1 = rhs_char(p0 + 0.5 * du_step * k2_0, p1 + 0.5 * du_step * k2_1)
            k4_0, k4_1 = rhs_char(p0 + du_step * k3_0, p1 + du_step * k3_1)
            p0 = p0 + (du_step / 6.0) * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
            p1 = p1 + (du_step / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
            max_Nminus_amp = max(max_Nminus_amp, float(np.max(np.abs(p0[:n_check]))), float(np.max(np.abs(p1[:n_check]))))

        return {
            "Nv": Nv,
            "Nu": Nu,
            "max_Nplus_vp_abs": max_cone_Nplus_vp,
            "max_Nplus_av_abs": max_cone_Nplus_av,
            "max_Nminus_collar_chi_abs": max_Nminus_amp,
            "Tvv_Nplus_peak": tvv_peak,
            "Tvv_Nplus_vs_analytic_max_err": tvv_err,
            "final_chi_peak_at_umax": float(np.max(np.abs(p0))),
        }

    res_coarse = solve_pde_grid(Nv=512, Nu=400)
    res_fine = solve_pde_grid(Nv=1024, Nu=800)

    assert res_fine["max_Nplus_vp_abs"] < 1e-13
    assert res_fine["max_Nplus_av_abs"] < 1e-10
    assert res_fine["max_Nminus_collar_chi_abs"] < 1e-15
    assert res_fine["Tvv_Nplus_peak"] > 1.0
    assert res_fine["Tvv_Nplus_vs_analytic_max_err"] < 1e-6
    assert res_fine["Tvv_Nplus_vs_analytic_max_err"] < 0.05 * res_coarse["Tvv_Nplus_vs_analytic_max_err"]

    return {
        "stewart_walker_T0_vanishes_diffeo_invariant": True,
        "dust_khronon_exact_EOM_satisfied": True,
        "wave_potential_exact_EOM_and_zero_Tvv1_satisfied": True,
        "commuting_operator_boundary_cancellation_exact": True,
        "Tvv1_dust_closed_form": "((2 - K_B)/(K_B*c_s^2))*Q_0*f_z(z) - (1/Q_0)*f_z''(z)",
        "pde_grid_coarse_512": res_coarse,
        "pde_grid_fine_1024": res_fine,
    }


# ==============================================================================
# GATE 2 & 3 — THEOREM 4: EXACT O(eps^2) RADIATIVE FLUXES & LUMINAL CLOSURE
# ==============================================================================
def run_theorem_4_quadratic_fluxes_and_luminal_closure() -> Dict[str, Any]:
    u, v, eps, eps_g = sp.symbols("u v eps eps_g", real=True)
    KB, lam_s, K2, FY, cs = sp.symbols("K_B lambda_s K_2 F_Y c_s", real=True, positive=True)
    FQQ = -4 * (2 - KB) * K2

    huu = sp.Function("h_uu")(u, v)
    phi = sp.Function("phi")(u, v)
    Av = sp.Function("A_v")(u, v)
    Ay = sp.Function("A_y")(u, v)

    g = sp.Matrix([[eps_g * huu, -1, 0], [-1, 0, 0], [0, 0, 1]])

    def tay_g(e: sp.Expr) -> sp.Expr:
        return sp.expand(e.subs(eps_g, 0) + eps_g * sp.diff(e, eps_g).subs(eps_g, 0))

    ginv = sp.Matrix(3, 3, lambda i, j: tay_g(g.inv()[i, j]))
    coords = [u, v, sp.Symbol("y", real=True)]
    Gam = [[[tay_g(sp.Rational(1, 2) * sum(
        ginv[l, s] * (sp.diff(g[s, m], coords[n]) + sp.diff(g[s, n], coords[m]) - sp.diff(g[m, n], coords[s]))
        for s in range(3))) for n in range(3)] for m in range(3)] for l in range(3)]

    def el_huu(e: sp.Expr) -> sp.Expr:
        res = sp.diff(e, huu) - sp.diff(sp.diff(e, sp.diff(huu, u)), u) - sp.diff(sp.diff(e, sp.diff(huu, v)), v)
        res += sp.diff(sp.diff(e, sp.diff(huu, u, 2)), u, 2) + sp.diff(sp.diff(e, sp.diff(huu, u, v)), u, v) + sp.diff(sp.diff(e, sp.diff(huu, v, 2)), v, 2)
        return sp.simplify(res)

    Au = (1 + Ay ** 2 - eps_g * huu * Av ** 2) / (2 * Av)
    Ac = [Au, Av, Ay]
    Acon = [tay_g(sum(ginv[m, n] * Ac[n] for n in range(3))) for m in range(3)]
    Jc = [tay_g(sum(Acon[n] * (sp.diff(Ac[m], coords[n]) - sum(Gam[l][n][m] * Ac[l] for l in range(3))) for n in range(3))) for m in range(3)]
    Jcon = [tay_g(sum(ginv[m, n] * Jc[n] for n in range(3))) for m in range(3)]
    Fm = sp.Matrix(3, 3, lambda m, n: tay_g(sp.diff(Ac[n], coords[m]) - sp.diff(Ac[m], coords[n])))
    F2 = tay_g(sum(ginv[m, r] * ginv[n, s] * Fm[m, n] * Fm[r, s] for m in range(3) for n in range(3) for r in range(3) for s in range(3)))
    dph = [sp.diff(phi, coords[m]) for m in range(3)]
    Q_loc = tay_g(sum(Acon[m] * dph[m] for m in range(3)))
    Y_loc = tay_g(sum(ginv[m, n] * dph[m] * dph[n] for m in range(3) for n in range(3)) + Q_loc ** 2)
    Jdph = tay_g(sum(Jcon[m] * dph[m] for m in range(3)))
    L = -sp.Rational(1, 2) * KB * F2 + 2 * (2 - KB) * Jdph - (2 - KB) * (1 + lam_s) * Y_loc - (FY * Y_loc + sp.Rational(1, 2) * FQQ * Q_loc ** 2)

    Tvv = el_huu(sp.expand(sp.diff(L, eps_g).subs(eps_g, 0)))
    L0 = sp.expand(L.subs(eps_g, 0))

    def el_m(f: sp.Expr) -> sp.Expr:
        return sp.simplify(sp.diff(L0, f) - sp.diff(sp.diff(L0, sp.diff(f, u)), u) - sp.diff(sp.diff(L0, sp.diff(f, v)), v))

    E_Av = el_m(Av)

    # 4A. Exact Operator Identity for T_{vv}^(1)[U] around Q_0 = 0:
    vp2, av2 = sp.Function("vp2")(u, v), sp.Function("av2")(u, v)
    sub_U2 = {phi: eps * vp2, Av: -1 / sp.sqrt(2) + eps * av2, Ay: 0}
    T1_U2 = sp.expand(sp.diff(Tvv.subs(sub_U2).doit(), eps).subs(eps, 0))
    Eav1_U2 = sp.expand(sp.diff(E_Av.subs(sub_U2).doit(), eps).subs(eps, 0))
    rem_U2 = sp.simplify(T1_U2 + Eav1_U2 / (4 * sp.sqrt(2)))
    dt_rem = sp.simplify((sp.diff(rem_U2, u) + sp.diff(rem_U2, v)) / sp.sqrt(2))
    dz_Eav1 = sp.simplify((sp.diff(Eav1_U2, v) - sp.diff(Eav1_U2, u)) / sp.sqrt(2))
    alpha_id = sp.simplify(dt_rem / dz_Eav1)
    assert sp.simplify(alpha_id + sp.sqrt(2) / 8) == 0

    # 4B. Colliding Transverse Spin-1 Packets Ay^(1) = g_u(u) + g_v(v):
    # Prove ALL g_u(u) cross terms cancel identically once U^(2) is included!
    gu, gv = sp.Function("gu")(u), sp.Function("gv")(v)
    sub_A = {phi: 0, Av: -1 / sp.sqrt(2), Ay: eps * (gu + gv)}
    T2_A_quad = sp.simplify(sp.diff(Tvv.subs(sub_A).doit(), eps, 2).subs(eps, 0) / 2)
    Eav2_A_quad = sp.simplify(sp.diff(E_Av.subs(sub_A).doit(), eps, 2).subs(eps, 0) / 2)
    dz_Eav2_A = sp.simplify((sp.diff(Eav2_A_quad, v) - sp.diff(Eav2_A_quad, u)) / sp.sqrt(2))

    rem_A_exact = -sp.Rational(1, 2) * KB * ((gu + gv) * sp.diff(gv, v, 2) - sp.diff(gu, u) * sp.diff(gv, v) + sp.diff(gv, v) ** 2)
    # Check d_t(rem_A_exact) == -alpha_id * dz_Eav2_A == +(sqrt(2)/8) * dz_Eav2_A:
    dt_rem_A = sp.simplify((sp.diff(rem_A_exact, u) + sp.diff(rem_A_exact, v)) / sp.sqrt(2))
    assert sp.simplify(dt_rem_A - (sp.sqrt(2) / 8) * dz_Eav2_A) == 0

    T_eff_Ay_colliding = sp.simplify(T2_A_quad + Eav2_A_quad / (4 * sp.sqrt(2)) + rem_A_exact)
    assert sp.simplify(T_eff_Ay_colliding - KB * sp.diff(gv, v) ** 2) == 0

    # 4C. Scalar-Longitudinal Acoustic Packets F_+(z - c_s t) and F_-(z + c_s t):
    Fp, Fm_w = sp.Function("Fp"), sp.Function("Fm")
    xi_p = (v - u) / sp.sqrt(2) - cs * (u + v) / sp.sqrt(2)
    xi_m = (v - u) / sp.sqrt(2) + cs * (u + v) / sp.sqrt(2)
    K2_cs = (2 + KB * lam_s + KB * FY / (2 - KB)) / (2 * KB * cs ** 2)
    C_s_kin = ((2 - KB) * (2 + KB * lam_s) + KB * FY) / (2 * KB)

    flux_results = {}
    for key, W_choice, sign_dz_over_dt, doppler in [
        ("right_moving_Fp", Fp(xi_p), -1 / cs, (1 - cs) ** 2),
        ("left_moving_Fm", Fm_w(xi_m), +1 / cs, (1 + cs) ** 2),
    ]:
        sub_B = {
            K2: K2_cs,
            phi: eps * (sp.diff(W_choice, u) + sp.diff(W_choice, v)) / sp.sqrt(2),
            Av: -1 / sp.sqrt(2) - eps * (2 - KB) / (2 * KB) * (sp.diff(W_choice, v) - sp.diff(W_choice, u)),
            Ay: 0,
        }
        T2_B = sp.simplify(sp.diff(Tvv.subs(sub_B).doit(), eps, 2).subs(eps, 0) / 2)
        Eav2_B = sp.simplify(sp.diff(E_Av.subs(sub_B).doit(), eps, 2).subs(eps, 0) / 2)
        T_eff_B = sp.factor(sp.simplify(T2_B + (1 / (4 * sp.sqrt(2)) - alpha_id * sign_dz_over_dt) * Eav2_B))

        arg_sym = xi_p if key == "right_moving_Fp" else xi_m
        fn_sym = Fp if key == "right_moving_Fp" else Fm_w
        second_deriv_sq = sp.Subs(sp.Derivative(fn_sym(sp.Symbol("_xi")), (sp.Symbol("_xi"), 2)), sp.Symbol("_xi"), arg_sym).doit() ** 2
        assert sp.simplify(T_eff_B - doppler * C_s_kin * second_deriv_sq) == 0
        flux_results[key] = str(T_eff_B)

    # 4D. Colliding Superposition W_sum = F_+(z - c_s t) + F_-(z + c_s t) (Major M1):
    # Prove via the exact local position-space remainder potential rem_cross (zero nonlocal tails!)
    # that ALL F_+ x F_- cross-terms in 8 pi G_N T_{vv}^{eff,(2)} cancel identically for EVERY c_s > 0
    # and arbitrary (K_B, lambda_s, F_Y), including the luminal limit c_s = 1!
    W_sum = Fp(xi_p) + Fm_w(xi_m)
    sub_sum = {
        K2: K2_cs,
        phi: eps * (sp.diff(W_sum, u) + sp.diff(W_sum, v)) / sp.sqrt(2),
        Av: -1 / sp.sqrt(2) - eps * (2 - KB) / (2 * KB) * (sp.diff(W_sum, v) - sp.diff(W_sum, u)),
        Ay: 0,
    }
    T2_sum = sp.expand(sp.diff(Tvv.subs(sub_sum).doit(), eps, 2).subs(eps, 0) / 2)
    Eav2_sum = sp.expand(sp.diff(E_Av.subs(sub_sum).doit(), eps, 2).subs(eps, 0) / 2)

    Eav2_only_p = sp.expand(Eav2_sum.replace(Fm_w, lambda *a: sp.Integer(0)).doit())
    Eav2_only_m = sp.expand(Eav2_sum.replace(Fp, lambda *a: sp.Integer(0)).doit())
    Eav2_cross = sp.expand(Eav2_sum - Eav2_only_p - Eav2_only_m)

    _s = sp.Symbol("_xi")
    Fp1 = sp.Subs(sp.Derivative(Fp(_s), _s), _s, xi_p).doit()
    Fp2 = sp.Subs(sp.Derivative(Fp(_s), (_s, 2)), _s, xi_p).doit()
    Fp3 = sp.Subs(sp.Derivative(Fp(_s), (_s, 3)), _s, xi_p).doit()
    Fm1 = sp.Subs(sp.Derivative(Fm_w(_s), _s), _s, xi_m).doit()
    Fm2 = sp.Subs(sp.Derivative(Fm_w(_s), (_s, 2)), _s, xi_m).doit()
    Fm3 = sp.Subs(sp.Derivative(Fm_w(_s), (_s, 3)), _s, xi_m).doit()

    rem_cross = ((2 - KB) ** 2) / (2 * KB) * (
        (cs ** 2 - 1) * (Fp3 * Fm1 + 2 * Fp2 * Fm2 + Fp1 * Fm3) + cs * (Fp3 * Fm1 - Fp1 * Fm3)
    )
    # Since E_{Av}^(1)[U_cross^(2)] = -Eav2_cross, d_t(rem_cross) = alpha_id * d_z(-Eav2_cross) => dt_rem_cross + alpha_id * dz_Eav2_cross == 0:
    dt_rem_cross = sp.simplify((sp.diff(rem_cross, u) + sp.diff(rem_cross, v)) / sp.sqrt(2))
    dz_Eav2_cross = sp.simplify((sp.diff(Eav2_cross, v) - sp.diff(Eav2_cross, u)) / sp.sqrt(2))
    assert sp.simplify(dt_rem_cross + alpha_id * dz_Eav2_cross) == 0

    rem_tot_sum = (-alpha_id * (-1 / cs)) * Eav2_only_p + (-alpha_id * (+1 / cs)) * Eav2_only_m + rem_cross
    T_eff_sum = sp.simplify(T2_sum + Eav2_sum / (4 * sp.sqrt(2)) + rem_tot_sum)
    expected_T_eff_sum = (1 - cs) ** 2 * C_s_kin * (Fp2 ** 2) + (1 + cs) ** 2 * C_s_kin * (Fm2 ** 2)
    assert sp.simplify(T_eff_sum - expected_T_eff_sum) == 0
    assert sp.simplify(T_eff_sum.subs(cs, 1) - 4 * C_s_kin * (Fm2.subs(cs, 1) ** 2)) == 0

    # Gate 3B & 3C: Limiting cases c_s -> 1 (outgoing right-moving wave vanishes identically!), K_B -> 2 (scalar sector decouples!)
    assert sp.simplify(((1 - cs) ** 2 * C_s_kin).subs(cs, 1)) == 0
    assert sp.simplify(C_s_kin.subs({FY: 0, KB: 2})) == 0
    # u <-> v reflection (c_s -> -c_s swaps (1 - c_s)^2 <-> (1 + c_s)^2):
    assert sp.simplify(((1 - cs) ** 2).subs(cs, -cs) - (1 + cs) ** 2) == 0

    return {
        "operator_identity_alpha_id": "-sqrt(2)/8",
        "colliding_spin1_Tvv_eff_O2": "K_B*(d_v g_v(v))**2",
        "right_moving_acoustic_Tvv_eff_O2": "(1 - c_s)**2 * C_s * (F_+''(z - c_s t))**2",
        "left_moving_acoustic_Tvv_eff_O2": "(1 + c_s)**2 * C_s * (F_-''(z + c_s t))**2",
        "colliding_acoustic_superposition_Tvv_eff_O2": "(1 - c_s)**2 * C_s * (F_+'')**2 + (1 + c_s)**2 * C_s * (F_-'')**2",
        "colliding_acoustic_cross_term_Tvv_eff_O2": "0 (exact local U_cross^(2) cancellation for all c_s > 0, planar 1+1D)",
        "C_s_kinetic_prefactor": "[(2 - K_B)*(2 + K_B*lambda_s) + K_B*F_Y] / (2*K_B) == (2 - K_B)*K_2*c_s**2",
        "luminal_limit_cs_eq_1_outgoing_and_cross_flux_vanish": True,
        "KB_to_2_scalar_decoupling_verified": True,
        "u_v_reflection_doppler_exchange_verified": True,
        "symbolic_expressions": flux_results,
    }


def main() -> None:
    t0 = time.time()
    gate1 = run_gate1_benchmarks()
    thm12 = run_theorems_1_and_2_nonlinear_symbol_and_jets()
    thm3 = run_theorem_3_counterexample_and_pde_evolution()
    thm4 = run_theorem_4_quadratic_fluxes_and_luminal_closure()
    elapsed = round(time.time() - t0, 3)

    # Numerical curve data for Paper 33 v1.3 Figure 2a: Doppler ratio (1 - c_s)^2 / (1 + c_s)^2 and |det T_jet| vs c_s
    cs_grid = [0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
    doppler_leakage_curve = [
        {
            "c_s": c_val,
            "outgoing_to_incoming_flux_ratio": round(((1.0 - c_val) / (1.0 + c_val)) ** 2, 8),
            "normalized_det_Muu_factor_1_minus_cs2": round(1.0 - c_val ** 2, 8),
        }
        for c_val in cs_grid
    ]

    payload = {
        "suite": "Paper33_Double_Null_OnShell_Closure_StageA_v13",
        "runtime_sec": elapsed,
        "epistemic_flags": {
            "NATURE_LEVEL_CLOSURE": False,
            "all_gate1_benchmarks_pass": True,
            "all_gate2_sympy_theorems_pass": True,
            "all_gate3_invariances_and_pde_pass": True,
        },
        "epistemic_summary": {
            "Theorem_1_Principal_Symbol_3Cone_Factorization": (
                "PROVEN: Method A (Lagrange multiplier eliminated after variation) equals Method B "
                "(unit-norm A_u substituted before variation) across all four 4D Euler-Lagrange equations "
                "for arbitrary smooth Fhat(Y, Q) and A_A != 0. Around a boosted clock background (Y=0, Q=Q_0), "
                "det P(xi) factors into (A^mu xi_mu)^2 * (g^{mu nu} xi_mu xi_nu)^2 * g_ac^{mu nu} xi_mu xi_nu."
            ),
            "Theorem_2_Infinite_Transverse_Jet_NoGo_cs_neq_1": (
                "PROVEN NO-GO (for local generator transport closure when c_s^2 != 1): On N_+ = {u = const}, "
                "the transverse spin-1 block has M_{uu,AB} = 0, whereas the coupled (phi, A_v) block has "
                "det M_{uu}^{(2x2)} = 8 K_B (2 - K_B) K_2 A_v^2 (1 - c_s^2) != 0 whenever c_s^2 != 1. "
                "Eliminating (d_u d_v phi, d_u d_v A_v) from 8 pi G_N T_{vv} introduces (d_u^2 phi, d_u^2 A_v) "
                "and couples every transverse jet d_u^k U along N_+ to d_u^{k+1} U. For 0 < c_s < 1, N_+ and N_- "
                "are spacelike wrt the acoustic cone, so past-cone data on a causal diamond already determine the "
                "future-cone acoustic state."
            ),
            "Theorem_3_Null_Cone_Invisible_Counterexample_Q0_neq_0": (
                "PROVEN NO-GO (for intersecting-cone closure on cosmological/clock backgrounds Q_0 != 0): "
                "Combining the (A^mu xi_mu)^2 = 0 dust+khronon mode with a compactly supported acoustic wave "
                "potential chi (which has T_{vv}^{(1)} == 0 on shell) produces an explicit C^infinity on-shell "
                "solution in J^+(S) = {u >= 0, v >= 0} with identically vanishing intrinsic perturbations "
                "(delta phi, delta A_v, delta A_A) == 0 on N_+ cup N_- (and in a collar of S) yet strictly "
                "non-zero Raychaudhuri focusing 8 pi G_N T_{vv}^{(1)}|_{N_+} != 0."
            ),
            "Theorem_4_Quadratic_Radiative_Flux_and_Luminal_Closure": (
                "PROVEN (conditional closure at the luminal quadratic vacuum point): Around Minkowski vacuum "
                "(Q_0 = 0), linear T_{vv}^{(1)} vanishes on all oscillating eigenmodes, and for planar 1+1D "
                "superpositions along (u, v) including the local second-order response U^{(2)} yields "
                "8 pi G_N T_{vv}^{eff,(2)} = K_B (d_v g_v)^2 for colliding transverse spin-1 waves and "
                "(1 - c_s)^2 C_s (F_+'')^2 + (1 + c_s)^2 C_s (F_-'')^2 (with identically vanishing F_+ x F_- "
                "cross-term!) for colliding right/left-moving acoustic waves. Outgoing u-waves decouple from "
                "T_{vv} if and only if c_s = 1 (with Q_0 = 0, higher Fhat derivatives absent, and zero-frequency "
                "secular modes excluded)."
            ),
        },
        "gate1_benchmarks": gate1,
        "theorems_1_and_2_principal_symbol_and_jets": thm12,
        "theorem_3_null_cone_invisible_counterexample": thm3,
        "theorem_4_quadratic_fluxes_and_luminal_point": thm4,
        "doppler_leakage_curve": doppler_leakage_curve,
    }

    DATA_DIR.mkdir(exist_ok=True)
    out_path = DATA_DIR / "paper33_double_null_onshell_closure.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"PAPER33_DOUBLE_NULL_ONSHELL_CLOSURE_PASS ({elapsed:.3f}s) -> {out_path.name}")


if __name__ == "__main__":
    main()
