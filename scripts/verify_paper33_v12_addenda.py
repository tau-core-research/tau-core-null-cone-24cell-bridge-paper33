#!/usr/bin/env python3
"""Paper 33 v1.2 addenda: independent checks of every statement added or corrected in v1.2.

Writes data/paper33_v12_addenda.json and prints PAPER33_V12_ADDENDA_PASS on success.
Requires numpy, sympy, mpmath.  Runtime < 10 s.
"""
import itertools, json, math, warnings
# mpmath >= 1.4 emits an internal DeprecationWarning ("bitcount") that would abort a run under -W error.
warnings.filterwarnings("ignore", message="bitcount function is deprecated", category=DeprecationWarning)
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np
import sympy as sp
import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
out = {}

# 1. D4 roots, time-axis stabilizer inside W(D4) -----------------------------------
roots = [np.array(v) for v in itertools.product((-1, 0, 1), repeat=4) if sum(x * x for x in v) == 2]
assert len(roots) == 24
eta = np.diag([-1, 1, 1, 1])
types = [int(r @ eta @ r) for r in roots]
assert (types.count(0), types.count(2), sum(t < 0 for t in types)) == (12, 12, 0)
W = []
for perm in itertools.permutations(range(4)):
    for signs in itertools.product((1, -1), repeat=4):
        if np.prod(signs) == 1:
            M = np.zeros((4, 4), int)
            for i, p in enumerate(perm):
                M[p, i] = signs[i]
            W.append(M)
assert len(W) == 192
e0 = np.array([1, 0, 0, 0])
stab = [M for M in W if (M @ e0 == e0).all()]
stab_pm = [M for M in W if abs((M @ e0)[0]) == 1]
dets = sorted({int(round(np.linalg.det(M[1:, 1:]))) for M in stab})
# T_d: permutations times even sign changes; contains reflections (det -1), no inversion
has_inversion = any((M[1:, 1:] == -np.eye(3)).all() for M in stab)
assert len(stab) == 24 and dets == [-1, 1] and not has_inversion
assert len(stab_pm) == 48
out["stabilizer"] = {"time_preserving_order": len(stab), "spatial_action": "T_d (isomorphic to S_4)",
                     "with_time_reversal_order": len(stab_pm), "contains_spatial_inversion": has_inversion}

# 2. wave weights: unique within orbit-constant weights (w+, w-, ws) ----------------
wp, wm, ws, om, kx, ky, kz, a = sp.symbols("w_p w_m w_s omega k_x k_y k_z a", real=True)
sym = 0
for r in roots:  # plane wave exp(i(-omega t + k.x))
    kr = -om * int(r[0]) + kx * int(r[1]) + ky * int(r[2]) + kz * int(r[3])
    w = ws if r[0] == 0 else (wp if r[0] == 1 else wm)
    sym += w * (1 - sp.exp(sp.I * a * kr))
ser = sp.expand(sp.series(sym, a, 0, 3).removeO() / a**2)
target = -om**2 + kx**2 + ky**2 + kz**2
coeffs = sp.Poly(sp.expand(ser - target), om, kx, ky, kz, 1 / a).coeffs()
sol = sp.solve(coeffs, [wp, wm, ws], dict=True)
assert sol == [{wp: sp.Rational(-1, 6), wm: sp.Rational(-1, 6), ws: sp.Rational(1, 3)}]
out["weights"] = {"w_future_null": "-1/6", "w_past_null": "-1/6", "w_space": "1/3",
                  "note": "first-order term forces w+ = w-; second-order fixes values"}

# 3. diamonds: closed forms and octahedral waist area ------------------------------
def c(t):
    return sum(1 for x in itertools.product(range(-t, t + 1), repeat=3)
               if sum(map(abs, x)) <= t and (sum(x) - t) % 2 == 0)
for t in range(0, 12):
    assert c(t) == (t + 1) * (2 * t * t + 4 * t + 3) // 3
for T in range(1, 15):
    D = 2 * sum(c(t) for t in range(T)) + c(T)
    assert D == (T + 1)**2 * ((T + 1)**2 + 2) // 3
    dB = sum(1 for x in itertools.product(range(-T, T + 1), repeat=3) if sum(map(abs, x)) == T)
    assert dB == 4 * T * T + 2
T = sp.symbols("T", positive=True, integer=True)
t = sp.symbols("t", integer=True, nonnegative=True)
cpoly = (t + 1) * (2 * t**2 + 4 * t + 3) / 3
Dsym = sp.factor(2 * sp.summation(cpoly, (t, 0, T - 1)) + cpoly.subs(t, T))
assert sp.simplify(Dsym - (T + 1)**2 * ((T + 1)**2 + 2) / 3) == 0
area_coeff = 2 * math.sqrt(3) * 2  # regular octahedron of edge sqrt(2) T a: 2 sqrt3 e^2 = 4 sqrt3 T^2 a^2
out["diamond"] = {"D14": (15**2) * (15**2 + 2) // 3, "waist_area_over_T2a2": area_coeff,
                  "sites_per_area_large_T": 4 / area_coeff}

# 4. log coefficients ---------------------------------------------------------------
def N90(nS, nW, nV, nP, n32, g32):
    return Fr(2) * nS + Fr(7, 2) * nW - 26 * nV - 24 * nP + 424 + g32 * n32
rows = {"GR": (0, 0, 0, 0), "2a": (0, 0, 1, 0), "2b": (0, 1, 1, 0), "3": (2, 1, 1, 0),
        "4a": (1, 1, 1, 1), "4b": (2, 1, 1, 1), "5": (4, 48, 12, 0), "6": (104, 64, 12, 0)}
lad = {}
for key, n in rows.items():
    base = N90(*n, 0, 0)
    lad[key] = {"sumJ": str(base / 180), "Jz0": str(base / 180 - Fr(1, 2)), "j0": str(base / 180 - Fr(3, 2))}
for lab, g in (("6g_majorana", Fr(-233, 4)), ("6g_dirac_type", Fr(-233, 2))):
    base = N90(*rows["6"], 1, g)
    lad[lab] = {"sumJ": str(base / 180), "Jz0": str(base / 180 - Fr(1, 2)), "j0": str(base / 180 - Fr(3, 2)),
                "decimal": float(base / 180)}
assert lad["GR"]["sumJ"] == "106/45" and lad["6"]["sumJ"] == "136/45"
assert lad["6g_majorana"]["sumJ"] == "1943/720" and lad["6g_dirac_type"]["sumJ"] == "19/8"
out["ladder"] = lad
# integrated a4 in units of chi/180 on Ricci-flat backgrounds (Christensen-Duff)
a4 = {"scalar": 1, "vector_laplacian": -11, "maxwell": -11 - 2 * 1, "proca": -11 + 1 - 2 * 1,
      "graviton": 190 - 2 * (-11)}
assert [2 * a4[x] for x in ("scalar", "maxwell", "proca", "graviton")] == [2, -26, -24, 424]
out["a4_units_chi_over_180"] = a4

# 5. Chandrasekaran pair sum ---------------------------------------------------------
mp.mp.dps = 40
def S(s, N=None):
    z = mp.e**(-2j / mp.mpf(s))
    L = mp.polylog(2, z)
    return L if N is None else L - z**(N + 1) * mp.lerchphi(z, 2, N + 1)
asym = []
for s in (1e2, 1e3, 1e4, 1e6):
    exact = mp.im(S(s))
    approx = -(2 / mp.mpf(s)) * (1 + mp.log(mp.mpf(s) / 2))
    asym.append({"s": s, "ImLi2": float(exact), "asymptotic": float(approx),
                 "rel_err": float(abs(exact / approx - 1))})
assert asym[-1]["rel_err"] < 1e-10
out["pair_sum_asymptotics"] = asym
# lattice truncation: N_BZ = omega_BZ R/(pi kappa), s = pi R^2/l_P^2 ; a = l_*, axis direction
lstar = math.sqrt(24 * math.pi)
wbz = {"body": 2 * math.pi / (lstar * (1 + math.sqrt(3))), "axis": math.pi / lstar}
tab = []
for R in (1e1, 1e2, 1e3, 1e6):
    s = math.pi * R * R
    N = max(1, int(wbz["axis"] * R / math.pi))
    ratio = float(mp.im(S(s, N)) / mp.im(S(s)))
    pert = (float(mp.harmonic(N))) / (1 + math.log(s / 2))
    tab.append({"R_over_lP": R, "s": s, "N_BZ": N, "N_BZ_over_s": N / s,
                "ImSN_over_ImSinf": ratio, "perturbative_estimate": pert})
out["lattice_truncation_kappa1_axis"] = tab
out["omega_BZ_a_eq_lstar"] = wbz
out["omega_BZ_root_length"] = {kk: v * math.sqrt(2) for kk, v in wbz.items()}
# large-R limit of the captured fraction: (ln N_BZ + gamma)/(1 + ln(s/2)) -> 1/2
Rbig = 1e30
Nb = wbz["axis"] * Rbig / math.pi
out["captured_fraction_R1e30"] = (math.log(Nb) + 0.5772156649) / (1 + math.log(math.pi * Rbig**2 / 2))
out["a_crit_condition"] = "N_BZ >= s  <=>  a <= l_P^2/(pi kappa R)  (axis direction, omega_BZ = pi/a)"

(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "paper33_v12_addenda.json").write_text(json.dumps(out, indent=2))
print("PAPER33_V12_ADDENDA_PASS")
