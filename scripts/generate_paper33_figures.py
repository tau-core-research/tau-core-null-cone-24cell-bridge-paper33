#!/usr/bin/env python3
"""Generate the bilingual (EN/HU) four-panel figures of Paper 33 (v1.3).

Every plotted number is computed here from closed-form expressions:
  Figure 1 (fig_paper33_null_cone_24cell_bridge_{en,hu}.pdf):
    (a) D4 null causal diamonds: |dB(T)| = 4T^2+2, |B(T)|, |D(T)|;
    (b) coefficients (2-K_B) and K_B of the two transverse (d_u d_v) terms in 8 pi G T_vv^AeST;
    (c) one-loop log-coefficients C(ln A_H) from N_90 = 2 n_S + 7/2 n_W - 26 n_V - 24 n_P + 424 (+ gravitino);
    (d) Chandrasekaran's graviton-pair mode sum truncated at k <= N:
        2 s^2 S_N = sum_{k<=N} e^{-2ik/s}/k^2 = Li2(z) - z^{N+1} Phi(z,2,N+1),  z = e^{-2i/s}.
  Figure 2 (fig2_paper33_onshell_and_refinement_{en,hu}.pdf):
    (a) on-shell AeST transverse jet factor (1 - c_s^2) and outgoing/incoming quadratic flux ratio ((1-c_s)/(1+c_s))^2;
    (b) explicit C^infinity null-cone-invisible counterexample on N_+ at Q_0 = 1, K_B = 1/2, c_s = 1/2;
    (c) fixed Planck-scale lattice (a = ell_*): global ell=0 ceiling (1/2) vs mesa-supertranslation packet (alpha = 7/12);
    (d) continuum-refining limit a -> 0: exact Lerch residual |1 - Im S_N / Im S_inf| vs Abel O(rho^{-2}) = O(a^2) envelope.
Usage: python3 generate_paper33_figures.py
"""
from pathlib import Path
import math
import numpy as np
import sympy as sp
import warnings
import mpmath as mp
warnings.filterwarnings("ignore", message="bitcount function is deprecated", category=DeprecationWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

# ---------------------------------------------------------------- data
def diamond_counts(Tmax=14):
    T = np.arange(1, Tmax + 1)
    dB = 4 * T**2 + 2
    B = (T + 1) * (2 * T**2 + 4 * T + 3) // 3
    D = (T + 1)**2 * ((T + 1)**2 + 2) // 3
    return T, dB, B, D

def n90(nS, nW, nV, nP, n32_majorana=0):
    return 2 * nS + 3.5 * nW - 26 * nV - 24 * nP + 424 - 58.25 * n32_majorana

LADDER = [  # key, (nS, nW, nV, nP, n32), EN label, HU label
    ("gr",   (0, 0, 0, 0, 0),    "Pure GR",                               "Tiszta gravitáció"),
    ("sm_a", (0, 0, 1, 0, 0),    "Astrophys. BH: photon only",            "Asztrofiz. FL: csak foton"),
    ("sm_b", (0, 1, 1, 0, 0),    "Astrophys. BH: photon + massless ν₁",   "Asztrofiz. FL: foton + tömeg nélküli ν₁"),
    ("ga",   (2, 1, 1, 0, 0),    "Astrophys. BH: + two light scalars",    "Asztrofiz. FL: + két könnyű skalár"),
    ("p_a",  (1, 1, 1, 1, 0),    "Astrophys. BH: minimal luminal AeST",   "Asztrofiz. FL: minimális luminális AeST"),
    ("p_b",  (2, 1, 1, 1, 0),    "Astrophys. BH: extended luminal AeST",  "Asztrofiz. FL: bővített luminális AeST"),
    ("sm_uv",(4, 48, 12, 0, 0),  "Micro BH: SM + 3 ν_R",                  "Mikro-FL: SM + 3 ν_R"),
    ("ss",   (104, 64, 12, 0, 0),"Micro BH: MSSM + 3 ν_R, no gravitino",  "Mikro-FL: MSSM + 3 ν_R, gravitínó nélkül"),
    ("ss_g", (104, 64, 12, 0, 1),"Micro BH: MSSM + 3 ν_R + gravitino",    "Mikro-FL: MSSM + 3 ν_R + gravitínó"),
]

def pair_ratio(s, N):
    """Im(2 s^2 S_N) / Im(2 s^2 S_inf) via the Lerch transcendent."""
    mp.mp.dps = 30
    z = mp.e**(-2j / mp.mpf(s))
    Sinf = mp.polylog(2, z)
    SN = Sinf - z**(N + 1) * mp.lerchphi(z, 2, N + 1)
    return float(mp.im(SN) / mp.im(Sinf))

# ---------------------------------------------------------------- style helpers
BLUE, ORANGE, GREY, DARK = "#1f5fa8", "#c4661f", "#8a8a8a", "#222222"

def fmt(v, nd, hu):
    s = f"{v:.{nd}f}"
    return s.replace(".", ",") if hu else s

def letter(ax, l):
    ax.text(-0.13, 1.06, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

def render(lang):
    hu = lang == "hu"
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "pdf.fonttype": 42})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    (aa, ab), (ac, ad) = axs

    # (a) diamonds
    T, dB, B, D = diamond_counts()
    for y, lab, col, mk in [(D, r"$|\mathcal{D}(T)|$", DARK, "o"), (B, r"$|\mathcal{B}(T)|$", BLUE, "s"), (dB, r"$|\partial\mathcal{B}(T)| = 4T^2+2$", ORANGE, "^")]:
        aa.plot(T, y, color=col, marker=mk, ms=3, lw=1.2)
        aa.text(T[-1] + 0.3, y[-1], lab, color=col, fontsize=7, va="center")
    aa.set_yscale("log"); aa.set_xlim(0.5, 18.5)
    aa.set_xlabel("Félmagasság $T$ (rácslépés)" if hu else "Half-height $T$ (lattice steps)")
    aa.set_ylabel("Rácspontok száma" if hu else "Number of lattice sites")
    aa.set_title("Kauzális gyémántok a $D_4$ null-gyökein" if hu else "Causal diamonds from the $D_4$ null roots")
    letter(aa, "a")

    # (b) transverse coefficients
    K = np.linspace(0, 2, 201)
    ab.plot(K, 2 - K, color=BLUE, lw=1.4)
    ab.plot(K, K, color=ORANGE, lw=1.4)
    ab.text(0.12, 1.86, r"$(2-K_B)$: $\partial_u\partial_v\phi$", color=BLUE, fontsize=7)
    ab.text(1.25, 1.86, r"$K_B$: $\partial_u\partial_v A_v$", color=ORANGE, fontsize=7)
    ab.plot([1], [1], "o", color=GREY, ms=4, zorder=3)
    ab.annotate(("$K_B=1$: mindkettő $=1$;\nsehol sem nulla egyszerre" if hu else "$K_B=1$: both equal 1;\nnever zero together"),
                xy=(1, 1), xytext=(1.0, 0.16), ha="center", fontsize=6.5, color=GREY,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    ab.set_xlim(-0.05, 2.05); ab.set_ylim(-0.05, 2.15)
    ab.set_xlabel(r"AeST-vektorcsatolás $K_B$" if hu else r"AeST vector coupling $K_B$")
    ab.set_ylabel("Együttható a $8\\pi G_N T_{vv}$-ben" if hu else "Coefficient in $8\\pi G_N T_{vv}$")
    ab.set_title("A két keresztkúp-tag nem tűnhet el egyszerre" if hu else "The two cross-cone terms never vanish together")
    letter(ab, "b")

    # (c) entropy ladder (lollipop)
    vals = [n90(*p[:4], n32_majorana=p[4]) / 180 for _, p, _, _ in LADDER]
    labs = [h if hu else e for _, _, e, h in LADDER]
    labs = [l.replace("ν_R", "$\\nu_R$").replace("ν₁", "$\\nu_1$") for l in labs]
    y = np.arange(len(vals))[::-1]
    gr = 106 / 45
    ac.axvline(gr, color=GREY, lw=0.8, ls=":")
    for yi, v, (key, *_r) in zip(y, vals, LADDER):
        col = DARK if key == "gr" else (ORANGE if key in ("p_a", "p_b") else BLUE)
        ac.plot([gr, v], [yi, yi], color=col, lw=1.0)
        ac.plot(v, yi, "o", color=col, ms=4, mfc=("white" if key == "ss_g" else col))
        ac.text(v + (0.04 if v >= gr else -0.04), yi + 0.32, fmt(v, 3, hu), fontsize=6.5, va="center", ha="center", color=col)
    ac.set_yticks(y); ac.set_yticklabels(labs, fontsize=6.5)
    ac.set_xlim(1.3, 3.3); ac.set_ylim(-0.6, len(vals) - 0.3)
    ac.set_xlabel(r"$\ln A_H$-együttható (J-re összegzett sokaság)" if hu else r"Coefficient of $\ln A_H$ (summed-$J$ ensemble)")
    ac.set_title("Anyaggal dúsított logaritmikus korrekció" if hu else "Matter-dressed logarithmic correction")
    letter(ac, "c")

    # (d) truncated pair sum
    for s, col, ylab in [(1e3, BLUE, 0.30), (1e6, DARK, 0.17)]:
        Ns = np.unique(np.round(np.logspace(0, math.log10(s) + 3, 40)).astype(np.int64))
        x = Ns / s
        r = [pair_ratio(s, int(n)) for n in Ns]
        ad.plot(x, r, color=col, lw=1.3, label=("$s=10^{%d}$" % int(round(math.log10(s)))))
    # lattice band: N_BZ/s = (omega_BZ l_P)(l_P/R)/(pi^2 kappa), kappa = 1, a = l_*, R/l_P in [10, 1e4]
    wbz = math.pi / math.sqrt(24 * math.pi)
    lo, hi = wbz / (math.pi**2 * 1e4), wbz / (math.pi**2 * 10)
    ad.axvspan(lo, hi, color=ORANGE, alpha=0.18, lw=0)
    ad.text(math.sqrt(lo * hi), 0.92, ("$D_4$-rács, $a=\\ell_*$,\n$R/\\ell_P=10\\ldots10^4$" if hu else "$D_4$ lattice, $a=\\ell_*$,\n$R/\\ell_P=10\\ldots10^4$"),
            color=ORANGE, fontsize=6.5, ha="center", va="top")
    ad.legend(loc="lower right", frameon=False, handlelength=1.6)
    ad.axvline(1, color=GREY, lw=0.8, ls=":")
    ad.text(1.25, 0.50, "$N = s$", color=GREY, fontsize=6.5)
    ad.set_xscale("log"); ad.set_ylim(-0.02, 1.08); ad.set_xlim(5e-7, 1e4)
    ad.set_xlabel("Levágott módusszám / $s$,  $s = A/(4G_N\\hbar)$" if hu else "Mode cutoff $N$ / $s$,  $s = A/(4G_N\\hbar)$")
    ad.set_ylabel("Im $S_N$ / Im $S_\\infty$")
    ad.set_title("A rács jóval $N\\sim s$ alatt vágja a párösszeget" if hu else "The lattice cuts the pair sum far below $N\\sim s$")
    letter(ad, "d")

    if hu:  # Hungarian decimal comma on linear axes
        from matplotlib.ticker import FuncFormatter
        comma = FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ","))
        for ax_, which in ((ab, "xy"), (ac, "x"), (ad, "y")):
            if "x" in which:
                ax_.xaxis.set_major_formatter(comma)
            if "y" in which:
                ax_.yaxis.set_major_formatter(comma)
    fig.tight_layout(w_pad=2.2, h_pad=2.0)
    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / f"fig_paper33_null_cone_24cell_bridge_{lang}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def counterexample_profile():
    """Exact C^infinity null-cone-invisible Raychaudhuri source on N_+ (Q_0=1, K_B=1/2, c_s=1/2)."""
    u_s, v_s = sp.symbols("u_s v_s", real=True)
    t_uv = (u_s + v_s) / sp.sqrt(2)
    z_uv = (v_s - u_s) / sp.sqrt(2)
    dt = lambda f: (sp.diff(f, u_s) + sp.diff(f, v_s)) / sp.sqrt(2)
    dz = lambda f: (sp.diff(f, v_s) - sp.diff(f, u_s)) / sp.sqrt(2)

    KB = sp.Rational(1, 2)
    cs = sp.Rational(1, 2)
    Q0 = sp.Integer(1)
    Om0_sq = (2 - KB) / KB * Q0**2
    chi = sp.Function("chi")(u_s, v_s)
    av_w = (2 - KB) / sp.sqrt(2) * (Q0 * dz(chi) + dt(dz(chi)))
    kg_pde = sp.expand(dt(dt(chi)) - cs**2 * dz(dz(chi)) + Om0_sq * chi)
    du2_sol = sp.solve(kg_pde, sp.diff(chi, u_s, 2))[0]

    r = sp.expand(av_w)
    for _ in range(3):
        for m_ord in (3, 2):
            for n_ord in (0, 1, 2, 3):
                if m_ord + n_ord <= 3:
                    d_term = sp.diff(chi, (u_s, m_ord), (v_s, n_ord)) if n_ord else sp.diff(chi, (u_s, m_ord))
                    rep = sp.diff(du2_sol, (u_s, m_ord - 2), (v_s, n_ord)) if (m_ord > 2 and n_ord) else (
                        sp.diff(du2_sol, (u_s, m_ord - 2)) if m_ord > 2 else (
                            sp.diff(du2_sol, (v_s, n_ord)) if n_ord else du2_sol
                        )
                    )
                    r = r.subs(d_term, rep).doit()

    chi0_f = sp.Function("chi0")(v_s)
    chi1_f = sp.Function("chi1")(v_s)
    chi0_rule = -2 * KB * sp.diff(chi1_f, v_s) / ((2 - KB) * Q0**2)
    for n_ord in (3, 2, 1, 0):
        d1 = sp.diff(chi, u_s, (v_s, n_ord)) if n_ord else sp.diff(chi, u_s)
        r = r.subs(d1, sp.diff(chi1_f, (v_s, n_ord)) if n_ord else chi1_f)
        d0 = sp.diff(chi, (v_s, n_ord)) if n_ord else chi
        r = r.subs(d0, sp.diff(chi0_f, (v_s, n_ord)) if n_ord else chi0_f)

    B_poly = sp.Rational(1, 10000) * sp.exp(8 - 8 / ((v_s - sp.Rational(6, 5)) * (sp.Rational(16, 5) - v_s)))
    L_wave_op = sp.simplify(r.subs(chi0_f, chi0_rule).doit())
    Fd_expr = L_wave_op.subs(chi1_f, B_poly).doit()
    d2Fd_expr = sp.diff(Fd_expr, v_s, 2)
    Tvv_expr = (2 - KB) / (KB * cs**2) * Q0 * Fd_expr - (2 / Q0) * d2Fd_expr
    fn = sp.lambdify(v_s, Tvv_expr, "numpy")

    # Cross-check exact agreement on the N_v = 1024 PDE grid of verify_paper33_double_null_onshell_closure.py:
    v1024 = np.arange(1024) * (6.0 / 1024.0)
    m1024 = (v1024 > 1.202) & (v1024 < 3.198)
    y1024 = np.zeros_like(v1024)
    y1024[m1024] = fn(v1024[m1024])
    assert abs(float(np.max(np.abs(y1024))) - 1.117222584776) < 1e-5

    vg = np.linspace(1.0, 3.4, 2401)
    y = np.zeros_like(vg)
    mask = (vg > 1.202) & (vg < 3.198)
    y[mask] = fn(vg[mask])
    return vg, y


def render_v13(lang):
    hu = lang == "hu"
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "pdf.fonttype": 42})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    (aa, ab), (ac, ad) = axs

    # (a) Acoustic obstruction & outgoing quadratic flux vs c_s
    cs = np.linspace(0.0, 1.0, 250)
    jet_fac = 1.0 - cs**2
    flux_rat = ((1.0 - cs) / (1.0 + cs))**2
    aa.plot(cs, jet_fac, color=BLUE, lw=1.4,
            label=(r"Jet-determináns faktor $1-c_s^2$" if hu else r"Jet determinant factor $1-c_s^2$"))
    aa.plot(cs, flux_rat, color=ORANGE, lw=1.4,
            label=(r"Kimenő/bejövő fluxus $((1-c_s)/(1+c_s))^2$" if hu else r"Outgoing/incoming flux $((1-c_s)/(1+c_s))^2$"))
    aa.plot([1.0], [0.0], "o", color=DARK, ms=4.2, zorder=4)
    aa.annotate(("$c_s=1$: luminális záródás" if hu else "$c_s=1$: luminal closure"),
                xy=(1.0, 0.0), xytext=(0.58, 0.28), ha="center", fontsize=6.5, color=DARK,
                arrowprops=dict(arrowstyle="->", color=DARK, lw=0.65))
    aa.set_xlim(-0.03, 1.05); aa.set_ylim(-0.05, 1.26)
    aa.set_xlabel(r"AeST skalár-hangsebesség $c_s$" if hu else r"AeST scalar sound speed $c_s$")
    aa.set_ylabel("Normált akadály / fluxusarány" if hu else "Normalized obstruction / flux ratio")
    aa.set_title("Héjon vett jet-akadály és kvadratikus fluxus" if hu else "On-shell jet obstruction and quadratic flux")
    aa.legend(loc="upper right", frameon=False, handlelength=1.5)
    letter(aa, "a")

    # (b) Explicit C^infinity null-cone-invisible counterexample on N_+ (Q_0 = 1)
    vg, tvv_y = counterexample_profile()
    ab.axhline(0.0, color=BLUE, lw=1.2, ls="--",
               label=(r"Kúpadatok $\delta\phi|_{\mathcal{N}_+}=\delta A_v|_{\mathcal{N}_+}=0$" if hu
                      else r"Cone data $\delta\phi|_{\mathcal{N}_+}=\delta A_v|_{\mathcal{N}_+}=0$"))
    ab.plot(vg, tvv_y, color=ORANGE, lw=1.35,
            label=(r"$8\pi G_N T_{vv}^{(1)}|_{\mathcal{N}_+}$ ($\max|\cdot|=1{,}12$)" if hu
                   else r"$8\pi G_N T_{vv}^{(1)}|_{\mathcal{N}_+}$ ($\max|\cdot|=1.12$)"))
    ab.set_xlim(1.0, 3.4); ab.set_ylim(-1.28, 1.75)
    ab.set_xlabel(r"Generátorparaméter $v$ az $\mathcal{N}_+$ kúpon" if hu else r"Generator parameter $v$ on $\mathcal{N}_+$")
    ab.set_ylabel("Érték az $\\mathcal{N}_+$ kúpon" if hu else "Amplitude on $\\mathcal{N}_+$")
    ab.set_title(r"Fénykúpon láthatatlan ellenpélda ($\mathcal{Q}_0=1$)" if hu else r"Null-cone-invisible counterexample ($\mathcal{Q}_0=1$)")
    ab.legend(loc="upper right", frameon=False, handlelength=1.6)
    letter(ab, "b")

    # (c) Fixed Planck-scale lattice (a = ell_*): global ell=0 ceiling vs mesa focused packet (alpha = 7/12)
    logR = np.array([6, 9, 12, 18, 24, 38], dtype=float)
    a_lP = math.sqrt(24.0 * math.pi)
    u0 = 0.2
    NS = 2.0 / (3.0 * u0)
    alpha = 7.0 / 12.0
    glob_frac, pkt_frac = [], []
    for lr in logR:
        R_lP = mp.mpf(10)**int(lr)
        s_val = mp.pi * R_lP**2
        NBZ_ax = int(mp.floor(R_lP / a_lP))
        glob_frac.append(pair_ratio(s_val, NBZ_ax))
        theta0 = 2.0 * (mp.mpf(a_lP) / R_lP)**mp.mpf(alpha)
        k_min = int(max(1, round(float(1.0 / theta0))))
        s_eff = s_val * (theta0**2 / (4.0 * u0)) / NS
        # Exact Lerch ratio for k >= k_min up to N_BZ:
        mp.mp.dps = 35
        z = mp.e**(-2j / s_eff)
        S_cont = z**k_min * mp.lerchphi(z, 2, k_min)
        S_tr = S_cont - z**(NBZ_ax + 1) * mp.lerchphi(z, 2, NBZ_ax + 1)
        pkt_frac.append(float(mp.im(S_tr) / mp.im(S_cont)))
    ac.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ac.axhline(1.0, color=GREY, lw=0.8, ls=":")
    ac.plot(logR, glob_frac, color=DARK, lw=1.3, ls="--", marker="s", ms=3.5,
            label=(r"Globális $\ell=0$ módus ($\to 1/2$)" if hu else r"Global $\ell=0$ mode ($\to 1/2$)"))
    ac.plot(logR, pkt_frac, color=BLUE, lw=1.4, marker="o", ms=3.6,
            label=(r"Kinematikus mesa-csomag, $\alpha=7/12$" if hu else r"Kinematic mesa packet, $\alpha=7/12$"))
    ac.text(26.5, 0.74,
            ("Tömbi $D_4$-diszperzió:\n$\\delta\\phi_{\\mathrm{disp}}\\propto (R/a)^{1/2}\\gg 1$" if hu
             else "Bulk $D_4$ dispersion:\n$\\delta\\phi_{\\mathrm{disp}}\\propto (R/a)^{1/2}\\gg 1$"),
            color=ORANGE, fontsize=6.5, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ORANGE, lw=0.6))
    ac.set_xlim(4.5, 39.5); ac.set_ylim(0.22, 1.10)
    ac.set_xlabel(r"$\log_{10}(R/\ell_{\mathrm{P}})$ rögzített $a=\ell_*$ mellett" if hu else r"$\log_{10}(R/\ell_{\mathrm{P}})$ at fixed $a=\ell_*$")
    ac.set_ylabel("Visszanyert fázishányad" if hu else "Recovered phase fraction")
    ac.set_title("Fókuszált csomagok vs globális $1/2$-plafon" if hu else "Focused packets vs global $1/2$ ceiling")
    ac.legend(loc="lower right", frameon=False, handlelength=1.6)
    letter(ac, "c")

    # (d) Continuum refinement a -> 0: |1 - F(rho, s)| vs Abel O(rho^{-2}) = O(a^2) envelope
    s_ref = 1e6
    rhos = np.logspace(-0.3, 2.3, 280)
    res_exact = [max(1e-12, abs(1.0 - pair_ratio(s_ref, int(round(r * s_ref))))) for r in rhos]
    env_abel = 1.0 / (4.0 * rhos**2 * (1.0 + math.log(s_ref / 2.0)))
    ad.plot(rhos, res_exact, color=BLUE, lw=1.2,
            label=(r"Pontos $|1-\mathrm{Im}\,S_N/\mathrm{Im}\,S_\infty|$ ($s=10^6$)" if hu
                   else r"Exact $|1-\mathrm{Im}\,S_N/\mathrm{Im}\,S_\infty|$ ($s=10^6$)"))
    ad.plot(rhos, env_abel, color=ORANGE, lw=1.3, ls="--",
            label=(r"Abel-burok $[4\rho^2(1+\ln(s/2))]^{-1}\propto a^2$" if hu
                   else r"Abel envelope $[4\rho^2(1+\ln(s/2))]^{-1}\propto a^2$"))
    r1_val = abs(1.0 - pair_ratio(s_ref, int(s_ref)))
    ad.plot([1.0], [r1_val], "o", color=DARK, ms=4.0, zorder=4)
    ad.annotate(("$\\rho=1$: $99{,}78\\%$" if hu else "$\\rho=1$: $99.78\\%$"),
                xy=(1.0, r1_val), xytext=(3.8, 3.5e-3), fontsize=6.5, color=DARK,
                arrowprops=dict(arrowstyle="->", color=DARK, lw=0.65))
    ad.set_xscale("log"); ad.set_yscale("log")
    ad.set_xlim(0.42, 230); ad.set_ylim(1e-8, 0.15)
    ad.set_xlabel(r"Finomítási arány $\rho = N_{\mathrm{BZ}}/s = a_{\mathrm{crit}}/a$" if hu
                  else r"Refinement ratio $\rho = N_{\mathrm{BZ}}/s = a_{\mathrm{crit}}/a$")
    ad.set_ylabel("Maradék hiba $|1 - F(\\rho,s)|$" if hu else "Residual error $|1 - F(\\rho,s)|$")
    ad.set_title("Kontinuum-finomítás $a\\to 0$: $\\mathcal{O}(a^2)$ konvergencia" if hu
                 else "Continuum refinement $a\\to 0$: $\\mathcal{O}(a^2)$ convergence")
    ad.legend(loc="lower left", frameon=False, handlelength=1.6)
    letter(ad, "d")

    if hu:  # Hungarian decimal comma on linear axes
        from matplotlib.ticker import FuncFormatter
        comma = FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ","))
        for ax_, which in ((aa, "xy"), (ab, "xy"), (ac, "y")):
            if "x" in which:
                ax_.xaxis.set_major_formatter(comma)
            if "y" in which:
                ax_.yaxis.set_major_formatter(comma)
    fig.tight_layout(w_pad=2.2, h_pad=2.0)
    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / f"fig2_paper33_onshell_and_refinement_{lang}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    for lang in ("en", "hu"):
        print("wrote", render(lang))
        print("wrote", render_v13(lang))
