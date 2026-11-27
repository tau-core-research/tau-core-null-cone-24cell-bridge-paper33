#!/usr/bin/env python3
"""Generate the bilingual (EN/HU) four-panel figure of Paper 33 (v1.2).

Every plotted number is computed here from closed-form expressions:
  (a) D4 null causal diamonds: |dB(T)| = 4T^2+2, |B(T)|, |D(T)|;
  (b) coefficients (2-K_B) and K_B of the two transverse (d_u d_v) terms in 8 pi G T_vv^AeST;
  (c) one-loop log-coefficients C(ln A_H) from N_90 = 2 n_S + 7/2 n_W - 26 n_V - 24 n_P + 424 (+ gravitino);
  (d) Chandrasekaran's graviton-pair mode sum truncated at k <= N:
      2 s^2 S_N = sum_{k<=N} e^{-2ik/s}/k^2 = Li2(z) - z^{N+1} Phi(z,2,N+1),  z = e^{-2i/s}.
Usage: python3 generate_paper33_figures.py   (writes figures/fig_paper33_null_cone_24cell_bridge_{en,hu}.pdf)
"""
from pathlib import Path
import math
import numpy as np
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

if __name__ == "__main__":
    for lang in ("en", "hu"):
        print("wrote", render(lang))
