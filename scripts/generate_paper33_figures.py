#!/usr/bin/env python3
"""
Generate bilingual (EN + HU) 4-panel vector PDF figures for Paper 33 (v1.0.0):
  - figures/fig_paper33_null_cone_24cell_bridge_en.pdf
  - figures/fig_paper33_null_cone_24cell_bridge_hu.pdf
Directly reads certified Stage-A outputs from data/paper33_null_cone_24cell_aest_bridge.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
DATA_PATH = REPO_DIR / "data" / "paper33_null_cone_24cell_aest_bridge.json"
FIG_DIR = REPO_DIR / "figures"


def fmt_hu(val: float, decimals: int = 4) -> str:
    s = f"{val:.{decimals}f}"
    return s.replace(".", ",")


def render_figure(data: dict, lang: str, out_path: Path) -> None:
    is_hu = lang == "hu"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "mathtext.fontset": "dejavusans",
    })

    fig, axes = plt.subplots(
        2, 2, figsize=(14.4, 10.4),
        gridspec_kw={"hspace": 0.36, "wspace": 0.32},
    )
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # ------------------------------------------------------------------
    # PANEL (a): Lorentzian 24-cell (D_4) Causal Diamond Scaling Laws
    # ------------------------------------------------------------------
    T_dense = np.linspace(1.0, 12.0, 300)
    area_curve = 4.0 * T_dense ** 2 + 2.0
    vol3_curve = (2.0 / 3.0) * T_dense ** 3 + 2.0 * T_dense ** 2 + (7.0 / 3.0) * T_dense + 1.0
    vol4_curve = ((T_dense + 1.0) ** 2) * ((T_dense + 1.0) ** 2 + 2.0) / 3.0

    T_pts = np.arange(1, 13)
    area_pts = 4 * T_pts ** 2 + 2
    vol3_pts = (2 * T_pts ** 3 + 6 * T_pts ** 2 + 7 * T_pts + 3) // 3
    vol4_pts = ((T_pts + 1) ** 2 * ((T_pts + 1) ** 2 + 2)) // 3

    lbl_area = (
        r"Derék-horizont felület $|\partial\mathcal{B}_{D_4}(T)| = 4T^2 + 2$"
        if is_hu else
        r"Waist horizon area $|\partial\mathcal{B}_{D_4}(T)| = 4T^2 + 2$"
    )
    lbl_v3 = (
        r"Derék 3-térfogat $|\mathcal{B}_{D_4}(T)| \sim \frac{2}{3}T^3$"
        if is_hu else
        r"Waist 3-ball $|\mathcal{B}_{D_4}(T)| \sim \frac{2}{3}T^3$"
    )
    lbl_v4 = (
        r"Kauzális gyémánt $|\mathcal{D}_{D_4}(T)| = \frac{1}{3}(T+1)^2[(T+1)^2+2]$"
        if is_hu else
        r"Causal diamond $|\mathcal{D}_{D_4}(T)| = \frac{1}{3}(T+1)^2[(T+1)^2+2]$"
    )

    ax_a.semilogy(T_dense, vol4_curve, color="#1f4e79", lw=2.2, label=lbl_v4)
    ax_a.semilogy(T_pts, vol4_pts, "o", color="#1f4e79", ms=4.8)
    ax_a.semilogy(T_dense, vol3_curve, color="#2e8b57", lw=2.0, ls="--", label=lbl_v3)
    ax_a.semilogy(T_pts, vol3_pts, "s", color="#2e8b57", ms=4.4)
    ax_a.semilogy(T_dense, area_curve, color="#c0392b", lw=2.2, label=lbl_area)
    ax_a.semilogy(T_pts, area_pts, "^", color="#c0392b", ms=5.0)

    box_txt = (
        "Lorentz-féle $D_4$ (24-cella) felbontás:\n"
        "$24 = 6_{\\mathrm{jövő\\,null}} + 6_{\\mathrm{múlt\\,null}} + 12_{\\mathrm{térszerű}} + 0_{\\mathrm{időszerű}}$\n"
        "$|W(D_4)| = 192,\\; |O_h| = 48$; $(w_{\\mathrm{null}}, w_{\\mathrm{tér}}) = (-1/6, +1/3)$"
        if is_hu else
        "Lorentzian $D_4$ (24-cell) root split:\n"
        "$24 = 6_{\\mathrm{fut\\,null}} + 6_{\\mathrm{past\\,null}} + 12_{\\mathrm{space}} + 0_{\\mathrm{time}}$\n"
        "$|W(D_4)| = 192,\\; |O_h| = 48$; $(w_{\\mathrm{null}}, w_{\\mathrm{space}}) = (-1/6, +1/3)$"
    )
    ax_a.text(
        0.035, 0.96, box_txt, transform=ax_a.transAxes, fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f7f9fc", "edgecolor": "#9fb3c8", "alpha": 0.95},
        verticalalignment="top",
    )

    ax_a.set_title(
        "(a) 4D 24-cella fénykúp-felbontás és kauzális gyémánt terület-törvény"
        if is_hu else
        "(a) 4D 24-Cell Light-Cone Split & Kinematic Causal-Diamond Area Law",
        fontweight="bold",
    )
    ax_a.set_xlabel("Diskrét null-lépésszám $T$ (deréksík $t = T$)" if is_hu else "Discrete null step radius $T$ (waist slice $t = T$)")
    ax_a.set_ylabel("Pontrács-csomópontok száma (log-skála)" if is_hu else "Exact lattice site count (log scale)")
    ax_a.set_xlim(0.7, 12.3)
    ax_a.set_ylim(4.0, 6.5e4)
    ax_a.grid(True, which="both", ls=":", alpha=0.45)
    ax_a.legend(loc="lower right", framealpha=0.93)

    # ------------------------------------------------------------------
    # PANEL (b): Unconditional Real-K_B Palatini Obstruction in AeST
    # ------------------------------------------------------------------
    kb_grid = np.linspace(-0.15, 2.15, 400)
    scalar_amp = np.abs(2.0 - kb_grid)
    vector_amp = np.abs(kb_grid)
    combined_norm = np.sqrt((2.0 - kb_grid) ** 2 + kb_grid ** 2)

    ax_b.axvspan(0.01, 0.15, color="#d4efdf", alpha=0.65,
                 label=(r"Fenomenológiai ablak $K_B \in (0, 0{,}15]$" if is_hu else r"Viable phenomenological window $K_B \in (0, 0.15]$"))
    ax_b.plot(kb_grid, combined_norm, color="#111111", lw=2.5,
              label=(r"Együttes 9-tagú norma $\sqrt{(2-K_B)^2 + K_B^2} \geq \sqrt{2}$" if is_hu
                     else r"Combined 9-term norm $\sqrt{(2-K_B)^2 + K_B^2} \geq \sqrt{2}$"))
    ax_b.plot(kb_grid, scalar_amp, color="#c0392b", lw=2.0, ls="--",
              label=(r"Skalár $\partial^2\phi$ blokk $|2 - K_B|$ (4 tag)" if is_hu
                     else r"Scalar $\partial^2\phi$ block $|2 - K_B|$ (4 terms)"))
    ax_b.plot(kb_grid, vector_amp, color="#1f618d", lw=2.0, ls="-.",
              label=(r"Vektor $\partial^2 A_\mu$ blokk $|K_B|$ (5 tag)" if is_hu
                     else r"Vector $\partial^2 A_\mu$ block $|K_B|$ (5 terms)"))

    ax_b.axhline(math.sqrt(2.0), color="#555555", ls=":", lw=1.2)
    ax_b.plot([1.0], [math.sqrt(2.0)], "o", color="#111111", ms=6.0)
    ax_b.annotate(
        r"Globális minimum $\sqrt{2} \approx 1{,}414 > 0$ ($K_B = 1$)"
        if is_hu else
        r"Global minimum $\sqrt{2} \approx 1.414 > 0$ ($K_B = 1$)",
        xy=(1.0, math.sqrt(2.0)), xytext=(0.45, 1.83),
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.1},
        fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ffffff", "edgecolor": "#bbbbbb", "alpha": 0.95},
    )

    subset_note = (
        "Görbült vákuum-részhalmaz tétel:\n"
        "$A_\\mu = -\\partial_\\mu T_s,\\; \\phi = \\mathrm{konst.},\\; \\mathcal{F}(0,0)=0$\n"
        "$\\Longrightarrow T_{vv}^{\\mathrm{AeST}} \\equiv 0$ (egzakt vákuum-GR kúp)"
        if is_hu else
        "Curved Vacuum Subset Theorem:\n"
        "$A_\\mu = -\\partial_\\mu T_s,\\; \\phi = \\mathrm{const},\\; \\mathcal{F}(0,0)=0$\n"
        "$\\Longrightarrow T_{vv}^{\\mathrm{AeST}} \\equiv 0$ (exact vacuum-GR cone)"
    )
    ax_b.text(
        0.36, 0.97, subset_note, transform=ax_b.transAxes, fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.36", "facecolor": "#fef9e7", "edgecolor": "#d4ac0d", "alpha": 0.95},
        verticalalignment="top",
    )

    ax_b.set_title(
        "(b) Feltétel nélküli valós-$K_B$ Palatini-akadály ($8\\pi G T_{vv}^{\\mathrm{AeST}}$)"
        if is_hu else
        "(b) Unconditional Real-$K_B$ Palatini Obstruction in $8\\pi G T_{vv}^{\\mathrm{AeST}}$",
        fontweight="bold",
    )
    ax_b.set_xlabel("AeST Maxwell-szerű csatolás $K_B$" if is_hu else "AeST vector kinetic coupling $K_B$")
    ax_b.set_ylabel("Normált másodrendű derivált-együttható" if is_hu else "Normalized 2nd-derivative obstruction amplitude")
    ax_b.set_xlim(-0.15, 2.15)
    ax_b.set_ylim(-0.08, 2.95)
    ax_b.grid(True, ls=":", alpha=0.45)
    ax_b.legend(loc="lower left", framealpha=0.94, fontsize=7.8)

    # ------------------------------------------------------------------
    # PANEL (c): 4D Schwarzschild 1-Loop ln(A_H) Coefficient Ladder
    # ------------------------------------------------------------------
    ladder = data["pillar3_sen_logarithmic_bh_entropy"]["horizon_scale_c_log_ladder"]
    rows_spec = [
        ("6_Microscopic_BH_BranchII_MSSM_plus_3nuR_UV_n32_zero",
         "UV Split-SUSY ($\\mathrm{MSSM}+3\\nu_R$)" if is_hu else "UV Split-SUSY ($\\mathrm{MSSM}+3\\nu_R$)",
         "#6c3483"),
        ("1_Pure_Vacuum_GR_Chandrasekaran2026",
         "Tiszta vákuum-GR (Chandrasekaran)" if is_hu else "Pure Vacuum GR (Chandrasekaran)",
         "#1f4e79"),
        ("3_Astrophysical_BH_TauCore_ScalarHelmholtz_gappedAether",
         "Tömeges éter (skalár-Helmholtz)" if is_hu else "Gapped aether (Scalar-Helmholtz)",
         "#2e8b57"),
        ("2b_Astrophysical_BH_SM_rank2_massless_nu1",
         "Asztrofiz. SM ($m_{\\nu_1}=0$)" if is_hu else "Astrophys. SM ($m_{\\nu_1}=0$)",
         "#5499c7"),
        ("2a_Astrophysical_BH_SM_massive_nu1",
         "Asztrofiz. SM ($m_{\\nu_1}>0$)" if is_hu else "Astrophys. SM ($m_{\\nu_1}>0$)",
         "#7fb3d5"),
        ("4b_Astrophysical_BH_ExtendedAeST_plus_sigma_LuminalProca_conditional",
         "Bővített AeST+$\\sigma$ (luminális Proca)" if is_hu else "Extended AeST+$\\sigma$ (luminal Proca)",
         "#d35400"),
        ("4a_Astrophysical_BH_MinimalAeST_6DOF_LuminalProca_conditional",
         "Minimális 6-DOF AeST (luminális Proca)" if is_hu else "Minimal 6-DOF AeST (luminal Proca)",
         "#c0392b"),
        ("5_Microscopic_BH_SM_plus_3nuR_UV_rH_lt_min_Mt_MnuR_inv",
         "Mikroszk. UV SM + $3\\nu_R$" if is_hu else "Microscopic UV SM + $3\\nu_R$",
         "#7f8c8d"),
    ]

    y_pos = np.arange(len(rows_spec))[::-1]
    vals = [ladder[k]["C_ln_AH_summedJ_float"] for k, _, _ in rows_spec]
    fracs = [ladder[k]["C_ln_AH_summedJ_exact"] for k, _, _ in rows_spec]
    labels_y = [lbl for _, lbl, _ in rows_spec]
    colors_c = [col for _, _, col in rows_spec]

    gr_val = ladder["1_Pure_Vacuum_GR_Chandrasekaran2026"]["C_ln_AH_summedJ_float"]
    ax_c.axvline(gr_val, color="#1f4e79", ls="--", lw=1.4, alpha=0.75)

    bars = ax_c.barh(y_pos, vals, height=0.62, color=colors_c, alpha=0.88, edgecolor="#222222", lw=0.7)
    for bar, v_f, fr in zip(bars, vals, fracs):
        num_str = fmt_hu(v_f, 4) if is_hu else f"{v_f:.4f}"
        ax_c.text(
            v_f + 0.04, bar.get_y() + bar.get_height() / 2.0,
            f"$+{fr}$ ({num_str})",
            va="center", ha="left", fontsize=8.0, fontweight="medium",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.85},
        )

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(labels_y, fontsize=8.3)
    ax_c.set_xlim(0.0, 3.85)
    ax_c.set_title(
        "(c) 4D Schwarzschild 1-hurok $C_{\\mathrm{sum}J}(\\ln A_H)$ együttható-létra"
        if is_hu else
        "(c) 4D Schwarzschild 1-Loop $C_{\\mathrm{sum}J}(\\ln A_H)$ Entropy Ladder",
        fontweight="bold",
    )
    ax_c.set_xlabel(
        r"Logaritmikus horizont-entrópia együttható $C_{\mathrm{sum}J}(\ln A_H)$ (Sen-határérték)"
        if is_hu else
        r"Logarithmic BH entropy coefficient $C_{\mathrm{sum}J}(\ln A_H)$ (summed-$\vec{J}$ ensemble)"
    )
    ax_c.grid(True, axis="x", ls=":", alpha=0.45)

    # ------------------------------------------------------------------
    # PANEL (d): 4D Reciprocal-24-Cell Null Brillouin Cutoff vs Damping
    # ------------------------------------------------------------------
    p4 = data["pillar4_raychaudhuri_vs_24cell_uv_cutoff"]
    c1 = p4["convention1_coord_step_a_eq_ell_star"]
    c2 = p4["convention2_root_length_sqrt2_a_eq_ell_star"]

    w_grid = np.linspace(0.015, 0.85, 500)
    mu_plot = 0.02
    integrand_free = w_grid / (w_grid ** 2 + mu_plot ** 2)
    integrand_c1 = integrand_free * np.exp(-1.0 * (w_grid ** 2))
    integrand_8pi = integrand_free * np.exp(-8.0 * math.pi * (w_grid ** 2))

    ax_d.axvspan(
        c1["omega_BZ_body_diag_over_M_Pl"], c1["omega_BZ_axis_over_M_Pl"],
        color="#fadbd8", alpha=0.65,
        label=(
            f"24-cella BZ sáv ($a=\\ell_*$): $[{fmt_hu(c1['omega_BZ_body_diag_over_M_Pl'], 3)};\\; {fmt_hu(c1['omega_BZ_axis_over_M_Pl'], 3)}]\\,M_{{\\mathrm{{Pl}}}}$"
            if is_hu else
            f"24-cell BZ band ($a=\\ell_*$): $[{c1['omega_BZ_body_diag_over_M_Pl']:.3f},\\; {c1['omega_BZ_axis_over_M_Pl']:.3f}]\\,M_{{\\mathrm{{Pl}}}}$"
        ),
    )
    ax_d.axvspan(
        c2["omega_BZ_body_diag_over_M_Pl"], c2["omega_BZ_axis_over_M_Pl"],
        color="#ebdef0", alpha=0.55,
        label=(
            f"Gyökhossz BZ sáv ($\\sqrt{{2}}a=\\ell_*$): $[{fmt_hu(c2['omega_BZ_body_diag_over_M_Pl'], 3)};\\; {fmt_hu(c2['omega_BZ_axis_over_M_Pl'], 3)}]\\,M_{{\\mathrm{{Pl}}}}$"
            if is_hu else
            f"Root-length BZ band ($\\sqrt{{2}}a=\\ell_*$): $[{c2['omega_BZ_body_diag_over_M_Pl']:.3f},\\; {c2['omega_BZ_axis_over_M_Pl']:.3f}]\\,M_{{\\mathrm{{Pl}}}}$"
        ),
    )

    ax_d.semilogy(
        w_grid, integrand_free, color="#888888", lw=1.6, ls=":",
        label=(r"Perturbatív $G_N \to 0$: $\omega/(\omega^2+\mu^2)$ (UV-log)" if is_hu
               else r"Perturbative $G_N \to 0$: $\omega/(\omega^2+\mu^2)$ (UV log)"),
    )
    ax_d.semilogy(
        w_grid, integrand_c1, color="#1f618d", lw=2.2,
        label=(r"Raychaudhuri-csillapítás $e^{-G_N \omega^2}$ ($c_{\mathrm{Raych}}=1$)" if is_hu
               else r"Raychaudhuri damping $e^{-G_N \omega^2}$ ($c_{\mathrm{Raych}}=1$)"),
    )
    ax_d.semilogy(
        w_grid, integrand_8pi, color="#2e8b57", lw=2.2, ls="--",
        label=(r"Redukált Einstein-csillapítás $e^{-8\pi G_N \omega^2}$ ($c_{\mathrm{Raych}}=8\pi$)" if is_hu
               else r"Reduced Einstein damping $e^{-8\pi G_N \omega^2}$ ($c_{\mathrm{Raych}}=8\pi$)"),
    )

    conv_note = (
        "Kontinuum határérték ($a/\\ell_P \\to 0$):\n"
        "$a = 0{,}5\\,\\ell_P \\Rightarrow |\\Delta I| = 8{,}8 \\times 10^{-20}$\n"
        "$a = 0{,}25\\,\\ell_P \\Rightarrow |\\Delta I| = 8{,}3 \\times 10^{-72}$"
        if is_hu else
        "Super-exponential $a/\\ell_P \\to 0$ limit:\n"
        "$a = 0.5\\,\\ell_P \\Rightarrow |\\Delta I| = 8.8 \\times 10^{-20}$\n"
        "$a = 0.25\\,\\ell_P \\Rightarrow |\\Delta I| = 8.3 \\times 10^{-72}$"
    )
    ax_d.text(
        0.44, 0.64, conv_note, transform=ax_d.transAxes, fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.36", "facecolor": "#f7f9fc", "edgecolor": "#9fb3c8", "alpha": 0.94},
    )

    ax_d.set_title(
        "(d) 4D reciprok 24-cella null Brillouin-levágás vs. Raychaudhuri-csillapítás"
        if is_hu else
        "(d) 4D Reciprocal-24-Cell Null Brillouin Cutoff vs. Raychaudhuri Damping",
        fontweight="bold",
    )
    ax_d.set_xlabel(r"Null-frekvencia $\omega / M_{\mathrm{Pl}}$" if is_hu else r"Null frequency $\omega / M_{\mathrm{Pl}}$")
    ax_d.set_ylabel("Pár-amplitúdó integrandus (log-skála)" if is_hu else "Graviton-pair integrand (log scale)")
    ax_d.set_xlim(0.015, 0.85)
    ax_d.set_ylim(1e-8, 50.0)
    ax_d.grid(True, which="both", ls=":", alpha=0.45)
    ax_d.legend(loc="lower left", framealpha=0.93, fontsize=7.6)

    fig.suptitle(
        "Fénykúpos kvantumgravitáció a vákuumon túl: 24-cella kinematika, AeST Raychaudhuri-akadály és horizont-entrópia"
        if is_hu else
        "Null-Cone Quantum Gravity Beyond the Vacuum: 24-Cell Kinematics, AeST Raychaudhuri Obstruction & Horizon Entropy",
        fontsize=11.6, fontweight="bold", y=0.985,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    en_pdf = FIG_DIR / "fig_paper33_null_cone_24cell_bridge_en.pdf"
    hu_pdf = FIG_DIR / "fig_paper33_null_cone_24cell_bridge_hu.pdf"
    render_figure(data, "en", en_pdf)
    render_figure(data, "hu", hu_pdf)
    print(f"Generated {en_pdf}")
    print(f"Generated {hu_pdf}")


if __name__ == "__main__":
    main()
