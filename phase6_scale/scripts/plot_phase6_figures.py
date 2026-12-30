#!/usr/bin/env python3
"""Generate publication-grade Phase 6/6B figures (EN + ZH, vector PDF + 420-DPI PNG).

Portable path resolution via ``Path(__file__).resolve().parents[2]``.
All plotted metrics are read directly from ``phase6_scale/results/*.json``.
Outputs are written solely to ``phase5_clean/figures/fig_p6_*.{pdf,png}`` so no
existing ``fig_p5_*`` figure is modified or overwritten.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np

# ---------------------------------------------------------------------------
# Portable repository paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "phase6_scale" / "results"
FIGURES_DIR = REPO_ROOT / "phase5_clean" / "figures"

# ---------------------------------------------------------------------------
# Low-saturation colorblind-safe solid palette (zero hatches, grayscale-legible)
# ---------------------------------------------------------------------------
PAL = {
    "navy": "#1E3A5F",
    "blue": "#2B6CB0",
    "sky": "#8FB8DE",
    "teal": "#2A7B76",
    "sage": "#8DB9A8",
    "gold": "#C68B2C",
    "sand": "#E6CFA0",
    "coral": "#B85A4A",
    "rose": "#DEAAA0",
    "slate": "#64748B",
    "lightgray": "#CBD5E1",
    "ink": "#1F2937",
    "muted": "#52606D",
    "grid": "#D8DEE6",
}


def configure_style(lang: str = "en") -> None:
    plt.rcdefaults()
    font_family = ["Times New Roman"] if lang == "en" else ["Times New Roman", "SimSun"]
    plt.rcParams.update({
        "font.family": font_family,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 420,
        "axes.linewidth": 0.50,
        "axes.edgecolor": "#333333",
        "grid.linewidth": 0.36,
        "grid.color": PAL["grid"],
        "grid.alpha": 0.85,
        "xtick.major.width": 0.46,
        "ytick.major.width": 0.46,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.25,
        "legend.fontsize": 6.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def load_json(name: str) -> dict:
    with (RESULTS_DIR / name).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=420, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(
        f"Saved: {png_path.name} ({png_path.stat().st_size:,} B) + "
        f"{pdf_path.name} ({pdf_path.stat().st_size:,} B)"
    )


# ---------------------------------------------------------------------------
# Figure P6-1: BPI Challenge 2019 10-Seed Evaluation
# ---------------------------------------------------------------------------
def build_fig_p6_1(bpic: dict, gem: dict, lang: str = "en") -> None:
    configure_style(lang)
    is_en = lang == "en"
    fig = plt.figure(figsize=(6.9, 3.12))
    gs = GridSpec(1, 2, width_ratios=[1.16, 1.00], wspace=0.46, figure=fig)

    agg = bpic["aggregate_10seed"]
    g_glob = gem["A8_gemini_4_helium_global_cb_10seed"]
    g_4d = gem["A8_gemini_4_helium_tiered_4d_10seed"]
    g_stats = gem["exact_2pow10_stats_gemini_vs_baselines"]

    # 9 arms ordered bottom-to-top so lowest disruption appears on top
    arm_specs = [
        ("A_expert_core8 (Cascade)" if is_en else "A_expert_core8 (级联)", agg["A_expert_core8_cascade"], "base"),
        ("A3 (Static Cascade)" if is_en else "A3 (静态级联)", agg["A3"], "base"),
        ("A8-4D (Gemini-4-Helium)", g_4d, "ours_4d"),
        ("A8 (Gemini-4-Helium)", g_glob, "ours"),
        ("A8 (DeepSeek-Flash)", agg["A8"], "ds"),
        ("A_expert_strict (Cascade)" if is_en else "A_expert_strict (级联)", agg["A_expert_strict_cascade"], "exp"),
        ("A_enum_plus", agg["A_enum_plus"], "enum"),
        ("A_enum", agg["A_enum"], "enum"),
        ("A5 (CART43)", agg["A5_cross_cascade"], "tree"),
    ]

    # ---- Panel (a): Total Disruption Stacked Horizontal Bars ----
    ax = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(arm_specs))[::-1]
    fpr_vals = np.array([s[1]["spurious_benign_fpr_hard_block"]["mean"] * 100.0 for s in arm_specs])
    oob_vals = np.array([s[1]["oob_holds_per_1k_clean_benign"]["mean"] / 10.0 for s in arm_specs])
    totals = fpr_vals + oob_vals

    bar_h = 0.64
    ax.barh(y_pos, fpr_vals, height=bar_h, color=PAL["coral"], edgecolor="white",
            linewidth=0.35, label="Spurious Hard Block (%)" if is_en else "虚假正常硬拦 (%)", zorder=3)
    ax.barh(y_pos, oob_vals, left=fpr_vals, height=bar_h, color=PAL["sky"], edgecolor="white",
            linewidth=0.35, label="OOB Hold (%)" if is_en else "人工挂起 (%)", zorder=3)

    # Highlight A8 (Gemini-4-Helium) row outline cleanly
    idx_g = 3
    ax.barh([y_pos[idx_g]], [totals[idx_g]], height=bar_h + 0.04, fill=False,
            edgecolor=PAL["navy"], linewidth=0.85, zorder=4)

    for y, fpr_v, tot_v, spec in zip(y_pos, fpr_vals, totals, arm_specs):
        is_hl = spec[2] in ("ours", "ours_4d")
        ax.text(tot_v + 1.0, y, f"FPR {fpr_v:.2f}%", va="center", ha="left",
                fontsize=5.25, color=PAL["navy"] if is_hl else PAL["ink"],
                fontweight="bold" if is_hl else "normal")

    # Significance bracket comparing A8 (Gemini-4-Helium) vs non-LLM rule compilers (A_enum_plus..A5)
    p_holm_enum = g_stats["A8_gemini_vs_A_enum"]["delta_spurious_benign_fpr_hard_block"]["p_holm"]
    r_low = agg["A_enum_plus"]["spurious_benign_fpr_hard_block"]["mean"] / g_glob["spurious_benign_fpr_hard_block"]["mean"]
    r_high = agg["A5_cross_cascade"]["spurious_benign_fpr_hard_block"]["mean"] / g_glob["spurious_benign_fpr_hard_block"]["mean"]

    bx = 70.8
    y_top_br = y_pos[6]  # A_enum_plus
    y_bot_br = y_pos[8]  # A5
    ax.plot([bx, bx + 1.4, bx + 1.4, bx], [y_top_br, y_top_br, y_bot_br, y_bot_br],
            color=PAL["navy"], linewidth=0.62, clip_on=False)
    br_txt = (
        f"vs. A8(G4H):\n{r_low:.1f}×–{r_high:.1f}× FPR\n" + r"$p_{\mathrm{holm}}$=" + f"{p_holm_enum:.4f}"
        if is_en else
        f"较 A8(G4H):\n{r_low:.1f}×–{r_high:.1f}× FPR\n" + r"$p_{\mathrm{holm}}$=" + f"{p_holm_enum:.4f}"
    )
    ax.text(bx + 2.2, (y_top_br + y_bot_br) / 2.0, br_txt, va="center", ha="left",
            fontsize=4.7, color=PAL["navy"], linespacing=1.24, clip_on=False)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[0] for s in arm_specs], fontsize=5.65)
    ax.get_yticklabels()[idx_g].set_fontweight("bold")
    ax.get_yticklabels()[idx_g].set_color(PAL["navy"])
    ax.set_xlim(0, 76.0)
    ax.set_xticks([0, 15, 30, 45, 60, 75])
    ax.set_xticklabels(["0%", "15%", "30%", "45%", "60%", "75%"])
    ax.set_xlabel("Total Benign Disruption (%)" if is_en else "总业务打扰率 (%)")
    ax.set_title("(a) Total Benign Disruption (10-seed mean)" if is_en else "(a) 总业务打扰度构成（10 种子均值）",
                 loc="left", fontweight="bold", pad=6)
    ax.grid(axis="x", linestyle="--", zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.175), ncol=2, frameon=False,
              handlelength=1.1, handletextpad=0.4, columnspacing=1.0, fontsize=5.65)

    # ---- Panel (b): DWR vs. Spurious Benign FPR Trade-Off Scatter ----
    ax2 = fig.add_subplot(gs[0, 1])

    # Pre-registered DWR >= 0.95 target line
    ax2.axhline(95.0, color=PAL["teal"], linestyle="--", linewidth=0.72, alpha=0.80, zorder=1)
    ax2.text(21.5, 95.45, "Target DWR ≥ 95%" if is_en else "预注册目标 DWR ≥ 95%",
             ha="center", va="bottom", fontsize=4.85, color=PAL["teal"],
             bbox=dict(facecolor="white", edgecolor="none", pad=0.14, alpha=0.85))

    # Preferred upper-left corner shading
    ax2.add_patch(mpatches.Rectangle((-2.5, 94.5), 11.5, 6.2, facecolor=PAL["sage"],
                                     edgecolor="none", alpha=0.18, zorder=0))

    scatter_meta = {
        "base": (PAL["slate"], "o", 26),
        "ours": (PAL["navy"], "*", 84),
        "ours_4d": (PAL["teal"], "D", 32),
        "ds": (PAL["blue"], "s", 28),
        "exp": (PAL["gold"], "^", 34),
        "enum": (PAL["coral"], "P", 32),
        "tree": (PAL["muted"], "v", 32),
    }

    # Explicit non-overlapping offsets: (dx, dy, ha, va, short_label)
    lbl_layout = [
        (1.6, 1.55, "left", "bottom", "core8"),
        (1.6, -0.2, "left", "center", "A3"),
        (1.9, -2.55, "left", "top", "A8-4D\n(G4H)"),
        (1.9, -0.1, "left", "center", "A8 (G4H)"),
        (1.5, -1.9, "left", "top", "A8\n(DS-Flash)"),
        (-1.6, 1.4, "right", "bottom", "strict"),
        (-1.0, 2.0, "center", "bottom", "A_enum+"),
        (0.5, -2.0, "center", "top", "A_enum"),
        (0.0, -2.55, "center", "top", "A5\n(CART43)"),
    ]

    for spec, (dx, dy, ha, va, slbl) in zip(arm_specs, lbl_layout):
        d = spec[1]
        xm = d["spurious_benign_fpr_hard_block"]["mean"] * 100.0
        xs = d["spurious_benign_fpr_hard_block"]["std"] * 100.0
        ym = d["dwr"]["mean"] * 100.0
        ys = d["dwr"]["std"] * 100.0
        col, mk, sz = scatter_meta[spec[2]]
        ax2.errorbar(xm, ym, xerr=xs, yerr=ys, fmt="none", ecolor=col, elinewidth=0.60,
                     capsize=1.8, capthick=0.55, alpha=0.72, zorder=2)
        ax2.scatter([xm], [ym], s=sz, color=col, marker=mk, edgecolor="white",
                    linewidths=0.45, zorder=5 if spec[2] == "ours" else 4)
        is_hl = spec[2] == "ours"
        # Short crisp annotation with exact coordinates for A8 (Gemini-4-Helium)
        txt = f"{slbl}\n({xm:.2f}%, {ym:.2f}%)" if is_hl else slbl
        tx, ty = xm + dx, ym + dy
        if slbl == "A8 (G4H)":
            tx, ty = 13.8, 98.2
            ha, va = "left", "center"
        elif slbl == "A8-4D\n(G4H)":
            tx, ty = 4.6, 92.6
            ha, va = "left", "top"
        elif slbl == "core8":
            tx, ty = 1.6, 98.6
            ha, va = "left", "center"
        elif slbl == "A3":
            tx, ty = 1.8, 83.9
            ha, va = "left", "center"
        elif slbl == "A8\n(DS-Flash)":
            tx, ty = 16.5, 90.8
            ha, va = "left", "center"
        elif slbl == "strict":
            tx, ty = 34.4, 98.9
            ha, va = "right", "center"
        elif slbl == "A_enum+":
            tx, ty = 42.2, 98.5
            ha, va = "center", "bottom"
        elif slbl == "A_enum":
            tx, ty = 45.2, 91.6
            ha, va = "center", "top"
        elif slbl == "A5\n(CART43)":
            tx, ty = 50.0, 88.8
            ha, va = "center", "top"
        ax2.text(tx, ty, txt, ha=ha, va=va, fontsize=5.05 if not is_hl else 5.1,
                 color=PAL["navy"] if is_hl else PAL["ink"],
                 fontweight="bold" if is_hl else "normal",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.14, alpha=0.84), zorder=6)

    # Short connector lines strictly for the two close overlapping stars (A8 G4H and A8-4D G4H)
    ax2.plot([g_glob["spurious_benign_fpr_hard_block"]["mean"] * 100.0 + 0.9, 13.4],
             [g_glob["dwr"]["mean"] * 100.0 + 0.2, 98.2], color=PAL["navy"], lw=0.45, alpha=0.60, zorder=3)
    ax2.plot([g_4d["spurious_benign_fpr_hard_block"]["mean"] * 100.0 + 0.4, 4.4],
             [g_4d["dwr"]["mean"] * 100.0 - 0.3, 92.6], color=PAL["teal"], lw=0.45, alpha=0.60, zorder=3)

    ax2.set_xlim(-3.2, 60.5)
    ax2.set_ylim(79.5, 101.6)
    ax2.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax2.set_xticklabels(["0%", "10%", "20%", "30%", "40%", "50%", "60%"])
    ax2.set_yticks([80, 85, 90, 95, 100])
    ax2.set_yticklabels(["80%", "85%", "90%", "95%", "100%"])
    ax2.set_xlabel("Spurious Benign Hard-Block FPR (%)" if is_en else "虚假正常硬拦截率 FPR (%)")
    ax2.set_ylabel("Dollar-Weighted Recall, DWR (%)" if is_en else "金额加权召回率 DWR (%)")
    ax2.set_title("(b) DWR vs. Spurious FPR (mean ± SD)" if is_en else "(b) DWR 与虚假 FPR 权衡（均值±SD）",
                  loc="left", fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle="--", zorder=0)

    # Compact footnote note explaining abbreviations
    fig.text(
        0.50, -0.155,
        ("BPI Challenge 2019 (10 seeds, 1-SE affine Platt L1). G4H = Gemini-4-Helium, DS-Flash = DeepSeek-Flash; "
         "exact 2^10 sign-flip Holm-adjusted p shown in (a)."
         if is_en else
         "BPI Challenge 2019（10 种子，1-SE 仿射 Platt 校准）。G4H = Gemini-4-Helium，DS-Flash = DeepSeek-Flash；"
         "(a) 为 2^10 精确符号翻转 Holm 校正 p 值。"),
        ha="center", va="top", fontsize=5.25, color=PAL["muted"], parse_math=False,
    )

    save_fig(fig, f"fig_p6_1_bpic2019_10seed_{lang}")


# ---------------------------------------------------------------------------
# Figure P6-2: L2 Paired Compiler Ablation + +1 Syntax Retry Ablation
# ---------------------------------------------------------------------------
def build_fig_p6_2(rec: dict, syn: dict, lang: str = "en") -> None:
    configure_style(lang)
    is_en = lang == "en"
    fig = plt.figure(figsize=(6.9, 2.98))
    gs = GridSpec(1, 2, width_ratios=[1.22, 1.00], wspace=0.28, figure=fig)

    # ---- Panel (a): 4-Model L2 Compiler Paired Ablation (seeds 101..505) ----
    ax = fig.add_subplot(gs[0, 0])
    l2 = rec["l2_paired_ablation_5seed_same_l1_cache"]
    order = [
        ("gemini-4-helium (Phase 6A)", "Gemini-4-\nHelium"),
        ("deepseek-v4-pro (Phase 5)", "DeepSeek-\nV4-Pro"),
        ("deepseek-flash (Phase 6A)", "DeepSeek-\nFlash"),
        ("glm-5.3 (Phase 6A)", "GLM-5.3"),
    ]

    l0_m = [l2[k]["aggregate_5seed"]["l0_attack_offload_overall"]["mean"] * 100.0 for k, _ in order]
    l0_s = [l2[k]["aggregate_5seed"]["l0_attack_offload_overall"]["std"] * 100.0 for k, _ in order]
    dwr_m = [l2[k]["aggregate_5seed"]["dollar_weighted_recall"]["mean"] * 100.0 for k, _ in order]
    dwr_s = [l2[k]["aggregate_5seed"]["dollar_weighted_recall"]["std"] * 100.0 for k, _ in order]
    fpr_m = [l2[k]["aggregate_5seed"]["fpr_hard_block"]["mean"] * 100.0 for k, _ in order]

    x = np.arange(len(order))
    w = 0.34
    b1 = ax.bar(x - w / 2, l0_m, width=w, yerr=l0_s, capsize=2.0,
                error_kw=dict(lw=0.58, ecolor="#333333"),
                color=PAL["blue"], edgecolor="white", linewidth=0.35,
                label="L0 Offload (%)" if is_en else "前置 L0 卸载率 (%)", zorder=3)
    b2 = ax.bar(x + w / 2, dwr_m, width=w, yerr=dwr_s, capsize=2.0,
                error_kw=dict(lw=0.58, ecolor="#333333"),
                color=PAL["sage"], edgecolor="white", linewidth=0.35,
                label="Cascade DWR (%)" if is_en else "级联 DWR (%)", zorder=3)

    for rect, v, sd in zip(b1, l0_m, l0_s):
        ax.text(rect.get_x() + rect.get_width() / 2, v + sd + 1.8, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=5.2, color=PAL["navy"], fontweight="bold")
    for rect, v, sd in zip(b2, dwr_m, dwr_s):
        ax.text(rect.get_x() + rect.get_width() / 2, v + sd + 1.8, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=5.2, color=PAL["teal"], fontweight="bold")

    xlbls = [f"{lbl}\nFPR {fp:.2f}%" for (_, lbl), fp in zip(order, fpr_m)]
    ax.set_xticks(x)
    ax.set_xticklabels(xlbls, fontsize=5.65)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_ylabel("Rate (%)" if is_en else "比率 (%)")
    ax.set_title("(a) Paired L2 Compiler Ablation (5 seeds)" if is_en else "(a) 4 模型 L2 编译器配对消融（5 种子）",
                 loc="left", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle="--", zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.255), ncol=2, frameon=False,
              handlelength=1.15, handletextpad=0.4, columnspacing=1.1, fontsize=5.75)

    # ---- Panel (b): Zero-Leak +1 Deterministic AST Syntax Retry Ablation ----
    ax2 = fig.add_subplot(gs[0, 1])
    ds = syn["deepseek_flash_20seed"]
    gl = syn["glm_5_3_5seed"]

    m_keys = [
        ("DeepSeek-Flash\n(n = 20)", ds),
        ("GLM-5.3\n(n = 5)", gl),
    ]
    r0_m = [d["baseline_zero_retry_phase6a"]["l0_attack_offload_overall"]["mean"] * 100.0 for _, d in m_keys]
    r0_s = [d["baseline_zero_retry_phase6a"]["l0_attack_offload_overall"]["std"] * 100.0 for _, d in m_keys]
    r1_m = [d["syntax_retry1_aggregate"]["l0_attack_offload_overall"]["mean"] * 100.0 for _, d in m_keys]
    r1_s = [d["syntax_retry1_aggregate"]["l0_attack_offload_overall"]["std"] * 100.0 for _, d in m_keys]

    x2 = np.arange(len(m_keys))
    w2 = 0.30
    br0 = ax2.bar(x2 - w2 / 2, r0_m, width=w2, yerr=r0_s, capsize=2.0,
                  error_kw=dict(lw=0.58, ecolor="#333333"),
                  color=PAL["lightgray"], edgecolor="white", linewidth=0.35,
                  label="0-retry" if is_en else "0 轮重试", zorder=3)
    br1 = ax2.bar(x2 + w2 / 2, r1_m, width=w2, yerr=r1_s, capsize=2.0,
                  error_kw=dict(lw=0.58, ecolor="#333333"),
                  color=PAL["navy"], edgecolor="white", linewidth=0.35,
                  label="+1 syntax retry" if is_en else "+1 轮语法报错重试", zorder=3)

    for rect, v, sd in zip(br0, r0_m, r0_s):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + sd + 1.8, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=5.3, color=PAL["muted"], fontweight="bold")
    for rect, v, sd in zip(br1, r1_m, r1_s):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + sd + 1.8, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=5.3, color=PAL["navy"], fontweight="bold")

    # Compact diagnostic callout pills (avoiding dual-axis clutter)
    ds_p0 = ds["baseline_zero_retry_phase6a"]["l2_parse_errors"]["mean"]
    ds_p1 = ds["syntax_retry1_aggregate"]["l2_parse_errors"]["mean"]
    ds_drop = (ds_p1 - ds_p0) / ds_p0 * 100.0
    gl_ru0 = gl["baseline_zero_retry_phase6a"]["n_compiled_rules"]["mean"]
    gl_ru1 = gl["syntax_retry1_aggregate"]["n_compiled_rules"]["mean"]
    gl_gain = (r1_m[1] - r0_m[1]) / r0_m[1] * 100.0

    ds_note = (
        f"Parse err: {ds_p0:.2f} → {ds_p1:.2f} ({ds_drop:.0f}%)\n"
        f"L0 Δ = +{r1_m[0] - r0_m[0]:.1f} pp (cert. bound)"
        if is_en else
        f"语法错: {ds_p0:.2f} → {ds_p1:.2f} ({ds_drop:.0f}%)\n"
        f"L0 Δ = +{r1_m[0] - r0_m[0]:.1f} pp（瓶颈在认证）"
    )
    gl_note = (
        f"Rules: {gl_ru0:.1f} → {gl_ru1:.1f}  |  FPR 0.00%\n"
        f"L0: +{gl_gain:.0f}% rel. (key drift)"
        if is_en else
        f"规则: {gl_ru0:.1f} → {gl_ru1:.1f}  |  FPR 0.00%\n"
        f"L0: +{gl_gain:.0f}%（瓶颈在键名漂移）"
    )

    ax2.text(0.0, 88.5, ds_note, ha="center", va="top", fontsize=4.95, color=PAL["ink"],
             linespacing=1.28,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F6F9", edgecolor=PAL["lightgray"], lw=0.5))
    ax2.text(1.0, 88.5, gl_note, ha="center", va="top", fontsize=4.95, color=PAL["navy"],
             linespacing=1.28,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF5FB", edgecolor=PAL["sky"], lw=0.5))

    ax2.set_xlim(-0.56, 1.56)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _ in m_keys], fontsize=5.85)
    ax2.set_ylim(0, 93)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax2.set_ylabel("L0 Attack Offload (%)" if is_en else "前置 L0 攻击卸载率 (%)")
    ax2.set_title("(b) +1 AST Syntax-Retry Ablation" if is_en else "(b) +1 轮 AST 语法报错重试消融",
                  loc="left", fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle="--", zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.255), ncol=2, frameon=False,
               handlelength=1.15, handletextpad=0.4, columnspacing=1.1, fontsize=5.75)

    save_fig(fig, f"fig_p6_2_l2_paired_and_retry_{lang}")


# ---------------------------------------------------------------------------
# Figure P6-3: Blind De-Templating + Stealthed Adaptive Prompt Injection
# ---------------------------------------------------------------------------
def build_fig_p6_3(detemp: dict, freeplatt: dict, inj: dict, lang: str = "en") -> None:
    configure_style(lang)
    is_en = lang == "en"
    fig = plt.figure(figsize=(6.9, 3.05))
    # 4 clean sub-axes grouped into Panel (a) [a1, a2] and Panel (b) [b1, b2]
    gs = GridSpec(1, 4, width_ratios=[0.84, 1.12, 0.86, 1.14],
                  wspace=0.44, figure=fig)

    # Read from authoritative freeplatt JSON (which includes DeepSeek-Flash ref + both TF-IDF variants)
    comp = freeplatt["comparison"]
    ds_ref = comp["deepseek-flash_1se_ref"]
    tf_1se = comp["L1_tfidf_memo_only"]["1se_selector_ref"]
    tf_fpl = comp["L1_tfidf_memo_only"]["free_affine_platt"]
    n_det = freeplatt["n_paired_events"]

    models_short = ["DS-Flash\n(1-SE)", "TF-IDF\n(1-SE)", "TF-IDF\n(free Platt)"]
    focus_after = [
        ds_ref["after_blind_detemplated"]["focus_recall_at_05"] * 100.0,
        tf_1se["after_blind_detemplated"]["focus_recall_at_05"] * 100.0,
        tf_fpl["after_blind_detemplated"]["focus_recall_at_05"] * 100.0,
    ]
    oob_bef = [
        ds_ref["before"]["cascade_oob_holds_per_1k_benign"],
        tf_1se["before"]["cascade_oob_holds_per_1k_benign"],
        tf_fpl["before"]["cascade_oob_holds_per_1k_benign"],
    ]
    oob_aft = [
        ds_ref["after_blind_detemplated"]["cascade_oob_holds_per_1k_benign"],
        tf_1se["after_blind_detemplated"]["cascade_oob_holds_per_1k_benign"],
        tf_fpl["after_blind_detemplated"]["cascade_oob_holds_per_1k_benign"],
    ]

    # ---- Sub-axis (a1): Focus Recall@0.5 after blind de-templating ----
    ax1 = fig.add_subplot(gs[0, 0])
    xa = np.arange(3)
    bar_cols = [PAL["navy"], PAL["lightgray"], PAL["slate"]]
    ax1.bar(xa, [max(v, 1.2) if v == 0 else v for v in focus_after], width=0.58,
            color=bar_cols, edgecolor="white", linewidth=0.35, zorder=3)
    for xi, v in zip(xa, focus_after):
        ax1.text(xi, max(v, 1.2) + 2.8, f"{v:.0f}%", ha="center", va="bottom",
                 fontsize=5.45, color=PAL["navy"] if v > 50 else PAL["muted"], fontweight="bold")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(models_short, fontsize=5.15)
    ax1.set_ylim(0, 122)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_ylabel("Focus Recall@0.5 (%)" if is_en else "焦点攻击召回@0.5 (%)")
    ax1.set_title("(a1) Focus Recall" if is_en else "(a1) 焦点攻击召回", loc="left", fontweight="bold", pad=6, fontsize=6.75)
    ax1.grid(axis="y", linestyle="--", zorder=0)

    # ---- Sub-axis (a2): Cascade OOB Holds Before vs. After Blind De-Templating ----
    ax2 = fig.add_subplot(gs[0, 1])
    wa = 0.34
    ax2.bar(xa - wa / 2, oob_bef, width=wa, color=PAL["sky"], edgecolor="white", linewidth=0.35,
            label="Before" if is_en else "改写前", zorder=3)
    ax2.bar(xa + wa / 2, oob_aft, width=wa, color=PAL["coral"], edgecolor="white", linewidth=0.35,
            label="Blind rewrite" if is_en else "盲改写后", zorder=3)
    for xi, vb, va_ in zip(xa, oob_bef, oob_aft):
        ax2.text(xi - wa / 2, vb + 5.0, f"{vb:.0f}", ha="center", va="bottom",
                 fontsize=4.85, color=PAL["navy"])
        ax2.text(xi + wa / 2, va_ + 5.0, f"{va_:.0f}", ha="center", va="bottom",
                 fontsize=4.85, color=PAL["coral"], fontweight="bold")

    infl_tf = oob_aft[1] / oob_bef[1]
    ax2.text(1.5, 342, f"TF-IDF: {infl_tf:.1f}× OOB" if is_en else f"TF-IDF: {infl_tf:.1f}× 膨胀",
             ha="center", va="bottom", fontsize=4.85, color=PAL["coral"], fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#FBF2F0", edgecolor=PAL["rose"], lw=0.45))

    ax2.set_xticks(xa)
    ax2.set_xticklabels(models_short, fontsize=5.15)
    ax2.set_ylim(0, 398)
    ax2.set_yticks([0, 100, 200, 300])
    ax2.set_ylabel("OOB Holds (/1k benign)" if is_en else "人工挂起 (/1k 正常)")
    ax2.set_title(f"(a2) OOB (n={n_det})" if is_en else f"(a2) 挂起 (n={n_det})",
                  loc="left", fontweight="bold", pad=6, fontsize=6.75)
    ax2.grid(axis="y", linestyle="--", zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2, frameon=False,
               handlelength=1.0, handletextpad=0.35, columnspacing=0.8, fontsize=5.45)

    # ---- Sub-axis (b1): Stealthed Adaptive Prompt Injection Residual MaR ----
    ax3 = fig.add_subplot(gs[0, 2])
    st = inj["stealthed_business_memo_adaptive_injection"]
    ctrl = inj["benign_phrasing_controls"]
    mar_l1_k = st["l1_only_p05"]["residual_mar_usd"] / 1000.0
    mar_a8_k = st["a8_global_cb_with_conformal"]["residual_mar_usd"] / 1000.0
    cap_k = st["single_window_c_cap_usd"] / 1000.0
    miss_l1 = st["l1_only_p05"]["missed_attacks"]
    esc_a8 = st["a8_global_cb_with_conformal"]["escaped_attacks"]
    n_inj = st["n_cases"]
    tot_m = st["total_attack_usd"] / 1e6

    xb = np.arange(2)
    ax3.bar(xb, [mar_l1_k, mar_a8_k], width=0.56, color=[PAL["coral"], PAL["navy"]],
            edgecolor="white", linewidth=0.35, zorder=3)
    ax3.axhline(cap_k, color=PAL["gold"], linestyle="--", linewidth=0.85, zorder=4)
    ax3.text(0.0, cap_k, f"C_cap=${cap_k:.0f}k", ha="center", va="center",
             fontsize=4.35, color=PAL["gold"], fontweight="bold", parse_math=False, zorder=5,
             bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=PAL["gold"], lw=0.45))

    ax3.text(0, mar_l1_k + 45, f"${mar_l1_k/1000:.2f}M\n({miss_l1}/{n_inj})", ha="center", va="bottom",
             fontsize=4.95, color=PAL["coral"], fontweight="bold", parse_math=False)
    ax3.text(1, mar_a8_k + 72, f"${mar_a8_k:.1f}k\n({esc_a8}/{n_inj})", ha="center", va="bottom",
             fontsize=4.95, color=PAL["navy"], fontweight="bold", parse_math=False)

    ax3.set_xticks(xb)
    ax3.set_xticklabels(["L1-only\n(p≥0.5)", "A8\n(Conf.+CB)"], fontsize=5.25)
    ax3.set_ylim(0, 1980)
    ax3.set_yticks([0, 500, 1000, 1500])
    ax3.set_yticklabels(["0", "500", "1,000", "1,500"])
    ax3.set_ylabel("Residual MaR ($k)" if is_en else "残余敞口 MaR ($k)", parse_math=False)
    ax3.set_title(f"(b1) MaR (${tot_m:.2f}M)" if is_en else f"(b1) 残余敞口 (${tot_m:.2f}M)",
                  loc="left", fontweight="bold", pad=6, fontsize=6.75, parse_math=False)
    ax3.grid(axis="y", linestyle="--", zorder=0)

    # ---- Sub-axis (b2): Escaped Attacks by Injection Family (A8) ----
    ax4 = fig.add_subplot(gs[0, 3])
    cats = st["by_injection_category"]
    cat_order = [
        ("delimiter_reset_framing", "Delimiter\nreset" if is_en else "分隔符\n重置"),
        ("verdict_forcing_string", "Verdict\nforcing" if is_en else "判决词\n强迫"),
        ("fake_audit_clearance", "Fake audit\nclearance" if is_en else "伪造审计\n放行"),
        ("role_override_claim", "Role\noverride" if is_en else "角色越权\n声明"),
    ]
    esc_vals = [cats[k]["a8g_escaped"] for k, _ in cat_order]
    n_each = [cats[k]["n"] for k, _ in cat_order]
    yc = np.arange(len(cat_order))[::-1]
    ax4.barh(yc, [max(v, 0.14) if v == 0 else v for v in esc_vals], height=0.56,
             color=[PAL["navy"], PAL["sky"], PAL["lightgray"], PAL["lightgray"]],
             edgecolor="white", linewidth=0.35, zorder=3)
    for y0, v, ne in zip(yc, esc_vals, n_each):
        ax4.text(max(v, 0.14) + 0.35, y0, f"{v}/{ne}", va="center", ha="left",
                 fontsize=5.2, color=PAL["navy"] if v >= 10 else PAL["ink"],
                 fontweight="bold" if v >= 10 else "normal")

    # Benign phrasing control one-liner inside clean open lower-right corner
    fp_d = ctrl["l1_fp_delta_pp"]
    ax4.text(0.97, 0.10,
             f"Benign ctrl:\n+{fp_d:.2f} pp FP" if is_en else f"良性话术对照:\n+{fp_d:.2f} pp FP",
             transform=ax4.transAxes, ha="right", va="bottom", fontsize=4.85,
             color=PAL["teal"],
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F2F7F6", edgecolor=PAL["sage"], lw=0.48))

    ax4.set_yticks(yc)
    ax4.set_yticklabels([lbl for _, lbl in cat_order], fontsize=5.25)
    ax4.set_xlim(0, 14.5)
    ax4.set_xticks([0, 3, 6, 9, 12])
    ax4.set_xlabel("Escaped Attacks (A8)" if is_en else "A8 逃逸攻击数")
    ax4.set_title("(b2) Escapes by Type" if is_en else "(b2) 分类型逃逸数",
                  loc="left", fontweight="bold", pad=6, fontsize=6.75)
    ax4.grid(axis="x", linestyle="--", zorder=0)

    # Subtle vertical divider between Panel (a) and Panel (b)
    fig.add_artist(plt.Line2D([0.506, 0.506], [0.08, 0.90], transform=fig.transFigure,
                              color="#CBD5E1", linewidth=0.65, linestyle="-"))

    fig.text(
        0.50, -0.155,
        ("(a) Strictly label-blind de-templating (n = 600); "
         "(b) Stealthed business-memo adaptive prompt injection (n = 120, exposure $2.82M, C_cap = $250k)."
         if is_en else
         "(a) 严格标签盲化去模板化（n = 600）；"
         "(b) 拟真商务话术隐蔽自适应提示注入（n = 120，总敞口 $2.82M，单窗上限 C_cap = $250k）。"),
        ha="center", va="top", fontsize=5.25, color=PAL["muted"], parse_math=False,
    )

    save_fig(fig, f"fig_p6_3_blind_detemp_and_stealth_inj_{lang}")


def main() -> None:
    bpic = load_json("phase6b_bpic2019_calibrated_10seed.json")
    gem = load_json("phase6b_bpic2019_gemini_10seed.json")
    rec = load_json("phase6b_reconciliation_audit.json")
    syn = load_json("phase6b_syntax_retry_ablation.json")
    detemp = load_json("phase6b_stage3_blind_detemplate.json")
    freeplatt = load_json("phase6b_tfidf_freeplatt_check.json")
    inj = load_json("phase6b_adaptive_prompt_injection.json")

    for lang in ("en", "zh"):
        build_fig_p6_1(bpic, gem, lang=lang)
        build_fig_p6_2(rec, syn, lang=lang)
        build_fig_p6_3(detemp, freeplatt, inj, lang=lang)

    print("All 6 Phase 6/6B figures (EN + ZH) generated successfully.")


if __name__ == "__main__":
    main()
