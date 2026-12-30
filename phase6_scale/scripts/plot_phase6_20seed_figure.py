#!/usr/bin/env python3
"""Generate Figure P6-6 (V5 terminology, EN + ZH, vector PDF + 420-DPI PNG):
20-seed synthetic main benchmark (48,000 tx) & W4-W8 full L2 outage resilience.

Portable path resolution via ``Path(__file__).resolve().parents[2]``.
All plotted metrics are loaded directly from
``phase6_scale/results/stage1_20seed_and_crossfamily.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_FILE = REPO_ROOT / "phase6_scale" / "results" / "stage1_20seed_and_crossfamily.json"
FIGURES_DIR = REPO_ROOT / "phase5_clean" / "figures"

# Muted low-saturation colorblind-safe solid palette (zero hatches, grayscale-legible)
PAL = {
    "navy": "#1E3A5F",
    "blue": "#2B6CB0",
    "sky": "#8FB8DE",
    "teal": "#2A7B76",
    "sage": "#8DB9A8",
    "gold": "#C68B2C",
    "coral": "#B85A4A",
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
        "grid.linewidth": 0.35,
        "grid.color": PAL["grid"],
        "grid.alpha": 0.85,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.labelsize": 6.75,
        "axes.titlesize": 7.05,
        "legend.fontsize": 5.75,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=420, bbox_inches="tight", pad_inches=0.055)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.055)
    plt.close(fig)
    print(
        f"Saved: {png_path.name} ({png_path.stat().st_size:,} B) + "
        f"{pdf_path.name} ({pdf_path.stat().st_size:,} B)"
    )


def format_sci_p(p_val: float) -> str:
    exp = int(np.floor(np.log10(p_val)))
    mant = p_val / (10.0 ** exp)
    return rf"${mant:.1f}\times 10^{{{exp}}}$"


def build_fig(data: dict, lang: str = "en") -> None:
    configure_style(lang)
    is_en = lang == "en"
    agg = data["aggregate_20seed"]
    n_seeds = data["n_seeds"]
    n_tx = data["n_eval_transactions_total"]

    fig = plt.figure(figsize=(6.85, 3.25))
    gs = GridSpec(1, 3, width_ratios=[1.05, 0.92, 1.32], wspace=0.35, figure=fig)

    # 10 arms grouped: top 7 with L2+L3 cascade, bottom 3 without L2
    arms_top = [
        ("A8_tiered_4d", "A8 (L1+L2+L3-4D)" if is_en else "A8 (L1+L2+L3-4D)", PAL["teal"]),
        ("A8", "A8 (Ours-Full)" if is_en else "A8 (本文完整)", PAL["navy"]),
        ("A_expert_core8_cascade", "Expert core8 (Casc.)" if is_en else "专家 core8 (级联)", PAL["blue"]),
        ("A3", "A3 (Static Casc.)" if is_en else "A3 (静态级联)", PAL["slate"]),
        ("A_enum_plus", "A_enum+ (Casc.)" if is_en else "A_enum+ (级联)", PAL["sky"]),
        ("A5_cross_cascade", "A5 CART43 (Casc.)" if is_en else "A5 CART43 (级联)", PAL["gold"]),
        ("A6", "A6 (No S_cert)" if is_en else "A6 (无认证门禁)", PAL["coral"]),
    ]
    arms_bot = [
        ("A_expert_core8_pure_L0", "Expert core8 (L1-only)" if is_en else "专家 core8 (纯 L1)", PAL["blue"]),
        ("A1_cross", "A1_cross (XGB43)" if is_en else "A1_cross (XGB43)", PAL["slate"]),
        ("A0", "A0 (Static Day-0)" if is_en else "A0 (静态 Day-0)", PAL["lightgray"]),
    ]

    all_arms = arms_top + arms_bot
    # Add subtle extra gap between top 7 and bottom 3
    y_pos = np.array([10.35, 9.35, 8.35, 7.35, 6.35, 5.35, 4.35, 2.70, 1.70, 0.70])
    sep_y = 3.52

    # ---- Panel (a1): DWR (%) horizontal bars ----
    ax_dwr = fig.add_subplot(gs[0, 0])
    dwr_m = np.array([agg[k]["dollar_weighted_recall"]["mean"] * 100.0 for k, _, _ in all_arms])
    dwr_s = np.array([agg[k]["dollar_weighted_recall"]["std"] * 100.0 for k, _, _ in all_arms])
    colors_dwr = [c for _, _, c in all_arms]

    bars_d = ax_dwr.barh(y_pos, dwr_m, height=0.66, color=colors_dwr, edgecolor="white",
                         linewidth=0.35, zorder=3)
    ax_dwr.errorbar(dwr_m, y_pos, xerr=dwr_s, fmt="none", ecolor="#222222",
                    elinewidth=0.55, capsize=1.5, capthick=0.50, zorder=4)
    ax_dwr.axhline(sep_y, color="#94A3B8", linestyle=":", linewidth=0.65, zorder=1)
    ax_dwr.text(2.0, sep_y - 0.16, "No L2" if is_en else "无 L2 语义层",
                ha="left", va="top", fontsize=4.65, color=PAL["muted"], style="italic")

    for y, v, sd, (k, _, _) in zip(y_pos, dwr_m, dwr_s, all_arms):
        is_hl = k in ("A8", "A8_tiered_4d")
        # Place label cleanly inside long bars (>92%) if needed or to the right
        if v >= 88.0:
            ax_dwr.text(v + sd + 2.0, y, f"{v:.1f}%", va="center", ha="left",
                        fontsize=4.9, color=PAL["navy"] if is_hl else PAL["ink"],
                        fontweight="bold" if is_hl else "normal")
        else:
            ax_dwr.text(v + sd + 2.0, y, f"{v:.1f}%", va="center", ha="left",
                        fontsize=4.9, color=PAL["ink"])

    ax_dwr.set_yticks(y_pos)
    ax_dwr.set_yticklabels([lbl for _, lbl, _ in all_arms], fontsize=5.35)
    ax_dwr.get_yticklabels()[1].set_fontweight("bold")
    ax_dwr.get_yticklabels()[1].set_color(PAL["navy"])
    ax_dwr.set_xlim(0, 126)
    ax_dwr.set_ylim(0.0, 11.15)
    ax_dwr.set_xticks([0, 25, 50, 75, 100])
    ax_dwr.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_dwr.set_xlabel("DWR (%)" if is_en else "金额加权召回 DWR (%)")
    ax_dwr.set_title("(a1) 20-Seed DWR" if is_en else "(a1) 20 种子 DWR",
                     loc="left", fontweight="bold", pad=6, fontsize=6.75)
    ax_dwr.grid(axis="x", linestyle="--", zorder=0)

    # ---- Panel (a2): W5 Drift Hard FPR (%) with overall FPR in parens ----
    ax_fpr = fig.add_subplot(gs[0, 1], sharey=ax_dwr)
    w5_m = np.array([agg[k]["wave_5_benign_fpr_hard_block"]["mean"] * 100.0 for k, _, _ in all_arms])
    fpr_all = np.array([agg[k]["fpr_hard_block"]["mean"] * 100.0 for k, _, _ in all_arms])
    bar_cols_fpr = [
        PAL["coral"] if k == "A6" else (PAL["navy"] if k in ("A8", "A8_tiered_4d") else PAL["gold"] if k in ("A5_cross_cascade", "A1_cross") else PAL["sky"])
        for k, _, _ in all_arms
    ]

    ax_fpr.barh(y_pos, np.where(w5_m == 0, 0.45, w5_m), height=0.66,
                color=bar_cols_fpr, edgecolor="white", linewidth=0.35, zorder=3)
    ax_fpr.axhline(sep_y, color="#94A3B8", linestyle=":", linewidth=0.65, zorder=1)

    for y, w5v, afv, (k, _, _) in zip(y_pos, w5_m, fpr_all, all_arms):
        is_hl = k in ("A8", "A8_tiered_4d")
        is_a6 = k == "A6"
        txt = f"{w5v:.2f}%" if w5v == 0 and afv == 0 else f"{w5v:.2f}% ({afv:.2f}%)"
        if is_a6:
            ax_fpr.text(w5v - 1.5, y, txt, va="center", ha="right",
                        fontsize=4.65, color="white", fontweight="bold", zorder=5)
        else:
            ax_fpr.text(max(w5v, 0.45) + 1.3, y, txt, va="center", ha="left",
                        fontsize=4.65,
                        color=PAL["navy"] if is_hl else PAL["ink"],
                        fontweight="bold" if is_hl else "normal")

    ax_fpr.tick_params(axis="y", left=False, labelleft=False)
    ax_fpr.set_xlim(0, 62)
    ax_fpr.set_xticks([0, 15, 30, 45, 60])
    ax_fpr.set_xticklabels(["0%", "15%", "30%", "45%", "60%"])
    ax_fpr.set_xlabel("W5 Drift FPR (all FPR)" if is_en else "W5 漂移误拦 (全程误拦)")
    ax_fpr.set_title("(a2) Hard-Block FPR" if is_en else "(a2) 硬误拦对比",
                     loc="left", fontweight="bold", pad=6, fontsize=6.75)
    ax_fpr.grid(axis="x", linestyle="--", zorder=0)

    # ---- Panel (b): W4-W8 Full L2 Outage Resilience (20 seeds) ----
    ax_out = fig.add_subplot(gs[0, 2])
    out_sum = data["l1_outage_w4_w8_20seed_summary"]
    out_stats = data["l1_outage_w4_w8_20seed_stats"]

    out_arms = [
        ("A9", "A9\n(Post-L2)" if is_en else "A9\n(后置 L2)"),
        ("A8", "A8\n(Pre-L2)" if is_en else "A8\n(前置 L2)"),
        ("A_enum", "A_enum\n(Enum.)" if is_en else "A_enum\n(枚举)"),
        ("A_enum_plus", "A_enum+\n(Enum.+)" if is_en else "A_enum+\n(增强枚举)"),
    ]
    l1_only_m = [out_sum[k]["fail_open_L0_only"]["dwr_mean"] * 100.0 for k, _ in out_arms]
    l1_only_s = [out_sum[k]["fail_open_L0_only"]["dwr_std"] * 100.0 for k, _ in out_arms]
    l1_l3_m = [out_sum[k]["fail_open_L0_plus_CB_global"]["dwr_mean"] * 100.0 for k, _ in out_arms]
    l1_l3_s = [out_sum[k]["fail_open_L0_plus_CB_global"]["dwr_std"] * 100.0 for k, _ in out_arms]
    out_fpr = [out_sum[k]["fail_open_L0_only"]["benign_hard_fpr_mean"] * 100.0 for k, _ in out_arms]

    xb = np.arange(len(out_arms))
    wb = 0.35
    b_l1 = ax_out.bar(xb - wb / 2, l1_only_m, width=wb, yerr=l1_only_s, capsize=1.8,
                      error_kw=dict(lw=0.55, ecolor="#333333"),
                      color=PAL["sky"], edgecolor="white", linewidth=0.35,
                      label="L1-only (L2 down)" if is_en else "仅 L1（L2 宕机）", zorder=3)
    b_l3 = ax_out.bar(xb + wb / 2, l1_l3_m, width=wb, yerr=l1_l3_s, capsize=1.8,
                      error_kw=dict(lw=0.55, ecolor="#333333"),
                      color=PAL["navy"], edgecolor="white", linewidth=0.35,
                      label="L1 + L3 (Global Cap)" if is_en else "L1 + L3（全局限额）", zorder=3)

    for idx_b, (rect, v, sd) in enumerate(zip(b_l1, l1_only_m, l1_only_s)):
        x_off = -0.065 if idx_b >= 2 else 0.0
        ax_out.text(rect.get_x() + rect.get_width() / 2 + x_off, v + sd + 1.5, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=4.55, color=PAL["blue"], fontweight="bold")
    for idx_b, (rect, v, sd) in enumerate(zip(b_l3, l1_l3_m, l1_l3_s)):
        x_off = 0.065 if idx_b >= 2 else 0.0
        ax_out.text(rect.get_x() + rect.get_width() / 2 + x_off, v + sd + 1.5, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=4.55, color=PAL["navy"], fontweight="bold")

    # Significance bracket: A8 vs A9 (L1-only, 20/20 seeds)
    st_a8_a9 = out_stats["A8_vs_A9_fail_open_L0_only"]["delta_dwr"]
    wins = st_a8_a9["wins_a8"]
    p_str = format_sci_p(st_a8_a9["exact_sign_flip_p"])
    yb = 73.5
    ax_out.plot([0.0 - wb / 2, 0.0 - wb / 2, 1.0 - wb / 2, 1.0 - wb / 2],
                [yb - 2.0, yb, yb, yb - 2.0], color=PAL["navy"], linewidth=0.60)
    ax_out.text(0.5 - wb / 2, yb + 1.5,
                f"A8 > A9 ({wins}/{n_seeds} seeds)\np = {p_str}" if is_en else f"A8 > A9（{wins}/{n_seeds} 种子）\np = {p_str}",
                ha="center", va="bottom", fontsize=4.85, color=PAL["navy"],
                fontweight="bold", linespacing=1.22)

    # Note higher outage FPR of enumeration arms cleanly in upper right
    ax_out.text(
        0.98, 0.96,
        ("Pre-L2 enum. higher DWR,\nbut outage FPR 1.55%–1.80%"
         if is_en else
         "枚举前置 DWR 更高，但\n停摆硬误拦 1.55%–1.80%"),
        transform=ax_out.transAxes, ha="right", va="top", fontsize=4.7,
        color=PAL["coral"], linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FBF2F0", edgecolor=PAL["coral"], lw=0.45),
    )

    xlbls = [f"{lbl}\nFPR {fp:.2f}%" for (_, lbl), fp in zip(out_arms, out_fpr)]
    ax_out.set_xticks(xb)
    ax_out.set_xticklabels(xlbls, fontsize=5.25)
    ax_out.set_ylim(0, 88)
    ax_out.set_yticks([0, 20, 40, 60, 80])
    ax_out.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax_out.set_ylabel("W4–W8 Outage DWR (%)" if is_en else "W4–W8 停摆 DWR (%)")
    ax_out.set_title("(b) Full L2 Outage Resilience (20 seeds)" if is_en else "(b) 全量 L2 宕机韧性（20 种子）",
                     loc="left", fontweight="bold", pad=6, fontsize=6.75)
    ax_out.grid(axis="y", linestyle="--", zorder=0)
    ax_out.legend(loc="upper center", bbox_to_anchor=(0.48, -0.235), ncol=2, frameon=False,
                  handlelength=1.1, handletextpad=0.35, columnspacing=0.9, fontsize=5.35)

    # Subtle vertical divider centered cleanly between Panel (a2) and Panel (b)
    div_x = (ax_fpr.get_position().x1 + ax_out.get_position().x0) / 2.0 - 0.025
    fig.add_artist(plt.Line2D([div_x, div_x], [0.06, 0.90], transform=fig.transFigure,
                              color="#CBD5E1", linewidth=0.65, linestyle="-"))

    fig.text(
        0.50, -0.155,
        (f"Synthetic main benchmark ({n_seeds} seeds, {n_tx:,} tx). Error bars show ±SD across seeds; "
         "(a2) reports W5 drift hard FPR with overall hard FPR in parentheses."
         if is_en else
         f"合成主基准（{n_seeds} 种子，共 {n_tx:,} 笔交易）。误差棒为跨种子 ±SD；"
         "(a2) 显示 W5 漂移硬误拦，括号内为全程硬误拦。"),
        ha="center", va="top", fontsize=5.1, color=PAL["muted"], parse_math=False,
    )

    save_fig(fig, f"fig_p6_6_20seed_main_and_outage_v5_{lang}")


def main() -> None:
    data = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    for lang in ("en", "zh"):
        build_fig(data, lang=lang)
    print("Both EN and ZH Figure P6-6 (V5) generated successfully.")


if __name__ == "__main__":
    main()
