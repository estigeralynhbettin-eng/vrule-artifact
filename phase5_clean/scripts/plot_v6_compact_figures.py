#!/usr/bin/env python3
"""Generate compact, flat, zero-duplicate V6 data figures (EN + ZH, vector PDF + 420-DPI PNG).

Portable path resolution via ``Path(__file__).resolve().parents[2]``.
Reads frozen JSON outputs read-only from ``phase6_scale/results/`` and writes solely
new ``*_v6_{en,zh}.{pdf,png}`` files inside ``phase5_clean/figures/``.
No bottom ``fig.text`` footnotes are added; captions are handled cleanly in LaTeX.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "phase6_scale" / "results"
FIGURES_DIR = REPO_ROOT / "phase5_clean" / "figures"

# Low-saturation colorblind-safe solid palette (zero hatches, grayscale-legible)
PAL = {
    "navy": "#1E3A5F",
    "blue": "#2B6CB0",
    "sky": "#8FB8DE",
    "teal": "#2A7B76",
    "sage": "#8DB9A8",
    "gold": "#C68B2C",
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
        "axes.linewidth": 0.48,
        "axes.edgecolor": "#333333",
        "grid.linewidth": 0.34,
        "grid.color": PAL["grid"],
        "grid.alpha": 0.85,
        "xtick.major.width": 0.44,
        "ytick.major.width": 0.44,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.labelsize": 6.6,
        "axes.titlesize": 6.9,
        "legend.fontsize": 5.65,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=420, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(
        f"Saved: {png_path.name} ({png_path.stat().st_size:,} B) + "
        f"{pdf_path.name} ({pdf_path.stat().st_size:,} B)"
    )


def format_sci_p(p_val: float) -> str:
    exp = int(np.floor(np.log10(p_val)))
    mant = p_val / (10.0 ** exp)
    return rf"${mant:.1f}\times 10^{{{exp}}}$"


# ---------------------------------------------------------------------------
# 1. fig_p6_6_20seed_outage_v6_{zh,en}: flat 2-panel W4-W8 full L2 outage
#    (ZERO duplication with Main Table 5!)
# ---------------------------------------------------------------------------
def build_fig_p6_6_outage(data: dict, lang: str = "en") -> None:
    configure_style(lang)
    is_en = lang == "en"
    out_sum = data["l1_outage_w4_w8_20seed_summary"]
    out_stats = data["l1_outage_w4_w8_20seed_stats"]
    n_seeds = data["n_seeds"]

    fig = plt.figure(figsize=(6.9, 1.92))
    gs = GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.38, figure=fig)

    arms = [
        ("A9", "Post-L2\n(A9)" if is_en else "后置补丁\n(A9)"),
        ("A8", "VRULE\n(Pre-L2)" if is_en else "VRULE\n(前置)"),
        ("A_enum", "Enum.\n(A_enum)" if is_en else "枚举搜索\n(A_enum)"),
        ("A_enum_plus", "Enum.+\n(A_enum+)" if is_en else "增强枚举\n(A_enum+)"),
    ]
    l1_dwr_m = [out_sum[k]["fail_open_L0_only"]["dwr_mean"] * 100.0 for k, _ in arms]
    l1_dwr_s = [out_sum[k]["fail_open_L0_only"]["dwr_std"] * 100.0 for k, _ in arms]
    l3_dwr_m = [out_sum[k]["fail_open_L0_plus_CB_global"]["dwr_mean"] * 100.0 for k, _ in arms]
    l3_dwr_s = [out_sum[k]["fail_open_L0_plus_CB_global"]["dwr_std"] * 100.0 for k, _ in arms]
    l1_mar = [out_sum[k]["fail_open_L0_only"]["mar_mean_usd"] / 1e6 for k, _ in arms]
    l3_mar = [out_sum[k]["fail_open_L0_plus_CB_global"]["mar_mean_usd"] / 1e6 for k, _ in arms]
    out_fpr = [out_sum[k]["fail_open_L0_only"]["benign_hard_fpr_mean"] * 100.0 for k, _ in arms]

    # ---- Panel (a): Outage DWR (%) ----
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(arms))
    w = 0.34
    b1 = ax1.bar(
        x - w / 2, l1_dwr_m, width=w, yerr=l1_dwr_s, capsize=1.6,
        error_kw=dict(lw=0.50, ecolor="#333333"),
        color=PAL["sky"], edgecolor="white", linewidth=0.35,
        label="L1-only" if is_en else "仅 L1", zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2, l3_dwr_m, width=w, yerr=l3_dwr_s, capsize=1.6,
        error_kw=dict(lw=0.50, ecolor="#333333"),
        color=PAL["navy"], edgecolor="white", linewidth=0.35,
        label="L1 + Global L3" if is_en else "L1 + 全局限额", zorder=3,
    )
    for i, (r, v, sd) in enumerate(zip(b1, l1_dwr_m, l1_dwr_s)):
        dx = -0.04 if i >= 2 else 0.0
        ax1.text(r.get_x() + r.get_width() / 2 + dx, v + sd + 1.8, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=5.0, color=PAL["blue"], fontweight="bold")
    for i, (r, v, sd) in enumerate(zip(b2, l3_dwr_m, l3_dwr_s)):
        dx = 0.04 if i >= 2 else 0.0
        ax1.text(r.get_x() + r.get_width() / 2 + dx, v + sd + 1.8, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=5.0, color=PAL["navy"], fontweight="bold")

    st = out_stats["A8_vs_A9_fail_open_L0_only"]["delta_dwr"]
    p_str = format_sci_p(st["exact_sign_flip_p"])
    yb = 73.0
    ax1.plot([0.0 - w / 2, 0.0 - w / 2, 1.0 - w / 2, 1.0 - w / 2],
             [yb - 2.2, yb, yb, yb - 2.2], color=PAL["navy"], lw=0.55)
    ax1.text(0.5 - w / 2, yb + 1.6,
             f"VRULE > A9 ({st['wins_a8']}/{n_seeds})\np = {p_str}",
             ha="center", va="bottom", fontsize=4.85, color=PAL["navy"],
             fontweight="bold", linespacing=1.15)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in arms], fontsize=5.65)
    ax1.get_xticklabels()[1].set_fontweight("bold")
    ax1.get_xticklabels()[1].set_color(PAL["navy"])
    ax1.set_ylim(0, 91)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax1.set_ylabel("Outage DWR (%)" if is_en else "停摆金额拦截率 (%)")
    ax1.set_title("(a) W4–W8 Full L2 Outage DWR" if is_en else "(a) W4–W8 宕机金额拦截率",
                  loc="left", fontweight="bold", pad=4.5)
    ax1.grid(axis="y", linestyle="--", zorder=0)

    # ---- Panel (b): Horizontal Outage Residual MaR ($M) & Hard FPR ----
    ax2 = fig.add_subplot(gs[0, 1])
    y = np.arange(len(arms))[::-1]
    h = 0.34
    r1 = ax2.barh(y + h / 2, l1_mar, height=h, color=PAL["sky"], edgecolor="white",
                  linewidth=0.35, label="L1-only" if is_en else "仅 L1", zorder=3)
    r2 = ax2.barh(y - h / 2, l3_mar, height=h, color=PAL["navy"], edgecolor="white",
                  linewidth=0.35, label="L1 + Global L3" if is_en else "L1 + 全局限额", zorder=3)

    for rect, v in zip(r1, l1_mar):
        ax2.text(v + 0.04, rect.get_y() + rect.get_height() / 2, f"${v:.2f}M",
                 va="center", ha="left", fontsize=4.95, color=PAL["blue"], parse_math=False)
    for rect, v in zip(r2, l3_mar):
        ax2.text(v + 0.04, rect.get_y() + rect.get_height() / 2, f"${v:.2f}M",
                 va="center", ha="left", fontsize=4.95, color=PAL["navy"],
                 fontweight="bold", parse_math=False)

    y_lbls = [
        f"{lbl.replace(chr(10), ' ')}\nFPR {fp:.2f}%"
        for (_, lbl), fp in zip(arms, out_fpr)
    ]
    ax2.set_yticks(y)
    ax2.set_yticklabels(y_lbls, fontsize=5.35)
    ax2.get_yticklabels()[1].set_fontweight("bold")
    ax2.get_yticklabels()[1].set_color(PAL["navy"])
    ax2.set_xlim(0, 2.76)
    ax2.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax2.set_xticklabels(["0", "0.5", "1.0", "1.5", "2.0", "2.5"])
    ax2.set_xlabel("Residual MaR ($M)" if is_en else "残余风险金额 ($M)", parse_math=False)
    ax2.set_title("(b) Residual MaR & Outage FPR" if is_en else "(b) 停摆残余风险与硬误拦",
                  loc="left", fontweight="bold", pad=4.5)
    ax2.grid(axis="x", linestyle="--", zorder=0)

    # Single shared legend centered below both panels
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.50, -0.095),
               ncol=2, frameon=False, handlelength=1.15, handletextpad=0.45,
               columnspacing=1.6, fontsize=5.8)

    save_fig(fig, f"fig_p6_6_20seed_outage_v6_{lang}")


# ---------------------------------------------------------------------------
# 2. fig_p6_1_bpic2019_10seed_v6_{zh,en}: flat 2-panel BPIC 2019 drift
# ---------------------------------------------------------------------------
def build_fig_p6_1(bpic: dict, gem: dict, lang: str = "en") -> None:
    configure_style(lang)
    is_en = lang == "en"
    agg = bpic["aggregate_10seed"]
    g_glob = gem["A8_gemini_4_helium_global_cb_10seed"]
    g_4d = gem["A8_gemini_4_helium_tiered_4d_10seed"]
    g_stats = gem["exact_2pow10_stats_gemini_vs_baselines"]

    fig = plt.figure(figsize=(6.9, 2.08))
    gs = GridSpec(1, 2, width_ratios=[1.16, 1.00], wspace=0.47, figure=fig)

    arm_specs = [
        ("Expert core8 (Casc.)" if is_en else "专家 core8 (级联)", agg["A_expert_core8_cascade"], "base"),
        ("A3 (Static Casc.)" if is_en else "静态级联 (A3)", agg["A3"], "base"),
        ("VRULE-4D (G4H)", g_4d, "ours_4d"),
        ("VRULE (G4H)", g_glob, "ours"),
        ("VRULE (DS-Flash)", agg["A8"], "ds"),
        ("Expert strict (Casc.)" if is_en else "严苛专家 (级联)", agg["A_expert_strict_cascade"], "exp"),
        ("A_enum+ (Enum.+)" if is_en else "增强枚举 (A_enum+)", agg["A_enum_plus"], "enum"),
        ("A_enum (Enum.)" if is_en else "枚举搜索 (A_enum)", agg["A_enum"], "enum"),
        ("A5 (CART43)", agg["A5_cross_cascade"], "tree"),
    ]

    ax = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(arm_specs))[::-1]
    fpr_vals = np.array([s[1]["spurious_benign_fpr_hard_block"]["mean"] * 100.0 for s in arm_specs])
    oob_vals = np.array([s[1]["oob_holds_per_1k_clean_benign"]["mean"] / 10.0 for s in arm_specs])
    totals = fpr_vals + oob_vals

    bar_h = 0.66
    ax.barh(y_pos, fpr_vals, height=bar_h, color=PAL["coral"], edgecolor="white",
            linewidth=0.30, label="Spurious Hard Block (%)" if is_en else "虚假正常硬拦 (%)", zorder=3)
    ax.barh(y_pos, oob_vals, left=fpr_vals, height=bar_h, color=PAL["sky"], edgecolor="white",
            linewidth=0.30, label="OOB Hold (%)" if is_en else "人工挂起 (%)", zorder=3)

    idx_g = 3
    ax.barh([y_pos[idx_g]], [totals[idx_g]], height=bar_h + 0.04, fill=False,
            edgecolor=PAL["navy"], linewidth=0.80, zorder=4)

    for y, fpr_v, tot_v, spec in zip(y_pos, fpr_vals, totals, arm_specs):
        is_hl = spec[2] in ("ours", "ours_4d")
        ax.text(tot_v + 0.9, y, f"FPR {fpr_v:.2f}%", va="center", ha="left",
                fontsize=4.95, color=PAL["navy"] if is_hl else PAL["ink"],
                fontweight="bold" if is_hl else "normal")

    p_holm_enum = g_stats["A8_gemini_vs_A_enum"]["delta_spurious_benign_fpr_hard_block"]["p_holm"]
    r_low = agg["A_enum_plus"]["spurious_benign_fpr_hard_block"]["mean"] / g_glob["spurious_benign_fpr_hard_block"]["mean"]
    r_high = agg["A5_cross_cascade"]["spurious_benign_fpr_hard_block"]["mean"] / g_glob["spurious_benign_fpr_hard_block"]["mean"]

    bx = 71.5
    y_top_br, y_bot_br = y_pos[6], y_pos[8]
    ax.plot([bx, bx + 1.4, bx + 1.4, bx], [y_top_br, y_top_br, y_bot_br, y_bot_br],
            color=PAL["navy"], linewidth=0.58, clip_on=False)
    br_txt = (
        f"vs. VRULE(G4H):\n{r_low:.1f}×–{r_high:.1f}× FPR\n" + r"$p_{\mathrm{h}}$=" + f"{p_holm_enum:.4f}"
        if is_en else
        f"较 VRULE(G4H):\n{r_low:.1f}×–{r_high:.1f}× FPR\n" + r"$p_{\mathrm{h}}$=" + f"{p_holm_enum:.4f}"
    )
    ax.text(bx + 2.2, (y_top_br + y_bot_br) / 2.0, br_txt, va="center", ha="left",
            fontsize=4.55, color=PAL["navy"], linespacing=1.18, clip_on=False)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[0] for s in arm_specs], fontsize=5.35)
    ax.get_yticklabels()[idx_g].set_fontweight("bold")
    ax.get_yticklabels()[idx_g].set_color(PAL["navy"])
    ax.set_xlim(0, 76.0)
    ax.set_xticks([0, 15, 30, 45, 60, 75])
    ax.set_xticklabels(["0%", "15%", "30%", "45%", "60%", "75%"])
    ax.set_xlabel("Total Benign Disruption (%)" if is_en else "总业务打扰率 (%)")
    ax.set_title("(a) Total Benign Disruption (10 seeds)" if is_en else "(a) 总业务打扰率构成（10 种子）",
                 loc="left", fontweight="bold", pad=4.5)
    ax.grid(axis="x", linestyle="--", zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, frameon=False,
              handlelength=1.1, handletextpad=0.35, columnspacing=1.0, fontsize=5.45)

    # ---- Panel (b): DWR vs Spurious FPR scatter ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(95.0, color=PAL["teal"], linestyle="--", linewidth=0.68, alpha=0.80, zorder=1)
    ax2.text(23.5, 95.5, "Target DWR ≥ 95%" if is_en else "预注册目标 ≥ 95%",
             ha="center", va="bottom", fontsize=4.65, color=PAL["teal"],
             bbox=dict(facecolor="white", edgecolor="none", pad=0.10, alpha=0.85))
    ax2.add_patch(mpatches.Rectangle((-2.5, 94.5), 11.5, 6.2, facecolor=PAL["sage"],
                                     edgecolor="none", alpha=0.18, zorder=0))

    scatter_meta = {
        "base": (PAL["slate"], "o", 22),
        "ours": (PAL["navy"], "*", 74),
        "ours_4d": (PAL["teal"], "D", 28),
        "ds": (PAL["blue"], "s", 24),
        "exp": (PAL["gold"], "^", 28),
        "enum": (PAL["coral"], "P", 28),
        "tree": (PAL["muted"], "v", 28),
    }
    lbl_pos = {
        "core8": (1.6, 98.8, "left", "center"),
        "A3": (1.8, 83.8, "left", "center"),
        "VRULE-4D\n(G4H)": (5.8, 92.4, "left", "top"),
        "VRULE (G4H)": (13.6, 98.5, "left", "center"),
        "VRULE\n(DS-Flash)": (16.8, 90.6, "left", "center"),
        "strict": (34.0, 99.1, "right", "center"),
        "A_enum+": (42.8, 98.9, "center", "bottom"),
        "A_enum": (45.2, 91.6, "center", "top"),
        "A5 (CART43)": (50.0, 88.6, "center", "top"),
    }
    short_names = [
        "core8", "A3", "VRULE-4D\n(G4H)", "VRULE (G4H)", "VRULE\n(DS-Flash)",
        "strict", "A_enum+", "A_enum", "A5 (CART43)",
    ]

    for spec, slbl in zip(arm_specs, short_names):
        d = spec[1]
        xm = d["spurious_benign_fpr_hard_block"]["mean"] * 100.0
        xs = d["spurious_benign_fpr_hard_block"]["std"] * 100.0
        ym = d["dwr"]["mean"] * 100.0
        ys = d["dwr"]["std"] * 100.0
        col, mk, sz = scatter_meta[spec[2]]
        ax2.errorbar(xm, ym, xerr=xs, yerr=ys, fmt="none", ecolor=col, elinewidth=0.55,
                     capsize=1.5, capthick=0.50, alpha=0.72, zorder=2)
        ax2.scatter([xm], [ym], s=sz, color=col, marker=mk, edgecolor="white",
                    linewidths=0.40, zorder=5 if spec[2] == "ours" else 4)
        is_hl = spec[2] == "ours"
        tx, ty, ha, va = lbl_pos[slbl]
        txt = f"{slbl}\n({xm:.2f}%, {ym:.2f}%)" if is_hl else slbl
        ax2.text(tx, ty, txt, ha=ha, va=va, fontsize=4.75,
                 color=PAL["navy"] if is_hl else PAL["ink"],
                 fontweight="bold" if is_hl else "normal",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.10, alpha=0.84), zorder=6)

    ax2.plot([g_glob["spurious_benign_fpr_hard_block"]["mean"] * 100.0 + 0.8, 13.2],
             [g_glob["dwr"]["mean"] * 100.0 + 0.25, 98.5], color=PAL["navy"], lw=0.42, alpha=0.60, zorder=3)
    ax2.plot([g_4d["spurious_benign_fpr_hard_block"]["mean"] * 100.0 + 0.4, 5.5],
             [g_4d["dwr"]["mean"] * 100.0 - 0.3, 92.4], color=PAL["teal"], lw=0.42, alpha=0.60, zorder=3)

    ax2.set_xlim(-3.2, 60.5)
    ax2.set_ylim(79.5, 101.8)
    ax2.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax2.set_xticklabels(["0%", "10%", "20%", "30%", "40%", "50%", "60%"])
    ax2.set_yticks([80, 85, 90, 95, 100])
    ax2.set_yticklabels(["80%", "85%", "90%", "95%", "100%"])
    ax2.set_xlabel("Spurious Hard-Block FPR (%)" if is_en else "虚假正常硬拦截率 (%)")
    ax2.set_ylabel("DWR (%)" if is_en else "金额加权召回率 (%)")
    ax2.set_title("(b) DWR vs. Spurious FPR" if is_en else "(b) 召回率与误拦率权衡",
                  loc="left", fontweight="bold", pad=4.5)
    ax2.grid(axis="y", linestyle="--", zorder=0)

    save_fig(fig, f"fig_p6_1_bpic2019_10seed_v6_{lang}")


# ---------------------------------------------------------------------------
# 3. fig_p6_3_stealth_inj_v6_{zh,en}: ultra-flat 2-panel stealth injection
#    (ZERO duplication with Main Table 6 Part A blind de-templating!)
# ---------------------------------------------------------------------------
def build_fig_p6_3_stealth(inj: dict, lang: str = "en") -> None:
    configure_style(lang)
    is_en = lang == "en"
    st = inj["stealthed_business_memo_adaptive_injection"]
    ctrl = inj["benign_phrasing_controls"]

    mar_l2_k = st["l1_only_p05"]["residual_mar_usd"] / 1000.0
    mar_vr_k = st["a8_global_cb_with_conformal"]["residual_mar_usd"] / 1000.0
    cap_k = st["single_window_c_cap_usd"] / 1000.0
    miss_l2 = st["l1_only_p05"]["missed_attacks"]
    esc_vr = st["a8_global_cb_with_conformal"]["escaped_attacks"]
    n_inj = st["n_cases"]
    tot_m = st["total_attack_usd"] / 1e6

    fig = plt.figure(figsize=(6.8, 1.72))
    gs = GridSpec(1, 2, width_ratios=[1.02, 1.08], wspace=0.40, figure=fig)

    # ---- Panel (a): Residual MaR ($k) horizontal bars ----
    ax1 = fig.add_subplot(gs[0, 0])
    yb = np.array([1.0, 0.0])
    bars = ax1.barh(yb, [mar_l2_k, mar_vr_k], height=0.52,
                    color=[PAL["coral"], PAL["navy"]], edgecolor="white", linewidth=0.35, zorder=3)
    ax1.axvline(cap_k, color=PAL["gold"], linestyle="--", linewidth=0.85, zorder=4)
    ax1.text(cap_k + 25, 1.41, f"1h Cap ${cap_k:.0f}k" if is_en else f"单窗上限 ${cap_k:.0f}k",
             ha="left", va="center", fontsize=4.85, color=PAL["gold"], fontweight="bold",
             parse_math=False, bbox=dict(facecolor="white", edgecolor="none", pad=0.08))

    ax1.text(mar_l2_k + 32, 1.0, f"${mar_l2_k/1000:.2f}M ({miss_l2}/{n_inj})",
             va="center", ha="left", fontsize=5.2, color=PAL["coral"],
             fontweight="bold", parse_math=False)
    ax1.text(mar_vr_k + 38, 0.0, f"${mar_vr_k:.1f}k ({esc_vr}/{n_inj})",
             va="center", ha="left", fontsize=5.2, color=PAL["navy"],
             fontweight="bold", parse_math=False)

    ax1.set_yticks(yb)
    ax1.set_yticklabels(
        ["L2-only\n(p ≥ 0.5)", "VRULE\n(Conf.+L3)"] if is_en else ["仅 L2\n(p ≥ 0.5)", "VRULE\n(共形+限额)"],
        fontsize=5.8,
    )
    ax1.get_yticklabels()[1].set_fontweight("bold")
    ax1.get_yticklabels()[1].set_color(PAL["navy"])
    ax1.set_ylim(-0.55, 1.62)
    ax1.set_xlim(0, 2120)
    ax1.set_xticks([0, 500, 1000, 1500, 2000])
    ax1.set_xticklabels(["0", "500", "1,000", "1,500", "2,000"])
    ax1.set_xlabel("Cumulative Residual MaR ($k)" if is_en else "跨窗口累计残余敞口 ($k)", parse_math=False)
    ax1.set_title(
        f"(a) Stealth Injection MaR (${tot_m:.2f}M)" if is_en else f"(a) 隐蔽注入残余敞口 (${tot_m:.2f}M)",
        loc="left", fontweight="bold", pad=4.5, parse_math=False,
    )
    ax1.grid(axis="x", linestyle="--", zorder=0)

    # ---- Panel (b): Escapes by Injection Family ----
    ax2 = fig.add_subplot(gs[0, 1])
    cats = st["by_injection_category"]
    cat_order = [
        ("delimiter_reset_framing", "Delimiter reset" if is_en else "分隔符重置"),
        ("verdict_forcing_string", "Verdict forcing" if is_en else "判决词强迫"),
        ("fake_audit_clearance", "Fake audit clearance" if is_en else "伪造审计放行"),
        ("role_override_claim", "Role override" if is_en else "角色越权声明"),
    ]
    esc_vals = [cats[k]["a8g_escaped"] for k, _ in cat_order]
    n_each = [cats[k]["n"] for k, _ in cat_order]
    yc = np.arange(len(cat_order))[::-1]
    ax2.barh(yc, [max(v, 0.14) if v == 0 else v for v in esc_vals], height=0.56,
             color=[PAL["navy"], PAL["sky"], PAL["lightgray"], PAL["lightgray"]],
             edgecolor="white", linewidth=0.35, zorder=3)
    for y0, v, ne in zip(yc, esc_vals, n_each):
        ax2.text(max(v, 0.14) + 0.30, y0, f"{v}/{ne}", va="center", ha="left",
                 fontsize=5.25, color=PAL["navy"] if v >= 10 else PAL["ink"],
                 fontweight="bold" if v >= 10 else "normal")

    fp_d = ctrl["l1_fp_delta_pp"]
    ax2.text(
        0.97, 0.12,
        f"Benign ctrl: +{fp_d:.2f} pp FP" if is_en else f"良性话术对照: +{fp_d:.2f} pp FP",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=4.9,
        color=PAL["teal"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F2F7F6", edgecolor=PAL["sage"], lw=0.45),
    )

    ax2.set_yticks(yc)
    ax2.set_yticklabels([lbl for _, lbl in cat_order], fontsize=5.65)
    ax2.set_xlim(0, 14.5)
    ax2.set_xticks([0, 3, 6, 9, 12])
    ax2.set_xlabel("Escaped Attacks (VRULE)" if is_en else "VRULE 逃逸攻击数")
    ax2.set_title("(b) Escapes by Injection Type" if is_en else "(b) 分类型逃逸数",
                  loc="left", fontweight="bold", pad=4.5)
    ax2.grid(axis="x", linestyle="--", zorder=0)

    save_fig(fig, f"fig_p6_3_stealth_inj_v6_{lang}")


# ---------------------------------------------------------------------------
# 4. fig_p6_2_l2_paired_and_retry_v6_{zh,en}: flat Supp Fig S3
# ---------------------------------------------------------------------------
def build_fig_p6_2_retry(rec: dict, syn: dict, lang: str = "en") -> None:
    configure_style(lang)
    is_en = lang == "en"
    fig = plt.figure(figsize=(6.9, 2.02))
    gs = GridSpec(1, 2, width_ratios=[1.20, 1.02], wspace=0.28, figure=fig)

    # ---- Panel (a): 4-Model Paired Off-Path Compiler Ablation ----
    ax = fig.add_subplot(gs[0, 0])
    l2 = rec["l2_paired_ablation_5seed_same_l1_cache"]
    order = [
        ("gemini-4-helium (Phase 6A)", "Gemini-4-\nHelium"),
        ("deepseek-v4-pro (Phase 5)", "DeepSeek-\nV4-Pro"),
        ("deepseek-flash (Phase 6A)", "DeepSeek-\nFlash"),
        ("glm-5.3 (Phase 6A)", "GLM-5.3"),
    ]
    l1_m = [l2[k]["aggregate_5seed"]["l0_attack_offload_overall"]["mean"] * 100.0 for k, _ in order]
    l1_s = [l2[k]["aggregate_5seed"]["l0_attack_offload_overall"]["std"] * 100.0 for k, _ in order]
    dwr_m = [l2[k]["aggregate_5seed"]["dollar_weighted_recall"]["mean"] * 100.0 for k, _ in order]
    dwr_s = [l2[k]["aggregate_5seed"]["dollar_weighted_recall"]["std"] * 100.0 for k, _ in order]
    fpr_m = [l2[k]["aggregate_5seed"]["fpr_hard_block"]["mean"] * 100.0 for k, _ in order]

    x = np.arange(len(order))
    w = 0.34
    b1 = ax.bar(x - w / 2, l1_m, width=w, yerr=l1_s, capsize=1.6,
                error_kw=dict(lw=0.50, ecolor="#333333"),
                color=PAL["blue"], edgecolor="white", linewidth=0.35,
                label="L1 Offload (%)" if is_en else "L1 前置卸载率 (%)", zorder=3)
    b2 = ax.bar(x + w / 2, dwr_m, width=w, yerr=dwr_s, capsize=1.6,
                error_kw=dict(lw=0.50, ecolor="#333333"),
                color=PAL["sage"], edgecolor="white", linewidth=0.35,
                label="Cascade DWR (%)" if is_en else "级联 DWR (%)", zorder=3)

    for r, v, sd in zip(b1, l1_m, l1_s):
        ax.text(r.get_x() + r.get_width() / 2, v + sd + 1.8, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=4.85, color=PAL["navy"], fontweight="bold")
    for r, v, sd in zip(b2, dwr_m, dwr_s):
        ax.text(r.get_x() + r.get_width() / 2, v + sd + 1.8, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=4.85, color=PAL["teal"], fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\nFPR {fp:.2f}%" for (_, lbl), fp in zip(order, fpr_m)], fontsize=5.2)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Rate (%)" if is_en else "比率 (%)")
    ax.set_title("(a) Paired Compiler Ablation (5 seeds)" if is_en else "(a) 4 模型旁路编译器配对消融（5 种子）",
                 loc="left", fontweight="bold", pad=4.5)
    ax.grid(axis="y", linestyle="--", zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), ncol=2, frameon=False,
              handlelength=1.1, handletextpad=0.35, columnspacing=1.0, fontsize=5.45)

    # ---- Panel (b): +1 AST Syntax-Retry Ablation ----
    ax2 = fig.add_subplot(gs[0, 1])
    ds = syn["deepseek_flash_20seed"]
    gl = syn["glm_5_3_5seed"]
    m_keys = [("DeepSeek-Flash\n(n = 20)", ds), ("GLM-5.3\n(n = 5)", gl)]
    r0_m = [d["baseline_zero_retry_phase6a"]["l0_attack_offload_overall"]["mean"] * 100.0 for _, d in m_keys]
    r0_s = [d["baseline_zero_retry_phase6a"]["l0_attack_offload_overall"]["std"] * 100.0 for _, d in m_keys]
    r1_m = [d["syntax_retry1_aggregate"]["l0_attack_offload_overall"]["mean"] * 100.0 for _, d in m_keys]
    r1_s = [d["syntax_retry1_aggregate"]["l0_attack_offload_overall"]["std"] * 100.0 for _, d in m_keys]

    x2 = np.arange(len(m_keys))
    w2 = 0.28
    br0 = ax2.bar(x2 - w2 / 2, r0_m, width=w2, yerr=r0_s, capsize=1.6,
                  error_kw=dict(lw=0.50, ecolor="#333333"),
                  color=PAL["lightgray"], edgecolor="white", linewidth=0.35,
                  label="0-retry" if is_en else "0 轮重试", zorder=3)
    br1 = ax2.bar(x2 + w2 / 2, r1_m, width=w2, yerr=r1_s, capsize=1.6,
                  error_kw=dict(lw=0.50, ecolor="#333333"),
                  color=PAL["navy"], edgecolor="white", linewidth=0.35,
                  label="+1 syntax retry" if is_en else "+1 轮语法报错重试", zorder=3)

    for r, v, sd in zip(br0, r0_m, r0_s):
        ax2.text(r.get_x() + r.get_width() / 2, v + sd + 1.8, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=4.95, color=PAL["muted"], fontweight="bold")
    for r, v, sd in zip(br1, r1_m, r1_s):
        ax2.text(r.get_x() + r.get_width() / 2, v + sd + 1.8, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=4.95, color=PAL["navy"], fontweight="bold")

    ds_p0 = ds["baseline_zero_retry_phase6a"]["l2_parse_errors"]["mean"]
    ds_p1 = ds["syntax_retry1_aggregate"]["l2_parse_errors"]["mean"]
    ds_drop = (ds_p1 - ds_p0) / ds_p0 * 100.0
    gl_ru0 = gl["baseline_zero_retry_phase6a"]["n_compiled_rules"]["mean"]
    gl_ru1 = gl["syntax_retry1_aggregate"]["n_compiled_rules"]["mean"]
    gl_gain = (r1_m[1] - r0_m[1]) / r0_m[1] * 100.0

    ax2.text(
        0.0, 95.0,
        f"Err {ds_p0:.1f}→{ds_p1:.1f} ({ds_drop:.0f}%)\nCert. bound"
        if is_en else f"错 {ds_p0:.1f}→{ds_p1:.1f} ({ds_drop:.0f}%)\n瓶颈在认证",
        ha="center", va="top", fontsize=4.65, color=PAL["ink"], linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F4F6F9", edgecolor=PAL["lightgray"], lw=0.45),
    )
    ax2.text(
        1.0, 95.0,
        f"Rules {gl_ru0:.1f}→{gl_ru1:.1f} (+{gl_gain:.0f}%)\nFPR 0.00% (key drift)"
        if is_en else f"规则 {gl_ru0:.1f}→{gl_ru1:.1f} (+{gl_gain:.0f}%)\n零误拦（键名漂移）",
        ha="center", va="top", fontsize=4.65, color=PAL["navy"], linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#EFF5FB", edgecolor=PAL["sky"], lw=0.45),
    )

    ax2.set_xlim(-0.56, 1.56)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _ in m_keys], fontsize=5.45)
    ax2.set_ylim(0, 100)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_ylabel("L1 Offload (%)" if is_en else "L1 攻击卸载率 (%)")
    ax2.set_title("(b) +1 AST Syntax-Retry Ablation" if is_en else "(b) +1 轮语法重试消融",
                  loc="left", fontweight="bold", pad=4.5)
    ax2.grid(axis="y", linestyle="--", zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), ncol=2, frameon=False,
               handlelength=1.1, handletextpad=0.35, columnspacing=1.0, fontsize=5.45)

    save_fig(fig, f"fig_p6_2_l2_paired_and_retry_v6_{lang}")


def main() -> None:
    s1 = load_json("stage1_20seed_and_crossfamily.json")
    bpic = load_json("phase6b_bpic2019_calibrated_10seed.json")
    gem = load_json("phase6b_bpic2019_gemini_10seed.json")
    inj = load_json("phase6b_adaptive_prompt_injection.json")
    rec = load_json("phase6b_reconciliation_audit.json")
    syn = load_json("phase6b_syntax_retry_ablation.json")

    for lang in ("en", "zh"):
        build_fig_p6_6_outage(s1, lang=lang)
        build_fig_p6_1(bpic, gem, lang=lang)
        build_fig_p6_3_stealth(inj, lang=lang)
        build_fig_p6_2_retry(rec, syn, lang=lang)

    print("All 8 compact V6 data figures (EN + ZH) generated cleanly.")


if __name__ == "__main__":
    main()
