import argparse
import os
from decimal import ROUND_HALF_UP, Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results/wave2")
parser.add_argument("--out", default="figures/out/article")
parser.add_argument("--only", nargs="*", default=None)
args = parser.parse_args()

os.makedirs(args.out, exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.7,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "text.color": INK, "axes.labelcolor": INK,
    "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5, "savefig.dpi": 300,
})

HUE = {"none": "#f47230", "xlsr": "#257de0", "wavlm": "#00b894", "xlsr53": "#666666"}
FAMILY = {"none": "без предобученного энкодера", "xlsr": "XLS-R 300M", "wavlm": "WavLM-large", "xlsr53": "XLSR-53"}
MODELS = {
    "reference_lfcc_logreg": ("LFCC-LR", "none", "X"),
    "rawnet2": ("RawNet2", "none", "P"),
    "aasist": ("AASIST", "none", "o"),
    "ssl_aasist": ("SSL-AASIST", "xlsr", "o"),
    "xlsr_mamba": ("XLSR-Mamba", "xlsr", "s"),
    "nes2net_v2": ("Nes2Net-X", "xlsr", "^"),
    "spectra_aasist3": ("Spectra-AASIST3", "xlsr", "D"),
    "xlsr_linear": ("Зонд XLS-R", "xlsr", "v"),
    "nes2net": ("Nes2Net", "wavlm", "^"),
    "wavlm_linear": ("Зонд WavLM", "wavlm", "v"),
    "aasist3_kan": ("AASIST3", "xlsr53", "D"),
}
POOL = list(MODELS)
ATTACKED = [m for m in POOL if m != "reference_lfcc_logreg"]
FACETS = [
    ("Без предобученного энкодера", ["reference_lfcc_logreg", "rawnet2", "aasist"]),
    ("Энкодер XLS-R 300M", ["ssl_aasist", "xlsr_mamba", "nes2net_v2", "spectra_aasist3", "xlsr_linear"]),
    ("Другие энкодеры", ["nes2net", "wavlm_linear", "aasist3_kan"]),
]
DASH = {"ssl_aasist": "-", "xlsr_mamba": (0, (5, 1.6)), "nes2net_v2": (0, (1.2, 1.2)), "spectra_aasist3": "-",
        "xlsr_linear": (0, (5, 1.4, 1.2, 1.4)), "reference_lfcc_logreg": (0, (1.2, 1.2)), "rawnet2": (0, (5, 1.6)),
        "aasist": "-", "nes2net": "-", "wavlm_linear": (0, (5, 1.4, 1.2, 1.4)), "aasist3_kan": (0, (5, 1.6))}
DOMAINS = [("asvspoof2019_la", "ASVspoof\n2019 LA"), ("asvspoof2021_la", "ASVspoof\n2021 LA"), ("in_the_wild", "In-the-\nWild")]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
STRONG = ["pgd", "pgd_restarts", "pgd_margin", "pgd_warm"]
FIX = "runs_aasist3fix"
SWEEPS = ["runs", FIX, "runs_g711"]
TELEPHONY = ["telephony_g711a_8k", "telephony_g711u_8k", "telephony_g722"]
WIDTH = 6.5
SIZE = {"X": 6.2, "P": 6.6}

read = {name: pd.read_csv(os.path.join(args.results, f"{name}.csv")) for name in
        ("sweep", "clean", "attack", "transfer", "defence", "perceptual", "alignment")}
sweep, clean, attack, transfer = read["sweep"], read["clean"], read["attack"], read["transfer"]


def comma(value, digits=3):
    text = str(Decimal(repr(round(float(value), 10))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace(".", ",").replace("-", "−")


def plain(value, _=None):
    return f"{round(value, 6):g}".replace(".", ",").replace("-", "−")


def save(fig, name):
    fig.savefig(os.path.join(args.out, f"{name}.png"), bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(os.path.join(args.out, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def look(model):
    name, family, marker = MODELS[model]
    return name, HUE[family], marker


def draw(ax, model, x, y, **extra):
    name, color, marker = look(model)
    style = dict(color=color, marker=marker, markersize=SIZE.get(marker, 5), markeredgecolor="white", markeredgewidth=0.4 if marker in SIZE else 0.6,
                 linewidth=1.3, linestyle=DASH[model], label=name, clip_on=False, zorder=3)
    style.update(extra)
    ax.plot(x, y, **style)


def handle(model):
    name, color, marker = look(model)
    return Line2D([], [], color=color, marker=marker, markersize=SIZE.get(marker, 5), markeredgecolor="white", markeredgewidth=0.4 if marker in SIZE else 0.6,
                  linewidth=1.3, linestyle=DASH[model], label=name)


def family_handles(families=("none", "xlsr", "wavlm", "xlsr53")):
    return [Patch(color=HUE[f], label=FAMILY[f]) for f in families]


def column_legends(fig, axes, models, offset):
    for ax, group in zip(axes, models):
        ax.legend(handles=[handle(m) for m in group], loc="upper center", bbox_to_anchor=(0.5, offset), frameon=False,
                  ncol=2 if len(group) > 3 else 1, handlelength=2.6, columnspacing=1.0, labelspacing=0.35, borderaxespad=0)


def tiles(ax, values, cmap, low, high):
    rows, columns = values.shape
    mesh = ax.pcolormesh(np.arange(columns + 1) - 0.5, np.arange(rows + 1) - 0.5, values, cmap=cmap, vmin=low, vmax=high, edgecolors="white", linewidth=1.5)
    ax.set_xlim(-0.5, columns - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return mesh


def measured(dataset, kind, model=None):
    rows = sweep[sweep.run_group.isin(SWEEPS) & (sweep.dataset == dataset) & (sweep.distortion_type == kind)]
    rows = rows[~((rows.dataset == "in_the_wild") & (rows.model_name == "reference_lfcc_logreg") & (rows.run == "real_itw_sweep"))]
    return rows if model is None else rows[rows.model_name == model]


def fig_curves():
    rows = [("noise", "Розовый шум: отношение сигнал/шум, дБ", True, [30, 20, 10, 0]),
            ("reverb", "Реверберация: время затухания RT60, с", False, [0.1, 0.3, 0.5, 0.7, 0.9])]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.7), sharey=True)
    for line, (kind, label, reverse, ticks) in zip(axes, rows):
        for ax, (title, group) in zip(line, FACETS):
            for model in group:
                frame = measured("asvspoof2019_la", kind, model).drop_duplicates("level").sort_values("level", ascending=not reverse)
                draw(ax, model, frame.level, frame.delta_eer)
            ax.axhline(0, color="#9c9c9c", linewidth=0.7, zorder=1)
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(FuncFormatter(plain))
            if reverse:
                ax.invert_xaxis()
        line[1].set_xlabel(label, labelpad=2)
        line[0].set_ylabel("ΔEER")
    for ax, (title, _) in zip(axes[0], FACETS):
        ax.set_title(title, pad=6)
    axes[0, 0].set_ylim(-0.13, 0.85)
    axes[0, 0].yaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8]))
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(plain))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.927, bottom=0.221, hspace=0.46, wspace=0.12)
    column_legends(fig, axes[1], [g for _, g in FACETS], -0.47)
    save(fig, "curves")


HEAT = [("Розовый\nшум", ["noise"]), ("Чирп", ["chirp"]), ("Реверб-\nерация", ["reverb"]), ("Полосовой\nфильтр", ["bandpass"]),
        ("Гром-\nкость", ["gain"]), ("MP3", ["codec", "transcode_identity"]), ("Потери\nпакетов", ["transmission"]),
        ("G.711,\nG.722", TELEPHONY), ("EnCodec", ["neural_encodec"])]


def fig_heat():
    kinds = [k for _, group in HEAT for k in group]
    frame = sweep[sweep.run_group.isin(SWEEPS) & (sweep.dataset == "asvspoof2019_la") & sweep.distortion_type.isin(kinds)]
    values = np.array([[frame[(frame.model_name == m) & frame.distortion_type.isin(group)].delta_eer.max() for _, group in HEAT] for m in POOL])
    fig, ax = plt.subplots(figsize=(WIDTH, 3.7))
    image = tiles(ax, np.clip(values, 0, None), BLUES, 0, 0.85)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, comma(values[i, j]), ha="center", va="center", fontsize=7.5, color="white" if values[i, j] > 0.42 else INK)
    ax.set_xticks(range(len(HEAT)), [name.replace("Реверб-\nерация", "Ревербе-\nрация") for name, _ in HEAT])
    ax.set_yticks(range(len(POOL)), [MODELS[m][0] for m in POOL])
    ax.tick_params(axis="x", labelsize=7.2)
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.015)
    bar.outline.set_visible(False)
    bar.ax.yaxis.set_major_formatter(FuncFormatter(plain))
    bar.set_label("Наибольший прирост ΔEER")
    save(fig, "heat")


def describe(kind, level):
    return {"noise": f"розовый шум, {plain(level)} дБ", "chirp": f"чирп, {plain(level)} дБ", "reverb": f"реверберация, {plain(level)} с",
            "bandpass": f"полоса до {plain(level / 1000)} кГц", "gain": f"громкость, {plain(level)} дБ", "codec": f"MP3, {plain(level)} кбит/с",
            "transcode_identity": "повторный MP3", "transmission": f"потери пакетов, {plain(level * 100)} %",
            "neural_encodec": f"EnCodec, {plain(level)} кбит/с"}.get(kind, "G.711, G.722")


def fig_forest():
    kinds = [k for _, group in HEAT for k in group]
    frame = sweep[sweep.run_group.isin(SWEEPS) & (sweep.dataset == "asvspoof2019_la") & sweep.distortion_type.isin(kinds)]
    worst = frame.loc[frame.groupby("model_name").delta_eer.idxmax()].set_index("model_name").loc[POOL].sort_values("delta_eer")
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1))
    for i, (model, row) in enumerate(worst.iterrows()):
        _, color, marker = look(model)
        ax.plot([row.delta_eer_ci_low, row.delta_eer_ci_high], [i, i], color=color, linewidth=1.6, zorder=2, solid_capstyle="butt")
        for edge in (row.delta_eer_ci_low, row.delta_eer_ci_high):
            ax.plot([edge, edge], [i - 0.17, i + 0.17], color=color, linewidth=1.2, zorder=2)
        ax.plot(row.delta_eer, i, color=color, marker=marker, markersize=SIZE.get(marker, 6) + (1 if marker in SIZE else 0), markeredgecolor="white", markeredgewidth=0.4 if marker in SIZE else 0.6, zorder=3)
        ax.text(0.9, i, describe(row.distortion_type, row.level), va="center", ha="left", fontsize=7.5)
    ax.set_yticks(range(len(worst)), [MODELS[m][0] for m in worst.index])
    ax.set_xlim(0, 0.88)
    ax.xaxis.set_major_formatter(FuncFormatter(plain))
    ax.set_xlabel("Наибольший прирост ΔEER и 95 %-й доверительный интервал")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=family_handles(), loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1, title="Энкодер", title_fontsize=7.5, alignment="left")
    fig.subplots_adjust(right=0.74)
    save(fig, "forest")


def fig_encodec():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.15), sharey=True)
    for ax, (title, group) in zip(axes, FACETS):
        for model in group:
            frame = measured("asvspoof2019_la", "neural_encodec", model).drop_duplicates("level").sort_values("level", ascending=False)
            draw(ax, model, -np.log2(frame.level), frame.delta_eer)
        ax.axhline(0, color="#9c9c9c", linewidth=0.7, zorder=1)
        ax.set_xticks([-np.log2(v) for v in (24, 12, 6, 3, 1.5)], ["24", "12", "6", "3", "1,5"])
        ax.set_title(title, pad=6)
    axes[1].set_xlabel("Битрейт EnCodec, кбит/с", labelpad=2)
    axes[0].set_ylabel("ΔEER")
    axes[0].set_ylim(-0.12, 0.85)
    axes[0].yaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(plain))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.3, wspace=0.12)
    column_legends(fig, axes, [g for _, g in FACETS], -0.31)
    save(fig, "encodec")


def fig_real():
    pairs = [("Шум: синтетический\nи записи MUSAN", "noise", "real_noise"), ("Птицы: чирп\nи записи ESC-50", "chirp", "real_bird"),
             ("Реверберация: синтетическая\nи характеристики RIRS", "reverb", "real_rir")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.3), sharey=True, sharex=True)
    order = POOL[::-1]
    for ax, (title, synthetic, recorded) in zip(axes, pairs):
        for i, model in enumerate(order):
            _, color, marker = look(model)
            a = measured("in_the_wild", synthetic, model).delta_eer.max()
            b = measured("in_the_wild", recorded, model).delta_eer.max()
            ax.plot([a, b], [i, i], color=color, linewidth=1.0, alpha=0.55, zorder=2)
            ax.plot(a, i, marker=marker, markersize=5.5, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.1, linestyle="", zorder=3)
            ax.plot(b, i, marker=marker, markersize=6, markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.6, linestyle="", zorder=4)
        ax.set_title(title, pad=6)
        ax.axvline(0, color="#9c9c9c", linewidth=0.7, zorder=1)
        ax.xaxis.set_major_locator(FixedLocator([0, 0.1, 0.2, 0.3, 0.4]))
        ax.xaxis.set_major_formatter(FuncFormatter(plain))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(-0.12, 0.42)
    axes[0].set_yticks(range(len(order)), [MODELS[m][0] for m in order])
    axes[1].set_xlabel("Наибольший прирост ΔEER")
    marks = [Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=MUTED, markersize=5.5, label="синтетическое искажение"),
             Line2D([], [], marker="o", linestyle="", markerfacecolor=MUTED, markeredgecolor="white", markersize=6, label="записанное искажение")]
    fig.legend(handles=marks, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.57, -0.01))
    fig.legend(handles=family_handles(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.57, -0.065))
    fig.subplots_adjust(left=0.16, right=0.99, top=0.88, bottom=0.18, wspace=0.08)
    save(fig, "real")


def large_clean():
    rows = clean[(clean.n == 8000) & clean.model_name.isin(POOL)]
    table = rows.pivot(index="model_name", columns="dataset", values="eer").reindex(index=POOL, columns=[d for d, _ in DOMAINS])
    if table.isna().any().any():
        raise ValueError("incomplete clean metrics")
    return table


def fig_shift():
    table = large_clean()
    ranks = table.rank(axis=0, method="first")
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.5), gridspec_kw={"width_ratios": [1, 1]})
    x = np.arange(3)
    for model in POOL:
        draw(left, model, x, table.loc[model])
        draw(right, model, x, ranks.loc[model])
        right.text(2.12, ranks.loc[model].iloc[2], MODELS[model][0], va="center", ha="left", fontsize=7.5)
    left.set_yscale("log")
    left.set_ylim(0.0008, 0.9)
    left.yaxis.set_major_locator(FixedLocator([0.001, 0.003, 0.01, 0.03, 0.1, 0.3]))
    left.yaxis.set_major_formatter(FuncFormatter(plain))
    left.yaxis.set_minor_locator(NullLocator())
    left.set_ylabel("EER, логарифмическая шкала")
    right.set_ylim(len(POOL) + 0.5, 0.5)
    right.set_yticks(range(1, len(POOL) + 1))
    right.set_ylabel("Место по EER")
    for ax, letter in ((left, "а"), (right, "б")):
        ax.set_xticks(x, [label for _, label in DOMAINS])
        ax.set_xlim(-0.12, 2.12)
        ax.set_title(letter, loc="left", fontweight="bold", pad=6)
    right.set_xlim(-0.12, 2.06)
    fig.legend(handles=family_handles(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(left=0.09, right=0.86, top=0.93, bottom=0.17, wspace=0.27)
    save(fig, "shift")


def fine_attack():
    rows = attack[(attack.dataset == "asvspoof2019_la") & (attack.distortion_type == "pgd") & (attack.level >= 45)]
    keep = ((rows.run_group == "runs_fine") & (rows.model_name != "spectra_aasist3")) | (rows.run_group.isin(["runs_spectrafix", FIX]) & rows.run.str.endswith("_asv19_attack_fine"))
    return rows[keep]


def fig_noise():
    pgd = fine_attack()
    order = ["aasist", "rawnet2", "ssl_aasist", "xlsr_mamba", "nes2net_v2", "spectra_aasist3", "xlsr_linear", "nes2net", "wavlm_linear", "aasist3_kan"]
    fig, axes = plt.subplots(2, 5, figsize=(WIDTH, 3.0), sharex=True, sharey=True)
    for ax, model in zip(axes.ravel(), order):
        name, color, marker = look(model)
        for kind, face, dash, mark, size in (("noise_fine_real", "#9c9c9c", (0, (4, 1.5)), "s", 3.6), ("noise_fine", "white", "-", "o", 2.4)):
            rows = measured("asvspoof2019_la", kind, model).sort_values("level", ascending=False)
            ax.plot(rows.level, rows.delta_eer, color="#9c9c9c", linewidth=1.0, linestyle=dash, marker=mark, markersize=size,
                    markerfacecolor=face, markeredgecolor="#7a7a7a", markeredgewidth=0.6, zorder=2)
        rows = pgd[pgd.model_name == model].sort_values("level", ascending=False)
        ax.plot(rows.level, rows.delta_eer, color=color, linewidth=1.5, marker=marker, markersize=SIZE.get(marker, 5), markeredgecolor="white", markeredgewidth=0.4 if marker in SIZE else 0.6, zorder=3, clip_on=False)
        ax.set_title(name, pad=4)
        ax.set_xlim(71.5, 43.5)
        ax.set_xticks([70, 60, 50])
    axes[0, 0].set_ylim(-0.08, 1.0)
    axes[0, 0].yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(plain))
    axes[0, 0].set_ylabel("ΔEER")
    axes[1, 0].set_ylabel("ΔEER")
    axes[1, 2].set_xlabel("Отношение сигнал/шум, дБ")
    marks = [Line2D([], [], color=INK, linewidth=1.5, marker="o", markersize=5, markeredgecolor="white", label="атака PGD (цвет — энкодер модели)"),
             Line2D([], [], color="#9c9c9c", marker="o", markerfacecolor="white", markeredgecolor="#7a7a7a", markeredgewidth=0.6, markersize=2.8, linewidth=1.0, label="розовый шум"),
             Line2D([], [], color="#9c9c9c", marker="s", markeredgecolor="#7a7a7a", markeredgewidth=0.6, markersize=3.6, linewidth=1.0, linestyle=(0, (4, 1.5)), label="записи шума MUSAN")]
    fig.legend(handles=marks, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.045), handlelength=2.6)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.93, bottom=0.17, hspace=0.32, wspace=0.12)
    save(fig, "noise")


def fig_thresholds():
    checked = attack.run_group.isin(["runs_strength", "runs_diag"]) | ((attack.run_group == FIX) & attack.run.str.endswith("_strength"))
    strong = attack[checked & (attack.dataset == "asvspoof2019_la") & attack.distortion_type.isin(STRONG) & (attack.level >= 45)]
    panels = [fine_attack().groupby(["model_name", "level"]).attack_success_rate.max(), strong.groupby(["model_name", "level"]).attack_success_rate.max()]
    names = ["PGD, 10 шагов", "Сильнейшая атака"]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.2), sharex=True, sharey=True)
    groups = [[m for m in g if m in ATTACKED] for _, g in FACETS]
    for line, table, label in zip(axes, panels, names):
        for ax, (title, _), group in zip(line, FACETS, groups):
            ax.axvspan(71.5, 50, color="#efefef", linewidth=0, zorder=0)
            ax.axhline(0.5, color=MUTED, linewidth=1.0, linestyle=(0, (6, 4)), zorder=1)
            for model in group:
                if model in table.index.get_level_values(0):
                    rows = table.loc[model].sort_index(ascending=False)
                    draw(ax, model, rows.index, rows.values)
        line[0].set_ylabel(f"{label}:\nдоля успеха атаки")
    for ax, (title, _) in zip(axes[0], FACETS):
        ax.set_title(title, pad=6)
    axes[0, 0].set_xlim(71.5, 43.8)
    axes[0, 0].set_xticks([70, 65, 60, 55, 50, 45])
    axes[0, 0].set_ylim(-0.03, 1.03)
    axes[0, 0].yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(plain))
    axes[1, 1].set_xlabel("Отношение сигнал/шум, дБ", labelpad=2)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.94, bottom=0.2, hspace=0.12, wspace=0.08)
    column_legends(fig, axes[1], groups, -0.27)
    save(fig, "thr")


def fig_calibration():
    rows = clean[(clean.n == 8000) & (clean.dataset == "in_the_wild") & clean.model_name.isin(POOL)].set_index("model_name")
    fig, ax = plt.subplots(figsize=(WIDTH, 4.0))
    ax.axhline(1, color=MUTED, linewidth=1.0, linestyle=(0, (6, 4)), zorder=1)
    ax.text(0.563, 1.05, "без информации: 1", ha="center", va="bottom", fontsize=7, color=MUTED)
    place = {"spectra_aasist3": ("top", 8, 0), "xlsr_mamba": ("low", -8, 0), "nes2net_v2": ("low", 7, -5), "ssl_aasist": ("low", 8, 0),
             "nes2net": ("low", -8, 0), "wavlm_linear": ("top", -8, 0), "xlsr_linear": ("low", 0, -12), "aasist3_kan": ("top", 8, 0),
             "aasist": ("top", -8, 0), "rawnet2": ("top", 8, 0), "reference_lfcc_logreg": ("top", 8, 0)}
    for model in POOL:
        name, color, marker = look(model)
        row = rows.loc[model]
        ax.plot([row.eer, row.eer], [row.min_cllr, row.cllr], color=color, linewidth=1.0, alpha=0.55, zorder=2)
        ax.plot(row.eer, row.min_cllr, marker=marker, markersize=5.5, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.1, linestyle="", zorder=3)
        ax.plot(row.eer, row.cllr, marker=marker, markersize=7, markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.5, linestyle="", zorder=4)
        end, dx, dy = place[model]
        ax.annotate(name, (row.eer, row.cllr if end == "top" else row.min_cllr), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, ha="left" if dx > 0 else "right" if dx < 0 else "center", va="center")
    ax.set_yscale("log")
    ax.set_ylim(0.04, 12)
    ax.set_xlim(-0.06, 0.73)
    ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(plain))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(plain))
    ax.set_xlabel("EER")
    ax.set_ylabel(r"$C_{\mathrm{llr}}$ и min$C_{\mathrm{llr}}$, логарифмическая шкала")
    marks = [Line2D([], [], marker="o", linestyle="", markerfacecolor=MUTED, markeredgecolor="white", markersize=6.5, label=r"$C_{\mathrm{llr}}$"),
             Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=MUTED, markersize=5.5, label=r"min$C_{\mathrm{llr}}$")]
    ax.legend(handles=marks + family_handles(), loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    save(fig, "calib")


def transferred(source, victim, level):
    group = FIX if "aasist3_kan" in (source, victim) else "runs_spectrafix" if source == "spectra_aasist3" else "runs"
    rows = transfer[(transfer.run_group == group) & transfer.run.str.endswith("_asv19_attack_matrix") & (transfer.source_model == source)
                    & (transfer.transfer_model == victim) & (transfer.distortion_type == "pgd") & (transfer.level == level)]
    if len(rows) != 1:
        raise ValueError((source, victim, level, len(rows)))
    return float(rows.delta_eer.iloc[0])


def fig_matrix():
    order = ["ssl_aasist", "xlsr_mamba", "nes2net_v2", "xlsr_linear", "spectra_aasist3", "nes2net", "wavlm_linear", "aasist3_kan", "aasist", "rawnet2"]
    values = np.array([[np.nan if s == v else transferred(s, v, 20.0) for v in order] for s in order])
    fig, ax = plt.subplots(figsize=(WIDTH, 4.7))
    cmap = BLUES.copy()
    cmap.set_bad("#efefef")
    image = tiles(ax, np.ma.masked_invalid(np.clip(values, 0, None)), cmap, 0, 1)
    for i in range(len(order)):
        for j in range(len(order)):
            if not np.isnan(values[i, j]):
                ax.text(j, i, comma(values[i, j]), ha="center", va="center", fontsize=7.5, color="white" if values[i, j] > 0.48 else INK)
    names = [MODELS[m][0] for m in order]
    ax.set_xticks(range(len(order)), names, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(order)), names)
    for lo, hi in ((0, 4), (5, 6)):
        ax.add_patch(Rectangle((lo - 0.5, lo - 0.5), hi - lo + 1, hi - lo + 1, fill=False, edgecolor=INK, linewidth=1.6, zorder=5, clip_on=False))
    ax.set_xlabel("Жертва")
    ax.set_ylabel("Источник")
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.015)
    bar.outline.set_visible(False)
    bar.ax.yaxis.set_major_formatter(FuncFormatter(plain))
    bar.set_label("ΔEER жертвы")
    save(fig, "matrix")


def fig_levels():
    groups = [["rawnet2", "aasist"], ["ssl_aasist", "nes2net_v2", "spectra_aasist3", "xlsr_linear"], ["nes2net", "wavlm_linear", "aasist3_kan"]]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.15), sharey=True)
    for ax, (title, _), group in zip(axes, FACETS, groups):
        for model in group:
            draw(ax, model, [40, 30, 20, 10], [transferred("xlsr_mamba", model, level) for level in (40.0, 30.0, 20.0, 10.0)])
        ax.axhline(0, color="#9c9c9c", linewidth=0.7, zorder=1)
        ax.set_xlim(41.5, 8.5)
        ax.set_xticks([40, 30, 20, 10])
        ax.set_title(title, pad=6)
    axes[0].set_ylim(-0.04, 1.02)
    axes[0].yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(plain))
    axes[0].set_ylabel("ΔEER жертвы")
    axes[1].set_xlabel("Отношение сигнал/шум, дБ", labelpad=2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.3, wspace=0.1)
    column_legends(fig, axes, groups, -0.31)
    save(fig, "levels")


def box(ax, x, y, w, h, text, face="white", edge="#9c9c9c", size=8, bold=False, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", facecolor=face, edgecolor=edge, linewidth=0.9))
    ax.text(x + w / 2 if align == "center" else x + 0.1, y + h / 2, text, ha=align, va="center", fontsize=size, fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, start, end, color="#666666", dashed=False, bend=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, color=color, linewidth=1.1, shrinkA=0, shrinkB=0,
                                 linestyle=(0, (4, 2)) if dashed else "-", connectionstyle=f"arc3,rad={bend}"))


def fig_pair():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.5)
    ax.axis("off")
    blue, tint, red = HUE["xlsr"], "#e8f2fd", "#dc3c3d"
    box(ax, 0.05, 2.25, 2.25, 1.0, "Чекпойнт\nXLS-R 300M", tint, blue, bold=True)
    for y, encoder, head, name in ((4.0, "Энкодер,\nдообучен", "Надстройка\nAASIST", "Оценка\nSSL-AASIST"), (0.5, "Энкодер,\nдообучен", "Надстройка\nMamba", "Оценка\nXLSR-Mamba")):
        box(ax, 4.55, y, 1.9, 1.0, encoder, tint, blue)
        box(ax, 7.25, y, 1.9, 1.0, head)
        box(ax, 9.95, y, 2.0, 1.0, name)
        arrow(ax, (6.45, y + 0.5), (7.25, y + 0.5))
        arrow(ax, (9.15, y + 0.5), (9.95, y + 0.5))
    arrow(ax, (1.2, 3.25), (4.55, 4.75), blue, bend=-0.22)
    arrow(ax, (1.2, 2.25), (4.55, 0.75), blue, bend=0.22)
    box(ax, 5.55, 2.35, 3.0, 0.8, "Возмущение δ", "#fdecec", red)
    arrow(ax, (10.95, 4.0), (8.55, 2.95), red, dashed=True, bend=-0.18)
    ax.text(10.35, 3.02, "градиент функции\nпотерь источника", ha="left", va="center", fontsize=7.5)
    arrow(ax, (5.55, 2.6), (4.9, 1.5), red, bend=0.2)
    ax.text(4.78, 2.1, "x + δ", ha="right", va="center", fontsize=8)
    ax.text(12.1, 4.5, "источник", ha="left", va="center", fontsize=7.5, color=MUTED)
    ax.text(12.1, 1.0, "жертва", ha="left", va="center", fontsize=7.5, color=MUTED)
    save(fig, "pair")


def fig_design():
    cllr = r"$C_{\mathrm{llr}}$, min$C_{\mathrm{llr}}$, minDCF"
    rows = [
        ("Корпуса, записей на класс", [("ASVspoof 2019 LA\n4000, 800 или 100", 1, None), ("ASVspoof 2021 LA\n4000 или 800", 1, None), ("In-the-Wild\n4000 или 800", 1, None),
                                       ("ASVspoof 5: 6000 подлинных,\n1500 на способ подделки", 1.35, None)]),
        ("Воздействия", [("Искажения:\nшум, реверберация,\nфильтр, сжатие", 1, None), ("Атаки FGSM и PGD,\nпроверка силы\nатаки", 1, None), ("Атаки без градиента:\nSPSA, Square\nAttack", 1.05, None),
                         ("Перенос\nвозмущений", 0.75, None), ("Преобразования\nвхода как защита", 0.9, None)]),
        ("Детекторы и происхождение энкодера", [("Без предобученного:\nLFCC-LR, RawNet2,\nAASIST, AASIST (B02)", 1.15, "none"), ("XLS-R 300M: SSL-AASIST,\nXLSR-Mamba, Nes2Net-X,\nSpectra-AASIST3, зонд", 1.42, "xlsr"),
                                               ("WavLM-large:\nNes2Net, зонд", 0.78, "wavlm"), ("XLSR-53:\nAASIST3", 0.58, "xlsr53"), ("Другие энкодеры:\nшесть зондов", 0.98, None)]),
        ("Метрики", [("EER, ΔEER\nс доверительным\nинтервалом", 0.95, None), (cllr, 1.15, None), ("Доля успеха\nатаки", 0.75, None), ("Согласованность\nградиентов", 0.95, None), ("PESQ, STOI", 0.7, None)]),
    ]
    tint = {"none": "#fdeee6", "xlsr": "#e8f2fd", "wavlm": "#e2f7f2", "xlsr53": "#efefef", None: "white"}
    fig, ax = plt.subplots(figsize=(WIDTH, 3.85))
    ax.set_xlim(-0.04, 13.04)
    ax.set_ylim(0.7, 8.6)
    ax.axis("off")
    top, height, step, gap = 8.6, 1.25, 2.05, 0.14
    for index, (name, cells) in enumerate(rows):
        y = top - index * step - 0.38 - height
        ax.text(0.02, y + height + 0.1, name, ha="left", va="bottom", fontsize=8, fontweight="bold")
        unit = (13 - gap * (len(cells) - 1)) / sum(w for _, w, _ in cells)
        x = 0
        for text, weight, family in cells:
            box(ax, x, y, unit * weight, height, text, tint[family], HUE.get(family, "#9c9c9c"), size=7.5)
            x += unit * weight + gap
        if index < len(rows) - 1:
            arrow(ax, (6.5, y - 0.05), (6.5, y - 0.44))
    save(fig, "design")


def fig_coverage():
    kinds = [
        ("Чистые записи", None), ("Искажения, MP3, потери пакетов", {"noise", "chirp", "reverb", "bandpass", "gain", "codec", "transcode_identity", "transmission"}),
        ("G.711, G.722", set(TELEPHONY)), ("EnCodec", {"neural_encodec"}),
        ("Записи шума, птиц, помещений", {"real_noise", "real_bird", "real_rir"}), ("«Отмывание»", {"laundering"}),
        ("Начальная тишина", {"trim_lead", "pad_lead", "lead_energy"}), ("Шум 45–70 дБ", {"noise_fine", "noise_fine_real"}),
        ("Атаки FGSM и PGD", None), ("Перенос атак", None), ("Проверка силы атаки", None), ("Преобразования входа", None), ("PESQ, STOI", None),
        ("Записи ASVspoof 5", None),
    ]
    columns = [name for name, _ in kinds]
    models = POOL + ["aasist_asv5", "probes"]
    datasets = [("asvspoof2019_la", "ASVspoof 2019 LA"), ("asvspoof2021_la", "ASVspoof 2021 LA"), ("in_the_wild", "In-the-Wild"), ("asvspoof5", "ASVspoof 5")]
    grid = {d: pd.DataFrame(0, index=models, columns=columns) for d, _ in datasets}
    for (dataset, model), frame in sweep.groupby(["dataset", "model_name"]):
        for name, members in kinds:
            if members and set(frame.distortion_type) & members:
                grid[dataset].loc[model, name] = 1
    for _, row in clean[(clean.n == 8000) & clean.model_name.isin(POOL)].iterrows():
        grid[row.dataset].loc[row.model_name, "Чистые записи"] = 1
    for (dataset, model), _ in attack[attack.distortion_type.isin(["fgsm", "pgd"]) & attack.run_group.isin(["runs", "runs_fine", "runs_spectrafix", FIX])].groupby(["dataset", "model_name"]):
        if dataset in grid and model in models:
            grid[dataset].loc[model, "Атаки FGSM и PGD"] = 1
    for (group, dataset, model), _ in transfer.groupby(["run_group", "dataset", "source_model"]):
        if group == "runs_probes":
            grid[dataset].loc["probes", ["Атаки FGSM и PGD", "Перенос атак"]] = 1
        elif group in ("runs", "runs_fine", "runs_spectrafix", FIX) and model in models:
            grid[dataset].loc[model, "Перенос атак"] = 1
    for model in attack[attack.run_group.isin(["runs_strength", FIX]) & attack.distortion_type.isin(["pgd_restarts", "pgd_margin", "pgd_warm"])].model_name.unique():
        grid["asvspoof2019_la"].loc[model, "Проверка силы атаки"] = 1
    for model in read["defence"].model_name.unique():
        grid["asvspoof2019_la"].loc[model, "Преобразования входа"] = 1
    for model in read["perceptual"].model.unique():
        grid["asvspoof2019_la"].loc[model, "PESQ, STOI"] = 1
    for model in clean[clean.dataset == "asvspoof5"].model_name.unique():
        if model in models:
            grid["asvspoof5"].loc[model, "Записи ASVspoof 5"] = 1
    used = {d: [c for c in columns if grid[d][c].any()] for d, _ in datasets}
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 3.3), sharey=True, gridspec_kw={"width_ratios": [len(used[d]) for d, _ in datasets], "wspace": 0.06})
    names = [MODELS[m][0] if m in MODELS else {"aasist_asv5": "AASIST (B02)", "probes": "Шесть зондов"}[m] for m in models]
    for ax, (dataset, title) in zip(axes, datasets):
        values = grid[dataset][used[dataset]].to_numpy()
        tiles(ax, values, ListedColormap(["#efefef", "#257de0"]), 0, 1)
        ax.set_xticks(range(values.shape[1]), used[dataset], rotation=90, fontsize=7)
        ax.set_yticks(range(len(models)), names)
        ax.set_title(title if values.shape[1] > 3 else title.replace(" ", "\n"), pad=5, fontsize=7.5)
    save(fig, "coverage")


FIGURES = {
    "pair": fig_pair, "design": fig_design, "curves": fig_curves, "heat": fig_heat, "forest": fig_forest, "encodec": fig_encodec,
    "real": fig_real, "shift": fig_shift, "noise": fig_noise, "thr": fig_thresholds, "calib": fig_calibration, "matrix": fig_matrix,
    "levels": fig_levels, "coverage": fig_coverage,
}
for key, function in FIGURES.items():
    if args.only is None or key in args.only:
        function()
        print("ok", key)
