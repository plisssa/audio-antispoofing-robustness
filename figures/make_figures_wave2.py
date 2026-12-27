import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results/wave2")
parser.add_argument("--out", default="figures/out_wave2")
args = parser.parse_args()

R = args.results
OUT = args.out
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "figure.dpi": 200, "axes.linewidth": 0.8, "font.family": "DejaVu Sans",
})

NAME = {
    "reference_lfcc_logreg": "reference", "rawnet2": "RawNet2", "aasist": "AASIST",
    "spectra_aasist3": "Spectra-AASIST3", "aasist3_kan": "AASIST3 (KAN)", "ssl_aasist": "SSL-AASIST",
    "xlsr_mamba": "XLSR-Mamba", "nes2net": "Nes2Net", "nes2net_v2": "Nes2Net-X",
    "xlsr_linear": "Зонд XLS-R", "wavlm_linear": "Зонд WavLM", "aasist_asv5": "AASIST (B02)",
}
COL = {
    "AASIST": "#0072B2", "AASIST3 (KAN)": "#D55E00", "Nes2Net": "#009E73", "RawNet2": "#CC79A7",
    "reference": "#666666", "Spectra-AASIST3": "#E69F00", "SSL-AASIST": "#56B4E9", "XLSR-Mamba": "#111111",
    "Nes2Net-X": "#882255", "Зонд XLS-R": "#44AA99", "Зонд WavLM": "#999933",
}
POOL = ["reference_lfcc_logreg", "rawnet2", "aasist", "spectra_aasist3", "aasist3_kan", "ssl_aasist",
        "xlsr_mamba", "nes2net", "nes2net_v2", "xlsr_linear", "wavlm_linear"]
MATRIX = ["aasist", "rawnet2", "aasist3_kan", "spectra_aasist3", "ssl_aasist", "xlsr_mamba", "nes2net_v2",
          "xlsr_linear", "nes2net", "wavlm_linear"]
GROUPS = [["spectra_aasist3", "ssl_aasist", "xlsr_mamba", "nes2net_v2", "xlsr_linear"], ["nes2net", "wavlm_linear"]]
DOMS = ["asvspoof2019_la", "asvspoof2021_la", "in_the_wild"]
DOM_LABEL = ["ASVspoof\n2019 LA", "ASVspoof\n2021 LA", "In-the-Wild"]
STRONG = ["pgd_restarts", "pgd_margin", "pgd_warm"]
RED = "#B03030"

attack = pd.read_csv(f"{R}/attack.csv")
transfer = pd.read_csv(f"{R}/transfer.csv")
clean = pd.read_csv(f"{R}/clean.csv")
sweep = pd.read_csv(f"{R}/sweep.csv")
defence = pd.read_csv(f"{R}/defence.csv")
perceptual = pd.read_csv(f"{R}/perceptual.csv")


def comma(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, text, face, edge="#444444", bold=False, size=11, color="#222222"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, start, end, color="#555555", style="-|>", dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=16, color=color, linewidth=2.2,
                                 linestyle="--" if dashed else "-"))


def pgd_transfer(source, victim, level, dataset="asvspoof2019_la"):
    rows = transfer[transfer.run.str.endswith("_attack_matrix") & (transfer.run != "spectra_aasist3_asv19_attack_matrix")
                    & (transfer.dataset == dataset) & (transfer.source_model == source)
                    & (transfer.transfer_model == victim) & (transfer.distortion_type == "pgd")
                    & (transfer.level == level)]
    return float(rows.delta_eer.iloc[0]) if len(rows) else np.nan


def fig_pair():
    peak = pgd_transfer("xlsr_mamba", "ssl_aasist", 10.0)
    fig, ax = plt.subplots(figsize=(13.6, 6.8))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 8.5)
    ax.axis("off")
    ax.set_title("Атакуемая пара с общим предобученным энкодером", fontsize=14)
    box(ax, 0.35, 3.3, 2.5, 1.25, "входной сигнал x", "#EEF3F8")
    box(ax, 4.0, 2.4, 4.8, 2.2, "Энкодер XLS-R 300M\n(один публичный чекпойнт)", "#FBF1E6", bold=True, size=11.5)
    ax.text(6.4, 2.1, "в каждой модели дообучен отдельно", ha="center", va="center", fontsize=10, color="#666666")
    box(ax, 9.8, 4.5, 3.3, 1.25, "Надстройка AASIST\n(графовое внимание)", "#E8F0F8")
    box(ax, 9.8, 1.4, 3.3, 1.25, "Надстройка Mamba\n(SSM)", "#EDF5EC")
    box(ax, 14.45, 4.6, 2.0, 1.1, "оценка\nSSL-AASIST", "white")
    box(ax, 14.45, 1.5, 2.0, 1.1, "оценка\nXLSR-Mamba", "white")
    box(ax, 1.15, 0.25, 2.85, 1.2, "возмущение δ\n(PGD, сила по SNR)", "#FDECEC", edge=RED)
    arrow(ax, (2.95, 3.92), (3.9, 3.92))
    arrow(ax, (8.9, 4.0), (9.7, 5.1))
    arrow(ax, (8.9, 3.15), (9.7, 2.0))
    arrow(ax, (13.25, 5.12), (14.3, 5.12))
    arrow(ax, (13.25, 2.02), (14.3, 2.02))
    arrow(ax, (2.6, 1.55), (1.95, 3.15), color=RED, dashed=True)
    ax.text(8.5, 0.85, f"атака, посчитанная по одной модели,\nпереносится на другую\n(ΔEER жертвы до {comma(peak)} при 10 дБ)",
            ha="center", va="center", fontsize=11, color=RED, style="italic", linespacing=1.25)
    save(fig, "fig01_pair")


def coverage():
    columns = ["базовые искажения", "EnCodec", "телефония", "реальные корпуса", "отмывание", "ведущая тишина",
               "шум 45–70 дБ", "состязательные атаки", "перенос", "сильная атака", "защиты", "PESQ, STOI",
               "чистая оценка 4000/класс", "оценка ASVspoof 5 (30 000)"]
    families = {
        "базовые искажения": {"noise", "chirp", "reverb", "bandpass", "gain", "codec", "transcode_identity", "transmission"},
        "EnCodec": {"neural_encodec"},
        "телефония": {"telephony_g711a_8k", "telephony_g711u_8k", "telephony_g722"},
        "реальные корпуса": {"real_noise", "real_bird", "real_rir"},
        "отмывание": {"laundering"},
        "ведущая тишина": {"trim_lead", "pad_lead", "lead_energy"},
        "шум 45–70 дБ": {"noise_fine", "noise_fine_real"},
    }
    rows = POOL + ["aasist_asv5", "probes"]
    datasets = DOMS + ["asvspoof5"]
    grid = {d: pd.DataFrame(0, index=rows, columns=columns) for d in datasets}
    for (dataset, model), frame in sweep.groupby(["dataset", "model_name"]):
        kinds = set(frame.distortion_type)
        for column, members in families.items():
            if dataset in grid and model in grid[dataset].index and kinds & members:
                grid[dataset].loc[model, column] = 1
    adversarial = attack[attack.distortion_type.isin(["fgsm", "pgd"]) & attack.run_group.isin(["runs", "runs_fine", "runs_spectrafix", "runs_aasist3fix"])]
    for (dataset, model), _ in adversarial.groupby(["dataset", "model_name"]):
        if model in grid[dataset].index:
            grid[dataset].loc[model, "состязательные атаки"] = 1
    for (group, dataset, model), _ in transfer.groupby(["run_group", "dataset", "source_model"]):
        if group == "runs_probes":
            grid[dataset].loc["probes", ["состязательные атаки", "перенос"]] = 1
        elif group in ("runs", "runs_fine", "runs_spectrafix", "runs_aasist3fix") and model in grid[dataset].index:
            grid[dataset].loc[model, "перенос"] = 1
    for model in attack[attack.run_group.isin(["runs_strength", "runs_aasist3fix"]) & attack.distortion_type.isin(STRONG)].model_name.unique():
        grid["asvspoof2019_la"].loc[model, "сильная атака"] = 1
    for model in defence.model_name.unique():
        grid["asvspoof2019_la"].loc[model, "защиты"] = 1
    for model in perceptual.model.unique():
        grid["asvspoof2019_la"].loc[model, "PESQ, STOI"] = 1
    for _, row in large_clean().iterrows():
        grid[row.dataset].loc[row.model_name, "чистая оценка 4000/класс"] = 1
    for model in clean[clean.dataset == "asvspoof5"].model_name.unique():
        if model in grid["asvspoof5"].index:
            grid["asvspoof5"].loc[model, ["состязательные атаки", "оценка ASVspoof 5 (30 000)"]] = 1
    labels = [NAME.get(m, "Зонды (×6)") for m in rows]
    titles = ["ASVspoof 2019 LA", "ASVspoof 2021 LA", "In-the-Wild", "ASVspoof 5"]
    cmap = matplotlib.colors.ListedColormap(["#EDEDED", "#2A9D8F"])
    fig, axes = plt.subplots(1, 4, figsize=(15.4, 5.6), sharey=True)
    for ax, dataset, title in zip(axes, datasets, titles):
        values = grid[dataset].to_numpy()
        ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels(columns, rotation=90, fontsize=9)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(labels, fontsize=10)
        ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8, alpha=0.6)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", length=0)
        ax.set_title(title, fontsize=12)
    fig.suptitle("Покрытие эксперимента: модель × воздействие × корпус", fontsize=13, y=1.0)
    fig.legend(handles=[Patch(color="#2A9D8F", label="есть измерение"), Patch(color="#EDEDED", label="нет измерения")],
               loc="upper right", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(1.0, 1.02))
    fig.tight_layout()
    save(fig, "fig02_coverage")


def fig_matrix():
    values = np.full((len(MATRIX), len(MATRIX)), np.nan)
    for i, source in enumerate(MATRIX):
        for j, victim in enumerate(MATRIX):
            if source != victim:
                values[i, j] = pgd_transfer(source, victim, 20.0)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#F2F2F2")
    fig, ax = plt.subplots(figsize=(8.0, 6.9))
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=matplotlib.colors.TwoSlopeNorm(vmin=min(-0.03, float(np.nanmin(values))), vcenter=0, vmax=1))
    labels = [NAME[m] for m in MATRIX]
    ax.set_xticks(range(len(MATRIX)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=10)
    ax.set_yticks(range(len(MATRIX)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.grid(False)
    for i in range(len(MATRIX)):
        for j in range(len(MATRIX)):
            if not np.isnan(values[i, j]):
                ax.text(j, i, comma(values[i, j]), ha="center", va="center", fontsize=8.5,
                        color="white" if values[i, j] > 0.5 else "#222222")
    for group in GROUPS:
        index = [MATRIX.index(m) for m in group]
        lo, hi = min(index) - 0.5, max(index) + 0.5
        ax.add_patch(Rectangle((lo, lo), hi - lo, hi - lo, fill=False, edgecolor=RED, linewidth=2.2))
    ax.set_xlabel("жертва", fontsize=12)
    ax.set_ylabel("источник атаки", fontsize=12)
    ax.set_title("Матрица переноса PGD при 20 дБ: ΔEER жертвы (ASVspoof 2019 LA)", fontsize=12)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label("ΔEER")
    bar.set_ticks([-0.03, 0, 0.2, 0.4, 0.6, 0.8, 1])
    bar.ax.tick_params(labelsize=8)
    fig.text(0.5, -0.14, "рамки — модели с общим предобученным энкодером (XLS-R, WavLM)", ha="center", fontsize=10, color=RED)
    save(fig, "fig07_transfer_matrix")


def large_clean():
    rows = clean[(clean.n >= 8000) & clean.dataset.isin(DOMS) & clean.model_name.isin(POOL)]
    return rows.drop_duplicates(["dataset", "model_name"], keep="last")


def eer_table():
    rows = large_clean()
    table = rows.pivot(index="model_name", columns="dataset", values="eer").reindex(index=POOL, columns=DOMS)
    if table.isna().any().any():
        raise ValueError("Incomplete n=8000 clean metrics; refusing to render ranks")
    return table


def spread(values, gap):
    order = np.argsort(values)
    placed = np.array(values, dtype=float)
    for k in range(1, len(order)):
        prev, cur = order[k - 1], order[k]
        if placed[cur] - placed[prev] < gap:
            placed[cur] = placed[prev] + gap
    return placed


def fig_ranks():
    table = eer_table()
    ranks = table.rank(axis=0, method="first")
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    x = np.arange(len(DOMS))
    for model in POOL:
        label = NAME[model]
        ax.plot(x, ranks.loc[model], color=COL[label], linewidth=2.2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=0.8)
        ax.text(-0.07, ranks.loc[model].iloc[0], label, ha="right", va="center", fontsize=9.5, color=COL[label])
        ax.text(x[-1] + 0.07, ranks.loc[model].iloc[-1], label, ha="left", va="center", fontsize=9.5, color=COL[label])
    ax.set_xticks(x)
    ax.set_xticklabels(DOM_LABEL)
    ax.set_xlim(-0.8, 2.8)
    ax.set_ylim(len(POOL) + 0.5, 0.5)
    ax.set_yticks(range(1, len(POOL) + 1))
    ax.set_ylabel("ранг (1 — лучший)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Ранги моделей по EER: перестановка при смене корпуса (4000 записей на класс)", fontsize=11.5)
    save(fig, "fig08_ranks")


def fig_shift():
    table = eer_table()
    fig, ax = plt.subplots(figsize=(6.9, 4.6))
    x = np.arange(len(DOMS))
    for model in POOL:
        label = NAME[model]
        ax.plot(x, table.loc[model], color=COL[label], linewidth=2.2, marker="o", markersize=5.5,
                markeredgecolor="white", markeredgewidth=0.8)
    last = table[DOMS[-1]].to_numpy()
    placed = spread(last, 0.022)
    for model, y in zip(POOL, placed):
        label = NAME[model]
        ax.text(x[-1] + 0.06, y, label, ha="left", va="center", fontsize=9.5, color=COL[label])
    ax.set_xticks(x)
    ax.set_xticklabels(DOM_LABEL)
    ax.set_xlim(-0.1, 2.95)
    ax.set_ylim(-0.02, 0.7)
    ax.set_ylabel("EER")
    ax.set_title("Сдвиг домена: EER детекторов по трём корпусам (4000 записей на класс)", fontsize=11.5)
    save(fig, "fig09_domain_shift")


def asr_lines(frame):
    return frame.groupby(["model_name", "level"]).attack_success_rate.max().reset_index()


def fig_thresholds():
    order = ["rawnet2", "aasist", "spectra_aasist3", "aasist3_kan", "ssl_aasist", "xlsr_mamba", "nes2net", "nes2net_v2",
             "xlsr_linear", "wavlm_linear"]
    levels = [70.0, 65.0, 60.0, 55.0, 50.0, 45.0]
    fine = attack[(attack.dataset == "asvspoof2019_la") & (attack.distortion_type == "pgd") & attack.level.isin(levels)]
    fine = fine[(fine.run_group.eq("runs_fine") & fine.model_name.ne("spectra_aasist3")) | fine.run_group.eq("runs_spectrafix")
                | fine.run.eq("aasist3_asv19_attack_fine")]
    strong = attack[attack.run_group.str.match(r"^runs_(strength|diag|warm|thr|aasist3fix)(_|$)") & (attack.dataset == "asvspoof2019_la") & attack.distortion_type.isin(STRONG)
                    & attack.level.isin(levels)]
    pesq = perceptual[perceptual.kind == "attack"].groupby("level").pesq_wb.median()
    panels = [(asr_lines(fine), "PGD из 10 шагов (800 записей на класс)"),
              (asr_lines(strong), "Максимум ASR усиленных атак (100 записей на класс)")]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), sharey=True)
    for ax, (table, title) in zip(axes, panels):
        ax.axvspan(71.5, 49.0, color="#2E8B57", alpha=0.11, linewidth=0)
        ax.axhline(0.5, color="#777777", linestyle=":", linewidth=1.3)
        ax.text(45.6, 0.52, "ASR = 0,5", ha="right", va="bottom", fontsize=9, color="#666666")
        for model in order:
            rows = table[table.model_name == model].sort_values("level", ascending=False)
            if len(rows):
                label = NAME[model]
                ax.plot(rows.level, rows.attack_success_rate, color=COL[label], linewidth=2.0, marker="o",
                        markersize=5, markeredgecolor="white", markeredgewidth=0.8, label=label)
        transform = blended_transform_factory(ax.transData, ax.transAxes)
        for level in (70.0, 60.0, 50.0, 45.0):
            if level in pesq.index:
                ax.text(level, 1.015, f"PESQ {comma(pesq[level])}", transform=transform, ha="center", va="bottom",
                        fontsize=8.5, color="#2E7D32")
        ax.set_xlim(71.5, 44.0)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks([70, 65, 60, 55, 50, 45])
        ax.set_xlabel("Сила возмущения, дБ (SNR)")
        ax.set_title(title, fontsize=12, pad=24)
    axes[0].set_ylabel("Доля успеха атаки")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Patch(color="#2E8B57", alpha=0.11, label="PESQ ≥ 4,3 в измеренных точках"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.995, 0.5), frameon=False, fontsize=9.5)
    fig.suptitle("Пороги устойчивости: доля успеха атаки по силе возмущения (ASVspoof 2019 LA)", fontsize=12.5, y=1.04)
    fig.tight_layout()
    fig.text(0.05, -0.08, "ASR: среди корректно распознанных чистых записей. Линии соединяют только измеренные точки.\nPESQ: медиана на отдельной подвыборке; не оценка каждого показанного возмущения.", fontsize=10, va="top")
    save(fig, "fig10_thresholds")


def fig_design():
    fig, ax = plt.subplots(figsize=(16.0, 8.64))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 10.6)
    ax.axis("off")
    ax.set_title("Дизайн эксперимента", fontsize=15)
    columns = [
        ("Корпуса", "#E8F0F8", ["ASVspoof 2019 LA\n(домен обучения)", "ASVspoof 2021 LA", "In-the-Wild",
                                "ASVspoof 5\n(16 атак, 7 состязательных)"]),
        ("Подвыборки", "#EDF5EC", ["800 на класс: искажения,\nматрицы переноса", "4000 на класс:\nчистое ранжирование",
                                   "100 на класс: сильная\nатака, пороги", "20 на класс: PESQ, STOI"]),
        ("Воздействия", "#FBF1E6", ["сигнальные и канал:\nшум, реверб., MP3,\nG.711/G.722, EnCodec",
                                    "реальные корпуса,\nотмывание, тишина",
                                    "атаки FGSM, PGD, PGD 100×3,\nстарт от суррогата,\nSPSA, Square",
                                    "перенос на все модели;\nзащиты и EOT"]),
        ("Детекторы (11 + B02)", "#F1ECF7", ["классический:\nreference (LFCC)", "end-to-end: RawNet2,\nAASIST (+ B02\nна ASVspoof 5)",
                                             "SSL: AASIST3, Spectra,\nSSL-AASIST, XLSR-Mamba,\nNes2Net, Nes2Net-X",
                                             "зонды на замороженных\nXLS-R и WavLM\n(+ 6 контрольных)"]),
        ("Метрики", "#F5F6E8", ["EER, ΔEER (95 % ДИ,\nпарный бутстрэп)", "Cllr, minDCF",
                                "доля успеха атаки,\nперенос, согласованность\nградиентов", "PESQ, STOI"]),
    ]
    width, height, gap = 3.45, 1.9, 0.3
    for c, (header, face, cells) in enumerate(columns):
        x = 0.25 + c * 4.0
        ax.text(x + width / 2, 9.5, header, ha="center", va="center", fontsize=12, fontweight="bold", color="#222222")
        for r, cell in enumerate(cells):
            y = 7.0 - r * (height + gap)
            box(ax, x, y, width, height, cell, face, size=9.5)
        if c < len(columns) - 1:
            arrow(ax, (x + width + 0.12, 4.05), (x + width + 0.42, 4.05))
    save(fig, "fig17_design")


fig_pair()
coverage()
fig_matrix()
fig_ranks()
fig_shift()
fig_thresholds()
fig_design()
print("saved to", OUT)
