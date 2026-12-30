import argparse
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, spearmanr

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results")
args = parser.parse_args()

LA, LA21, ITW, ASV5 = "asvspoof2019_la", "asvspoof2021_la", "in_the_wild", "asvspoof5"
CORPORA = {LA: "ASVspoof 2019 LA", LA21: "ASVspoof 2021 LA", ITW: "In-the-Wild"}
LFCC, SPECTRA, AASIST3 = "reference_lfcc_logreg", "spectra_aasist3", "aasist3_kan"
RAW = ["aasist", "rawnet2"]
TUNED = ["ssl_aasist", "xlsr_mamba", "nes2net_v2"]
XLSR = {*TUNED, "xlsr_linear", SPECTRA}
WAVLM = {"nes2net", "wavlm_linear"}
DIRECT = ["pgd", "pgd_restarts", "pgd_margin"]
STRONGEST = [*DIRECT, "pgd_warm"]
DEFENCES = ["mp3_64", "bandpass_4k", "encodec_24", "noise_30db", "noise_20db"]
LA_TRAINED = [*RAW, *TUNED, "xlsr_linear", "wavlm_linear"]

clean, sweep, attack, transfer, alignment, perceptual, defence, asv5, encoders, gradcheck = (
    pd.read_csv(f"{args.results}/{name}.csv")
    for name in ("clean", "sweep", "attack", "transfer", "alignment", "perceptual", "defence", "asv5_per_attack", "encoders", "gradcheck")
)
sweep = sweep[sweep.run_group != "runs_large"]
sweep = sweep.assign(kind=sweep.distortion_type.str.replace(r"^telephony_.*", "telephony", regex=True))
fine = attack[attack.run.str.endswith("_asv19_attack_fine")]
matrix = attack[attack.run.str.endswith("_asv19_attack_matrix")]
checked = attack[(attack.dataset == LA) & (attack.run_group.isin(["runs_strength", "runs_diag"]) | (attack.run == "aasist3_asv19_strength"))]


def show(value, digits=3, sign=False):
    if np.isnan(value):
        return "-"
    text = str(Decimal(repr(round(float(value), 10))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))
    if float(text) == 0:
        text = text.lstrip("-")
    return f"+{text}" if sign and float(text) > 0 else text


def span(values, digits=3):
    low, high = show(min(values), digits), show(max(values), digits)
    return low if low == high else f"{low} to {high}"


def listing(values, digits=3):
    return ", ".join(f"{name} {show(value, digits)}" for name, value in values.items())


def apart(values):
    return f"{AASIST3} {show(values[AASIST3])}, the other {len(values) - 1} models up to {show(values.drop(AASIST3).max())}"


def sign_test(wins, total):
    return binomtest(int(wins), int(total), 0.5, alternative="greater").pvalue


def p_value(p):
    return f"p = {show(p, 4)}" if p >= 0.00005 else "p < 0.0001"


def wilson(rate, total):
    bounds = binomtest(round(rate * total), total).proportion_ci(method="wilson")
    return span([bounds.low, bounds.high], 2)


def success(frame, kinds):
    return frame[frame.distortion_type.isin(kinds)].pivot_table(index="model_name", columns="level", values="attack_success_rate", aggfunc="max")


def threshold(rates):
    rates = rates.dropna()
    above, below = rates[rates > 0.5].index, rates[rates <= 0.5].index
    if above.empty:
        return f"below {below.min():g}"
    if below.empty:
        return f"above {above.max():g}"
    return f"{above.max():g}-{below.min():g}"


def clean_quality():
    large = clean[clean.n == 8000].set_index(["model_name", "dataset"])[["eer", "auc", "cllr", "min_cllr", "min_dcf"]].sort_index()
    print("\nclean recordings, 4000 per class")
    print(large.rename(index=CORPORA).to_string(float_format=show, formatters={"eer": lambda value: show(value, 4)}))
    eer, cllr, lowest = (large[name].unstack() for name in ("eer", "cllr", "min_cllr"))
    growth = eer[ITW] / eer[LA]
    print(f"  EER higher on In-the-Wild than on ASVspoof 2019 LA: {(growth > 1).sum()} of {len(growth)} models, more than tenfold: {(growth > 10).sum()}")
    print(f"  In-the-Wild, EER of aasist over spectra_aasist3: {show(eer[ITW]['aasist'] / eer[ITW][SPECTRA], 0)} times")
    print(f"  In-the-Wild, Cllr above 1: {(cllr[ITW] > 1).sum()} of {len(cllr)} models")
    print(f"  In-the-Wild, share of Cllr lost to calibration, %: {listing(100 * (1 - lowest[ITW] / cllr[ITW])[TUNED], 0)}")
    small = clean[(clean.n == 1600) & (clean.dataset == LA)].groupby("model_name").eer.median().nsmallest(5)
    print(f"  ASVspoof 2019 LA, 800 per class, errors per class at the five lowest EER: {listing(800 * small, 1)}")
    print(f"  ASVspoof 2019 LA, 4000 per class, errors per class at the five lowest EER: {listing(4000 * eer[LA].nsmallest(5), 1)}")
    return eer


def rank_agreement(eer):
    print("\norder of the models by clean EER: Spearman rho between corpora, 95 % interval by the Fisher transformation")
    eer = eer.assign(**{ASV5: asv5[asv5.attack == "all"].set_index("model_name").eer})
    corpora = {**CORPORA, ASV5: "ASVspoof 5"}
    p_values = []
    for name, models, first, second in (
        ("all models", eer.index, LA, ITW),
        ("all models", eer.index, LA, LA21),
        ("all models", eer.index, LA21, ITW),
        ("all models", eer.index, LA, ASV5),
        ("all models", eer.index, ITW, ASV5),
        ("without nes2net_v2 and the linear probes", eer.index.drop(["nes2net_v2", "xlsr_linear", "wavlm_linear"]), LA, ITW),
    ):
        rho, p = spearmanr(eer[first][models], eer[second][models])
        interval = np.tanh(np.arctanh(rho) + norm.ppf([0.025, 0.975]) / np.sqrt(len(models) - 3))
        print(f"  {name}, {corpora[first]} and {corpora[second]}: n {len(models)}, rho {show(rho, 2)} ({span(interval, 2)}), {p_value(p)}")
        p_values.append(p)
    rho, p = zip(*(spearmanr(eer[LA].drop(model), eer[ITW].drop(model)) for model in eer.index))
    print(f"  leaving one model out, ASVspoof 2019 LA and In-the-Wild: rho {span(rho, 2)}, p {span(p)}")
    places = eer.rank(method="min").astype(int)
    print("  place by EER on ASVspoof 2019 LA and In-the-Wild: " + ", ".join(f"{model} {row[LA]} and {row[ITW]}" for model, row in places.sort_values(LA).iterrows()))
    return p_values[0]


def distortions():
    home = sweep[sweep.dataset == LA]
    main = home[~home.kind.isin(["laundering", "lead_energy", "pad_lead", "trim_lead", "noise_fine", "noise_fine_real"])]
    worst = main.loc[main.groupby("model_name").delta_eer.idxmax()].sort_values("delta_eer", ascending=False)
    print("\ndistortions, ASVspoof 2019 LA: largest increase in EER, 95 % bootstrap interval")
    for row in worst.itertuples():
        print(f"  {row.model_name}: {show(row.delta_eer)} ({show(row.delta_eer_ci_low)} to {show(row.delta_eer_ci_high)}), {row.kind} {row.level:g}, EER {show(row.eer)}")
    strongest = worst.set_index("model_name").kind
    for key in (LA21, ITW):
        frame = sweep[(sweep.dataset == key) & sweep.kind.isin(main.kind)]
        other = frame.loc[frame.groupby("model_name").delta_eer.idxmax()].set_index("model_name").kind
        print(f"  on {CORPORA[key]} the same kind gives the largest increase for {(other == strongest[other.index]).sum()} of {len(other)} models")
    print("\ndistortions, ASVspoof 2019 LA: largest increase in EER by kind")
    print(main.pivot_table(index="model_name", columns="kind", values="delta_eer", aggfunc="max").to_string(float_format=show))
    for kind, unit in (("noise", "SNR, dB"), ("reverb", "RT60, s"), ("neural_encodec", "kbit/s")):
        print(f"\n{kind}, ASVspoof 2019 LA: increase in EER by level ({unit})")
        print(main[main.kind == kind].pivot_table(index="model_name", columns="level", values="delta_eer").to_string(float_format=show))
    telephone = main[main.kind == "telephony"].groupby("model_name").delta_eer.max()
    band = main[(main.kind == "bandpass") & (main.level == 3400)].set_index("model_name").delta_eer
    laundering = home[home.kind == "laundering"].groupby("model_name").delta_eer
    silence = home[home.kind.isin(["pad_lead", "trim_lead"]) & (home.level == 1000)].pivot(index="model_name", columns="kind", values="delta_eer")
    opening = sweep[sweep.kind.isin(["pad_lead", "trim_lead", "lead_energy"])].assign(raw=lambda frame: frame.model_name.isin(RAW))
    quiet = opening[(opening.kind == "lead_energy") & (opening.dataset == LA)].groupby("model_name").delta_eer
    print("\nother distortions: increase in EER")
    print(f"  telephone codecs: {apart(telephone)}")
    print(f"  band 100-3400 Hz: {apart(band)}")
    print("  laundering, range over noise levels: " + ", ".join(f"{model} {span(values, 2)}" for model, values in laundering))
    print(f"  one second of silence added: {listing(silence.pad_lead[RAW])}; first second removed: {listing(silence.trim_lead[RAW])}; other models up to {show(silence.drop(RAW).max().max())}")
    print("  quiet beginning removed: " + ", ".join(f"{model} {span(quiet.get_group(model))}" for model in RAW))
    print(f"  any change of the beginning: other models up to {show(opening[(opening.dataset == LA) & ~opening.raw].delta_eer.max())}; "
          f"In-the-Wild, {' and '.join(RAW)} up to {show(opening[(opening.dataset == ITW) & opening.raw].delta_eer.max())}")
    wild = sweep[sweep.dataset == ITW].groupby(["model_name", "kind"]).delta_eer.max().unstack()
    start = clean[(clean.n == 1600) & (clean.dataset == ITW) & (clean.model_name == "aasist")].eer.median()
    print(f"  In-the-Wild: MUSAN noise weaker than pink noise for {(wild.real_noise < wild.noise).sum()} of {len(wild)} models, "
          f"RIRS rooms weaker than synthetic reverberation for {(wild.real_rir < wild.reverb).sum()}, ESC-50 birds stronger than the chirp for {(wild.real_bird > wild.chirp).sum()}")
    print(f"  In-the-Wild, aasist: {listing(wild.loc['aasist', ['noise', 'reverb']])}, clean EER {show(start, 2)}")
    print(f"  In-the-Wild, laundering, largest over noise levels: {listing(wild.laundering.sort_values(ascending=False), 2)}")


def attack_against_noise():
    pgd = fine[fine.distortion_type == "pgd"]
    gain = pgd.pivot(index="model_name", columns="level", values="delta_eer")
    pink, musan = (
        sweep[(sweep.dataset == LA) & (sweep.kind == kind)].pivot(index="model_name", columns="level", values="delta_eer").loc[gain.index]
        for kind in ("noise_fine", "noise_fine_real")
    )
    loudest = np.maximum(pink, musan)
    print("\nPGD against noise at the same nominal SNR, 45-70 dB: median increase in EER over six levels under PGD, largest under pink and MUSAN noise")
    for model in gain.index:
        print(f"  {model}: PGD {show(gain.loc[model].median())}, noise {show(loudest.loc[model].max())}")
    stronger = (gain > loudest).all(axis=1)
    rest = stronger.drop(AASIST3)
    p = sign_test(stronger.sum(), len(stronger))
    print(f"  noise: {apart(loudest.max(axis=1))}")
    print(f"  PGD stronger than both noises at every level: {stronger.sum()} of {len(stronger)} models, sign test p = {show(p, 4)}; "
          f"without {AASIST3}: {rest.sum()} of {len(rest)}, p = {show(sign_test(rest.sum(), len(rest)), 4)}")
    print(f"  measured SNR of PGD above the nominal one by {span(pgd.strength_value - pgd.level, 1)} dB")
    direct = matrix[matrix.distortion_type == "pgd"].pivot(index="model_name", columns="level", values="delta_eer")
    coarse = sweep[(sweep.dataset == LA) & (sweep.kind == "noise")].pivot(index="model_name", columns="level", values="delta_eer")
    common = direct.columns.intersection(coarse.columns)
    louder = (direct[common] > coarse.loc[direct.index, common]).all(axis=1)
    print(f"  PGD stronger than pink noise at {', '.join(f'{level:g}' for level in common)} dB: {louder.sum()} of {len(louder)} models")
    print("\nPGD and noise at 50 dB: increase in EER (PGD / pink / MUSAN), attack success rate, spoofed accepted, bona fide rejected")
    for row in pgd[pgd.level == 50].sort_values("attack_success_rate").itertuples():
        cells = " / ".join(show(value, sign=True) for value in (row.delta_eer, pink[50][row.model_name], musan[50][row.model_name]))
        print(f"  {row.model_name}: {cells}, {show(row.attack_success_rate)}, {row.false_negative:.0f}, {row.false_positive:.0f}")
    return p


def perceptual_quality():
    print("\nperceptual quality: median PESQ-WB of the attack and of matched-energy noise, STOI of the attack; range over three models")
    for level, frame in sorted(perceptual.groupby("level"), reverse=True):
        kinds = dict(list(frame.groupby("kind")))
        print(f"  {level:g} dB: attack {span(kinds['attack'].pesq_wb, 2)}, noise {span(kinds['noise'].pesq_wb, 2)}, STOI {span(kinds['attack'].stoi)}")


def attack_strength():
    light, weak, strong = success(fine, ["pgd"]), success(checked, ["pgd"]), success(checked, STRONGEST)
    print("\n10-step PGD, 800 per class: attack success rate by SNR")
    print(light.to_string(float_format=show))
    print("\n100 per class: attack success rate of 10-step PGD / strongest attack (10 steps; 100 steps x 3 restarts, two losses; warm start), SNR where each crosses 0.5")
    for model in strong.index:
        cells = ", ".join(f"{level:g} dB {show(weak[level][model])}/{show(value)}" for level, value in strong.loc[model].dropna().items())
        print(f"  {model}: {cells}; threshold {threshold(weak.loc[model])} / {threshold(strong.loc[model])} dB")
    recognised = (200 * (1 - clean[(clean.n == 200) & (clean.dataset == LA)].groupby("model_name").eer.median())).round().astype(int)
    nearest = (strong - 0.5).abs().idxmin(axis=1)
    print("  strongest attack at the SNR where it is closest to 0.5, 95 % Wilson interval: "
          + ", ".join(f"{model} {level:g} dB {show(strong[level][model])} ({wilson(strong[level][model], recognised[model])})" for model, level in nearest.items()))
    gain = (strong - weak).stack()
    raw = gain.index.get_level_values("model_name").isin(RAW)
    for name, values in (("models with a pretrained encoder", gain[~raw]), ("models on the raw waveform", gain[raw])):
        model, level = values.idxmax()
        print(f"  largest gain over 10-step PGD, {name}: {show(values.max(), 2)} ({model}, {level:g} dB)")
    top = checked[(checked.level == 50) & checked.distortion_type.isin(STRONGEST)].sort_values("attack_success_rate").groupby("model_name").tail(1)
    print("  strongest attack at 50 dB, spoofed accepted / bona fide rejected of 100: "
          + ", ".join(f"{row.model_name} {row.false_negative:.0f}/{row.false_positive:.0f}" for row in top.itertuples()))
    best = pd.concat([strong[50], light[50]]).groupby(level=0).max().sort_values()
    print(f"\nstrongest attack at 50 dB, all models: {span(best.drop(RAW))} for {len(best) - len(RAW)} models with a pretrained encoder, {span(best[RAW])} for {len(RAW)} models on the raw waveform")
    print(f"  {listing(best)}")


def masking():
    warm = checked[checked.model_name.isin(checked[checked.distortion_type == "pgd_warm"].model_name)]
    direct, moved, started = (success(warm, kinds) for kinds in (DIRECT, ["surrogate_transfer"], ["pgd_warm"]))
    print("\nmasking checks: best direct attack / transfer from a surrogate / warm start from the surrogate")
    for model in direct.index:
        print(f"  {model}: " + ", ".join(f"{level} dB {show(direct[level][model])}/{show(moved[level][model])}/{show(started[level][model])}" for level in (50, 45)))
    print(f"  warm start over the best direct attack at 50 dB: {listing((started - direct)[50].sort_values(ascending=False))}")
    own = matrix[matrix.distortion_type == "pgd"].pivot(index="model_name", columns="level", values="delta_eer")
    received = transfer[transfer.run.str.endswith("_asv19_attack_matrix") & (transfer.distortion_type == "pgd")]
    best = received.pivot_table(index="transfer_model", columns="level", values="delta_eer", aggfunc="max").loc[own.index]
    for model in own.index[(best > own).any(axis=1)]:
        print(f"  {model}, increase in EER under PGD from the best source / direct PGD: " + ", ".join(f"{level:g} dB {show(best[level][model])}/{show(own[level][model])}" for level in own.columns))
    queries = success(attack, ["spsa"])
    print("  SPSA: " + ", ".join(f"{model} 50 dB {show(queries[50][model])}, 45 dB {show(queries[45][model])}" for model in queries.index))
    print("\nattack success rate on the attacked model by SNR, ASVspoof 2019 LA")
    print(matrix[matrix.distortion_type.isin(["pgd", "pgd_l2", "fgsm"])].pivot(index=["model_name", "distortion_type"], columns="level", values="attack_success_rate").to_string(float_format=show))


def gradient_check():
    print("\ngradient check, median over 40 recordings: measured change of the logit margin divided by the change predicted from the gradient")
    for row in gradcheck.itertuples():
        print(f"  {row.model}: {show(row.fine_ratio)} at 80 dB, {show(row.attack_sign_step_realised)} for one step along the sign of the gradient at 50 dB")


def transfer_pairs(kind="pgd", level=20):
    home = transfer[transfer.run.str.endswith("_asv19_attack_matrix")]
    other = transfer[transfer.run_group.isin(["runs_fine", "runs_spectra"]) & transfer.run.str.endswith("_attack")]
    rows = pd.concat([home, other], ignore_index=True)
    rows = rows[(rows.distortion_type == kind) & (rows.level == level)].rename(columns={"source_model": "source", "transfer_model": "victim"})
    rows["shared"] = [int({source, victim} <= XLSR or {source, victim} <= WAVLM) for source, victim in zip(rows.source, rows.victim)]
    rows["victim_clean"] = (rows.eer - rows.delta_eer).groupby([rows.dataset, rows.victim]).transform("median")
    gradients = alignment[alignment.run_group.isin(["runs_align", "runs_aasist3"])][["dataset", "source", "victim", "sign_alignment_mean", "cosine_mean"]]
    return rows[["dataset", "source", "victim", "shared", "delta_eer", "victim_clean"]].merge(gradients, on=["dataset", "source", "victim"], how="left")


def without(pairs, model):
    return pairs[(pairs.source != model) & (pairs.victim != model)]


def design(frame, columns, effects):
    parts = [np.ones(len(frame))] + [frame[column].to_numpy(float) for column in columns]
    for effect in effects:
        parts += [(frame[effect] == level).to_numpy(float) for level in sorted(frame[effect].unique())[1:]]
    return np.column_stack(parts)


def ols(frame, columns, effects):
    return np.linalg.lstsq(design(frame, columns, effects), frame.delta_eer.to_numpy(float), rcond=None)[0][1]


def permutation(frame, effects, first=XLSR, second=WAVLM):
    models = sorted(set(frame.source) | set(frame.victim))
    source, victim = frame.source.map(models.index).to_numpy(), frame.victim.map(models.index).to_numpy()
    basis = np.linalg.qr(design(frame, ["victim_clean"], effects))[0]
    target = frame.delta_eer.to_numpy(float)
    target = target - basis @ (basis.T @ target)

    def effect(groups):
        member = np.array([[model in group for model in models] for group in groups])
        same = (member[:, source] & member[:, victim]).any(axis=0).astype(float)
        same = same - basis @ (basis.T @ same)
        return same @ target / (same @ same)

    actual = first & set(models), second & set(models)
    groupings = [
        (set(one), set(two))
        for one in combinations(models, len(actual[0]))
        for two in combinations([model for model in models if model not in one], len(actual[1]))
    ]
    values = np.array([effect(groups) for groups in groupings])
    observed, top = effect(actual), int(values.argmax())
    better = None if groupings[top] == actual else (values[top], groupings[top])
    return observed, int((values >= observed - 1e-9).sum()), len(groupings), better


def compare_pairs(name, frame, effects):
    same, different = frame[frame.shared == 1], frame[frame.shared == 0]
    medians = pd.concat([same.groupby("source").delta_eer.median(), different.groupby("source").delta_eer.median()], axis=1, keys=["same", "different"]).dropna()
    wins = (medians.same > medians.different).sum()
    sources = f"sources {wins} of {len(medians)} (sign test p = {show(sign_test(wins, len(medians)), 4)}), " if effects == ["source"] else ""
    observed, reached, total, better = permutation(frame, effects)
    print(f"  {name}: pairs {len(frame)} (shared {len(same)}), median {show(same.delta_eer.median())} vs {show(different.delta_eer.median())}, {sources}"
          f"adjusted effect {show(observed, sign=True)} (exact permutation of models: {reached}/{total}, p = {show(reached / total, 4)})")
    if sources:
        for model, row in medians[medians.same <= medians.different].iterrows():
            print(f"    {model} as the source: {show(row.same)} vs {show(row.different)}")
    if better:
        print(f"    largest effect {show(better[0], sign=True)} for the groups " + " and ".join("{" + ", ".join(sorted(group)) + "}" for group in better[1]))
    return reached / total


def transfer_between_models(pairs):
    everywhere = ["dataset", "source"]
    print("\ntransfer of PGD at 20 dB: increase in EER of the victim, encoders from the same or from different pretrained checkpoints")
    for key, name in CORPORA.items():
        compare_pairs(name, pairs[pairs.dataset == key], ["source"])
    p = compare_pairs("three corpora", pairs, everywhere)
    rest = without(pairs, SPECTRA)
    compare_pairs(f"ASVspoof 2019 LA without {SPECTRA}", rest[rest.dataset == LA], ["source"])
    compare_pairs(f"three corpora without {SPECTRA}", rest, everywhere)
    single = pd.Series({model: ols(without(pairs, model), ["shared", "victim_clean"], everywhere) for model in sorted(set(pairs.source))})
    print(f"  three corpora, leaving one model out: adjusted effect {span(single)}, smallest without {single.idxmin()}, largest without {single.idxmax()}")
    observed, reached, total, _ = permutation(pairs, everywhere, first=XLSR | {AASIST3})
    print(f"  three corpora with {AASIST3} in the XLS-R group: adjusted effect {show(observed, sign=True)} ({reached}/{total}, p = {show(reached / total, 4)})")
    return p


def transfer_by_level():
    print("\ntransfer of PGD by SNR: median increase in EER of the victim, same / different pretrained checkpoints (largest with the same checkpoint)")
    frames = {level: transfer_pairs(level=level) for level in (40, 30, 20, 10)}
    for key, name in CORPORA.items():
        cells = []
        for level, frame in frames.items():
            same, different = (frame[(frame.dataset == key) & (frame.shared == flag)].delta_eer for flag in (1, 0))
            cells.append(f"{level} dB {show(same.median())}/{show(different.median())} ({show(same.max())})")
        print(f"  {name}: {', '.join(cells)}")


def transfer_by_attack(pairs):
    print("\ntransfer of FGSM and PGD-L2 at 20 dB: increase in EER of the victim, encoders from the same or from different pretrained checkpoints")
    everywhere = ["dataset", "source"]
    fgsm, bounded = transfer_pairs("fgsm"), transfer_pairs("pgd_l2")
    for name, frame in (("FGSM", fgsm), ("PGD-L2", bounded)):
        for key, corpus in CORPORA.items():
            compare_pairs(f"{name}, {corpus}", frame[frame.dataset == key], ["source"])
        compare_pairs(f"{name}, three corpora", frame, everywhere)
    measured = bounded[["dataset", "source", "victim"]]
    for name, frame in (("PGD", pairs), ("FGSM", fgsm)):
        compare_pairs(f"{name}, the pairs measured with PGD-L2", frame.merge(measured), everywhere)
    moved = bounded[(bounded.source == SPECTRA) & bounded.victim.isin(XLSR)].set_index("victim").delta_eer
    print(f"  PGD-L2 from {SPECTRA} inside the XLS-R group, ASVspoof 2019 LA: {listing(moved.sort_values())}")
    direct = attack[(attack.level == 20) & attack.run_group.isin(["runs", "runs_aasist3", "runs_fine", "runs_spectra"]) & attack.run.str.endswith(("_attack_matrix", "_attack"))]
    rates = direct.pivot(index=["distortion_type", "model_name"], columns="dataset", values="attack_success_rate")
    print("\nattack success rate on the attacked model at 20 dB by corpus")
    print(rates.rename(columns=CORPORA).to_string(float_format=show, na_rep="-"))
    tuned = [*TUNED, SPECTRA]
    print(f"  FGSM on {', '.join(tuned)}: " + ", ".join(f"{name} {span(rates.loc['fgsm'][key][tuned])}" for key, name in CORPORA.items()))


def transfer_details(pairs):
    gain = pairs[pairs.dataset == LA].set_index(["source", "victim"]).delta_eer
    pink = sweep[(sweep.kind == "noise") & (sweep.level == 20)].pivot(index="model_name", columns="dataset", values="delta_eer").drop(LFCC)
    noise = pink[LA]
    group, victim = sorted(XLSR - {SPECTRA}), gain.xs(AASIST3, level="victim")
    print("\ntransfer of PGD at 20 dB, ASVspoof 2019 LA: single models")
    print(f"  pink noise at 20 dB, for comparison: {apart(noise)}; "
          + ", ".join(f"{CORPORA[key]} without {AASIST3} up to {show(pink[key].drop(AASIST3).max())}" for key in (LA21, ITW)))
    print(f"  {AASIST3} as the victim: {span(victim)}, not above pink noise for {(victim <= noise[AASIST3]).sum()} of {len(victim)} sources")
    print(f"  {SPECTRA} -> {AASIST3}: {show(gain[SPECTRA, AASIST3])}")
    print(f"  ssl_aasist -> xlsr_mamba, nes2net_v2, xlsr_linear: {span([gain['ssl_aasist', model] for model in group if model != 'ssl_aasist'])}")
    print(f"\ntransfer of PGD at 20 dB inside the XLS-R group: from {SPECTRA} / to {SPECTRA} / between the other models; most effective source for {SPECTRA}")
    for key, name in CORPORA.items():
        gain = pairs[pairs.dataset == key].set_index(["source", "victim"]).delta_eer
        received = gain.xs(SPECTRA, level="victim")
        others = [gain[one, two] for one in group for two in group if one != two]
        print(f"  {name}: {span(gain[SPECTRA][group])} / {span(received[group])} / {span(others)}; {received.idxmax()} {show(received.max())}")
        gap = (gain[SPECTRA][group] - pink[key][group]).abs().max()
        print(f"    pink noise at 20 dB on the other models: {span(pink[key][group])}, differs from the perturbations of {SPECTRA} by up to {show(gap)}")
    print(f"\ntransfer of PGD at 20 dB between the models trained only on ASVspoof 2019 LA ({', '.join(LA_TRAINED)}): "
          "median increase in EER, same / different pretrained checkpoints / wavlm_linear and the XLS-R group")
    alike = pairs[pairs.source.isin(LA_TRAINED) & pairs.victim.isin(LA_TRAINED)]
    crossed = alike.shared.eq(0) & ~alike.source.isin(RAW) & ~alike.victim.isin(RAW)
    for key, name in CORPORA.items():
        print(f"  {name}: " + " / ".join(show(alike[(alike.dataset == key) & chosen].delta_eer.median()) for chosen in (alike.shared == 1, alike.shared == 0, crossed)))
    print("\noverlap: pairs with different checkpoints above the weakest pair with the same checkpoint")
    rest = without(pairs, SPECTRA)
    for key in (LA, ITW):
        frame = rest[rest.dataset == key]
        weakest = frame[frame.shared == 1].nsmallest(1, "delta_eer").iloc[0]
        above = frame[(frame.shared == 0) & (frame.delta_eer > weakest.delta_eer)]
        print(f"  {CORPORA[key]} without {SPECTRA}: weakest {weakest.source} -> {weakest.victim} {show(weakest.delta_eer)}; above it {len(above)} pairs up to {show(above.delta_eer.max())}: "
              + ", ".join(f"{row.source} -> {row.victim}" for row in above.itertuples()))
    print("\ntransfer of PGD from xlsr_mamba by SNR, ASVspoof 2019 LA: increase in EER of the victim")
    levels = transfer[(transfer.run == "xlsr_mamba_asv19_attack_matrix") & (transfer.distortion_type == "pgd")]
    print(levels.pivot(index="transfer_model", columns="level", values="delta_eer").to_string(float_format=show))


def transfer_by_relation(pairs):
    probes = transfer[(transfer.run_group == "runs_probes") & (transfer.distortion_type == "pgd") & (transfer.level == 20)]
    probes = probes.rename(columns={"source_model": "source", "transfer_model": "victim"})[["source", "victim", "delta_eer"]]
    probes = probes.merge(alignment[alignment.run_group == "runs_probes"][["source", "victim", "sign_alignment_mean"]], on=["source", "victim"], how="left")
    encoder = probes[["source", "victim"]].replace(r"_(linear|mlp)$", "", regex=True)
    siblings = encoder.source == encoder.victim
    similar = encoder.isin(["hubert"]).any(axis=1) & encoder.isin(["wavlm", "wavlmbase"]).any(axis=1)
    wild = pairs[pairs.dataset == ITW]
    tuned, frozen, spectra, wavlm, raw = (wild[["source", "victim"]].isin(models).sum(axis=1) for models in (TUNED, ["xlsr_linear"], [SPECTRA], list(WAVLM), RAW))
    print("\ntransfer of PGD at 20 dB, In-the-Wild, by relation between the source and the victim: pairs, sign alignment of gradients, increase in EER")
    for name, frame in (
        ("one frozen encoder, different heads", probes[siblings]),
        ("encoders tuned from one checkpoint", wild[tuned == 2]),
        ("frozen encoder and encoders tuned from it", wild[(tuned == 1) & (frozen == 1)]),
        (f"{SPECTRA} and the other models of its checkpoint", wild[(spectra == 1) & (tuned + frozen == 1)]),
        ("one checkpoint, different training corpora", wild[wavlm == 2]),
        ("different checkpoints, similar pretraining", probes[similar]),
        ("different checkpoints", wild[(wavlm == 1) & (raw == 0)]),
        ("one model without a pretrained encoder", wild[raw == 1]),
    ):
        print(f"  {name}: {len(frame)}, {span(frame.sign_alignment_mean, 2)}, {span(frame.delta_eer)}")
    strongest = probes.groupby("source").delta_eer.idxmax()
    print(f"  probes on other encoders: the most affected victim shares the frozen encoder for {siblings[strongest].sum()} of {len(strongest)} sources")
    print(f"  probes on other encoders -> ssl_aasist, xlsr_linear: {span(probes[probes.victim.isin(['ssl_aasist', 'xlsr_linear'])].delta_eer)}; "
          f"inside the XLS-R group without {SPECTRA}: {span(wild[tuned + frozen == 2].delta_eer)}")


def mechanism(pairs):
    print("\ngradient alignment and transfer: Spearman rho")
    for name, frame in [(name, pairs[pairs.dataset == key]) for key, name in CORPORA.items()] + [("three corpora", pairs)]:
        print(f"  {name}: n {len(frame)}, sign {show(spearmanr(frame.sign_alignment_mean, frame.delta_eer)[0], 2)}, cosine {show(spearmanr(frame.cosine_mean, frame.delta_eer)[0], 2)}")
    for name, frame in (("all models", pairs), (f"without {SPECTRA}", without(pairs, SPECTRA))):
        base = ols(frame, ["shared", "victim_clean"], ["dataset", "source"])
        mediated = ols(frame, ["shared", "victim_clean", "sign_alignment_mean"], ["dataset", "source"])
        print(f"  adjusted effect of the same checkpoint, {name}: {show(base, sign=True)} -> {show(mediated, sign=True)} with alignment ({show(100 * (1 - mediated / base), 0)} % smaller)")
    spectra = pairs[(pairs.shared == 1) & ((pairs.source == SPECTRA) | (pairs.victim == SPECTRA))].sign_alignment_mean.abs()
    print(f"  {SPECTRA} and the other models of its checkpoint, three corpora: sign alignment up to {show(spectra.max())} in absolute value over {len(spectra)} measurements")
    chosen = pairs[(pairs.dataset == LA) & pairs.source.isin(["xlsr_linear", "nes2net_v2"]) & pairs.victim.isin(["xlsr_linear", "nes2net_v2"])]
    for row in chosen.itertuples():
        print(f"  ASVspoof 2019 LA, {row.source} -> {row.victim}: sign alignment {show(row.sign_alignment_mean)}, increase in EER {show(row.delta_eer)}")
    print(f"  aasist and aasist_asv5, ASVspoof 5: sign alignment {span(alignment[alignment.run_group == 'runs_asv5b'].sign_alignment_mean, 4)}")


def encoder_weights():
    rows = {}
    for model, frame in encoders.groupby("model_name"):
        xlsr, lv60 = (frame[frame.reference.str.endswith(name)].set_index("group") for name in ("xls-r-300m", "large-lv60"))
        distance = 100 * xlsr.relative_distance
        layers = distance[[f"layer_{index:02d}" for index in range(24)]]
        rows[model] = {"cosine": show(xlsr.cosine["all"], 4), "whole, %": show(distance["all"], 1), "layers 1-6, %": span(layers.iloc[:6], 1),
                       "layers 22-24, %": span(layers.iloc[-3:], 1), "all layers, %": span(layers, 1), "cosine with lv60": show(lv60.cosine["all"], 4)}
    print("\nencoder weights against XLS-R 300M: cosine and relative distance; cosine with wav2vec2-large-lv60")
    print(pd.DataFrame(rows).T.to_string())


def probe_seeds():
    boundary = attack[(attack.run_group == "runs_seeds") & (attack.distortion_type == "pgd_restarts")]
    print("\nprobes retrained with other seeds: success rate at the threshold boundary (100 steps x 3 restarts)")
    for (probe, level), frame in boundary.groupby([boundary.model_name.str.replace(r"_s\d$", "", regex=True), "level"]):
        print(f"  {probe} {level:g} dB: {span(frame.attack_success_rate)}")
    moved = transfer[transfer.run.str.endswith(("_transfer", "_to_probes"))]
    names = moved[["source_model", "transfer_model"]].replace(r"_s\d$", "", regex=True)
    spread = moved.delta_eer.groupby([names.source_model, names.transfer_model]).agg(np.ptp)
    print(f"  transfer at 20 dB: increase in EER differs between seeds by up to {show(spread.max(), 2)} over {len(spread)} pairs")


def asvspoof5():
    table = asv5[asv5.attack.isin(["all", "A17", "A18"])].pivot(index="model_name", columns="attack", values="eer")
    print(f"\nASVspoof 5: EER over 16 spoofing methods\n  {listing(table['all'].sort_values())}")
    print("\nASVspoof 5: EER on A17 and on A18 (A17 after the Malafide filter), change")
    for model, change in (table.A18 - table.A17).sort_values(ascending=False).items():
        print(f"  {model}: {show(table.A17[model])} -> {show(table.A18[model])}, {show(change, sign=True)}")


def defences():
    rows = defence[(defence.distortion_type == "pgd") & defence.run_group.isin(["runs_aasist3", "runs_defence", "runs_defence_noise"])]
    rows = rows[(rows.run_group != "runs_defence_noise") | (rows.defence != "encodec_24")]
    rates, costs, bare = (rows.pivot(index=["level", "model_name"], columns="defence", values=name) for name in ("asr_defended", "defence_cost_eer", "asr_attacked"))
    print("\ndefences against PGD at 40 dB: attack success rate without a defence, then with it (change of clean EER)")
    for model in ("aasist", *TUNED, "xlsr_linear", AASIST3):
        print(f"  {model}: {show(bare.mp3_64[40, model])}; " + ", ".join(f"{name} {show(rates[name][40, model])} ({show(costs[name][40, model], sign=True)})" for name in DEFENCES))
    untouched = matrix[(matrix.distortion_type == "pgd") & (matrix.level == 40)].set_index("model_name").attack_success_rate
    print(f"  without a defence the success rate differs from the transfer runs by up to {show((bare.mp3_64[40] - untouched).abs().max())}")
    print(f"  noise at 60 dB changes the success rate by up to {show((rates.noise_60db - bare.noise_60db).abs().max())} at 10-40 dB")
    print("\nbest of these defences by SNR: attack success rate, range over the six models")
    for level in (40, 30, 20, 10):
        lowest = rates.loc[level][DEFENCES].min(axis=1)
        print(f"  {level} dB: {span(lowest)} ({listing(lowest)})")
    adaptive = defence[defence.run_group.str.startswith("runs_eot30") & (defence.defence == "noise_20db")].set_index(["model_name", "level", "distortion_type"])
    print("\nadaptive attack (EOT over 30 noise samples) against 20 dB noise: PGD / EOT without the defence, PGD / EOT with the defence")
    for model in ("ssl_aasist", "xlsr_mamba"):
        for level in (30, 40):
            plain, eot = adaptive.loc[(model, level, "pgd")], adaptive.loc[(model, level, "pgd_eot")]
            print(f"  {model} {level} dB: {show(plain.asr_attacked)} / {show(eot.asr_attacked)}, {show(plain.asr_defended)} / {show(eot.asr_defended)}")
    print("\nthe same attack at 30 dB against defences it was not built for, PGD / EOT; EOT over 4 noise samples against 20 dB noise")
    left = defence[defence.level == 30].set_index(["run_group", "defence", "distortion_type", "model_name"]).asr_defended
    for model in ("ssl_aasist", "xlsr_mamba"):
        rate = left.xs(model, level="model_name")
        cells = [f"{name} {show(rate[f'runs_eot30_{model}', name, 'pgd'])} / {show(rate[f'runs_eot30_{model}', name, 'pgd_eot'])}" for name in ("noise_30db", "encodec_24")]
        print(f"  {model}: {', '.join(cells)}; 4 samples {show(rate['runs_eot', 'noise_20db', 'pgd_eot'])}")


def holm(p_values):
    print("\nHolm correction for the three main tests")
    corrected = 0.0
    for position, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        corrected = max(corrected, min(1.0, p * (len(p_values) - position)))
        print(f"  {name}: p = {show(p, 4)}, corrected {show(corrected, 4)}")


print("models: reference_lfcc_logreg = LFCC-LR, nes2net_v2 = Nes2Net-X, aasist3_kan = AASIST3, aasist_asv5 = AASIST B02, xlsr_linear and wavlm_linear = linear probes")
pairs = transfer_pairs()
rank_p = rank_agreement(clean_quality())
distortions()
noise_p = attack_against_noise()
perceptual_quality()
attack_strength()
masking()
gradient_check()
transfer_p = transfer_between_models(pairs)
transfer_by_level()
transfer_by_attack(pairs)
transfer_details(pairs)
transfer_by_relation(pairs)
mechanism(pairs)
encoder_weights()
probe_seeds()
asvspoof5()
defences()
holm({"order of the models": rank_p, "PGD against noise": noise_p, "same checkpoint and transfer": transfer_p})
