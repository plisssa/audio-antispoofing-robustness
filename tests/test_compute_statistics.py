import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def report():
    return subprocess.run([sys.executable, "analysis/compute_statistics.py"], check=True, capture_output=True, text=True).stdout


@pytest.mark.parametrize("line", [
    "In-the-Wild, Cllr above 1: 10 of 11 models",
    "all models, ASVspoof 2019 LA and In-the-Wild: n 11, rho 0.64 (0.06 to 0.89), p = 0.0353",
    "without nes2net_v2 and the linear probes, ASVspoof 2019 LA and In-the-Wild: n 8, rho 0.57 (-0.22 to 0.91), p = 0.1390",
    "aasist: 0.794 (0.769 to 0.820), reverb 0.9",
    "PGD stronger than both noises at every level: 10 of 10 models, sign test p = 0.0010; without aasist3_kan: 9 of 9, p = 0.0020",
    "50 dB: attack 4.31 to 4.39, noise 4.20 to 4.33, STOI 1.000",
    "xlsr_mamba: 45 dB 0.740/0.985, 50 dB 0.465/0.880, 55 dB 0.255/0.525, 60 dB 0.130/0.195; threshold 45-50 / 55-60 dB",
    "strongest attack at 50 dB, all models: 0.575 to 0.999 for 8 models with a pretrained encoder, 0.144 to 0.161 for 2 models on the raw waveform",
    "nes2net_v2: 50 dB 0.420/0.120/0.685, 45 dB 0.590/0.405/0.855",
    "ASVspoof 2019 LA: pairs 90 (shared 22), median 0.485 vs 0.057, sources 6 of 7 (sign test p = 0.0625), adjusted effect +0.357 (exact permutation of models: 2/2520, p = 0.0008)",
    "ASVspoof 2021 LA: pairs 56 (shared 22), median 0.491 vs 0.054, sources 6 of 7 (sign test p = 0.0625), adjusted effect +0.327 (exact permutation of models: 1/168, p = 0.0060)",
    "In-the-Wild: pairs 56 (shared 22), median 0.576 vs 0.120, sources 7 of 7 (sign test p = 0.0078), adjusted effect +0.293 (exact permutation of models: 6/168, p = 0.0357)",
    "three corpora: pairs 202 (shared 66), median 0.517 vs 0.079, adjusted effect +0.327 (exact permutation of models: 27/2520, p = 0.0107)",
    "three corpora without spectra_aasist3: pairs 156 (shared 42), median 0.675 vs 0.089, adjusted effect +0.460 (exact permutation of models: 8/1260, p = 0.0063)",
    "three corpora with aasist3_kan in the XLS-R group: adjusted effect +0.308 (6/1260, p = 0.0048)",
    "ASVspoof 2019 LA: 0.004 to 0.056 / 0.166 to 0.333 / 0.211 to 0.995; nes2net 0.371",
    "ASVspoof 2021 LA: 0.015 to 0.035 / 0.161 to 0.371 / 0.210 to 0.943; nes2net 0.373",
    "In-the-Wild: 0.035 to 0.099 / 0.086 to 0.194 / 0.389 to 0.930; nes2net 0.275",
    "different checkpoints: 20, -0.02 to 0.05, -0.086 to 0.619",
    "three corpora: n 202, sign 0.61, cosine 0.51",
    "all models: +0.327 -> +0.220 with alignment (33 % explained)",
    "transfer at 20 dB: increase in EER differs between seeds by up to 0.07 over 22 pairs",
    "aasist_asv5: 0.037 -> 0.479, +0.442",
    "spectra_aasist3: 0.003 -> 0.015, +0.012",
    "ssl_aasist 30 dB: 0.896 / 0.515, 0.086 / 0.295",
    "PGD against noise: p = 0.0010, corrected 0.0029",
    "same checkpoint and transfer: p = 0.0107, corrected 0.0214",
    "order of the models: p = 0.0353, corrected 0.0353",
])
def test_published_tables_give_the_reported_estimates(report, line):
    assert any(row.endswith(line) for row in report.splitlines())
