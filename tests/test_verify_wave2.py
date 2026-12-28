import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def report():
    return subprocess.run([sys.executable, "analysis/verify_wave2.py"], check=True, capture_output=True, text=True).stdout


@pytest.mark.parametrize("line", [
    "In-the-Wild, Cllr above 1: 10 of 11 models",
    "all models, ASVspoof 2019 LA and In-the-Wild: n 11, rho 0.64 (0.06 to 0.89), p = 0.0353",
    "models of the first wave, ASVspoof 2019 LA and In-the-Wild: n 8, rho 0.57 (-0.22 to 0.91), p = 0.1390",
    "aasist: 0.794 (0.769 to 0.820), reverb 0.9",
    "PGD stronger than both noises at every level: 10 of 10 models, sign test p = 0.0010; without aasist3_kan: 9 of 9, p = 0.0020",
    "50 dB: attack 4.31 to 4.39, noise 4.20 to 4.33, STOI 1.000",
    "xlsr_mamba: 45 dB 0.740/0.985, 50 dB 0.465/0.880, 55 dB 0.255/0.525, 60 dB 0.130/0.195; threshold 45-50 / 55-60 dB",
    "strongest attack at 50 dB, all models: 0.575 to 0.999 for 8 models with a pretrained encoder, 0.144 to 0.161 for 2 models on the raw waveform",
    "nes2net_v2: 50 dB 0.420/0.120/0.685, 45 dB 0.590/0.405/0.855",
    "ASVspoof 2019 LA: pairs 90 (shared 22), median 0.485 vs 0.057, sources 6 of 7 (sign test p = 0.0625), adjusted effect +0.357 (exact permutation of models: 2/2520, p = 0.0008)",
    "three corpora: pairs 174 (shared 50), median 0.638 vs 0.082, adjusted effect +0.381 (exact permutation of models: 14/2520, p = 0.0056)",
    "three corpora with aasist3_kan in the XLS-R group: adjusted effect +0.352 (2/1260, p = 0.0016)",
    "different checkpoints: 16, 0.01 to 0.05, 0.083 to 0.619",
    "three corpora: n 174, sign 0.66, cosine 0.55",
    "all models: +0.381 -> +0.293 with alignment (23 % explained)",
    "transfer at 20 dB: increase in EER differs between seeds by up to 0.07 over 22 pairs",
    "aasist_asv5: 0.037 -> 0.479, +0.442",
    "spectra_aasist3: 0.003 -> 0.015, +0.012",
    "ssl_aasist 30 dB: 0.896 / 0.515, 0.086 / 0.295",
    "PGD against noise: p = 0.0010, corrected 0.0029",
    "same checkpoint and transfer: p = 0.0056, corrected 0.0111",
    "order of the models: p = 0.0353, corrected 0.0353",
])
def test_published_tables_give_the_reported_estimates(report, line):
    assert any(row.endswith(line) for row in report.splitlines())
