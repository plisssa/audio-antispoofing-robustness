import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def report():
    return subprocess.run([sys.executable, "analysis/compute_statistics.py"], check=True, capture_output=True, text=True).stdout


@pytest.mark.parametrize("line", [
    "In-the-Wild, Cllr above 1: 10 of 11 models",
    "ASVspoof 2019 LA, 4000 per class, errors per class at the five lowest EER: nes2net_v2 4.5, ssl_aasist 8.5, xlsr_mamba 15.5, aasist 28.0, spectra_aasist3 28.5",
    "all models, ASVspoof 2019 LA and In-the-Wild: n 11, rho 0.64 (0.06 to 0.89), p = 0.0353",
    "all models, ASVspoof 2019 LA and ASVspoof 5: n 11, rho 0.41 (-0.25 to 0.81), p = 0.2115",
    "all models, In-the-Wild and ASVspoof 5: n 11, rho 0.93 (0.74 to 0.98), p < 0.0001",
    "without nes2net_v2 and the linear probes, ASVspoof 2019 LA and In-the-Wild: n 8, rho 0.57 (-0.22 to 0.91), p = 0.1390",
    "leaving one model out, ASVspoof 2019 LA and In-the-Wild: rho 0.52 to 0.76, p 0.011 to 0.128",
    "aasist: 0.794 (0.769 to 0.820), reverb 0.9, EER 0.801",
    "on ASVspoof 2021 LA the same kind gives the largest increase for 10 of 11 models",
    "on In-the-Wild the same kind gives the largest increase for 6 of 11 models",
    "quiet beginning removed: aasist 0.174 to 0.199, rawnet2 0.184 to 0.204",
    "any change of the beginning: other models up to 0.119; In-the-Wild, aasist and rawnet2 up to 0.080",
    "PGD stronger than both noises at every level: 10 of 10 models, sign test p = 0.0010; without aasist3_kan: 9 of 9, p = 0.0020",
    "measured SNR of PGD above the nominal one by 0.4 to 3.3 dB",
    "PGD stronger than pink noise at 10, 20, 30 dB: 10 of 10 models",
    "50 dB: attack 4.31 to 4.39, noise 4.20 to 4.33, STOI 1.000",
    "xlsr_mamba: 45 dB 0.740/0.985, 50 dB 0.465/0.880, 55 dB 0.255/0.525, 60 dB 0.130/0.195; threshold 45-50 / 55-60 dB",
    "wavlm_linear 65 dB 0.480 (0.41 to 0.55), xlsr_linear 65 dB 0.591 (0.52 to 0.66), xlsr_mamba 55 dB 0.525 (0.46 to 0.59)",
    "strongest attack at 50 dB, all models: 0.575 to 0.999 for 8 models with a pretrained encoder, 0.144 to 0.161 for 2 models on the raw waveform",
    "nes2net_v2: 50 dB 0.420/0.120/0.685, 45 dB 0.590/0.405/0.855",
    "warm start over the best direct attack at 50 dB: nes2net_v2 0.265, xlsr_mamba 0.150, ssl_aasist 0.075, rawnet2 0.000, aasist -0.010",
    "nes2net_v2, increase in EER under PGD from the best source / direct PGD: 10 dB 0.999/0.888, 20 dB 0.995/0.936, 30 dB 0.955/0.911, 40 dB 0.648/0.575",
    "ssl_aasist: 0.975 at 80 dB, 0.091 for one step along the sign of the gradient at 50 dB",
    "ASVspoof 2019 LA: pairs 90 (shared 22), median 0.485 vs 0.057, sources 6 of 7 (sign test p = 0.0625), adjusted effect +0.357 (exact permutation of models: 2/2520, p = 0.0008)",
    "ASVspoof 2021 LA: pairs 56 (shared 22), median 0.491 vs 0.054, sources 6 of 7 (sign test p = 0.0625), adjusted effect +0.327 (exact permutation of models: 1/168, p = 0.0060)",
    "In-the-Wild: pairs 56 (shared 22), median 0.576 vs 0.120, sources 7 of 7 (sign test p = 0.0078), adjusted effect +0.293 (exact permutation of models: 6/168, p = 0.0357)",
    "three corpora: pairs 202 (shared 66), median 0.517 vs 0.079, adjusted effect +0.327 (exact permutation of models: 27/2520, p = 0.0107)",
    "three corpora without spectra_aasist3: pairs 156 (shared 42), median 0.675 vs 0.089, adjusted effect +0.460 (exact permutation of models: 8/1260, p = 0.0063)",
    "three corpora, leaving one model out: adjusted effect 0.246 to 0.460, smallest without xlsr_mamba, largest without spectra_aasist3",
    "three corpora with aasist3_kan in the XLS-R group: adjusted effect +0.308 (6/1260, p = 0.0048)",
    "ASVspoof 2019 LA: 40 dB 0.076/0.006 (0.741), 30 dB 0.226/0.017 (0.982), 20 dB 0.485/0.057 (0.995), 10 dB 0.628/0.140 (0.999)",
    "FGSM, ASVspoof 2019 LA: pairs 90 (shared 22), median 0.050 vs 0.049, sources 2 of 7 (sign test p = 0.9375), adjusted effect -0.008 (exact permutation of models: 1500/2520, p = 0.5952)",
    "FGSM, three corpora: pairs 202 (shared 66), median 0.072 vs 0.056, adjusted effect +0.050 (exact permutation of models: 166/2520, p = 0.0659)",
    "PGD-L2, three corpora: pairs 156 (shared 50), median 0.625 vs 0.096, adjusted effect +0.378 (exact permutation of models: 2/756, p = 0.0026)",
    "PGD-L2 from spectra_aasist3 inside the XLS-R group, ASVspoof 2019 LA: ssl_aasist 0.006, nes2net_v2 0.013, xlsr_mamba 0.020, xlsr_linear 0.158",
    "ASVspoof 2019 LA 0.059 to 0.119, ASVspoof 2021 LA 0.231 to 0.422, In-the-Wild 0.168 to 0.826",
    "ASVspoof 2019 LA: 0.004 to 0.056 / 0.166 to 0.333 / 0.211 to 0.995; nes2net 0.371",
    "ASVspoof 2021 LA: 0.015 to 0.035 / 0.161 to 0.371 / 0.210 to 0.943; nes2net 0.373",
    "In-the-Wild: 0.035 to 0.099 / 0.086 to 0.194 / 0.389 to 0.930; nes2net 0.275",
    "pink noise at 20 dB on the other models: 0.018 to 0.068, differs from the perturbations of spectra_aasist3 by up to 0.049",
    "ASVspoof 2019 LA: 0.714 / 0.038 / 0.140",
    "In-the-Wild: 0.796 / 0.115 / 0.308",
    "different checkpoints: 20, -0.02 to 0.05, -0.086 to 0.619",
    "three corpora: n 202, sign 0.61, cosine 0.51",
    "all models: +0.327 -> +0.220 with alignment (33 % smaller)",
    "spectra_aasist3 and the other models of its checkpoint, three corpora: sign alignment up to 0.011 in absolute value over 24 measurements",
    "transfer at 20 dB: increase in EER differs between seeds by up to 0.07 over 22 pairs",
    "aasist_asv5 0.229, aasist 0.304, reference_lfcc_logreg 0.336, rawnet2 0.402",
    "aasist_asv5: 0.037 -> 0.479, +0.442",
    "spectra_aasist3: 0.003 -> 0.015, +0.012",
    "30 dB: 0.074 to 0.491 (aasist 0.296, aasist3_kan 0.472, nes2net_v2 0.074, ssl_aasist 0.088, xlsr_linear 0.491, xlsr_mamba 0.204)",
    "20 dB: 0.507 to 0.986 (aasist 0.720, aasist3_kan 0.507, nes2net_v2 0.614, ssl_aasist 0.696, xlsr_linear 0.986, xlsr_mamba 0.617)",
    "ssl_aasist 30 dB: 0.896 / 0.515, 0.086 / 0.295",
    "ssl_aasist: noise_30db 0.746 / 0.453, encodec_24 0.568 / 0.437; 4 samples 0.173",
    "PGD against noise: p = 0.0010, corrected 0.0029",
    "same checkpoint and transfer: p = 0.0107, corrected 0.0214",
    "order of the models: p = 0.0353, corrected 0.0353",
])
def test_published_tables_give_the_reported_estimates(report, line):
    assert any(row.endswith(line) for row in report.splitlines())
