import argparse
import os
import subprocess
import tempfile
from math import gcd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from scipy.io import wavfile
from scipy.signal import fftconvolve, resample_poly, stft

RATE = 16000
SECONDS = 3.2
PHRASE = "Audio deepfake detectors must remain reliable in real conditions."
TICKS_HZ = [500, 1000, 2000, 4000, 8000]

parser = argparse.ArgumentParser()
parser.add_argument("--input", default=None)
parser.add_argument("--out", default="figures")
args = parser.parse_args()

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8,
    "axes.linewidth": 0.6, "axes.edgecolor": "#666666", "xtick.color": "#1a1a1a", "ytick.color": "#1a1a1a",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
})


def read_wav(path):
    rate, signal = wavfile.read(path)
    signal = signal.astype(np.float64)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = signal / max(np.abs(signal).max(), 1e-12)
    if rate != RATE:
        divisor = gcd(rate, RATE)
        signal = resample_poly(signal, RATE // divisor, rate // divisor)
    return signal


def synthesize(folder):
    path = os.path.join(folder, "phrase.wav")
    subprocess.run(["espeak-ng", "-v", "en", "-s", "150", "-w", path, PHRASE], check=True)
    return read_wav(path)


def add_noise(signal, snr_db):
    noise = np.random.default_rng(7).standard_normal(len(signal))
    power = np.mean(signal ** 2) / 10 ** (snr_db / 10)
    return signal + noise * np.sqrt(power / np.mean(noise ** 2))


def telephone(signal, folder):
    source, coded, decoded = (os.path.join(folder, name) for name in ("source.wav", "coded.wav", "decoded.wav"))
    wavfile.write(source, RATE, (signal * 32767 * 0.9).astype(np.int16))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", source, "-ar", "8000", "-acodec", "pcm_mulaw", coded], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", coded, "-ar", str(RATE), "-acodec", "pcm_s16le", decoded], check=True)
    return read_wav(decoded)


def reverberate(signal, rt60):
    time = np.arange(int(rt60 * RATE)) / RATE
    response = np.random.default_rng(3).standard_normal(len(time)) * np.exp(-6.9 * time / rt60)
    response[0] = 1.0
    response = response / np.sqrt(np.sum(response ** 2))
    result = fftconvolve(signal, response)[: len(signal)]
    return result / np.abs(result).max()


def mel_filterbank(bands, size):
    top = 2595 * np.log10(1 + RATE / 2 / 700)
    points = 700 * (10 ** (np.linspace(0, top, bands + 2) / 2595) - 1)
    bins = np.floor((size + 1) * points / RATE).astype(int)
    bank = np.zeros((bands, size // 2 + 1))
    for index in range(bands):
        low, center, high = bins[index: index + 3]
        center = center + 1 if center == low else center
        high = center + 1 if high <= center else high
        bank[index, low:center] = (np.arange(low, center) - low) / (center - low)
        bank[index, center:high] = (high - np.arange(center, high)) / (high - center)
    return bank, points[1:-1]


def mel_spectrogram(signal, size=512, hop=160, bands=80):
    _, time, spectrum = stft(signal, fs=RATE, nperseg=size, noverlap=size - hop, padded=False)
    bank, centers = mel_filterbank(bands, size)
    return 10 * np.log10(np.maximum(bank @ np.abs(spectrum) ** 2, 1e-10)), time, centers


def comma(value):
    return f"{value:g}".replace(".", ",").replace("-", "−")


with tempfile.TemporaryDirectory() as folder:
    speech = (read_wav(args.input) if args.input else synthesize(folder))[: int(SECONDS * RATE)]
    panels = [
        ("а", "исходный сигнал", speech),
        ("б", "белый шум, 10 дБ", add_noise(speech, 10)),
        ("в", "G.711 μ-law, 8 кГц", telephone(speech, folder)),
        ("г", "реверберация, RT60 0,5 с", reverberate(speech, 0.5)),
    ]
    spectra = [mel_spectrogram(signal) for _, _, signal in panels]

top = max(levels.max() for levels, _, _ in spectra)
fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.1), sharex=True, sharey=True)
for ax, (letter, title, _), (levels, time, centers) in zip(axes.ravel(), panels, spectra):
    image = ax.imshow(levels, aspect="auto", origin="lower", cmap="magma", vmin=top - 70, vmax=top, extent=[time[0], time[-1], 0, len(levels)])
    ax.text(0, 1.03, letter, transform=ax.transAxes, fontweight="bold", ha="left", va="bottom")
    ax.text(0.045, 1.03, title, transform=ax.transAxes, ha="left", va="bottom")
    ax.set_yticks([int(np.abs(centers - tick).argmin()) for tick in TICKS_HZ], [comma(tick / 1000) for tick in TICKS_HZ])
    ax.set_xticks(np.arange(0, SECONDS, 0.5), [comma(tick) for tick in np.arange(0, SECONDS, 0.5)])
for ax in axes[1]:
    ax.set_xlabel("Время, с")
for ax in axes[:, 0]:
    ax.set_ylabel("Частота, кГц")
fig.subplots_adjust(left=0.07, right=0.89, top=0.95, bottom=0.1, hspace=0.18, wspace=0.07)
bar = fig.colorbar(image, cax=fig.add_axes([0.91, 0.22, 0.02, 0.6]))
bar.outline.set_linewidth(0.6)
bar.ax.yaxis.set_major_locator(MultipleLocator(20))
bar.ax.yaxis.set_major_formatter(lambda value, _: comma(value))
bar.set_label("Уровень, дБ")
os.makedirs(args.out, exist_ok=True)
fig.savefig(os.path.join(args.out, "fig01_spectrogram.png"), dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
print("ok")
