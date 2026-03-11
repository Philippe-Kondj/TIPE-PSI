# -*- coding: utf-8 -*-
"""
Created on Wed Mar 11 14:46:25 2026

@author: PKONDJOYAN1
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import get_window

# ============================================================
# PARAMÈTRES À MODIFIER
# ============================================================

wav_path = "Ex 5.wav"   # chemin vers ton fichier wav

# Liste des températures (°C)
temperatures = [36.5, 36.0, 35.5, 35.0, 34.5, 34.0, 33.5, 33.0,
                32.5, 32.0, 31.5, 31.0, 30.5, 30.0, 29.5]

# Liste des temps écoulés (s) correspondant à chaque palier
# Exemple fictif : à adapter à ton expérience
times_sec = [6, 11, 17, 24, 30, 38, 46, 55,
             64, 75, 86, 99, 113, 130, 149]

# Durée de la fenêtre analysée autour de chaque temps (en secondes)
window_duration = 1.0

# Bande de fréquence à rechercher (utile pour éviter de prendre du bruit)
fmin = 100     # Hz
fmax = 1000    # Hz

# ----------------------------
# Incertitudes expérimentales
# ----------------------------

# Incertitude-type sur la lecture du temps (s)
# ex : si tu penses repérer le palier à ±2 s uniforme :
# u = 2 / sqrt(3) ~ 1.15 s
u_time = 1.0

# Incertitude-type sur la température (°C)
# ex : résolution 0.5 °C affichée => demi-graduation 0.25 °C
# si loi uniforme : u = 0.25/sqrt(3)
u_temp = 0.15

# Monte Carlo
N_mc = 2000
random_seed = 42

# ============================================================
# FONCTIONS
# ============================================================

def read_wav_mono(path):
    fs, signal = wavfile.read(path)

    if signal.ndim == 2:
        signal = signal.mean(axis=1)

    signal = signal.astype(np.float64)
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val

    return fs, signal


def dominant_frequency_fft(segment, fs, fmin=0.0, fmax=None):
    """
    Renvoie la fréquence dominante d'un segment via FFT.
    """
    n = len(segment)
    if n < 8:
        return np.nan

    if fmax is None:
        fmax = fs / 2

    window = get_window("hann", n)
    seg = segment * window

    fft_vals = np.fft.rfft(seg)
    freqs = np.fft.rfftfreq(n, d=1/fs)
    mags = np.abs(fft_vals)

    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return np.nan

    freqs_sel = freqs[mask]
    mags_sel = mags[mask]

    idx = np.argmax(mags_sel)
    return freqs_sel[idx]


def extract_frequency(signal, fs, center_time, window_duration, fmin=0.0, fmax=None):
    """
    Extrait la fréquence dominante autour d'un temps center_time.
    """
    half = window_duration / 2.0
    t1 = center_time - half
    t2 = center_time + half

    i1 = max(0, int(np.floor(t1 * fs)))
    i2 = min(len(signal), int(np.floor(t2 * fs)))

    if i2 <= i1 + 8:
        return np.nan

    segment = signal[i1:i2]
    return dominant_frequency_fft(segment, fs, fmin=fmin, fmax=fmax)


def linear_regression(x, y):
    """
    Régression linéaire y = a x + b
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return np.nan, np.nan, np.full_like(x, np.nan), np.nan

    a, b = np.polyfit(x, y, 1)
    yfit = a * x + b

    ss_res = np.sum((y - yfit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return a, b, yfit, r2


# ============================================================
# LECTURE DU FICHIER WAV
# ============================================================

fs, signal = read_wav_mono(wav_path)

if len(temperatures) != len(times_sec):
    raise ValueError("temperatures et times_sec doivent avoir la même longueur.")

# ============================================================
# EXTRACTION NOMINALE
# ============================================================

frequencies_nominal = np.array([
    extract_frequency(signal, fs, t, window_duration, fmin=fmin, fmax=fmax)
    for t in times_sec
], dtype=float)

# Régression nominale
a_nom, b_nom, _, r2_nom = linear_regression(temperatures, frequencies_nominal)

# ============================================================
# MONTE CARLO
# ============================================================

rng = np.random.default_rng(random_seed)

# Stockage des fréquences simulées à chaque palier
freq_mc = np.full((N_mc, len(times_sec)), np.nan)

# Stockage des paramètres de régression
a_mc = np.full(N_mc, np.nan)
b_mc = np.full(N_mc, np.nan)
r2_mc = np.full(N_mc, np.nan)

for k in range(N_mc):
    # Perturbation des grandeurs d'entrée
    T_sim = temperatures + rng.normal(0, u_temp, size=len(temperatures))
    t_sim = times_sec + rng.normal(0, u_time, size=len(times_sec))

    # Extraction des fréquences simulées
    f_sim = np.array([
        extract_frequency(signal, fs, t, window_duration, fmin=fmin, fmax=fmax)
        for t in t_sim
    ], dtype=float)

    freq_mc[k, :] = f_sim

    # Régression simulée
    a, b, _, r2 = linear_regression(T_sim, f_sim)
    a_mc[k] = a
    b_mc[k] = b
    r2_mc[k] = r2

# ============================================================
# STATISTIQUES MONTE CARLO
# ============================================================

# Fréquences : moyenne et incertitude-type
freq_mean = np.nanmean(freq_mc, axis=0)
freq_std = np.nanstd(freq_mc, axis=0, ddof=1)

# Paramètres de régression
a_mean = np.nanmean(a_mc)
a_std = np.nanstd(a_mc, ddof=1)

b_mean = np.nanmean(b_mc)
b_std = np.nanstd(b_mc, ddof=1)

r2_mean = np.nanmean(r2_mc)
r2_std = np.nanstd(r2_mc, ddof=1)

# Intervalle de confiance 95 % (approx. par percentiles)
a_p2_5, a_p97_5 = np.nanpercentile(a_mc, [2.5, 97.5])
b_p2_5, b_p97_5 = np.nanpercentile(b_mc, [2.5, 97.5])

# ============================================================
# AFFICHAGE CONSOLE
# ============================================================

print("====================================================")
print("MESURES NOMINALES")
print("====================================================")
for i, (T, t, f) in enumerate(zip(temperatures, times_sec, frequencies_nominal), start=1):
    print(f"{i:2d} | T = {T:5.1f} °C | t = {t:7.2f} s | f = {f:8.3f} Hz")

print("\n====================================================")
print("RÉSULTATS MONTE CARLO PAR PALIER")
print("====================================================")
for i, (T, t, fm, uf) in enumerate(zip(temperatures, times_sec, freq_mean, freq_std), start=1):
    print(f"{i:2d} | T = {T:5.1f} °C | t = {t:7.2f} s | f = ({fm:8.3f} ± {uf:6.3f}) Hz")

print("\n====================================================")
print("RÉGRESSION LINÉAIRE (MONTE CARLO)")
print("====================================================")
print(f"Pente a       = ({a_mean:.6f} ± {a_std:.6f}) Hz/°C")
print(f"Ordonnée b    = ({b_mean:.6f} ± {b_std:.6f}) Hz")
print(f"R²            = ({r2_mean:.6f} ± {r2_std:.6f})")
print(f"IC95% pente   = [{a_p2_5:.6f}, {a_p97_5:.6f}] Hz/°C")
print(f"IC95% ordonnée= [{b_p2_5:.6f}, {b_p97_5:.6f}] Hz")

# ============================================================
# TRACÉS
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# ------------------------------------------------------------
# (1) Fréquence en fonction de la température
# ------------------------------------------------------------
ax = axes[0, 0]

ax.errorbar(
    temperatures, freq_mean, yerr=freq_std,
    fmt='o', capsize=4, color='blue', ecolor='black',
    label='Fréquence dominante ± u(Monte Carlo)'
)

# droite moyenne MC
T_line = np.linspace(np.min(temperatures), np.max(temperatures), 300)
f_line = a_mean * T_line + b_mean
ax.plot(T_line, f_line, color='red', label='Régression linéaire')

eq = f"f = ({a_mean:.3f} ± {a_std:.3f}) T + ({b_mean:.3f} ± {b_std:.3f})\nR² = {r2_mean:.3f} ± {r2_std:.3f}"
ax.text(
    0.05, 0.95, eq,
    transform=ax.transAxes,
    va='top',
    bbox=dict(facecolor='white', alpha=0.85),
    fontsize=10
)

ax.set_xlabel("Température (°C)")
ax.set_ylabel("Fréquence dominante (Hz)")
ax.set_title("Fréquence dominante en fonction de la température")
ax.grid(True)
ax.legend()

# ------------------------------------------------------------
# (2) Histogramme de la pente
# ------------------------------------------------------------
ax = axes[0, 1]
ax.hist(a_mc[np.isfinite(a_mc)], bins=40, color='orange', edgecolor='black')
ax.axvline(a_mean, color='red', linestyle='--', label=f"moyenne = {a_mean:.4f}")
ax.set_title("Distribution Monte Carlo de la pente")
ax.set_xlabel("Pente a (Hz/°C)")
ax.set_ylabel("Effectif")
ax.grid(True)
ax.legend()

# ------------------------------------------------------------
# (3) Histogramme de l'ordonnée à l'origine
# ------------------------------------------------------------
ax = axes[1, 0]
ax.hist(b_mc[np.isfinite(b_mc)], bins=40, color='lightgreen', edgecolor='black')
ax.axvline(b_mean, color='red', linestyle='--', label=f"moyenne = {b_mean:.4f}")
ax.set_title("Distribution Monte Carlo de l'ordonnée à l'origine")
ax.set_xlabel("Ordonnée b (Hz)")
ax.set_ylabel("Effectif")
ax.grid(True)
ax.legend()

# ------------------------------------------------------------
# (4) Fréquences nominales vs moyennes MC
# ------------------------------------------------------------
ax = axes[1, 1]
ax.errorbar(
    temperatures, freq_mean, yerr=freq_std,
    fmt='o', capsize=4, label='Moyenne MC ± u'
)
ax.scatter(temperatures, frequencies_nominal, color='red', marker='x', s=80, label='Nominal')
ax.set_title("Comparaison nominal / Monte Carlo")
ax.set_xlabel("Température (°C)")
ax.set_ylabel("Fréquence (Hz)")
ax.grid(True)
ax.legend()

plt.tight_layout()
plt.show()