# -*- coding: utf-8 -*-
"""
Created on Wed Mar 11 15:45:18 2026

@author: PKONDJOYAN1
"""


# ============================================================
# IMPORT DES BIBLIOTHÈQUES
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import get_window

# ============================================================
# PARAMÈTRES À MODIFIER
# ============================================================

# Nom / chemin du fichier audio .wav à analyser
wav_path = "Ex 5.wav"

# Liste des températures (en °C) correspondant aux différents paliers
temperatures = [36.5, 36.0, 35.5, 35.0, 34.5, 34.0, 33.5, 33.0,
                32.5, 32.0, 31.5, 31.0, 30.5, 30.0, 29.5]

# Liste des temps écoulés (en s) correspondant aux paliers de température
# Exemple : 6 s correspond à l’instant où le thermomètre indique 36.5 °C
times_sec = [6, 11, 17, 24, 30, 38, 46, 55,
             64, 75, 86, 99, 113, 130, 149]

# Durée de la fenêtre temporelle analysée autour de chaque palier (en s)
# Ici, si center_time = 11 s et window_duration = 1 s,
# on analyse le signal entre 10.5 s et 11.5 s
window_duration = 1.0

# Bande de fréquence dans laquelle on cherche la fréquence dominante
# Cela permet d’éviter de détecter du bruit hors de la zone utile
fmin = 100     # fréquence minimale en Hz
fmax = 1000    # fréquence maximale en Hz

# ============================================================
# INCERTITUDES EXPÉRIMENTALES
# ============================================================

# Incertitude-type sur le temps de repérage d’un palier (en s)
# Exemple : si on estime l’instant du palier à environ ±1 s
u_time = 1.0

# Incertitude-type sur la température (en °C)
# Exemple : si la lecture de température est incertaine d’environ ±0.15 °C
u_temp = 0.15

# Nombre de simulations Monte Carlo
N_mc = 2000

# Graine pour rendre les tirages aléatoires reproductibles
random_seed = 42

# ============================================================
# CONVERSION DES LISTES EN TABLEAUX NUMPY
# ============================================================

# Cette conversion est importante :
# - elle garantit un comportement correct dans les calculs numériques
# - elle permet d’additionner directement du bruit aléatoire aux données
temperatures = np.array(temperatures, dtype=float)
times_sec = np.array(times_sec, dtype=float)

# ============================================================
# FONCTIONS
# ============================================================

def read_wav_mono(path):
    """
    Lit un fichier WAV et renvoie :
    - fs     : fréquence d'échantillonnage (Hz)
    - signal : signal audio mono, converti en float et normalisé

    Si le fichier est stéréo, on moyenne les deux canaux
    pour obtenir un seul signal mono.
    """
    fs, signal = wavfile.read(path)

    # Si le signal possède deux canaux (stéréo),
    # on calcule la moyenne pour obtenir un signal mono
    if signal.ndim == 2:
        signal = signal.mean(axis=1)

    # Conversion en float pour faciliter les calculs
    signal = signal.astype(np.float64)

    # Normalisation de l'amplitude pour que le signal reste
    # dans une gamme numérique confortable (entre -1 et 1 environ)
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val

    return fs, signal


def dominant_frequency_fft(segment, fs, fmin=0.0, fmax=None):
    """
    Détermine la fréquence dominante d’un segment audio à l’aide de la FFT.

    Paramètres
    ----------
    segment : tableau numpy
        Segment du signal à analyser.
    fs : float
        Fréquence d’échantillonnage (Hz).
    fmin : float
        Fréquence minimale de recherche.
    fmax : float ou None
        Fréquence maximale de recherche.
        Si None, on prend fs/2.

    Renvoie
    -------
    freq_dom : float
        Fréquence dominante (Hz), ou NaN si le calcul n’est pas possible.
    """
    n = len(segment)

    # Si le segment est trop court, le calcul n'est pas fiable
    if n < 8:
        return np.nan

    # Si aucune fréquence maximale n’est précisée,
    # on prend la fréquence de Nyquist
    if fmax is None:
        fmax = fs / 2

    # Application d'une fenêtre de Hann pour réduire les effets de bord
    window = get_window("hann", n)
    segment_windowed = segment * window

    # FFT réelle du signal fenêtré
    fft_vals = np.fft.rfft(segment_windowed)

    # Fréquences associées aux coefficients de la FFT
    freqs = np.fft.rfftfreq(n, d=1/fs)

    # Module de la FFT = amplitude spectrale
    mags = np.abs(fft_vals)

    # On ne garde que les fréquences dans la bande utile [fmin, fmax]
    mask = (freqs >= fmin) & (freqs <= fmax)

    # Si aucun point spectral ne tombe dans la bande choisie
    if not np.any(mask):
        return np.nan

    freqs_sel = freqs[mask]
    mags_sel = mags[mask]

    # Recherche de l'indice du pic d'amplitude maximal
    idx_max = np.argmax(mags_sel)

    # Renvoie la fréquence correspondant au pic principal
    return freqs_sel[idx_max]


def extract_frequency(signal, fs, center_time, window_duration, fmin=0.0, fmax=None):
    """
    Extrait la fréquence dominante autour d’un instant donné.

    On prend une fenêtre temporelle centrée sur center_time,
    puis on calcule sa fréquence dominante par FFT.

    Paramètres
    ----------
    signal : tableau numpy
        Signal audio complet.
    fs : float
        Fréquence d’échantillonnage (Hz).
    center_time : float
        Temps central de la fenêtre (s).
    window_duration : float
        Durée totale de la fenêtre (s).
    fmin, fmax : float
        Bande fréquentielle recherchée.

    Renvoie
    -------
    freq_dom : float
        Fréquence dominante extraite du segment (Hz).
    """
    half = window_duration / 2.0

    # Bornes temporelles de la fenêtre
    t1 = center_time - half
    t2 = center_time + half

    # Conversion temps -> indices d'échantillons
    i1 = max(0, int(np.floor(t1 * fs)))
    i2 = min(len(signal), int(np.floor(t2 * fs)))

    # Si la fenêtre est trop petite, on renvoie NaN
    if i2 <= i1 + 8:
        return np.nan

    # Extraction du segment audio
    segment = signal[i1:i2]

    # Calcul de la fréquence dominante sur ce segment
    return dominant_frequency_fft(segment, fs, fmin=fmin, fmax=fmax)


def linear_regression(x, y):
    """
    Effectue une régression linéaire y = a*x + b.

    Paramètres
    ----------
    x : tableau
        Variable explicative (ici la température).
    y : tableau
        Variable expliquée (ici la fréquence).

    Renvoie
    -------
    a : float
        Pente de la droite.
    b : float
        Ordonnée à l’origine.
    yfit : tableau
        Valeurs ajustées.
    r2 : float
        Coefficient de détermination.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # On supprime les valeurs non définies éventuelles
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    # Il faut au moins 2 points pour ajuster une droite
    if len(x) < 2:
        return np.nan, np.nan, np.full_like(x, np.nan), np.nan

    # Régression linéaire
    a, b = np.polyfit(x, y, 1)

    # Valeurs prédites par le modèle
    yfit = a * x + b

    # Calcul du coefficient de détermination R²
    ss_res = np.sum((y - yfit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    if ss_tot > 0:
        r2 = 1 - ss_res / ss_tot
    else:
        r2 = np.nan

    return a, b, yfit, r2

# ============================================================
# LECTURE DU FICHIER AUDIO
# ============================================================

# Lecture du wav
fs, signal = read_wav_mono(wav_path)

# Vérification de cohérence :
# il faut une température par temps correspondant
if len(temperatures) != len(times_sec):
    raise ValueError("temperatures et times_sec doivent avoir la même longueur.")

# ============================================================
# EXTRACTION NOMINALE DES FRÉQUENCES
# ============================================================

# On extrait, pour chaque temps de palier, la fréquence dominante
# sans perturbation aléatoire
frequencies_nominal = np.array([
    extract_frequency(signal, fs, t, window_duration, fmin=fmin, fmax=fmax)
    for t in times_sec
], dtype=float)

# Régression linéaire sur les données nominales
a_nom, b_nom, yfit_nom, r2_nom = linear_regression(temperatures, frequencies_nominal)

# ============================================================
# MONTE CARLO
# ============================================================

# Générateur aléatoire
rng = np.random.default_rng(random_seed)

# Tableau pour stocker les fréquences extraites à chaque simulation
# Dimensions : (nombre de simulations) x (nombre de paliers)
freq_mc = np.full((N_mc, len(times_sec)), np.nan)

# Tableaux pour stocker les paramètres de régression à chaque simulation
a_mc = np.full(N_mc, np.nan)
b_mc = np.full(N_mc, np.nan)
r2_mc = np.full(N_mc, np.nan)

# Boucle principale Monte Carlo
for k in range(N_mc):

    # On perturbe les températures selon une loi normale
    T_sim = temperatures + rng.normal(0, u_temp, size=len(temperatures))

    # On perturbe les temps selon une loi normale
    t_sim = times_sec + rng.normal(0, u_time, size=len(times_sec))

    # On extrait les fréquences dominantes aux temps perturbés
    f_sim = np.array([
        extract_frequency(signal, fs, t, window_duration, fmin=fmin, fmax=fmax)
        for t in t_sim
    ], dtype=float)

    # Stockage des fréquences simulées
    freq_mc[k, :] = f_sim

    # Régression sur les données simulées
    a, b, _, r2 = linear_regression(T_sim, f_sim)

    # Stockage des paramètres
    a_mc[k] = a
    b_mc[k] = b
    r2_mc[k] = r2

# ============================================================
# TRAITEMENT STATISTIQUE DES RÉSULTATS MONTE CARLO
# ============================================================

# Moyenne et écart-type des fréquences pour chaque palier
freq_mean = np.nanmean(freq_mc, axis=0)
freq_std = np.nanstd(freq_mc, axis=0, ddof=1)

# Moyenne et écart-type des paramètres de régression
a_mean = np.nanmean(a_mc)
a_std = np.nanstd(a_mc, ddof=1)

b_mean = np.nanmean(b_mc)
b_std = np.nanstd(b_mc, ddof=1)

r2_mean = np.nanmean(r2_mc)
r2_std = np.nanstd(r2_mc, ddof=1)

# Intervalles empiriques à 95 % sur a et b
a_p2_5, a_p97_5 = np.nanpercentile(a_mc, [2.5, 97.5])
b_p2_5, b_p97_5 = np.nanpercentile(b_mc, [2.5, 97.5])

# ============================================================
# AFFICHAGE DANS LA CONSOLE
# ============================================================

print("\n==================== MESURES NOMINALES ====================")
for T, t, f in zip(temperatures, times_sec, frequencies_nominal):
    print(f"T = {T:5.1f} °C | t = {t:6.1f} s | f = {f:8.3f} Hz")

print("\n=========== RÉSULTATS MONTE CARLO PAR PALIER ===========")
for T, f_m, f_s in zip(temperatures, freq_mean, freq_std):
    print(f"T = {T:5.1f} °C | f = {f_m:8.3f} ± {f_s:6.3f} Hz")

print("\n================ RÉGRESSION LINÉAIRE =================")
print(f"Pente a               = {a_mean:.6f} ± {a_std:.6f} Hz/°C")
print(f"Ordonnée à l'origine b = {b_mean:.6f} ± {b_std:.6f} Hz")
print(f"R²                    = {r2_mean:.6f} ± {r2_std:.6f}")
print(f"Intervalle 95 % sur a = [{a_p2_5:.6f} ; {a_p97_5:.6f}]")
print(f"Intervalle 95 % sur b = [{b_p2_5:.6f} ; {b_p97_5:.6f}]")

# ============================================================
# PRÉPARATION DE LA DROITE DE RÉGRESSION MOYENNE
# ============================================================

# Axe en température pour tracer la droite de régression
T_line = np.linspace(np.min(temperatures), np.max(temperatures), 300)
f_line = a_mean * T_line + b_mean

# ============================================================
# TRACÉS GRAPHIQUES
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# ------------------------------------------------------------
# 1) Graphe principal : fréquence en fonction de la température
# ------------------------------------------------------------
ax = axes[0, 0]

ax.errorbar(
    temperatures, freq_mean, yerr=freq_std,
    fmt='o', capsize=4,
    color='blue', ecolor='black',
    label='Fréquence dominante ± u(MC)'
)

ax.plot(T_line, f_line, color='red', label='Régression linéaire')

ax.set_xlabel("Température (°C)")
ax.set_ylabel("Fréquence (Hz)")
ax.set_title("Fréquence en fonction de la température")
ax.grid(True)
ax.legend()

# Texte affiché sur le graphe
equation_text = (
    f"f = ({a_mean:.3f} ± {a_std:.3f}) T + ({b_mean:.3f} ± {b_std:.3f})\n"
    f"R² = {r2_mean:.3f} ± {r2_std:.3f}"
)
ax.text(
    0.02, 0.98, equation_text,
    transform=ax.transAxes,
    verticalalignment='top',
    bbox=dict(facecolor='white', alpha=0.85)
)

# ------------------------------------------------------------
# 2) Histogramme des pentes a
# ------------------------------------------------------------
ax = axes[0, 1]

valid_a = a_mc[np.isfinite(a_mc)]
ax.hist(valid_a, bins=40, color='orange', edgecolor='black')
ax.axvline(a_mean, color='red', linestyle='--', label=f"moyenne = {a_mean:.4f}")

ax.set_xlabel("Pente a (Hz/°C)")
ax.set_ylabel("Effectif")
ax.set_title("Distribution Monte Carlo de la pente")
ax.grid(True)
ax.legend()

# ------------------------------------------------------------
# 3) Histogramme des ordonnées à l'origine b
# ------------------------------------------------------------
ax = axes[1, 0]

valid_b = b_mc[np.isfinite(b_mc)]
ax.hist(valid_b, bins=40, color='lightgreen', edgecolor='black')
ax.axvline(b_mean, color='red', linestyle='--', label=f"moyenne = {b_mean:.2f}")

ax.set_xlabel("Ordonnée à l'origine b (Hz)")
ax.set_ylabel("Effectif")
ax.set_title("Distribution Monte Carlo de l'ordonnée à l'origine")
ax.grid(True)
ax.legend()

# ------------------------------------------------------------
# 4) Comparaison nominal / moyenne Monte Carlo
# ------------------------------------------------------------
ax = axes[1, 1]

ax.errorbar(
    temperatures, freq_mean, yerr=freq_std,
    fmt='o', capsize=4,
    color='blue', ecolor='black',
    label='Moyenne MC ± u'
)

ax.scatter(
    temperatures, frequencies_nominal,
    color='red', marker='x', s=80,
    label='Valeurs nominales'
)

ax.set_xlabel("Température (°C)")
ax.set_ylabel("Fréquence (Hz)")
ax.set_title("Comparaison nominal / Monte Carlo")
ax.grid(True)
ax.legend()

plt.tight_layout()
plt.show()
