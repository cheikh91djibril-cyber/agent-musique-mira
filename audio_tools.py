"""Outils audio de Mira : décodage, analyse (tempo, tonalité, structure) et sonneries.

Dépendances : numpy, scipy et l'outil système ffmpeg (déclaré dans packages.txt).
Les résultats sont des ESTIMATIONS automatiques, à vérifier à l'oreille.
"""

import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

SR = 22050  # fréquence d'échantillonnage utilisée pour l'analyse
HOP = 512  # pas pour la détection du tempo
NFFT = 2048
NT = 8192  # fenêtre pour la tonalité et la structure (meilleure précision en fréquence)
HT = 4096
DUREE_MAX_ANALYSE = 600  # on analyse au maximum les 10 premières minutes

NOTES = ["Do", "Do#", "Ré", "Ré#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]
PROFIL_MAJEUR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
PROFIL_MINEUR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def ffmpeg_disponible():
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _fichier_temporaire(octets, nom):
    ext = os.path.splitext(nom)[1].lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", ext):
        ext = ".bin"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
        f.write(octets)
        return f.name


def duree_fichier(octets, nom):
    """Durée du fichier en secondes (ffprobe)."""
    chemin = _fichier_temporaire(octets, nom)
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", chemin],
            capture_output=True, text=True, timeout=60,
        )
        return float(r.stdout.strip())
    except (ValueError, subprocess.SubprocessError):
        raise ValueError("Fichier audio illisible.")
    finally:
        os.unlink(chemin)


def decoder(octets, nom):
    """Décode n'importe quel format audio en signal mono (numpy)."""
    chemin = _fichier_temporaire(octets, nom)
    try:
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", chemin, "-t", str(DUREE_MAX_ANALYSE),
             "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
            capture_output=True, timeout=180,
        )
    except subprocess.SubprocessError:
        raise ValueError("Fichier audio illisible.")
    finally:
        os.unlink(chemin)
    if r.returncode != 0 or len(r.stdout) < SR * 4:
        raise ValueError("Fichier audio illisible ou trop court (moins de 4 secondes).")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


# ---------------------------------------------------------------
# Tempo
# ---------------------------------------------------------------
def estimer_tempo(y):
    f, t, Z = signal.stft(y, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP,
                          boundary=None, padded=False)
    mag = np.abs(Z)
    logm = np.log1p(100.0 * mag)
    flux = np.maximum(0.0, np.diff(logm, axis=1)).sum(axis=0)
    o = flux - flux.mean()
    n = len(o)
    fps = SR / HOP
    if n < fps * 8 or not np.any(o):
        return None, []
    ac = signal.correlate(o, o, mode="full", method="fft")[n - 1:]
    ac = ac / ac[0]
    bpms = np.arange(60.0, 180.5, 0.5)
    lags = fps * 60.0 / bpms
    valeurs = np.interp(lags, np.arange(len(ac)), ac)
    prior = np.exp(-0.5 * (np.log2(bpms / 110.0) / 0.9) ** 2)
    score = valeurs * prior
    bpm = float(bpms[int(np.argmax(score))])
    alternatives = [round(b, 1) for b in (bpm / 2, bpm * 2) if 50 <= b <= 220]
    return round(bpm, 1), alternatives


# ---------------------------------------------------------------
# Tonalité, structure
# ---------------------------------------------------------------
def _caracteristiques(y):
    f, t, Z = signal.stft(y, fs=SR, nperseg=NT, noverlap=NT - HT,
                          boundary=None, padded=False)
    mag = np.abs(Z)
    masque = (f >= 110) & (f <= 2000)
    pcs = np.round(12 * np.log2(f[masque] / 440.0) + 69).astype(int) % 12
    P = np.zeros((12, int(masque.sum())))
    P[pcs, np.arange(len(pcs))] = 1.0
    chroma = P @ (mag[masque] ** 2)
    energie_db = 10 * np.log10((mag ** 2).sum(axis=0) + 1e-10)
    centroide = (f[:, None] * mag).sum(axis=0) / (mag.sum(axis=0) + 1e-9)
    return chroma, energie_db, centroide


def estimer_tonalite(chroma):
    moyenne = chroma.sum(axis=1)
    if moyenne.sum() <= 0:
        return None, None, 0.0
    moyenne = moyenne / moyenne.sum()
    scores = []
    for k in range(12):
        for mode, profil in (("majeur", PROFIL_MAJEUR), ("mineur", PROFIL_MINEUR)):
            c = np.corrcoef(moyenne, np.roll(profil, k))[0, 1]
            scores.append((c, f"{NOTES[k]} {mode}"))
    scores.sort(reverse=True)
    ecart = float(scores[0][0] - scores[1][0])
    return scores[0][1], scores[1][1], ecart


def estimer_sections(chroma, energie_db, centroide, duree):
    n = chroma.shape[1]
    fps = SR / HT
    cn = chroma / (chroma.sum(axis=0, keepdims=True) + 1e-9)

    def z(x):
        return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-9)

    feats = np.vstack([z(cn), 1.5 * z(energie_db[None, :]), z(centroide[None, :])])
    feats = uniform_filter1d(feats, size=max(1, int(2 * fps)), axis=1)

    w = int(6 * fps)
    frontieres = []
    if n > 2 * w + 2:
        cs = np.concatenate([np.zeros((feats.shape[0], 1)), np.cumsum(feats, axis=1)], axis=1)
        nov = np.zeros(n)
        for i in range(w, n - w):
            gauche = (cs[:, i] - cs[:, i - w]) / w
            droite = (cs[:, i + w] - cs[:, i]) / w
            nov[i] = np.linalg.norm(droite - gauche)
        pics, props = signal.find_peaks(nov, distance=int(10 * fps))
        seuil = nov[w:n - w].mean() + 0.5 * nov[w:n - w].std()
        pics = [p for p in pics if nov[p] >= seuil]
        pics.sort(key=lambda p: nov[p], reverse=True)
        k = int(np.clip(round(duree / 30.0), 1, 7))
        pics = sorted(pics[:k])
        frontieres = [(p * HT + NT / 2) / SR for p in pics]
        frontieres = [b for b in frontieres if 6 < b < duree - 6]

    bornes = [0.0] + frontieres + [duree]
    sections = []
    for a, b in zip(bornes[:-1], bornes[1:]):
        ia = int(a * fps)
        ib = max(ia + 1, int(b * fps))
        sections.append({"debut": round(a, 1), "fin": round(b, 1),
                         "energie_db": float(np.mean(energie_db[ia:ib]))})
    maxi = max(s["energie_db"] for s in sections)
    for s in sections:
        s["energie_relative_db"] = round(s.pop("energie_db") - maxi, 1)
    return sections


def analyser(octets, nom):
    y = decoder(octets, nom)
    duree = len(y) / SR
    tronque = duree >= DUREE_MAX_ANALYSE - 1
    tempo, alternatives = estimer_tempo(y)
    chroma, energie_db, centroide = _caracteristiques(y)
    tonalite, tonalite_2, ecart = estimer_tonalite(chroma)
    sections = estimer_sections(chroma, energie_db, centroide, duree)
    niveau = 20 * np.log10(float(np.sqrt(np.mean(y ** 2))) + 1e-9)
    return {
        "duree_s": round(duree, 1),
        "tronque": tronque,
        "tempo_bpm": tempo,
        "tempo_alternatives": alternatives,
        "tonalite": tonalite,
        "tonalite_alternative": tonalite_2,
        "ecart_tonalite": round(ecart, 3),
        "sections": sections,
        "niveau_moyen_dbfs": round(float(niveau), 1),
    }


def horodatage(s):
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def resume_texte(a, nom):
    lignes = [
        f"Fichier : {nom}",
        f"Durée analysée : {horodatage(a['duree_s'])}"
        + (" (limitée aux 10 premières minutes)" if a["tronque"] else ""),
        f"Tempo estimé : {a['tempo_bpm']} BPM (alternatives possibles : "
        f"{', '.join(str(b) for b in a['tempo_alternatives'])})",
        f"Tonalité estimée : {a['tonalite']} (2e hypothèse : {a['tonalite_alternative']} ; "
        f"écart de confiance : {a['ecart_tonalite']}, plus il est petit, moins c'est sûr)",
        f"Niveau sonore moyen : {a['niveau_moyen_dbfs']} dBFS",
        "Sections repérées (changements de timbre, d'harmonie ou d'énergie) :",
    ]
    for i, s in enumerate(a["sections"], 1):
        lignes.append(
            f"  {i}. de {horodatage(s['debut'])} à {horodatage(s['fin'])}, "
            f"énergie {s['energie_relative_db']} dB par rapport à la section la plus forte"
        )
    return "\n".join(lignes)


# ---------------------------------------------------------------
# Sonnerie
# ---------------------------------------------------------------
def creer_sonnerie(octets, nom, debut, duree, fondu=True):
    """Découpe un extrait et l'exporte en MP3 (octets)."""
    chemin = _fichier_temporaire(octets, nom)
    try:
        filtre = []
        if fondu and duree >= 4:
            filtre.append("afade=t=in:st=0:d=1")
            filtre.append(f"afade=t=out:st={duree - 2:.2f}:d=2")
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{debut:.2f}", "-t", f"{duree:.2f}",
               "-i", chemin, "-vn"]
        if filtre:
            cmd += ["-af", ",".join(filtre)]
        cmd += ["-ac", "2", "-ar", "44100", "-b:a", "192k", "-f", "mp3", "-"]
        r = subprocess.run(cmd, capture_output=True, timeout=180)
    except subprocess.SubprocessError:
        raise ValueError("La création de la sonnerie a échoué.")
    finally:
        os.unlink(chemin)
    if r.returncode != 0 or not r.stdout:
        raise ValueError("La création de la sonnerie a échoué.")
    return r.stdout
