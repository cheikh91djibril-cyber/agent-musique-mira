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


# ---------------------------------------------------------------
# Transcription d'une mélodie (une seule note à la fois) en partition ABC
# ---------------------------------------------------------------
DUREE_MAX_TRANSCRIPTION = 90  # secondes
_NOM_CLE_MAJEURE = {0: ("C", 0), 1: ("Db", -5), 2: ("D", 2), 3: ("Eb", -3), 4: ("E", 4), 5: ("F", -1),
                    6: ("F#", 6), 7: ("G", 1), 8: ("Ab", -4), 9: ("A", 3), 10: ("Bb", -2), 11: ("B", 5)}
_NOM_CLE_MINEURE = {0: "Cm", 1: "C#m", 2: "Dm", 3: "Ebm", 4: "Em", 5: "Fm", 6: "F#m", 7: "Gm", 8: "G#m", 9: "Am", 10: "Bbm", 11: "Bm"}
_BASE_LETTRE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_DIESES = ["F", "C", "G", "D", "A", "E", "B"]
_BEMOLS = ["B", "E", "A", "D", "G", "C", "F"]


def suivre_hauteur(y, sr=SR, fmin=70.0, fmax=1100.0, pas_s=0.01, seuil=0.15):
    """Hauteur fondamentale image par image (méthode YIN). Retourne (midi flottant ou nan, confiance, niveau RMS)."""
    y = np.asarray(y, dtype=np.float64)
    W = 1024
    tau_max = int(sr / fmin) + 1
    tau_min = max(2, int(sr / fmax))
    hop = max(1, int(sr * pas_s))
    n_fft = 2048
    long_cadre = W + tau_max + 1
    debuts = np.arange(0, len(y) - long_cadre, hop)
    if len(debuts) < 5:
        raise ValueError("Extrait trop court pour être transcrit.")
    midi = np.full(len(debuts), np.nan)
    conf = np.zeros(len(debuts))
    rms = np.zeros(len(debuts))
    taus = np.arange(tau_max + 1)
    for debut_lot in range(0, len(debuts), 400):
        idx = debuts[debut_lot:debut_lot + 400]
        cadres = np.stack([y[i:i + long_cadre] for i in idx])
        tete = cadres[:, :W]
        X = np.fft.rfft(tete, n_fft, axis=1)
        Z = np.fft.rfft(cadres, n_fft, axis=1)
        r = np.fft.irfft(np.conj(X) * Z, n_fft, axis=1)[:, :tau_max + 1]
        e = np.concatenate([np.zeros((len(idx), 1)), np.cumsum(cadres ** 2, axis=1)], axis=1)
        e0 = e[:, W] - e[:, 0]
        etau = e[:, taus + W] - e[:, taus]
        d = e0[:, None] + etau - 2.0 * r
        d = np.maximum(d, 0.0)
        cum = np.cumsum(d[:, 1:], axis=1)
        dn = np.ones_like(d)
        dn[:, 1:] = d[:, 1:] * taus[1:][None, :] / np.maximum(cum, 1e-12)
        for k in range(len(idx)):
            rms[debut_lot + k] = np.sqrt(e0[k] / W)
            v = dn[k]
            tau = None
            t = tau_min
            while t < tau_max - 1:
                if v[t] < seuil:
                    while t + 1 < tau_max and v[t + 1] < v[t]:
                        t += 1
                    tau = t
                    break
                t += 1
            if tau is None:
                t = tau_min + int(np.argmin(v[tau_min:tau_max]))
                if v[t] > 0.35:
                    continue
                tau = t
            a, b, c = v[tau - 1], v[tau], v[tau + 1]
            den = a - 2 * b + c
            dec = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
            T = tau + max(-1.0, min(1.0, dec))
            if T <= 0:
                continue
            midi[debut_lot + k] = 69.0 + 12.0 * np.log2(sr / T / 440.0)
            conf[debut_lot + k] = 1.0 - v[tau]
    return midi, conf, rms, pas_s


def segmenter_notes(midi, conf, rms, pas_s, duree_min_s=0.09, silence_db=-38.0):
    """Regroupe les images en notes. Retourne ([(début_s, fin_s, hauteur_midi_entière)], décalage_accord_en_demi-tons)."""
    n = len(midi)
    ref = np.percentile(rms, 95) + 1e-9
    porte = rms > ref * 10 ** (silence_db / 20.0)
    voise = porte & (conf > 0.6) & ~np.isnan(midi)
    # accordage global : décalage moyen par rapport au demi-ton le plus proche
    decalage = 0.0
    if voise.sum() > 10:
        fr = midi[voise] - np.round(midi[voise])
        decalage = float(np.angle(np.mean(np.exp(2j * np.pi * fr))) / (2 * np.pi))
        decalage = max(-0.5, min(0.5, decalage))
    m = midi - decalage
    # suivi avec hystérésis (tolère le vibrato)
    etats = []   # par image : hauteur entière ou None
    courant = None
    candidat, nb_cand = None, 0
    for i in range(n):
        if not voise[i]:
            etats.append(None)
            courant, candidat, nb_cand = None, None, 0
            continue
        v = m[i]
        if courant is None:
            courant = int(round(v)); candidat, nb_cand = None, 0
        elif abs(v - courant) > 0.65:
            c = int(round(v))
            if c == candidat:
                nb_cand += 1
            else:
                candidat, nb_cand = c, 1
            if nb_cand >= 3:
                courant, candidat, nb_cand = c, None, 0
        else:
            candidat, nb_cand = None, 0
        etats.append(courant)
    # rattache les 3 images de bascule à la nouvelle note (décalage de 2 images vers l'arrière)
    for i in range(2, n):
        if etats[i] is not None and etats[i - 1] is not None and etats[i] != etats[i - 1] and etats[i - 2] == etats[i - 1]:
            for j in (i - 2, i - 1):
                if etats[j] is not None and abs(etats[j] - etats[i]) >= 1 and abs(m[j] - etats[i]) < abs(m[j] - etats[j]):
                    etats[j] = etats[i]
    # séparation d'une même hauteur répétée : creux net du niveau sonore
    for i in range(6, n):
        if etats[i] is not None and etats[i - 1] == etats[i]:
            creux = np.min(rms[i - 6:i])
            if creux < 0.45 * rms[i] and rms[i] > 1.6 * creux and rms[i] > rms[i - 1] * 1.15:
                etats[i - 1] = None if rms[i - 1] <= creux * 1.05 else etats[i - 1]
    # découpe en segments
    segs = []
    i = 0
    while i < n:
        if etats[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and etats[j + 1] == etats[i]:
            j += 1
        segs.append([i, j + 1, etats[i]])
        i = j + 1
    min_im = max(1, int(round(duree_min_s / pas_s)))
    # absorbe les segments trop courts
    changed = True
    while changed:
        changed = False
        for k, (a, b, h) in enumerate(segs):
            if b - a < min_im:
                prec = segs[k - 1] if k > 0 and segs[k - 1][1] >= a - 2 else None
                suiv = segs[k + 1] if k + 1 < len(segs) and segs[k + 1][0] <= b + 2 else None
                if prec and suiv and prec[2] == suiv[2]:
                    prec[1] = suiv[1]
                    del segs[k:k + 2]
                elif prec and (not suiv or (prec[1] - prec[0]) >= (suiv[1] - suiv[0])):
                    prec[1] = b
                    del segs[k]
                elif suiv:
                    suiv[0] = a
                    del segs[k]
                else:
                    del segs[k]
                changed = True
                break
    # fusionne les segments voisins de même hauteur séparés par un très court trou
    fus = []
    for s in segs:
        if fus and fus[-1][2] == s[2] and s[0] - fus[-1][1] <= 2 and not _creux_net(rms, fus[-1][1], s[0]):
            fus[-1][1] = s[1]
        else:
            fus.append(s)
    notes = [(a * pas_s, b * pas_s, h) for a, b, h in fus]
    return notes, decalage


def _creux_net(rms, i, j):
    return False


def choisir_tonalite(notes):
    """Tonalité la plus probable (profils de Krumhansl) à partir des notes, pondérées par la durée. Retourne (nom ABC, nombre d'altérations)."""
    if not notes:
        return "C", 0
    h = np.zeros(12)
    for a, b, p in notes:
        h[p % 12] += (b - a)
    meilleur = (-9.0, 0, "maj")
    for t in range(12):
        for mode, prof in (("maj", PROFIL_MAJEUR), ("min", PROFIL_MINEUR)):
            c = np.corrcoef(h, np.roll(prof, t))[0, 1]
            if np.isnan(c):
                continue
            if c > meilleur[0]:
                meilleur = (c, t, mode)
    _, t, mode = meilleur
    rel = t if mode == "maj" else (t + 3) % 12
    nom_maj, alt = _NOM_CLE_MAJEURE[rel]
    return (nom_maj if mode == "maj" else _NOM_CLE_MINEURE[t]), alt


def _alterations_cle(alt):
    d = {l: 0 for l in "CDEFGAB"}
    if alt > 0:
        for l in _DIESES[:alt]:
            d[l] = 1
    elif alt < 0:
        for l in _BEMOLS[:-alt]:
            d[l] = -1
    return d


def _epeler(m, cle_alt, etat_mesure):
    """Écrit la hauteur midi m en ABC ; met à jour les altérations de la mesure en cours."""
    cle = _alterations_cle(cle_alt)
    pc = m % 12
    choix = None
    for l, base in _BASE_LETTRE.items():
        if (base + cle[l]) % 12 == pc:
            choix = (l, cle[l])
            break
    if choix is None and pc in (0, 2, 4, 5, 7, 9, 11):
        choix = ({0: "C", 2: "D", 4: "E", 5: "F", 7: "G", 9: "A", 11: "B"}[pc], 0)   # note naturelle, hors de l'armure
    if choix is None:
        if cle_alt >= 0:
            table = {1: ("C", 1), 3: ("D", 1), 6: ("F", 1), 8: ("G", 1), 10: ("A", 1)}
        else:
            table = {1: ("D", -1), 3: ("E", -1), 6: ("G", -1), 8: ("A", -1), 10: ("B", -1)}
        choix = table[pc]
    l, acc = choix
    octave = (m - acc - _BASE_LETTRE[l]) // 12 - 1
    cle_note = (l, octave)
    courant = etat_mesure.get(cle_note, cle[l])
    prefixe = ""
    if acc != courant:
        prefixe = {1: "^", -1: "_", 0: "="}[acc]
    etat_mesure[cle_note] = acc
    if octave >= 5:
        txt = l.lower() + "'" * (octave - 5)
    else:
        txt = l + "," * (4 - octave)
    return prefixe + txt


def affiner_tempo(notes, tempo, grille="1/16", ecart_max=0.08):
    """Cherche, à ±8 % du tempo donné, celui qui range le mieux les débuts de notes sur la grille (corrige une dérive lente)."""
    if len(notes) < 6:
        return tempo
    tpb = 4 if grille == "1/16" else 2
    t0 = notes[0][0]
    deb = np.array([a - t0 for a, _, _ in notes])
    meilleur, cout_m = tempo, None
    for f in np.arange(1 - ecart_max, 1 + ecart_max + 1e-9, 0.001):
        tp = tempo * f
        x = deb / (60.0 / tp / tpb)
        cout = float(np.mean(np.abs(x - np.round(x)))) + 0.15 * abs(f - 1.0)
        if cout_m is None or cout < cout_m - 1e-9:
            meilleur, cout_m = tp, cout
    return float(meilleur)


def notes_vers_abc(notes, tempo, meter=(4, 4), titre="Transcription", grille="1/16", tonalite=None):
    """Quantifie les notes sur une grille et écrit la partition ABC (mesures complètes, silences, liaisons de prolongation)."""
    if not notes:
        raise ValueError("Aucune note n'a été détectée dans cet extrait.")
    tpb = 4 if grille == "1/16" else 2           # cases par noire
    unite = 16 if tpb == 4 else 8
    num, den = meter
    mesure = int(round(tpb * 4 * num / den))
    tick = 60.0 / tempo / tpb
    t0 = notes[0][0]
    evts = []
    fin_prec = 0
    for a, b, p in notes:
        s = int(round((a - t0) / tick))
        e = int(round((b - t0) / tick))
        s = max(s, fin_prec)
        if e <= s:
            e = s + 1
        evts.append([s, e - s, p])
        fin_prec = e
    total = evts[-1][0] + evts[-1][1]
    nb_mesures = max(1, -(-total // mesure))
    nom_cle, alt = (tonalite if tonalite else choisir_tonalite(notes))
    # place les notes et les silences dans les mesures
    pieces = []   # (début, durée, hauteur ou None)
    pos = 0
    for s, d, p in evts:
        if s > pos:
            pieces.append((pos, s - pos, None))
        pieces.append((s, d, p))
        pos = s + d
    if pos < nb_mesures * mesure:
        pieces.append((pos, nb_mesures * mesure - pos, None))
    lignes = []
    mes_txt = []
    etat = {}
    for (s, d, p) in pieces:
        restant = d
        debut = s
        while restant > 0:
            fin_mesure = (debut // mesure + 1) * mesure
            part = min(restant, fin_mesure - debut)
            if p is None:
                tok = "z" + (str(part) if part > 1 else "")
            else:
                tok = _epeler(p, alt, etat) + (str(part) if part > 1 else "")
                if restant - part > 0:
                    tok += "-"
            mes_txt.append(tok)
            debut += part
            restant -= part
            if debut % mesure == 0:
                lignes.append(" ".join(mes_txt))
                mes_txt = []
                etat = {}
    if mes_txt:
        lignes.append(" ".join(mes_txt))
    corps = []
    for k in range(0, len(lignes), 4):
        corps.append(" | ".join(lignes[k:k + 4]) + (" |]" if k + 4 >= len(lignes) else " |"))
    titre = re.sub(r"[\r\n]+", " ", str(titre))[:80]
    entete = [f"X:1", f"T:{titre}", f"M:{num}/{den}", f"L:1/{unite}", f"Q:1/4={int(round(tempo))}", f"K:{nom_cle}"]
    return "\n".join(entete + corps) + "\n", {"mesures": len(lignes), "notes": len(evts), "tonalite": nom_cle}


def transcrire_melodie(octets, nom, debut=0.0, duree=45.0, tempo=None, meter=(4, 4), grille="1/16",
                       duree_min_ms=90, titre=None, affiner=True):
    """Transcrit une mélodie à une voix (chant, sifflement, instrument seul) en ABC. Retourne (abc, infos)."""
    duree = min(float(duree), DUREE_MAX_TRANSCRIPTION)
    chemin = _fichier_temporaire(octets, nom)
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, debut):.2f}", "-t", f"{duree:.2f}", "-i", chemin,
                            "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, timeout=180)
    except subprocess.SubprocessError:
        raise ValueError("Fichier audio illisible.")
    finally:
        os.unlink(chemin)
    if r.returncode != 0 or len(r.stdout) < SR * 4 * 2:
        raise ValueError("Extrait audio illisible ou trop court.")
    y = np.frombuffer(r.stdout, dtype=np.float32).copy()
    return transcrire_signal(y, tempo=tempo, meter=meter, grille=grille, duree_min_ms=duree_min_ms,
                             affiner=affiner, titre=titre or re.sub(r"\.[A-Za-z0-9]{2,4}$", "", nom or "") or "Transcription")


def transcrire_signal(y, tempo=None, meter=(4, 4), grille="1/16", duree_min_ms=90, titre="Transcription", affiner=True):
    y = np.asarray(y, dtype=np.float32)
    infos = {}
    if tempo is None:
        tempo, alts = estimer_tempo(y) if len(y) > SR * 8 else (None, [])
        infos["tempo_estime"] = True
        tempo = tempo or 100.0
    midi, conf, rms, pas = suivre_hauteur(y)
    notes, decalage = segmenter_notes(midi, conf, rms, pas, duree_min_s=duree_min_ms / 1000.0)
    tempo = float(tempo)
    if affiner:
        tempo = affiner_tempo(notes, tempo, grille)
    abc, i2 = notes_vers_abc(notes, tempo, meter=meter, grille=grille, titre=titre)
    infos.update(i2)
    infos["tempo"] = round(tempo, 1)
    infos["accordage_cents"] = int(round(decalage * 100))
    infos["duree_s"] = round(len(y) / SR, 1)
    return abc, infos
