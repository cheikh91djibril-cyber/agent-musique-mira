"""Atelier partition de Mira.

Lit une partition (photo -> ABC via Claude, texte en lettres/solfege, ABC, MIDI),
puis la joue avec un instrument synthetique (piano, guitare, basse, violon, batterie).
Aucune dependance autre que numpy, scipy, PIL (optionnel) et ffmpeg (optionnel, pour le MP3).
"""
import base64
import io
import re
import struct
import subprocess
import tempfile
import os
import wave
from fractions import Fraction

import numpy as np

SR = 22050
MAX_SECONDES = 300
MAX_NOTES = 4000

INSTRUMENTS = ["Piano", "Guitare", "Basse", "Violon", "Batterie"]
PROGRAMMES = {"Piano": 0, "Guitare": 24, "Basse": 33, "Violon": 40, "Batterie": 0}

# ---------------------------------------------------------------- ABC

NOTE_BASE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ORDRE_DIESES = "FCGDAEB"
ORDRE_BEMOLS = "BEADGCF"
TONIC_FIFTHS = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F": -1}
MODES = {"": 0, "maj": 0, "ion": 0, "m": -3, "min": -3, "aeo": -3,
         "mix": -1, "dor": -2, "phr": -4, "lyd": 1, "loc": -5}
TUPLET_Q = {2: 3, 3: 2, 4: 3, 5: 2, 6: 2, 7: 2, 8: 3, 9: 2}


def _cle_vers_alterations(valeur):
    """'G', 'Bb', 'F#m', 'D dor' -> dict lettre -> decalage (+1/-1)."""
    v = valeur.strip().split("%")[0].strip()
    m = re.match(r"^([A-Ga-g])([#b]?)\s*([A-Za-z]*)", v)
    if not m or v.lower().startswith(("none", "hp", "hump")):
        return {}
    lettre, alt, mode = m.group(1).upper(), m.group(2), m.group(3).lower()[:3]
    if mode.startswith("m") and mode not in ("mix",):
        mode = "m"
    quint = TONIC_FIFTHS[lettre] + (7 if alt == "#" else -7 if alt == "b" else 0)
    quint += MODES.get(mode, 0)
    quint = max(-7, min(7, quint))
    res = {}
    if quint > 0:
        for c in ORDRE_DIESES[:quint]:
            res[c] = 1
    elif quint < 0:
        for c in ORDRE_BEMOLS[:-quint]:
            res[c] = -1
    return res


def _fraction_longueur(s, i):
    """Lit une longueur ABC (3, /2, 3/2, //) a partir de s[i]. Retourne (Fraction, i)."""
    num = ""
    while i < len(s) and s[i].isdigit():
        num += s[i]
        i += 1
    n = int(num) if num else 1
    d = 1
    while i < len(s) and s[i] == "/":
        i += 1
        dd = ""
        while i < len(s) and s[i].isdigit():
            dd += s[i]
            i += 1
        d = int(dd) if dd else d * 2
    return Fraction(n, max(d, 1)), i


def lire_abc(abc):
    """Analyse un texte ABC. Retourne un dict: events, accords, tempo, meter, barres, avertissements..."""
    avert = []
    titre = ""
    meter = (4, 4)
    tempo = None
    L = None
    alter = {}
    cle_txt = "C"
    voix_vue = None
    voix_ignoree = False
    multi_voix = False

    events = []        # [debut, duree, hauteur, velocite]
    accords = []       # [(debut, symbole)]
    barres = [0.0]
    t = 0.0
    bar_acc = {}
    ties = {}          # hauteur -> index d'evenement
    tuplet = [0, 1.0]  # restant, facteur
    facteur_suivant = 1.0
    derniere = None    # (indices des evenements, duree)
    rep_debut = (0, 0.0, 0)  # index event, temps, index accord

    def longueur_defaut():
        return L if L is not None else (Fraction(1, 16) if meter[0] / meter[1] < 0.75 else Fraction(1, 8))

    def traiter_champ(lettre, val):
        nonlocal titre, meter, tempo, L, alter, cle_txt
        val = val.strip()
        if lettre == "T" and not titre:
            titre = val
        elif lettre == "M":
            if val.upper().startswith("C|"):
                meter = (2, 2)
            elif val.upper().startswith("C"):
                meter = (4, 4)
            else:
                mm = re.match(r"(\d+)\s*/\s*(\d+)", val)
                if mm:
                    meter = (int(mm.group(1)), int(mm.group(2)))
        elif lettre == "L":
            mm = re.match(r"(\d+)\s*/\s*(\d+)", val)
            if mm and int(mm.group(2)) > 0:
                L = Fraction(int(mm.group(1)), int(mm.group(2)))
        elif lettre == "Q":
            mm = re.search(r"(\d+)\s*/\s*(\d+)\s*=\s*(\d+)", val)
            if mm:
                tempo = float(mm.group(3)) * (int(mm.group(1)) / int(mm.group(2))) * 4
            else:
                mm = re.search(r"(\d+)", val)
                if mm:
                    tempo = float(mm.group(1))
        elif lettre == "K":
            cle_txt = val.split()[0] if val else "C"
            alter = _cle_vers_alterations(val)

    def hauteur(acc, lettre, octave_delta, minuscule):
        octv = 5 if minuscule else 4
        octv += octave_delta
        cle = (lettre, octv)
        if acc == "=":
            bar_acc[cle] = 0
        elif acc:
            bar_acc[cle] = (1 if acc[0] == "^" else -1) * len(acc)
        dec = bar_acc.get(cle, alter.get(lettre, 0))
        return 12 * (octv + 1) + NOTE_BASE[lettre] + dec

    lignes = abc.replace("\r", "").split("\n")
    for ligne in lignes:
        brut = ligne.split("%")[0].rstrip()
        if not brut.strip():
            continue
        mf = re.match(r"^\s*([A-Za-z]):\s*(.*)$", brut)
        if mf and not brut.lstrip().startswith(('"', "[")):
            lettre, val = mf.group(1), mf.group(2)
            if lettre == "V":
                vid = val.split()[0] if val.split() else ""
                if voix_vue is None:
                    voix_vue = vid
                voix_ignoree = vid != voix_vue
                if voix_ignoree:
                    multi_voix = True
            else:
                traiter_champ(lettre, val)
            continue
        if voix_ignoree:
            continue
        s = brut
        i = 0
        n = len(s)
        while i < n:
            c = s[i]
            if c in " \t":
                i += 1
                continue
            if c == '"':
                j = s.find('"', i + 1)
                if j < 0:
                    break
                sym = s[i + 1:j].strip()
                if sym and sym[0] in "ABCDEFG":
                    accords.append((t, sym))
                i = j + 1
                continue
            if c == "!" or c == "+":
                j = s.find(c, i + 1)
                i = j + 1 if j > 0 else i + 1
                continue
            if c == "{":
                j = s.find("}", i)
                i = j + 1 if j > 0 else n
                continue
            if c == "(" and i + 1 < n and s[i + 1].isdigit():
                m = re.match(r"\((\d)(?::(\d+))?(?::(\d+))?", s[i:])
                p_ = int(m.group(1))
                q = int(m.group(2)) if m.group(2) else TUPLET_Q.get(p_, 2)
                r = int(m.group(3)) if m.group(3) else p_
                tuplet = [r, q / p_]
                i += len(m.group(0))
                continue
            if c in "():.~HLMOPSTuv\\" and s[i:i + 2] != ":|":
                i += 1
                continue
            if i >= n:
                break
            c = s[i]
            two = s[i:i + 2]
            if two in ("|:", "::", ":|") or c == "|" or (c == "[" and two == "[|"):
                if two == ":|" or two == "::":
                    a, ta, ac = rep_debut
                    copie = [list(e) for e in events[a:]]
                    copie_ac = list(accords[ac:])
                    d = t - ta
                    if d > 0:
                        if t - barres[-1] > 1e-9:
                            barres.append(t)
                        for bt in [x for x in barres if ta + 1e-9 < x <= t + 1e-9]:
                            barres.append(bt + d)
                        for e in copie:
                            events.append([e[0] + d, e[1], e[2], e[3]])
                        for (tt, sy) in copie_ac:
                            accords.append((tt + d, sy))
                        t += d
                        bar_acc = {}
                if two in ("|:", "::"):
                    rep_debut = (len(events), t, len(accords))
                if two in ("|:", "::", ":|", "[|", "||", "|]"):
                    i += 2
                else:
                    i += 1
                if t - barres[-1] > 1e-9:
                    barres.append(t)
                bar_acc = {}
                ties = {}
                while i < n and (s[i].isdigit() or s[i] in "[]") and not (s[i] == "[" and i + 1 < n and s[i + 1] in "ABCDEFGabcdefg^_="):
                    i += 1
                continue
            if c == "[":
                m = re.match(r"\[([A-Za-z]):([^\]]*)\]", s[i:])
                if m:
                    if m.group(1) in "MLKQ":
                        traiter_champ(m.group(1), m.group(2))
                    i += len(m.group(0))
                    continue
                if i + 1 < n and s[i + 1].isdigit():
                    i += 2
                    continue
                j = s.find("]", i)
                if j < 0:
                    i += 1
                    continue
                interieur = s[i + 1:j]
                k = 0
                hauts = []
                dur_prem = None
                while k < len(interieur):
                    ch = interieur[k]
                    if ch in "^_=" or ch in "ABCDEFGabcdefg":
                        acc = ""
                        while k < len(interieur) and interieur[k] in "^_=":
                            acc += interieur[k]
                            k += 1
                        if k >= len(interieur) or interieur[k] not in "ABCDEFGabcdefg":
                            continue
                        lettre = interieur[k].upper()
                        mini = interieur[k].islower()
                        k += 1
                        od = 0
                        while k < len(interieur) and interieur[k] in ",'":
                            od += 1 if interieur[k] == "'" else -1
                            k += 1
                        fr, k = _fraction_longueur(interieur, k)
                        if dur_prem is None:
                            dur_prem = fr
                        hauts.append(hauteur(acc, lettre, od, mini))
                    else:
                        k += 1
                fr_ext, i = _fraction_longueur(s, j + 1)
                dl = longueur_defaut()
                if dur_prem is None:
                    dur_prem = Fraction(1)
                dur = float(dur_prem * fr_ext * dl) * 4
                dur *= facteur_suivant
                facteur_suivant = 1.0
                if tuplet[0] > 0:
                    dur *= tuplet[1]
                    tuplet[0] -= 1
                idx = []
                for h in hauts:
                    if h in ties:
                        events[ties[h]][1] += dur
                        idx.append(ties[h])
                        del ties[h]
                    else:
                        events.append([t, dur, h, 0.8])
                        idx.append(len(events) - 1)
                t += dur
                if i < n and s[i] == "-":
                    for h, ix in zip(hauts, idx):
                        ties[h] = ix
                    i += 1
                derniere = (idx, dur)
                continue
            if c in "^_=" or c in "ABCDEFGabcdefgzZxX":
                acc = ""
                while i < n and s[i] in "^_=":
                    acc += s[i]
                    i += 1
                if i >= n:
                    break
                ch = s[i]
                i += 1
                od = 0
                if ch in "zZxX":
                    pass
                elif ch in "ABCDEFGabcdefg":
                    while i < n and s[i] in ",'":
                        od += 1 if s[i] == "'" else -1
                        i += 1
                else:
                    continue
                fr, i = _fraction_longueur(s, i)
                dur = float(fr * longueur_defaut()) * 4
                if ch in "Zz" and ch == "Z":
                    dur = float(fr) * meter[0] * 4 / meter[1]
                dur *= facteur_suivant
                facteur_suivant = 1.0
                if tuplet[0] > 0:
                    dur *= tuplet[1]
                    tuplet[0] -= 1
                if ch in "zZxX":
                    t += dur
                    derniere = ([], dur)
                    ties = {}
                else:
                    h = hauteur(acc, ch.upper(), od, ch.islower())
                    if h in ties:
                        events[ties[h]][1] += dur
                        ix = ties.pop(h)
                    else:
                        events.append([t, dur, h, 0.8])
                        ix = len(events) - 1
                    t += dur
                    if i < n and s[i] == "-":
                        ties[h] = ix
                        i += 1
                    derniere = ([ix], dur)
                # rythme pointe
                while i < n and s[i] == " ":
                    j = i
                    while j < n and s[j] == " ":
                        j += 1
                    if j < n and s[j] in "<>":
                        i = j
                    break
                if i < n and s[i] in "<>":
                    sens = s[i]
                    i += 1
                    if derniere:
                        idx, d0 = derniere
                        if sens == ">":
                            nd, fs = d0 * 1.5, 0.5
                        else:
                            nd, fs = d0 * 0.5, 1.5
                        for ix in idx:
                            events[ix][1] += nd - d0
                        t += nd - d0
                        facteur_suivant = fs
                continue
            i += 1

    if t - barres[-1] > 1e-9:
        barres.append(t)

    # verification des mesures
    longueur_mesure = meter[0] * 4 / meter[1]
    if meter[1] in (8,) and meter[0] % 3 == 0 and meter[0] > 3:
        pass
    problemes = []
    for k in range(len(barres) - 1):
        d = barres[k + 1] - barres[k]
        if k == 0 and d < longueur_mesure - 1e-6:
            continue  # levee possible
        if k == len(barres) - 2 and d < longueur_mesure - 1e-6:
            continue  # derniere mesure incomplete tolerable
        if abs(d - longueur_mesure) > 0.02:
            problemes.append((k + 1, round(d, 3)))
    if multi_voix:
        avert.append("Plusieurs voix détectées : seule la première est jouée.")
    if not events:
        avert.append("Aucune note trouvée dans le texte ABC.")
    if len(events) > MAX_NOTES:
        avert.append(f"Partition très longue : seules les {MAX_NOTES} premières notes sont gardées.")
        events = events[:MAX_NOTES]
    events.sort(key=lambda e: (e[0], e[2]))
    return {
        "titre": titre or "Partition", "events": [tuple(e) for e in events],
        "accords": sorted(accords), "tempo": tempo or 100.0, "tempo_indique": tempo is not None,
        "meter": meter, "cle": cle_txt, "barres": barres,
        "mesure_beats": longueur_mesure, "mesures_suspectes": problemes,
        "avertissements": avert,
    }


# ------------------------------------------------- texte lettres / solfege

SOLFEGE = {"do": "C", "re": "D", "ré": "D", "mi": "E", "fa": "F", "sol": "G", "la": "A", "si": "B", "ti": "B"}
_TOKEN = re.compile(r"^(sol|do|re|ré|mi|fa|la|si|ti|[a-g])([#b♯♭]?)(\d)?(?:[:/*x]([\d.]+))?$", re.I)
_REPOS = re.compile(r"^(r|z|-|_|silence|pause|soupir)(?:[:/*x]([\d.]+))?$", re.I)


def texte_vers_abc(texte, tempo=100, mesure="4/4"):
    """Convertit 'do re mi:2 sol#4 r fa' en ABC (L:1/4). Retourne (abc, avertissements)."""
    avert = []
    sorties = []
    for tok in re.split(r"[\s,;|]+", texte.strip()):
        if not tok:
            continue
        mr = _REPOS.match(tok)
        if mr:
            sorties.append("z" + _long_abc(mr.group(2)))
            continue
        m = _TOKEN.match(tok)
        if not m:
            avert.append(f"« {tok} » non reconnu, ignoré.")
            continue
        nom, alt, octv, dur = m.groups()
        lettre = SOLFEGE.get(nom.lower(), nom.upper())
        octv = int(octv) if octv else 4
        acc = "^" if alt in ("#", "♯") else "_" if alt in ("b", "♭") else "="
        if octv >= 5:
            corps = lettre.lower() + "'" * (octv - 5)
        else:
            corps = lettre + "," * (4 - octv)
        sorties.append(acc + corps + _long_abc(dur))
    entete = f"X:1\nT:Texte\nM:{mesure}\nL:1/4\nQ:1/4={int(tempo)}\nK:C\n"
    return entete + " ".join(sorties) + " |]\n", avert


def _long_abc(txt):
    if not txt:
        return ""
    try:
        fr = Fraction(float(txt)).limit_denominator(8)
    except Exception:
        return ""
    if fr == 1:
        return ""
    if fr.denominator == 1:
        return str(fr.numerator)
    return f"{fr.numerator if fr.numerator != 1 else ''}/{fr.denominator}"


# ------------------------------------------------------------------ MIDI

def _vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def ecrire_midi(couches, tempo):
    """couches: liste de dict {events:[(debut,duree,hauteur,vel)], canal:int, programme:int}."""
    tpq = 480
    pistes = []
    meta = _vlq(0) + b"\xff\x51\x03" + int(60000000 / tempo).to_bytes(3, "big")
    pistes.append(meta + _vlq(0) + b"\xff\x2f\x00")
    for c in couches:
        ev = []
        canal = c["canal"]
        if canal != 9:
            ev.append((0, 0, bytes([0xC0 | canal, c["programme"] & 0x7F])))
        for (d, du, h, v) in c["events"]:
            h = int(max(0, min(127, h)))
            vv = int(max(1, min(127, v * 127)))
            a = int(round(d * tpq))
            b = a + max(1, int(round(du * tpq)))
            ev.append((a, 1, bytes([0x90 | canal, h, vv])))
            ev.append((b, 0, bytes([0x80 | canal, h, 0])))
        ev.sort(key=lambda x: (x[0], x[1]))
        data = b""
        prec = 0
        for (tk, _, msg) in ev:
            data += _vlq(tk - prec) + msg
            prec = tk
        data += _vlq(0) + b"\xff\x2f\x00"
        pistes.append(data)
    out = b"MThd" + struct.pack(">IHHH", 6, 1, len(pistes), tpq)
    for p in pistes:
        out += b"MTrk" + struct.pack(">I", len(p)) + p
    return out


def lire_midi(octets):
    """Lit un fichier MIDI. Retourne (events, tempo, avertissements)."""
    avert = []
    if octets[:4] != b"RIFF" and octets[:4] != b"MThd":
        raise ValueError("Ce fichier n'est pas un MIDI valide.")
    if octets[:4] == b"RIFF":
        k = octets.find(b"MThd")
        if k < 0:
            raise ValueError("Ce fichier n'est pas un MIDI valide.")
        octets = octets[k:]
    _, longueur, fmt, ntr, division = struct.unpack(">4sIHHH", octets[:14])
    if division & 0x8000:
        raise ValueError("Format de temps MIDI (SMPTE) non géré.")
    pos = 8 + longueur
    notes = []
    tempo = None
    for _ in range(ntr):
        if pos + 8 > len(octets):
            break
        tag, ln = struct.unpack(">4sI", octets[pos:pos + 8])
        data = octets[pos + 8:pos + 8 + ln]
        pos += 8 + ln
        if tag != b"MTrk":
            continue
        i = 0
        tick = 0
        statut = 0
        actives = {}
        while i < len(data):
            delta = 0
            while True:
                b = data[i]
                i += 1
                delta = (delta << 7) | (b & 0x7F)
                if not b & 0x80:
                    break
            tick += delta
            b = data[i]
            if b == 0xFF:
                typ = data[i + 1]
                i += 2
                ln2 = 0
                while True:
                    bb = data[i]
                    i += 1
                    ln2 = (ln2 << 7) | (bb & 0x7F)
                    if not bb & 0x80:
                        break
                corps = data[i:i + ln2]
                i += ln2
                if typ == 0x51 and tempo is None and len(corps) == 3:
                    tempo = 60000000 / int.from_bytes(corps, "big")
                continue
            if b in (0xF0, 0xF7):
                i += 1
                ln2 = 0
                while True:
                    bb = data[i]
                    i += 1
                    ln2 = (ln2 << 7) | (bb & 0x7F)
                    if not bb & 0x80:
                        break
                i += ln2
                continue
            if b & 0x80:
                statut = b
                i += 1
            typ = statut & 0xF0
            canal = statut & 0x0F
            if typ in (0xC0, 0xD0):
                i += 1
            else:
                d1, d2 = data[i], data[i + 1]
                i += 2
                if typ == 0x90 and d2 > 0:
                    actives[(canal, d1)] = (tick, d2)
                elif typ == 0x80 or (typ == 0x90 and d2 == 0):
                    st = actives.pop((canal, d1), None)
                    if st and canal != 9:
                        notes.append((st[0] / division, max(0.05, (tick - st[0]) / division), d1, st[1] / 127))
                    elif st and canal == 9:
                        notes.append((st[0] / division, max(0.05, (tick - st[0]) / division), d1, st[1] / 127))
    notes.sort()
    if not notes:
        avert.append("Aucune note trouvée dans ce MIDI.")
    return notes[:MAX_NOTES], tempo or 100.0, avert


# ---------------------------------------------------------------- accords

_INTERV = [
    ("dim7", [0, 3, 6, 9]), ("dim", [0, 3, 6]), ("aug", [0, 4, 8]), ("+", [0, 4, 8]),
    ("m7b5", [0, 3, 6, 10]), ("maj7", [0, 4, 7, 11]), ("M7", [0, 4, 7, 11]),
    ("m7", [0, 3, 7, 10]), ("m6", [0, 3, 7, 9]), ("min", [0, 3, 7]),
    ("sus4", [0, 5, 7]), ("sus2", [0, 2, 7]), ("sus", [0, 5, 7]),
    ("7", [0, 4, 7, 10]), ("9", [0, 4, 7, 10, 14]), ("6", [0, 4, 7, 9]), ("m", [0, 3, 7]),
]


def decoder_accord(sym):
    """'Am7', 'F#', 'C/E' -> (racine_pc, [intervalles], basse_pc)."""
    m = re.match(r"^([A-G])([#b]?)([^/]*)(?:/([A-G])([#b]?))?$", sym.strip())
    if not m:
        return None
    pc = (NOTE_BASE[m.group(1)] + (1 if m.group(2) == "#" else -1 if m.group(2) == "b" else 0)) % 12
    reste = m.group(3).strip("()")
    inter = [0, 4, 7]
    for nom, iv in _INTERV:
        if reste.startswith(nom):
            inter = iv
            break
    basse = pc
    if m.group(4):
        basse = (NOTE_BASE[m.group(4)] + (1 if m.group(5) == "#" else -1 if m.group(5) == "b" else 0)) % 12
    return pc, inter, basse


# -------------------------------------------------------------- synthese

_RNG = np.random.default_rng(7)


def _freq(h):
    return 440.0 * 2 ** ((h - 69) / 12.0)


def _tvec(n):
    return np.arange(n) / SR


def _release(t, dur, taux):
    return np.where(t < dur, 1.0, np.exp(-(t - dur) * taux))


def synth_piano(h, dur, vel):
    f = _freq(h)
    n = int((dur + 0.5) * SR)
    t = _tvec(n)
    y = np.zeros(n)
    for k in range(1, 10):
        fk = f * k * (1 + 0.0003 * k * k)
        if fk > SR * 0.45:
            break
        d = 0.9 + 0.55 * k + max(0.0, f - 250) / 500
        y += (1.0 / k ** 1.15) * np.sin(2 * np.pi * fk * t) * np.exp(-t * d)
    y *= np.minimum(1, t / 0.004) * _release(t, dur, 9.0)
    return y * vel * 0.5


def synth_guitare(h, dur, vel):
    f = _freq(h)
    n = int((dur + 0.4) * SR)
    t = _tvec(n)
    y = np.zeros(n)
    for k in range(1, 12):
        fk = f * k
        if fk > SR * 0.45:
            break
        y += (1.0 / k ** 1.0) * np.sin(2 * np.pi * fk * t + 0.3 * k) * np.exp(-t * (2.2 + 0.8 * k))
    bruit = _RNG.standard_normal(n)
    bruit = np.convolve(bruit, np.ones(4) / 4, mode="same")
    y += 0.25 * bruit * np.exp(-t * 90)
    y *= np.minimum(1, t / 0.002) * _release(t, dur, 14.0)
    return y * vel * 0.55


def synth_basse(h, dur, vel):
    f = _freq(h)
    n = int((dur + 0.3) * SR)
    t = _tvec(n)
    amps = [1.0, 0.55, 0.28, 0.14, 0.07]
    y = np.zeros(n)
    for k, a in enumerate(amps, 1):
        if f * k > SR * 0.45:
            break
        y += a * np.sin(2 * np.pi * f * k * t) * np.exp(-t * (1.2 + 0.6 * k))
    y *= np.minimum(1, t / 0.008) * _release(t, dur, 18.0)
    return y * vel * 0.8


def synth_violon(h, dur, vel):
    f = _freq(h)
    n = int((dur + 0.25) * SR)
    t = _tvec(n)
    rampe = np.clip((t - 0.12) / 0.25, 0, 1)
    phase = 2 * np.pi * f * (t - rampe * 0.007 / (2 * np.pi * 5.5) * np.cos(2 * np.pi * 5.5 * t))
    y = np.zeros(n)
    for k in range(1, 14):
        if f * k > SR * 0.45:
            break
        y += (1.0 / k ** 0.95) * np.sin(k * phase)
    y += 0.02 * _RNG.standard_normal(n)
    att = np.minimum(1, t / 0.05)
    y *= att * (0.85 + 0.15 * np.exp(-t * 0.5)) * _release(t, dur, 14.0)
    return y * vel * 0.28


def synth_batterie(kind, vel):
    if kind == "kick":
        n = int(0.4 * SR)
        t = _tvec(n)
        fr = 48 + 110 * np.exp(-t * 28)
        y = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 8)
        y += 0.15 * _RNG.standard_normal(n) * np.exp(-t * 120)
        return y * vel * 0.95
    if kind == "snare":
        n = int(0.28 * SR)
        t = _tvec(n)
        y = _RNG.standard_normal(n) * np.exp(-t * 17) * 0.55
        y += np.sin(2 * np.pi * 190 * t) * np.exp(-t * 28) * 0.5
        return y * vel * 0.8
    n = int((0.3 if kind == "hat_open" else 0.08) * SR)
    t = _tvec(n)
    bruit = np.diff(_RNG.standard_normal(n + 1))
    y = bruit * np.exp(-t * (11 if kind == "hat_open" else 65)) * 0.35
    return y * vel


def sorte_percussion(h):
    if h < 57:
        return "kick"
    if h < 68:
        return "snare"
    if h < 80:
        return "hat"
    return "hat_open"


PLAGES = {"Guitare": (40, 88), "Basse": (28, 55), "Violon": (55, 100), "Piano": (21, 108)}


def _replier(h, instrument):
    lo, hi = PLAGES.get(instrument, (0, 127))
    while h < lo:
        h += 12
    while h > hi:
        h -= 12
    return h


def _synth_note(instrument, h, dur, vel):
    if instrument == "Piano":
        return synth_piano(h, dur, vel)
    if instrument == "Guitare":
        return synth_guitare(h, dur, vel)
    if instrument == "Basse":
        return synth_basse(h, dur, vel)
    if instrument == "Violon":
        return synth_violon(h, dur, vel)
    return synth_batterie(sorte_percussion(h), vel)


def _plan_accords(analyse, beats_total):
    """Liste (debut, duree, [hauteurs], hauteur_basse) pour l'accompagnement a la pulsation."""
    res = []
    ac = analyse["accords"]
    for k, (t0, sym) in enumerate(ac):
        t1 = ac[k + 1][0] if k + 1 < len(ac) else beats_total
        dec = decoder_accord(sym)
        if not dec or t1 <= t0:
            continue
        pc, inter, basse = dec
        racine = 48 + pc
        hauts = [racine + iv for iv in inter]
        hauts = [x if x <= 64 else x - 12 for x in hauts]
        res.append((t0, t1 - t0, hauts, 36 + basse if 36 + basse < 48 else 24 + basse))
    return res


def _pattern_batterie(beats_total, mesure_beats):
    ev = []
    nm = int(np.ceil(beats_total / mesure_beats))
    for m in range(nm):
        d0 = m * mesure_beats
        if abs(mesure_beats - 4) < 1e-6:
            kick, snare = [0, 2], [1, 3]
        elif abs(mesure_beats - 3) < 1e-6:
            kick, snare = [0], [1, 2]
        elif abs(mesure_beats - 2) < 1e-6:
            kick, snare = [0], [1]
        else:
            kick, snare = [0], [mesure_beats / 2]
        for x in kick:
            ev.append((d0 + x, "kick", 0.9))
        for x in snare:
            ev.append((d0 + x, "snare", 0.8))
        x = 0.0
        while x < mesure_beats - 1e-6:
            ev.append((d0 + x, "hat", 0.45 if x % 1 else 0.6))
            x += 0.5
    return [e for e in ev if e[0] < beats_total]


def rendre(analyse, instrument, tempo=None, transposition=0, accords=True, batterie=False, reverb=True):
    """Fabrique l'audio. Retourne (signal float32 mono, couches_midi, avertissements)."""
    avert = []
    tempo = float(tempo or analyse["tempo"])
    spb = 60.0 / tempo
    events = analyse["events"]
    if not events:
        raise ValueError("Rien à jouer : aucune note.")
    fin_beats = max(e[0] + e[1] for e in events)
    if fin_beats * spb > MAX_SECONDES:
        limite = MAX_SECONDES / spb
        events = [e for e in events if e[0] < limite]
        fin_beats = limite
        avert.append(f"Partition tronquée à {MAX_SECONDES // 60} minutes.")
    total = int((fin_beats * spb + 2.5) * SR)
    tampon = np.zeros(total, dtype=np.float64)
    couches = {"melodie": [], "accords": [], "basse": [], "batterie": []}

    def poser(y, debut_s):
        a = int(debut_s * SR)
        if a >= total:
            return
        b = min(total, a + len(y))
        tampon[a:b] += y[:b - a]

    # melodie
    for (d, du, h, v) in events:
        hh = int(h) + int(transposition)
        if instrument != "Batterie":
            hh = _replier(hh, instrument)
        du_s = max(0.06, du * spb * (0.97 if instrument in ("Piano", "Guitare") else 1.0))
        poser(_synth_note(instrument, hh, du_s, v), d * spb)
        couches["melodie"].append((d, du, hh, v))

    # accords
    plan = _plan_accords(analyse, fin_beats) if accords and analyse["accords"] and instrument != "Batterie" else []
    instr_acc = "Guitare" if instrument == "Guitare" else "Piano"
    for (d0, dd, hauts, basse) in plan:
        b = 0.0
        while b < dd - 1e-6:
            temps = d0 + b
            fort = abs(b % analyse["mesure_beats"]) < 1e-6 if analyse["mesure_beats"] else b == 0
            for k, hh in enumerate(hauts):
                dec = k * (0.012 if instr_acc == "Guitare" else 0.0)
                longueur = min(1.0, dd - b) * spb
                poser(_synth_note(instr_acc, hh, longueur, 0.28), temps * spb + dec)
                couches["accords"].append((temps, min(1.0, dd - b), hh, 0.35))
            if instrument != "Basse" and fort:
                poser(synth_basse(basse, min(2.0, dd - b) * spb * 0.9, 0.55), temps * spb)
                couches["basse"].append((temps, min(2.0, dd - b) * 0.9, basse, 0.6))
            b += 1.0

    # batterie d'accompagnement
    if batterie and instrument != "Batterie":
        for (d, sorte, v) in _pattern_batterie(fin_beats, analyse["mesure_beats"]):
            poser(synth_batterie(sorte, v * 0.7), d * spb)
            h = {"kick": 36, "snare": 38, "hat": 42}[sorte]
            couches["batterie"].append((d, 0.25, h, v))

    y = tampon
    if reverb:
        ir_n = int(0.5 * SR)
        ir = _RNG.standard_normal(ir_n) * np.exp(-np.arange(ir_n) / SR * 9)
        ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
        from scipy.signal import oaconvolve
        humide = oaconvolve(y, ir)[:len(y)]
        y = 0.88 * y + 0.12 * humide * (np.std(y) / (np.std(humide) + 1e-9))
    pic = np.max(np.abs(y)) + 1e-9
    y = (y / pic * 0.9).astype(np.float32)
    # couches pour MIDI
    midi = []
    if instrument == "Batterie":
        midi.append({"events": [(d, du, {"kick": 36, "snare": 38, "hat": 42, "hat_open": 46}[sorte_percussion(h)], v)
                                for (d, du, h, v) in couches["melodie"]], "canal": 9, "programme": 0})
    else:
        midi.append({"events": couches["melodie"], "canal": 0, "programme": PROGRAMMES[instrument]})
    if couches["accords"]:
        midi.append({"events": couches["accords"], "canal": 1, "programme": PROGRAMMES[instr_acc]})
    if couches["basse"]:
        midi.append({"events": couches["basse"], "canal": 2, "programme": 33})
    if couches["batterie"]:
        midi.append({"events": couches["batterie"], "canal": 9, "programme": 0})
    return y, midi, avert, tempo


def vers_wav(y):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def vers_mp3(wav_octets):
    """MP3 via ffmpeg si disponible, sinon None."""
    try:
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.wav")
            b = os.path.join(d, "a.mp3")
            with open(a, "wb") as f:
                f.write(wav_octets)
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a, "-b:a", "128k", b],
                               capture_output=True, timeout=120)
            if r.returncode != 0 or not os.path.exists(b):
                return None
            with open(b, "rb") as f:
                return f.read()
    except Exception:
        return None


# ------------------------------------------------------------ voix

def decoder_voix(octets):
    """Decode un enregistrement (wav/webm/ogg/mp4...) en signal mono float32 a SR Hz via ffmpeg."""
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "voix.bin")
        with open(a, "wb") as f:
            f.write(octets)
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a, "-f", "f32le", "-ac", "1",
                            "-ar", str(SR), "-"], capture_output=True, timeout=120)
    if r.returncode != 0 or not r.stdout:
        raise ValueError("Enregistrement illisible (ffmpeg n'a pas pu le décoder).")
    return np.frombuffer(r.stdout, dtype="<f4").astype(np.float32)


def wav_vers_signal(wav_octets):
    with wave.open(io.BytesIO(wav_octets), "rb") as w:
        brut = w.readframes(w.getnframes())
    return np.frombuffer(brut, dtype="<i2").astype(np.float32) / 32767.0


def melanger(fond, voix, decalage_ms=0, vol_voix=1.0, vol_fond=0.8):
    """Superpose la voix au fond. decalage_ms > 0 retarde la voix, < 0 l'avance."""
    dec = int(SR * decalage_ms / 1000.0)
    if dec > 0:
        voix = np.concatenate([np.zeros(dec, dtype=np.float32), voix])
    elif dec < 0:
        voix = voix[min(-dec, len(voix)):]
    n = max(len(fond), len(voix))
    out = np.zeros(n, dtype=np.float32)
    out[:len(fond)] += fond * vol_fond
    out[:len(voix)] += voix * vol_voix
    pic = float(np.max(np.abs(out))) + 1e-9
    if pic > 0.95:
        out = out / pic * 0.95
    return out


# ------------------------------------------------- karaoke (navigateur)

KARAOKE_HTML = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font-family:system-ui,-apple-system,sans-serif;margin:0;padding:6px;color:#222;background:transparent}
@media (prefers-color-scheme: dark){body{color:#eee} button{background:#333;color:#eee;border-color:#666} select{background:#333;color:#eee}}
button{font-size:16px;padding:12px 14px;margin:4px 6px 4px 0;border-radius:10px;border:1px solid #999;background:#f4f4f4;color:#222}
button:disabled{opacity:.45}
#chanter{background:#e53935;color:#fff;border-color:#e53935}
#etat{margin:8px 0;font-size:17px;min-height:26px}
.rg{display:flex;align-items:center;gap:8px;margin:6px 0;font-size:14px}
.rg input[type=range]{flex:1}
h4{margin:14px 0 4px 0;font-size:15px}
.cases label{display:inline-block;margin:3px 12px 3px 0;font-size:15px;white-space:nowrap}
audio{width:100%;margin-top:8px}
a#dl{display:inline-block;margin-top:8px;padding:10px 14px;border-radius:10px;background:#1e88e5;color:#fff;text-decoration:none}
#resultat{display:none;margin-top:10px}
.petit{font-size:13px;opacity:.75}
</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/lamejs/1.2.1/lame.min.js" onerror="window.__nolame=1"></script>
</head><body>
<div>
<button id="chanter">🎤 Chanter</button>
<button id="arreter" disabled>⏹ Arrêter</button>
<button id="reprendre" disabled>↺ Reprendre</button>
</div>
<div class="cases"><label><input type="checkbox" id="compte" checked> Décompte 3‑2‑1 avant de chanter</label></div>
<div id="etat">Mettez des écouteurs, puis appuyez sur Chanter : décompte, puis la musique et le micro démarrent ensemble.</div>
<div id="resultat">
<b>Résultat : voix + musique</b>
<audio id="res" controls></audio>

<h4>Calage</h4>
<div id="info" class="petit"></div>
<div style="font-size:18px;margin:6px 0"><b>Décalage voix : <span id="vdec">0</span> ms</b></div>
<div>
<button class="aj" data-d="-20">−20</button><button class="aj" data-d="-5">−5</button><button class="aj" data-d="5">+5</button><button class="aj" data-d="20">+20</button><button id="auto">Auto</button>
</div>
<div class="rg"><input id="dec" type="range" min="-500" max="300" step="5" value="0"></div>
<div class="petit">Voix en retard sur la musique : valeur plus négative (−). Voix en avance : plus positive (+).</div>

<h4>Volumes</h4>
<div class="cases"><label><input type="checkbox" id="niv" checked class="fx"> Équilibrage automatique voix / musique</label></div>
<div class="rg"><span style="min-width:110px">Volume voix</span><input id="vv" type="range" min="0.2" max="3" step="0.1" value="1" class="fx"></div>
<div class="rg"><span style="min-width:110px">Volume musique</span><input id="vf" type="range" min="0.2" max="1.5" step="0.1" value="1" class="fx"></div>

<h4>Autotune</h4>
<div class="rg"><span style="min-width:110px">Mode</span><select id="at_mode" class="at" style="font-size:16px;padding:8px;flex:1">
<option value="none">Aucun</option><option value="robot">Robot (effet marqué)</option><option value="naturel">Naturel (discret)</option></select></div>
<div class="rg"><span style="min-width:110px">Notes visées</span><select id="at_gamme" class="at" style="font-size:16px;padding:8px;flex:1">
<option value="gamme">Gamme de la partition</option><option value="chrom">Toutes les notes (demi-tons)</option></select></div>
<div class="rg"><span style="min-width:110px">Force (naturel)</span><input id="at_force" class="at" type="range" min="0.3" max="1" step="0.05" value="0.8"></div>

<h4>Effets (combinables)</h4>
<div class="cases">
<label><input type="checkbox" class="fx" id="ef_comp"> Compression</label>
<label><input type="checkbox" class="fx" id="ef_clair"> Voix claire</label>
<label><input type="checkbox" class="fx" id="ef_chaude"> Voix chaude</label>
<label><input type="checkbox" class="fx" id="ef_radio"> Radio / téléphone</label>
<label><input type="checkbox" class="fx" id="ef_satur"> Saturation</label>
<label><input type="checkbox" class="fx" id="ef_doub"> Doublage (voix épaissie)</label>
<label><input type="checkbox" class="fx" id="ef_echo"> Écho</label>
</div>
<div class="rg"><span style="min-width:110px">Réverbération</span><select id="rev" class="fx" style="font-size:16px;padding:8px;flex:1">
<option value="none">Aucune</option><option value="salle">Salle</option><option value="eglise">Église</option></select></div>
<div class="rg"><span style="min-width:110px">Intensité effets</span><input id="dose" class="fx" type="range" min="0" max="1" step="0.05" value="0.6"></div>

<button id="dlmp3">Télécharger (MP3)</button>
<a id="dl" download="voix-et-musique.wav">Télécharger (WAV)</a>
</div>
<script>
const B64="__B64__", MIME="__MIME__", BPM=__BPM__, PCS=__PCS__;
const $=id=>document.getElementById(id);
const backing=new Audio("data:"+MIME+";base64,"+B64);
let stream=null, rec=null, app="idle", gen=0, voiceBuf=null, backBuf=null, lastUrl=null, timer=null, t0=0, actx=null;
let lastData=null, lastSr=44100, profil="inconnu", autoMs=0, typeAppareil="", appliqueAuto=false;
let tunedBuf=null, cleTuned="", voixCourante=null; const rmsCache=new Map();
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
function etat(t){$("etat").textContent=t}
function boutons(){ $("chanter").disabled=app!=="idle"; $("arreter").disabled=!(app==="rec"||app==="compte"); $("reprendre").disabled=!(app!=="idle"||voiceBuf); }
function b64buf(b){const bin=atob(b);const u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return u.buffer}
function clampDec(v){ return Math.max(-500,Math.min(300,Math.round(v/5)*5)); }

/* ---------- micro et estimation du decalage ---------- */
async function micro(){
  if(stream && stream.getTracks().every(t=>t.readyState==="live")) return stream;
  stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:false,autoGainControl:false}});
  try{ estimer(); }catch(_){}
  return stream;
}
function estimer(){
  let ent=0, sor=0, label="";
  try{ const t=stream.getAudioTracks()[0]; label=t.label||""; const st=t.getSettings?t.getSettings():{}; if(st.latency) ent=st.latency*1000; }catch(_){}
  try{ const c=ctxAudio(); sor=((c.outputLatency||0)+(c.baseLatency||0))*1000; }catch(_){}
  const L=label.toLowerCase(); let heur=290; typeAppareil="micro du téléphone";
  if(/bluetooth|airpods|buds|\bbt\b|jabra|bose|jbl|sony|galaxy|oppo|huawei|xiaomi.*buds/.test(L)){ typeAppareil="écouteurs Bluetooth"; heur=400; }
  else if(/usb|wired|headset|headphone|casque|jack|filaire/.test(L)){ typeAppareil="casque ou écouteurs filaires"; heur=250; }
  const est=Math.max(sor+ent,heur)+30;
  autoMs=clampDec(-est); profil=label||typeAppareil;
  if(!appliqueAuto){
    appliqueAuto=true; let mem=null; try{ mem=localStorage.getItem("mira_dec::"+profil); }catch(_){}
    if(mem!==null && !isNaN(parseInt(mem))){ $("dec").value=clampDec(parseInt(mem)); $("info").textContent="Réglage mémorisé pour : "+typeAppareil+"."; }
    else { $("dec").value=autoMs; $("info").textContent="Réglage automatique pour : "+typeAppareil+" (estimation, à ajuster finement)."; }
    $("vdec").textContent=$("dec").value;
  }
}
function sauver(){ try{ localStorage.setItem("mira_dec::"+profil,$("dec").value); }catch(_){} }
function ajuster(d){ $("dec").value=clampDec(parseInt($("dec").value)+d); $("vdec").textContent=$("dec").value; sauver(); melanger(); }

/* ---------- decompte ---------- */
function ctxAudio(){ const AC=window.AudioContext||window.webkitAudioContext; if(!actx) actx=new AC(); if(actx.state==="suspended") actx.resume(); return actx; }
function bip(f,d){ const ac=ctxAudio(), o=ac.createOscillator(), g=ac.createGain(); o.type="sine"; o.frequency.value=f;
  const t=ac.currentTime; g.gain.setValueAtTime(0.5,t); g.gain.exponentialRampToValueAtTime(0.001,t+d); o.connect(g); g.connect(ac.destination); o.start(t); o.stop(t+d+0.02); }
async function decompte(myGen){
  const beat=Math.max(350,Math.min(1000,60000/BPM)); ctxAudio();
  for(const n of [3,2,1]){ if(myGen!==gen) return false; etat("⏳ "+n+" …"); bip(n===1?1320:880,0.15); await sleep(beat); }
  return myGen===gen;
}

/* ---------- enregistrement ---------- */
async function demarrer(){
  if(app!=="idle") return;
  const myGen=++gen; app="compte"; boutons();
  try{ await micro(); }catch(e){ app="idle"; boutons(); etat("Micro indisponible ou refusé : "+(e.message||e)); return; }
  if(myGen!==gen) return;
  if($("compte").checked){ if(!(await decompte(myGen))) return; }
  const morceaux=[]; const r=new MediaRecorder(stream); rec=r; r.annule=false;
  r.ondataavailable=e=>{ if(e.data&&e.data.size) morceaux.push(e.data); };
  r.onstop=async()=>{ if(r.annule||r!==rec) return; app="idle"; clearInterval(timer); boutons();
    await traiter(new Blob(morceaux,{type:r.mimeType||"audio/webm"})); };
  backing.pause(); backing.currentTime=0;
  r.start();
  try{ await backing.play(); }
  catch(e){ r.annule=true; try{r.stop()}catch(_){} app="idle"; boutons(); etat("Le navigateur a bloqué la musique. Appuyez encore une fois sur Chanter."); return; }
  app="rec"; t0=Date.now(); boutons();
  timer=setInterval(()=>etat("🔴 Enregistrement… "+((Date.now()-t0)/1000).toFixed(0)+" s"+(backing.ended?" (musique finie, continuez ou appuyez sur Arrêter)":" (musique en cours)")),250);
  etat("🔴 Enregistrement… chantez !");
}
function arreter(){
  if(app==="compte"){ gen++; app="idle"; boutons(); etat("Décompte annulé."); return; }
  if(app!=="rec") return; backing.pause(); etat("Traitement…"); rec.stop();
}
function reprendre(){
  gen++;
  if(app==="rec"){ rec.annule=true; try{rec.stop()}catch(_){} clearInterval(timer); }
  backing.pause(); app="idle"; voiceBuf=null; tunedBuf=null; cleTuned=""; $("resultat").style.display="none"; boutons();
  etat("On reprend depuis le début…"); setTimeout(demarrer,200);
}
async function traiter(blob){
  try{
    const c=new (window.AudioContext||window.webkitAudioContext)();
    voiceBuf=await c.decodeAudioData(await blob.arrayBuffer());
    if(!backBuf) backBuf=await c.decodeAudioData(b64buf(B64));
    c.close(); tunedBuf=null; cleTuned="";
    await melanger(); boutons();
    etat("Terminé. Écoutez le résultat, réglez le calage, l'autotune et les effets, ou appuyez sur Reprendre.");
  }catch(e){ etat("Impossible de traiter l'enregistrement : "+(e.message||e)); }
}

/* ---------- autotune ---------- */
function mono(buf){ const n=buf.length,ch=buf.numberOfChannels,o=new Float32Array(n); for(let c=0;c<ch;c++){const d=buf.getChannelData(c); for(let i=0;i<n;i++)o[i]+=d[i]/ch;} return o; }
function f0Piste(x,sr){
  const D=Math.max(1,Math.round(sr/16000)), sr2=sr/D, n2=Math.floor(x.length/D);
  const y=new Float32Array(n2); for(let i=0;i<n2;i++){let s=0;for(let k=0;k<D;k++)s+=x[i*D+k]; y[i]=s/D;}
  const hop=Math.max(1,Math.round(sr2*0.01)), W=Math.round(sr2*0.032), tauMin=Math.floor(sr2/800), tauMax=Math.floor(sr2/70);
  const nf=Math.max(0,Math.floor((n2-W-tauMax)/hop)); const f0=new Float32Array(nf); const d=new Float32Array(tauMax+2);
  for(let f=0;f<nf;f++){ const o=f*hop; let e=0; for(let i=0;i<W;i++) e+=y[o+i]*y[o+i];
    if(e/W<2e-6){ f0[f]=0; continue; }
    for(let tau=1;tau<=tauMax;tau++){ let s=0; for(let i=0;i<W;i++){const q=y[o+i]-y[o+i+tau]; s+=q*q;} d[tau]=s; }
    let run=0; d[0]=1; for(let tau=1;tau<=tauMax;tau++){ run+=d[tau]; d[tau]=d[tau]*tau/(run||1); }
    let tau=-1; for(let t=tauMin;t<=tauMax;t++){ if(d[t]<0.15){ while(t+1<=tauMax&&d[t+1]<d[t])t++; tau=t; break; } }
    if(tau<0){ f0[f]=0; continue; }
    let tf=tau; if(tau>1&&tau<tauMax){ const a=d[tau-1],b=d[tau],c=d[tau+1],den=a-2*b+c; if(Math.abs(den)>1e-9) tf=tau+0.5*(a-c)/den; }
    f0[f]=sr2/tf; }
  return {f0, t0:(W/2)*D/sr, hop:hop*D/sr};
}
function cibleMidi(m,pcs){ const base=Math.round(m); let best=base,bd=1e9;
  for(let k=base-7;k<=base+7;k++){ if(pcs[((k%12)+12)%12]){ const dd=Math.abs(k-m); if(dd<bd){bd=dd;best=k;} } } return best; }
function psola(x,sr,f0,t0,hopS,sh){
  const n=x.length, nf=f0.length;
  const idx=s=>Math.min(nf-1,Math.max(0,Math.round((s/sr-t0)/hopS)));
  const per=s=>{ const f=f0[idx(s)]; return f>0? sr/f : 0; };
  const mk=[]; let p=-1;
  for(let pos=0;pos<n;){
    const T=per(pos);
    if(T<=0){ p=-1; pos+=Math.floor(sr*0.005); continue; }
    let a,z;
    if(p<0){ a=pos; z=Math.min(n-1,pos+Math.floor(T)); } else { a=Math.floor(p+0.8*T); z=Math.min(n-1,Math.floor(p+1.2*T)); if(a>=n) break; }
    let b=a,bv=-1e9; for(let i=a;i<=z;i++){ if(x[i]>bv){bv=x[i];b=i;} }
    if(p>=0 && b<=p) b=Math.min(n-1,p+Math.floor(T));
    p=b; mk.push(p); pos=p+1;
  }
  if(mk.length<3) return x.slice();
  const out=new Float32Array(n), ws=new Float32Array(n);
  let k=0, ts=mk[0];
  while(ts<n){
    const T0=per(ts);
    if(T0<=0){ ts+=Math.floor(sr*0.005); continue; }
    while(k+1<mk.length && Math.abs(mk[k+1]-ts)<=Math.abs(mk[k]-ts)) k++;
    if(Math.abs(mk[k]-ts)>T0*1.5){ ts+=Math.max(1,Math.floor(T0)); continue; }
    const Tk=Math.max(sr/800, Math.min(sr/70, (k>0? mk[k]-mk[k-1] : (k+1<mk.length? mk[k+1]-mk[k] : T0))));
    const L=Math.max(2,Math.floor(Tk)), r=Math.pow(2,sh[idx(ts)]/12);
    for(let i=-L;i<=L;i++){ const si=mk[k]+i, di=ts+i; if(si<0||si>=n||di<0||di>=n) continue; const w=0.5*(1+Math.cos(Math.PI*i/L)); out[di]+=x[si]*w; ws[di]+=w; }
    ts+=Math.max(1,Math.round(Tk/r));
  }
  const res=new Float32Array(n);
  for(let i=0;i<n;i++){ const m=Math.min(1,ws[i]); res[i]= m>0 ? m*(out[i]/ws[i]) + (1-m)*x[i] : x[i]; }
  return res;
}
function autotune(x,sr,pcs,opt){
  const P=f0Piste(x,sr), f0=P.f0, nf=f0.length; if(nf<5) return x.slice();
  const hopS=P.hop, m=new Float32Array(nf);
  for(let f=0;f<nf;f++) m[f]=f0[f]>0? 69+12*Math.log2(f0[f]/440) : 0;
  const med=new Float32Array(nf);
  for(let f=0;f<nf;f++){ if(m[f]<=0){ med[f]=0; continue; } const v=[]; for(let j=-2;j<=2;j++){ const q=m[Math.min(nf-1,Math.max(0,f+j))]; if(q>0) v.push(q); } v.sort((a,b)=>a-b); med[f]=v[Math.floor(v.length/2)]; }
  const sh=new Float32Array(nf); const a=opt.tau>0? 1-Math.exp(-hopS/opt.tau) : 1; let prev=0, tgtPrev=null;
  for(let f=0;f<nf;f++){
    if(med[f]>0){ let tgt=cibleMidi(med[f],pcs);
      if(tgtPrev!==null && Math.abs(med[f]-tgtPrev)<0.65 && pcs[((tgtPrev%12)+12)%12]) tgt=tgtPrev;
      tgtPrev=tgt; const want=(tgt-med[f])*opt.force; prev=prev+(want-prev)*a; sh[f]=prev;
    } else { sh[f]=0; prev=0; tgtPrev=null; } }
  return psola(x,sr,f0,P.t0,hopS,sh);
}
async function preparerVoix(){
  const mode=$("at_mode").value;
  if(mode==="none"||!voiceBuf){ voixCourante=voiceBuf; return; }
  const cle=mode+"|"+$("at_gamme").value+"|"+$("at_force").value+"|"+voiceBuf.length;
  if(cle===cleTuned && tunedBuf){ voixCourante=tunedBuf; return; }
  etat("Autotune en cours…"); await sleep(30);
  const pcs=$("at_gamme").value==="chrom"? new Array(12).fill(1) : PCS;
  const y=autotune(mono(voiceBuf),voiceBuf.sampleRate,pcs, mode==="robot"? {force:1,tau:0} : {force:parseFloat($("at_force").value),tau:0.08});
  const ab=new AudioBuffer({length:y.length,sampleRate:voiceBuf.sampleRate,numberOfChannels:1}); ab.copyToChannel(y,0);
  tunedBuf=ab; cleTuned=cle; voixCourante=ab; etat("Autotune appliqué.");
}

/* ---------- effets ---------- */
function filtre(oc,type,f,gain){ const b=oc.createBiquadFilter(); b.type=type; b.frequency.value=f; b.gain.value=gain; return b; }
function reverbIR(oc,sec,sr){ const n=Math.floor(sec*sr), ir=oc.createBuffer(1,n,sr), x=ir.getChannelData(0); for(let i=0;i<n;i++) x[i]=(Math.random()*2-1)*Math.pow(1-i/n,3.2); return ir; }
function effets(){ return {clair:$("ef_clair").checked, chaude:$("ef_chaude").checked, radio:$("ef_radio").checked, satur:$("ef_satur").checked,
  comp:$("ef_comp").checked, doub:$("ef_doub").checked, echo:$("ef_echo").checked, rev:$("rev").value}; }
function chaine(oc,src,E,dose,sr){
  let n=src;
  if(dose<=0) return n;
  if(E.clair){ const a=filtre(oc,"highshelf",3500,7*dose), b=filtre(oc,"lowshelf",160,-3*dose); n.connect(b); b.connect(a); n=a; }
  if(E.chaude){ const a=filtre(oc,"lowshelf",250,6*dose), b=filtre(oc,"highshelf",6000,-5*dose); n.connect(a); a.connect(b); n=b; }
  if(E.radio){ const h=filtre(oc,"highpass",400+300*dose,0), l=filtre(oc,"lowpass",3400-600*dose,0); n.connect(h); h.connect(l); n=l; }
  if(E.satur){ const w=oc.createWaveShaper(), k=1+8*dose, c=new Float32Array(1024); for(let i=0;i<1024;i++){ const x=i/512-1; c[i]=Math.tanh(k*x)/Math.tanh(k); } w.curve=c; w.oversample="2x"; n.connect(w); n=w; }
  if(E.comp){ const c=oc.createDynamicsCompressor(); c.threshold.value=-18-20*dose; c.ratio.value=2+4*dose; c.attack.value=0.005; c.release.value=0.2; const g=oc.createGain(); g.gain.value=1+dose; n.connect(c); c.connect(g); n=g; }
  if(E.doub){ const out=oc.createGain(), dl=oc.createDelay(0.1); dl.delayTime.value=0.025; const lfo=oc.createOscillator(), lg=oc.createGain(); lfo.frequency.value=0.8; lg.gain.value=0.004; lfo.connect(lg); lg.connect(dl.delayTime); lfo.start();
    const wet=oc.createGain(); wet.gain.value=0.35+0.4*dose; n.connect(out); n.connect(dl); dl.connect(wet); wet.connect(out); n=out; }
  if(E.echo){ const out=oc.createGain(), dl=oc.createDelay(1.0), fb=oc.createGain(), wet=oc.createGain(); dl.delayTime.value=0.33; fb.gain.value=0.25+0.3*dose; wet.gain.value=0.35+0.5*dose;
    dl.connect(fb); fb.connect(dl); n.connect(out); n.connect(dl); dl.connect(wet); wet.connect(out); n=out; }
  if(E.rev!=="none"){ const out=oc.createGain(), conv=oc.createConvolver(), dry=oc.createGain(), wet=oc.createGain(); conv.buffer=reverbIR(oc,E.rev==="eglise"?3.2:1.1,sr);
    dry.gain.value=1-0.3*dose; wet.gain.value=dose*(E.rev==="eglise"?1.2:0.9); n.connect(dry); dry.connect(out); n.connect(conv); conv.connect(wet); wet.connect(out); n=out; }
  return n;
}
function rmsActif(buf){
  if(rmsCache.has(buf)) return rmsCache.get(buf);
  const d=buf.getChannelData(0), F=2048, r=[]; let mx=1e-6;
  for(let i=0;i+F<=d.length;i+=F){ let s=0; for(let j=0;j<F;j++) s+=d[i+j]*d[i+j]; const v=Math.sqrt(s/F); r.push(v); if(v>mx) mx=v; }
  let s2=0,c=0; for(const v of r){ if(v>=0.2*mx){ s2+=v*v; c++; } }
  const res=Math.sqrt(s2/Math.max(1,c))||1e-4; rmsCache.set(buf,res); return res;
}

/* ---------- melange ---------- */
function wav16(d,sr){
  const n=d.length, buf=new ArrayBuffer(44+n*2), v=new DataView(buf);
  const w=(o,t)=>{for(let i=0;i<t.length;i++)v.setUint8(o+i,t.charCodeAt(i))};
  w(0,"RIFF"); v.setUint32(4,36+n*2,true); w(8,"WAVEfmt "); v.setUint32(16,16,true); v.setUint16(20,1,true);
  v.setUint16(22,1,true); v.setUint32(24,sr,true); v.setUint32(28,sr*2,true); v.setUint16(32,2,true); v.setUint16(34,16,true);
  w(36,"data"); v.setUint32(40,n*2,true);
  for(let i=0;i<n;i++){const x=Math.max(-1,Math.min(1,d[i])); v.setInt16(44+i*2,x<0?x*0x8000:x*0x7FFF,true);}
  return new Blob([buf],{type:"audio/wav"});
}
let mixBusy=false, mixRedo=false;
async function melanger(){
  if(!voiceBuf||!backBuf) return;
  if(mixBusy){ mixRedo=true; return; }
  mixBusy=true;
  try{ do{ mixRedo=false; await preparerVoix(); await rendu(); } while(mixRedo); }
  catch(e){ etat("Erreur de mélange : "+(e.message||e)); }
  mixBusy=false;
}
async function rendu(){
  const voix=voixCourante||voiceBuf;
  const off=parseInt($("dec").value)/1000, E=effets(), dose=parseFloat($("dose").value);
  let vv=parseFloat($("vv").value), vf=parseFloat($("vf").value);
  if($("niv").checked){ vv*=Math.max(0.4,Math.min(15,0.12/rmsActif(voix))); vf*=Math.max(0.3,Math.min(2.5,0.07/rmsActif(backBuf))); }
  $("vdec").textContent=$("dec").value;
  const sr=44100, debut=Math.max(0,off), saut=Math.max(0,-off);
  const queue=Math.max(E.rev==="eglise"?3.5:E.rev==="salle"?1.5:0, E.echo?2.5:0);
  const dur=Math.max(backBuf.duration, debut+voix.duration-saut)+0.3+(dose>0?queue:0);
  const oc=new OfflineAudioContext(1,Math.ceil(dur*sr),sr);
  const sb=oc.createBufferSource(); sb.buffer=backBuf; const gb=oc.createGain(); gb.gain.value=vf; sb.connect(gb); gb.connect(oc.destination); sb.start(0);
  const sv=oc.createBufferSource(); sv.buffer=voix; const gv=oc.createGain(); gv.gain.value=vv; gv.connect(oc.destination);
  chaine(oc,sv,E,dose,sr).connect(gv); sv.start(debut,saut);
  const out=await oc.startRendering(); const d=out.getChannelData(0);
  let pic=0; for(let i=0;i<d.length;i++){const a=Math.abs(d[i]); if(a>pic)pic=a;}
  if(pic>0.95){const g=0.95/pic; for(let i=0;i<d.length;i++)d[i]*=g;}
  lastData=d; lastSr=sr;
  const blob=wav16(d,sr); if(lastUrl) URL.revokeObjectURL(lastUrl); lastUrl=URL.createObjectURL(blob);
  $("res").src=lastUrl; $("dl").href=lastUrl; $("resultat").style.display="block"; window.__mixDuree=dur;
}
function mp3Blob(d,sr){
  const enc=new lamejs.Mp3Encoder(1,sr,128), pcm=new Int16Array(d.length);
  for(let i=0;i<d.length;i++){const x=Math.max(-1,Math.min(1,d[i])); pcm[i]=x<0?x*0x8000:x*0x7FFF;}
  const out=[]; for(let i=0;i<pcm.length;i+=1152){ const b=enc.encodeBuffer(pcm.subarray(i,i+1152)); if(b.length) out.push(new Uint8Array(b)); }
  const f=enc.flush(); if(f.length) out.push(new Uint8Array(f)); return new Blob(out,{type:"audio/mpeg"});
}
function telechargerMp3(){
  if(!lastData) return;
  if(typeof lamejs==="undefined"){ etat("Le MP3 n'est pas disponible (outil d'encodage non chargé). Utilisez le WAV."); return; }
  try{ const u=URL.createObjectURL(mp3Blob(lastData,lastSr)); const a=document.createElement("a"); a.href=u; a.download="voix-et-musique.mp3"; document.body.appendChild(a); a.click(); a.remove(); etat("MP3 prêt : regardez les téléchargements de votre navigateur."); }
  catch(e){ etat("Échec de l'encodage MP3 : "+(e.message||e)+". Utilisez le WAV."); }
}

/* ---------- branchements ---------- */
$("chanter").onclick=demarrer; $("arreter").onclick=arreter; $("reprendre").onclick=reprendre; $("dlmp3").onclick=telechargerMp3;
document.querySelectorAll(".fx,.at").forEach(e=>e.addEventListener("change",melanger));
$("dec").addEventListener("change",()=>{ sauver(); melanger(); });
$("dec").addEventListener("input",()=>{$("vdec").textContent=$("dec").value});
document.querySelectorAll(".aj").forEach(b=>b.addEventListener("click",()=>ajuster(parseInt(b.dataset.d))));
$("auto").addEventListener("click",()=>{ $("dec").value=autoMs; $("vdec").textContent=autoMs; try{localStorage.removeItem("mira_dec::"+profil)}catch(_){} $("info").textContent="Réglage automatique rétabli pour : "+typeAppareil+"."; melanger(); });
boutons();
</script></body></html>"""


def gamme_pcs(cle):
    """Notes (0-11) de la gamme d'une tonalite ABC (ex: 'G', 'Am'). Inconnue -> toutes les notes."""
    try:
        alt = _cle_vers_alterations(str(cle))
        if not re.match(r"^[A-Ga-g]", str(cle).strip()):
            return [1] * 12
        pcs = [0] * 12
        for lettre, base in NOTE_BASE.items():
            pcs[(base + alt.get(lettre, 0)) % 12] = 1
        return pcs
    except Exception:
        return [1] * 12


def html_karaoke(octets, mime, bpm=100, pcs=None):
    """Page HTML autonome : decompte, musique + micro, autotune, effets, melange dans le navigateur."""
    pcs = pcs if pcs and len(pcs) == 12 else [1] * 12
    return (KARAOKE_HTML.replace("__B64__", base64.b64encode(octets).decode())
            .replace("__MIME__", mime).replace("__BPM__", str(int(max(30, min(240, bpm)))))
            .replace("__PCS__", "[" + ",".join(str(int(x)) for x in pcs) + "]"))


# ------------------------------------------------------- Claude (lecture)

PROMPT_IMAGE = """Tu es un copiste musical expert. Lis la partition sur l'image et transcris-la en notation ABC (norme 2.1).
Règles :
- Une seule voix : la mélodie principale (portée du haut / chant). Ajoute les symboles d'accords entre guillemets ("Am7") s'ils sont imprimés.
- Commence par X:1, T:, M:, L:, Q: (tempo, estime-le si absent), K: (armure et mode).
- Respecte les altérations de l'armure, les dièses/bémols accidentels, les silences, les liaisons, les triolets et les reprises (|: :|).
- Chaque mesure doit avoir exactement la durée indiquée par M: (sauf levée au début). Vérifie mesure par mesure.
- Si un passage est illisible, fais ton meilleur choix de musicien et signale-le.
Réponds avec : 1) le code ABC seul dans un bloc ```abc ... ```, 2) puis 2 à 4 lignes en français : tonalité/mesure/tempo détectés et les passages incertains (numéro de mesure)."""

PROMPT_TEXTE = """Tu es un copiste musical expert. Convertis la description suivante en notation ABC (norme 2.1), une seule voix, avec X:1, T:, M:, L:, Q:, K:.
L'utilisateur peut écrire en lettres (C D E), en solfège (do ré mi), en tablature simple, ou décrire une mélodie connue en mots.
Chaque mesure doit avoir exactement la durée de M:. Réponds avec le code ABC seul dans un bloc ```abc ... ```, puis 1 à 3 lignes en français sur les choix que tu as faits."""

PROMPT_CORRIGER = """Voici une partition en ABC et la liste des mesures dont la durée ne correspond pas au chiffrage.
Corrige UNIQUEMENT les erreurs probables (durée d'une note, silence manquant, barre de mesure), sans changer le reste.
Réponds avec le code ABC complet dans un bloc ```abc ... ``` puis 1 à 2 lignes en français expliquant ce que tu as changé."""


def _texte(rep):
    return "".join(b.text for b in rep.content if getattr(b, "type", "") == "text")


def _extraire_abc(texte):
    m = re.search(r"```(?:abc)?\s*\n(.*?)```", texte, re.S)
    abc = (m.group(1) if m else texte).strip()
    remarque = (texte[:m.start()] + texte[m.end():]).strip() if m else ""
    return abc + "\n", remarque


def preparer_image(octets, cote_max=1800):
    """Redimensionne et convertit en JPEG (PIL). Retourne (octets, media_type)."""
    try:
        from PIL import Image, ImageOps
        im = Image.open(io.BytesIO(octets))
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > cote_max:
            im.thumbnail((cote_max, cote_max))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        return buf.getvalue(), "image/jpeg"
    except Exception:
        return octets, "image/png" if octets[:4] == b"\x89PNG" else "image/jpeg"


def abc_depuis_image(client, modele, octets, indications=""):
    img, mt = preparer_image(octets)
    consigne = PROMPT_IMAGE + (f"\nIndications de l'utilisateur : {indications}" if indications else "")
    rep = client.messages.create(
        model=modele, max_tokens=12000,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": mt, "data": base64.b64encode(img).decode()}},
            {"type": "text", "text": consigne}]}])
    return _extraire_abc(_texte(rep))


def abc_depuis_description(client, modele, texte):
    rep = client.messages.create(
        model=modele, max_tokens=8000,
        messages=[{"role": "user", "content": PROMPT_TEXTE + "\n\nDescription :\n" + texte}])
    return _extraire_abc(_texte(rep))


def corriger_abc(client, modele, abc, suspectes, meter):
    liste = ", ".join(f"mesure {n} (durée lue {d} temps)" for n, d in suspectes)
    rep = client.messages.create(
        model=modele, max_tokens=8000,
        messages=[{"role": "user", "content":
                   f"{PROMPT_CORRIGER}\n\nChiffrage : {meter[0]}/{meter[1]}\nMesures suspectes : {liste}\n\n```abc\n{abc}\n```"}])
    return _extraire_abc(_texte(rep))


# ------------------------------------------------------------------ UI

def atelier_partition(client, modele):
    import streamlit as st

    st.header("🎼 Atelier partition")
    st.caption("Donnez une partition (photo, texte, ABC ou MIDI) : Mira la lit, puis la joue avec l'instrument choisi. "
               "Les sons sont synthétiques (maquette), pas des enregistrements réels.")

    if "abc_pending" in st.session_state:
        st.session_state["abc_box"] = st.session_state.pop("abc_pending")
    st.session_state.setdefault("abc_box", "")
    st.session_state.setdefault("part_notes", "")

    onglets = st.tabs(["📷 Photo", "✍️ Texte", "🔤 ABC", "🎹 MIDI"])

    with onglets[0]:
        fichier = st.file_uploader("Photo ou scan de la partition (JPG, PNG)", type=["jpg", "jpeg", "png"], key="part_img")
        photo = st.camera_input("…ou prenez la photo directement", key="part_cam")
        indic = st.text_input("Indication utile (facultatif)", placeholder="ex : clé de sol, seulement la mélodie du haut, tempo 90", key="part_ind")
        precis = st.checkbox("Lecture plus précise (modèle Opus, plus coûteux)", key="part_opus")
        if st.button("Lire la partition", key="btn_lire_img"):
            src = fichier or photo
            if src is None:
                st.warning("Ajoutez d'abord une photo.")
            else:
                try:
                    with st.spinner("Mira lit la partition…"):
                        abc, rem = abc_depuis_image(client, "claude-opus-5-5" if precis else modele, src.getvalue(), indic)
                    st.session_state["abc_pending"] = abc
                    st.session_state["part_notes"] = rem
                    st.rerun()
                except Exception as e:
                    if type(e).__name__ == "RerunException":
                        raise
                    st.error(f"Lecture impossible : {e}")

    with onglets[1]:
        st.write("Écrivez des notes en lettres ou en solfège, ou décrivez une mélodie en mots.")
        txt = st.text_area("Notes", height=110, key="part_txt",
                           placeholder="do ré mi fa sol:2 sol:2   ou   C D E F G:2   (octave : do5, durée : sol:2 = 2 temps, silence : r)")
        c1, c2 = st.columns(2)
        with c1:
            btn_loc = st.button("Convertir (sans IA)", key="btn_txt_loc")
        with c2:
            btn_ia = st.button("Convertir avec Claude", key="btn_txt_ia")
        if btn_loc and txt.strip():
            abc, av = texte_vers_abc(txt)
            st.session_state["abc_pending"] = abc
            st.session_state["part_notes"] = " ".join(av)
            st.rerun()
        if btn_ia and txt.strip():
            try:
                with st.spinner("Claude transcrit…"):
                    abc, rem = abc_depuis_description(client, modele, txt)
                st.session_state["abc_pending"] = abc
                st.session_state["part_notes"] = rem
                st.rerun()
            except Exception as e:
                if type(e).__name__ == "RerunException":
                    raise
                st.error(f"Conversion impossible : {e}")

    with onglets[2]:
        st.write("Le texte ABC ci-dessous est ce que Mira joue. Vous pouvez le coller ou le corriger à la main.")

    with onglets[3]:
        mid = st.file_uploader("Fichier MIDI (.mid)", type=["mid", "midi"], key="part_mid")
        if st.button("Charger le MIDI", key="btn_mid"):
            if mid is None:
                st.warning("Ajoutez un fichier .mid.")
            else:
                try:
                    notes, tp, av = lire_midi(mid.getvalue())
                    st.session_state["midi_notes"] = (notes, tp)
                    st.session_state["part_notes"] = " ".join(av) or f"MIDI chargé : {len(notes)} notes, tempo {tp:.0f}."
                    st.session_state["abc_pending"] = ""
                    st.rerun()
                except Exception as e:
                    if type(e).__name__ == "RerunException":
                        raise
                    st.error(f"MIDI illisible : {e}")

    st.divider()
    abc_txt = st.text_area("Partition (ABC)", key="abc_box", height=200)
    if st.session_state.get("part_notes"):
        st.info(st.session_state["part_notes"])

    analyse = None
    if abc_txt.strip():
        try:
            analyse = lire_abc(abc_txt)
        except Exception as e:
            st.error(f"ABC illisible : {e}")
    elif st.session_state.get("midi_notes"):
        notes, tp = st.session_state["midi_notes"]
        analyse = {"titre": "MIDI", "events": notes, "accords": [], "tempo": tp, "tempo_indique": True,
                   "meter": (4, 4), "cle": "?", "barres": [], "mesure_beats": 4.0,
                   "mesures_suspectes": [], "avertissements": []}

    if analyse is None:
        st.caption("Chargez ou saisissez une partition pour continuer.")
        return

    st.write(f"**{analyse['titre']}** — {len(analyse['events'])} notes · mesure {analyse['meter'][0]}/{analyse['meter'][1]} · "
             f"tonalité {analyse['cle']} · tempo {analyse['tempo']:.0f}")
    for a in analyse["avertissements"]:
        st.warning(a)
    if analyse["mesures_suspectes"]:
        liste = ", ".join(f"n°{n} ({d} temps)" for n, d in analyse["mesures_suspectes"][:12])
        st.warning(f"Mesures dont la durée ne correspond pas au chiffrage : {liste}. "
                   "Souvent une erreur de lecture de la photo.")
        if st.button("Demander à Claude de corriger ces mesures", key="btn_corr"):
            try:
                with st.spinner("Correction…"):
                    abc, rem = corriger_abc(client, modele, abc_txt, analyse["mesures_suspectes"], analyse["meter"])
                st.session_state["abc_pending"] = abc
                st.session_state["part_notes"] = rem
                st.rerun()
            except Exception as e:
                if type(e).__name__ == "RerunException":
                    raise
                st.error(f"Correction impossible : {e}")

    st.subheader("Jouer")
    instrument = st.radio("Instrument", INSTRUMENTS, horizontal=True, key="part_instr")
    c1, c2 = st.columns(2)
    with c1:
        tempo = st.slider("Tempo (battements/min)", 40, 220, int(max(40, min(220, round(analyse["tempo"])))), key="part_tempo")
    with c2:
        transpo = st.slider("Transposition (demi-tons)", -12, 12, 0, key="part_transpo")
    opts = st.multiselect("Ajouter", ["Accords (si indiqués)", "Batterie"], default=["Accords (si indiqués)"], key="part_opts")

    if st.button("▶️ Jouer la partition", key="btn_jouer"):
        try:
            with st.spinner("Synthèse en cours…"):
                y, midi, av, tp = rendre(analyse, instrument, tempo=tempo, transposition=transpo,
                                         accords="Accords (si indiqués)" in opts, batterie="Batterie" in opts)
                wav = vers_wav(y)
                mp3 = vers_mp3(wav)
                mid_octets = ecrire_midi(midi, tp)
            st.session_state["part_result"] = {"wav": wav, "mp3": mp3, "midi": mid_octets, "av": av, "tempo": tp, "pcs": gamme_pcs(analyse["cle"]),
                                               "nom": f"{analyse['titre']} - {instrument}".replace("/", "-")}
        except Exception as e:
            st.error(f"Synthèse impossible : {e}")

    if st.button("🎤 Chanter sur la musique", key="btn_chant"):
        if not st.session_state.get("part_result"):
            st.warning("Cliquez d'abord sur « Jouer la partition » pour préparer la musique.")
        else:
            st.session_state["chant_actif"] = True

    res = st.session_state.get("part_result")
    if st.session_state.get("chant_actif") and res:
        st.subheader("🎤 Chanter sur la musique")
        st.markdown("Mettez des **écouteurs**, puis appuyez sur **Chanter** : la musique et le micro démarrent ensemble. "
                    "Vous pouvez chanter plus longtemps que la musique. Une erreur ? **Reprendre** repart du début.")
        import streamlit.components.v1 as components
        components.html(html_karaoke(res["mp3"] or res["wav"], "audio/mpeg" if res["mp3"] else "audio/wav", res.get("tempo", 100), res.get("pcs")), height=980, scrolling=True)
        with st.expander("Méthode de secours (si le bouton Chanter ci-dessus ne marche pas)"):
            st.audio(res["mp3"] or res["wav"], format="audio/mp3" if res["mp3"] else "audio/wav")
            if not hasattr(st, "audio_input"):
                st.error("Cette version de Streamlit ne propose pas l'enregistrement micro.")
            else:
                voix = st.audio_input("Enregistrez votre voix", key="voix_in")
                c1, c2, c3 = st.columns(3)
                with c1:
                    dec = st.slider("Décalage voix (ms)", -1500, 1500, 0, 50, key="voix_dec",
                                    help="Positif : la voix arrive plus tard. Négatif : plus tôt.")
                with c2:
                    vv = st.slider("Volume voix", 0.2, 2.0, 1.0, 0.1, key="voix_vol")
                with c3:
                    vf = st.slider("Volume musique", 0.2, 1.5, 0.8, 0.1, key="voix_fond")
                if st.button("Mélanger la voix et la musique", key="btn_melange"):
                    if voix is None:
                        st.warning("Enregistrez d'abord votre voix.")
                    else:
                        try:
                            with st.spinner("Mélange…"):
                                v = decoder_voix(voix.getvalue())
                                fond = wav_vers_signal(res["wav"])
                                mix = melanger(fond, v, dec, vv, vf)
                                wav = vers_wav(mix)
                                mp3 = vers_mp3(wav)
                            st.session_state["chant_result"] = {"wav": wav, "mp3": mp3, "nom": res["nom"] + " - avec voix"}
                        except Exception as e:
                            st.error(f"Mélange impossible : {e}")
                cr = st.session_state.get("chant_result")
                if cr:
                    st.audio(cr["mp3"] or cr["wav"], format="audio/mp3" if cr["mp3"] else "audio/wav")
                    st.download_button("Télécharger", cr["mp3"] or cr["wav"], file_name=cr["nom"] + (".mp3" if cr["mp3"] else ".wav"),
                                       mime="audio/mpeg" if cr["mp3"] else "audio/wav", key="dl_chant")

    if res:
        for a in res["av"]:
            st.warning(a)
        st.audio(res["mp3"] or res["wav"], format="audio/mp3" if res["mp3"] else "audio/wav")
        d1, d2 = st.columns(2)
        with d1:
            if res["mp3"]:
                st.download_button("Télécharger en MP3", res["mp3"], file_name=res["nom"] + ".mp3", mime="audio/mpeg", key="dl_mp3")
            else:
                st.download_button("Télécharger en WAV", res["wav"], file_name=res["nom"] + ".wav", mime="audio/wav", key="dl_wav")
        with d2:
            st.download_button("Télécharger le MIDI", res["midi"], file_name=res["nom"] + ".mid", mime="audio/midi", key="dl_mid")
        st.caption("Sons synthétiques : une maquette pour vérifier les notes et le rythme. "
                   "Le MIDI peut être ouvert dans une appli pour obtenir des sons plus réalistes.")
