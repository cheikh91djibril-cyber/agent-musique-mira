# -*- coding: utf-8 -*-
"""Miley apprend d'un instrumental : lecture d'un fichier MIDI multi-pistes (usage personnel et éducatif) et analyse de l'ARRANGEMENT :
structure, instruments, rôles, présence de chaque instrument par section, accords, motifs de batterie et de basse.
Le rapport décrit l'assemblage sans reproduire de mélodie : aucune suite de notes n'est transmise ni stockée."""
import hashlib
import json
import math
import re
import struct
import time
from collections import Counter

import atelier_partition as ap

MAX_OCTETS = 3_000_000
MAX_NOTES = 80000
MAX_MESURES = 400

NOMS_GM = (
    "Piano acoustique|Piano clair|Piano électrique (grand)|Piano bastringue|Piano électrique Rhodes|Piano électrique chorus|Clavecin|Clavinet|"
    "Célesta|Glockenspiel|Boîte à musique|Vibraphone|Marimba|Xylophone|Cloches tubulaires|Dulcimer|"
    "Orgue Hammond|Orgue percussif|Orgue rock|Orgue d'église|Harmonium|Accordéon|Harmonica|Bandonéon|"
    "Guitare nylon|Guitare acoustique (acier)|Guitare jazz|Guitare claire|Guitare étouffée|Guitare saturée|Guitare distorsion|Harmoniques de guitare|"
    "Basse acoustique|Basse électrique (doigts)|Basse électrique (médiator)|Basse fretless|Basse slap 1|Basse slap 2|Basse synthé 1|Basse synthé 2|"
    "Violon|Alto|Violoncelle|Contrebasse|Cordes tremolo|Cordes pizzicato|Harpe|Timbales|"
    "Cordes ensemble 1|Cordes ensemble 2|Cordes synthé 1|Cordes synthé 2|Chœur « aah »|Voix « ooh »|Voix synthé|Coup d'orchestre|"
    "Trompette|Trombone|Tuba|Trompette bouchée|Cor d'harmonie|Ensemble de cuivres|Cuivres synthé 1|Cuivres synthé 2|"
    "Saxophone soprano|Saxophone alto|Saxophone ténor|Saxophone baryton|Hautbois|Cor anglais|Basson|Clarinette|"
    "Piccolo|Flûte|Flûte à bec|Flûte de pan|Bouteille soufflée|Shakuhachi|Sifflet|Ocarina|"
    "Lead carré|Lead dent de scie|Lead calliope|Lead chiff|Lead charang|Lead voix|Lead quintes|Lead basse + lead|"
    "Pad nouvel âge|Pad chaud|Pad polysynthé|Pad chœur|Pad archet|Pad métallique|Pad halo|Pad balayage|"
    "FX pluie|FX bande-son|FX cristal|FX atmosphère|FX brillance|FX gobelins|FX échos|FX science-fiction|"
    "Sitar|Banjo|Shamisen|Koto|Kalimba|Cornemuse|Fiddle|Shanai|"
    "Clochettes|Agogo|Steel drums|Woodblock|Taiko|Tom mélodique|Tom synthé|Cymbale inversée|"
    "Bruit de frette|Bruit de souffle|Bord de mer|Chant d'oiseaux|Sonnerie de téléphone|Hélicoptère|Applaudissements|Coup de feu").split("|")

NOMS_NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
GROUPES_BATTERIE = {"grosse caisse": {35, 36}, "caisse claire": {37, 38, 40}, "clap": {39}, "charleston fermé": {42, 44}, "charleston ouvert": {46},
                    "ride": {51, 53, 59}, "crash": {49, 52, 55, 57}, "toms": {41, 43, 45, 47, 48, 50}, "percussions": {54, 56, 58, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 75, 76, 77, 80, 81}}


# ------------------------------------------------------------------ lecture MIDI multi-pistes

def _vlq(data, i):
    v = 0
    while True:
        b = data[i]
        i += 1
        v = (v << 7) | (b & 0x7F)
        if not b & 0x80:
            return v, i


def lire_midi_multi(octets):
    """Lit un fichier MIDI et sépare les pistes par (piste, canal). Retourne un dict : pistes, tempo, mesure (num, den), mb (temps par mesure)."""
    if len(octets) > MAX_OCTETS:
        raise ValueError("Fichier trop gros (3 Mo maximum).")
    k = octets.find(b"MThd")
    if k < 0:
        raise ValueError("Ce fichier n'est pas un MIDI valide.")
    octets = octets[k:]
    _, longueur, fmt, ntr, division = struct.unpack(">4sIHHH", octets[:14])
    if division & 0x8000 or division == 0:
        raise ValueError("Format de temps MIDI (SMPTE) non géré.")
    pos = 8 + longueur
    tempo, mesure = None, None
    pistes = {}
    total = 0
    for t in range(ntr):
        if pos + 8 > len(octets):
            break
        tag, ln = struct.unpack(">4sI", octets[pos:pos + 8])
        data = octets[pos + 8:pos + 8 + ln]
        pos += 8 + ln
        if tag != b"MTrk":
            continue
        i, tick, statut, nom_piste = 0, 0, 0, ""
        actives, programmes = {}, {}
        while i < len(data):
            d, i = _vlq(data, i)
            tick += d
            b = data[i]
            if b == 0xFF:
                typ = data[i + 1]
                ln2, i = _vlq(data, i + 2)
                corps = data[i:i + ln2]
                i += ln2
                if typ == 0x51 and tempo is None and len(corps) == 3:
                    tempo = 60000000 / int.from_bytes(corps, "big")
                elif typ == 0x58 and mesure is None and len(corps) >= 2:
                    mesure = (corps[0], 2 ** corps[1])
                elif typ == 0x03 and not nom_piste:
                    nom_piste = corps.decode("latin-1", "ignore").strip()[:30]
                continue
            if b in (0xF0, 0xF7):
                ln2, i = _vlq(data, i + 1)
                i += ln2
                continue
            if b & 0x80:
                statut = b
                i += 1
            typ, canal = statut & 0xF0, statut & 0x0F
            if typ in (0xC0, 0xD0):
                if typ == 0xC0:
                    programmes[canal] = data[i]
                i += 1
                continue
            d1, d2 = data[i], data[i + 1]
            i += 2
            if typ == 0x90 and d2 > 0:
                actives[(canal, d1)] = (tick, d2)
            elif typ == 0x80 or (typ == 0x90 and d2 == 0):
                s = actives.pop((canal, d1), None)
                if s and total < MAX_NOTES:
                    cle = (t, canal)
                    p = pistes.setdefault(cle, {"nom": nom_piste, "canal": canal, "programme": 0, "batterie": canal == 9, "notes": []})
                    p["programme"] = programmes.get(canal, p["programme"])
                    p["notes"].append((s[0] / division, max(0.03, (tick - s[0]) / division), d1, s[1]))
                    total += 1
    liste = [p for p in pistes.values() if p["notes"]]
    if not liste:
        raise ValueError("Aucune note dans ce fichier MIDI.")
    mesure = mesure or (4, 4)
    return {"pistes": liste, "tempo": tempo or 120.0, "mesure": mesure, "mb": mesure[0] * 4.0 / mesure[1]}


# ------------------------------------------------------------------ analyse de l'arrangement

def _nom_hauteur(m):
    return f"{NOMS_NOTES[m % 12]}{m // 12 - 1}"


def _modele_accords():
    mod = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11), "dim": (0, 3, 6), "sus4": (0, 5, 7)}
    return mod


def accord_de_mesure(notes):
    """Symbole d'accord d'un groupe de notes [(hauteur, poids)] ou None ; les graves comptent double."""
    poids = [0.0] * 12
    for h, w in notes:
        poids[h % 12] += w * (2.0 if h < 55 else 1.0)
    if sum(poids) <= 0:
        return None
    meilleur, score_max = None, -1e9
    for racine in range(12):
        for nom, iv in _modele_accords().items():
            dedans = sum(poids[(racine + x) % 12] for x in iv)
            dehors = sum(poids) - dedans
            sc = dedans - 0.7 * dehors + (0.15 * poids[racine])
            if len(iv) == 4:
                sc -= 0.05 * sum(poids)         # les accords à 4 sons ne l'emportent que s'ils sont nets
            if sc > score_max:
                meilleur, score_max = f"{NOMS_NOTES[racine]}{nom}", sc
    return meilleur


def tonalite_de(poids):
    maj = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    mi = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
    meilleur, sc_max = "?", -9
    for r in range(12):
        for nom, prof in (("majeur", maj), ("mineur", mi)):
            a = [poids[(r + k) % 12] for k in range(12)]
            ma, mp = sum(a) / 12, sum(prof) / 12
            num = sum((x - ma) * (y - mp) for x, y in zip(a, prof))
            den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mp) ** 2 for y in prof)) or 1
            if num / den > sc_max:
                sc_max, meilleur = num / den, f"{NOMS_NOTES[r]} {nom}"
    return meilleur


def _role(p, stats, plus_aigu):
    if p["batterie"]:
        return "batterie"
    if stats["poly"] < 1.6 and (32 <= p["programme"] <= 39 or stats["mediane"] < 52):
        return "basse"
    if stats["mediane"] < 46 and stats["poly"] < 2.6:
        return "basse"       # synthé ou guitare tout dans le grave (sub-basse, notes doublées à l'octave)
    if stats["poly"] >= 2.4:
        return "harmonie (accords)"
    if stats["duree_moy"] >= 2.0 and stats["poly"] >= 1.3:
        return "nappe"
    if p is plus_aigu:
        return "mélodie"
    return "contre-chant / ostinato"


def _grille(notes, debut, mb, pas=0.25):
    """Positions des attaques (en doubles-croches) dans une mesure commençant à `debut`."""
    n = int(round(mb / pas))
    g = ["."] * n
    for (d, _, _, v) in notes:
        if debut - 1e-6 <= d < debut + mb - 1e-6:
            k = int(round((d - debut) / pas))
            if 0 <= k < n:
                g[k] = "X" if v >= 100 else "x"
    return "".join(g)


def _motif_frequent(notes, mesures, mb):
    """Mesure rythmique la plus fréquente parmi les mesures données (chaîne de 'x' et '.'), et sa fréquence."""
    c = Counter(_grille(notes, m * mb, mb) for m in mesures)
    c.pop("." * int(round(mb / 0.25)), None)
    if not c:
        return "", 0
    motif, n = c.most_common(1)[0]
    return motif, n


def _nom_court(x):
    return x["instrument"].split("(")[0].strip()


def _articulation(duree_moy, mb_beats=1.0):
    d = duree_moy
    return ("très court (staccato)" if d < 0.3 else "court" if d < 0.8 else "de longueur moyenne" if d < 2.0 else "tenu" if d < 4.0 else "nappe (notes très longues)")


def _et(sec):
    """Lettre de la section suivie de son nom quand l'analyse en a trouvé un (« B Couplet »)."""
    return sec["lettre"] + (" " + sec["nom"] if sec.get("nom") else "")


def _orchestration(pistes, sections, accords, nb_mes, mb):
    """Lignes de texte décrivant l'orchestration : entrées/sorties, textures, doublures, transitions, articulations, dynamique.
    Rien de mélodique : seulement qui joue, quand, à quelle hauteur relative, avec quelle densité."""
    L = []
    doubl = []
    noms = [_nom_court(x) for x in pistes]
    # unicité des noms
    vus = Counter()
    for i, n in enumerate(noms):
        vus[n] += 1
        if vus[n] > 1:
            noms[i] = f"{n} {vus[n]}"
    melodiques = [i for i, x in enumerate(pistes) if not x["batterie"]]
    batt = [i for i, x in enumerate(pistes) if x["batterie"]]

    def actifs(sec, seuil=0.25):
        return [i for i in range(len(pistes)) if sec["presence"].get(i, 0) >= seuil]

    # --- entrées et sorties par section
    prec = None
    inchangees = 0
    for k, sec in enumerate(sections):
        act = set(actifs(sec))
        tete = f"Section {_et(sec)} (mes. {sec['debut'] + 1}–{sec['fin']})"
        if prec is None:
            L.append(f"{tete} : ouvre avec " + (", ".join(noms[i] for i in sorted(act)) or "rien"))
        else:
            ent, sor = sorted(act - prec), sorted(prec - act)
            bouts = []
            if ent:
                bouts.append("entrent " + ", ".join(noms[i] for i in ent))
            if sor:
                bouts.append("sortent " + ", ".join(noms[i] for i in sor))
            if bouts:
                L.append(f"{tete} : " + " ; ".join(bouts))
            else:
                inchangees += 1
        prec = act
    if inchangees:
        L.append(f"Dans {inchangees} section(s), l'effectif ne change pas par rapport à la précédente (aucune entrée ni sortie d'instrument).")
    # --- première entrée de chaque instrument
    prem = []
    for i, x in enumerate(pistes):
        pm = next((m for m in range(nb_mes) if len(x["_par_mes"][m]) >= 1), None)
        if pm is not None and pm > 0:
            prem.append(f"{noms[i]} mes. {pm + 1}")
    if prem:
        L.append("Première entrée des instruments tardifs : " + ", ".join(prem))
    # --- texture et dynamique par section
    dens_prec = None
    lettres_vues = set()
    for sec in sections:
        if sec["lettre"] in lettres_vues:
            continue
        lettres_vues.add(sec["lettre"])
        ms = list(range(sec["debut"], sec["fin"]))
        act = [i for i in melodiques if sec["presence"].get(i, 0) >= 0.25]
        ordre = sorted(act, key=lambda i: pistes[i]["stats"]["mediane"])
        dens = sum(sec["presence"].get(i, 0) for i in range(len(pistes)))
        vel = [n[3] for i in range(len(pistes)) for m in ms for n in pistes[i]["_par_mes"][m]]
        vm = sum(vel) / len(vel) if vel else 0
        tex = "plein" if len(act) >= 5 else "moyen" if len(act) >= 3 else "léger"
        evol = "" if dens_prec is None else (" (plus dense que la section précédente)" if dens > dens_prec * 1.25 else " (plus léger que la section précédente)" if dens < dens_prec * 0.8 else "")
        dens_prec = dens
        L.append(f"Texture {_et(sec)} : {tex}, {len(act)} instruments mélodiques" + (", du grave à l'aigu : " + " < ".join(noms[i] for i in ordre) if ordre else "")
                 + f" ; force moyenne {vm:.0f}" + evol)
    # --- chaque instrument : rôle, articulation, registre relatif
    for i in melodiques:
        x, st_ = pistes[i], pistes[i]["stats"]
        L.append(f"{noms[i]} : rôle {x['role']}, articulation : {_articulation(st_['duree_moy'])}, {st_['poly']:.1f} notes simultanées en moyenne, "
                 f"registre {_nom_hauteur(st_['bas'])}–{_nom_hauteur(st_['haut'])}, joue {sum(1 for m in range(nb_mes) if x['_par_mes'][m]) * 100 // nb_mes} % des mesures")
    # --- doublures : attaques simultanées entre deux instruments
    marques = {i: {} for i in melodiques}
    for i in melodiques:
        for n in pistes[i]["notes"]:
            marques[i].setdefault(round(n[0] * 4), []).append(n[2])
    for a_ in range(len(melodiques)):
        for b_ in range(a_ + 1, len(melodiques)):
            i, j = melodiques[a_], melodiques[b_]
            if pistes[i]["role"] == "basse" and pistes[j]["role"] == "basse":
                continue
            commun = set(marques[i]) & set(marques[j])
            mini = min(len(marques[i]), len(marques[j]))
            if len(commun) < 16 or len(commun) / max(1, mini) < 0.6:
                continue
            ecarts = Counter()
            for t in commun:
                hi, hj = sorted(marques[i][t]), sorted(marques[j][t])
                e = min((abs(u - v) for u in hi for v in hj))
                ecarts[(e % 12) if e % 12 in (0, 3, 4, 8, 9) else -1] += 1
            e, nb_e = ecarts.most_common(1)[0]
            if e == -1 or nb_e / len(commun) < 0.7:
                continue   # simple synchronisme rythmique : pas une vraie doublure
            moy_i = sum(h for t in commun for h in marques[i][t]) / sum(len(marques[i][t]) for t in commun)
            moy_j = sum(h for t in commun for h in marques[j][t]) / sum(len(marques[j][t]) for t in commun)
            octave = abs(moy_i - moy_j) > 8
            nature = "à l'unisson / à l'octave" if e == 0 else "en tierces" if e in (3, 4) else "en sixtes"
            doubl.append({"i": i, "j": j, "nature": nature, "octave": (12 if moy_j - moy_i > 8 else -12 if moy_i - moy_j > 8 else 0) if e == 0 else 0})
            L.append(f"Doublure : {noms[i]} et {noms[j]} jouent ensemble {len(commun) * 100 // max(1, mini)} % de leurs attaques, {nature}" + (", à une octave d'écart ou plus" if octave and e == 0 else ""))
    # --- batterie / basse
    kicks = {round(n[0] * 4) for i in batt for n in pistes[i]["notes"] if n[2] in (35, 36)}
    for i in melodiques:
        if pistes[i]["role"] == "basse" and kicks:
            att = {round(n[0] * 4) for n in pistes[i]["notes"]}
            part = len(att & kicks) / max(1, len(att))
            L.append(f"Basse et grosse caisse : {noms[i]} attaque en même temps que la grosse caisse {round(part * 100)} % du temps"
                     + (" (verrouillage rythmique)" if part >= 0.6 else " (la basse a son propre rythme)" if part < 0.3 else ""))
    # --- transitions entre sections
    crash = set(GROUPES_BATTERIE["crash"])
    for k in range(1, len(sections)):
        a0, b0 = sections[k - 1], sections[k]
        dern = b0["debut"] - 1
        bouts = []
        tot_m = [sum(len(x["_par_mes"][m]) for x in pistes) for m in range(nb_mes)]
        moy = sum(tot_m[a0["debut"]:a0["fin"]]) / max(1, a0["fin"] - a0["debut"])
        if moy and tot_m[dern] < 0.4 * moy:
            bouts.append("coupure / silence presque complet à la dernière mesure")
        for i in batt:
            dm = [sum(1 for n in pistes[i]["_par_mes"][m]) for m in range(a0["debut"], a0["fin"])]
            mdm = sum(dm) / max(1, len(dm))
            if mdm and dm[-1] >= 1.5 * mdm and dm[-1] - mdm >= 3:
                bouts.append("roulement / fill de batterie à la dernière mesure")
            if any(n[2] in crash and b0["debut"] * mb - 0.26 <= n[0] <= b0["debut"] * mb + 0.26 for n in pistes[i]["notes"]):
                bouts.append("cymbale crash sur le premier temps de la section suivante")
        v1 = [n[3] for x in pistes for m in range(max(a0["debut"], dern - 1), dern + 1) for n in x["_par_mes"][m]]
        v0 = [n[3] for x in pistes for m in range(a0["debut"], a0["fin"]) for n in x["_par_mes"][m]]
        if v1 and v0 and sum(v1) / len(v1) > 1.12 * sum(v0) / len(v0):
            bouts.append("montée de force juste avant")
        if bouts:
            L.append(f"Passage {_et(a0)} → {_et(b0)} (mesure {b0['debut'] + 1}) : " + " ; ".join(dict.fromkeys(bouts)))
    # --- rythme harmonique
    vus_h = set()
    for sec in sections:
        if sec["lettre"] in vus_h:
            continue
        vus_h.add(sec["lettre"])
        n = max(1, sec["fin"] - sec["debut"])
        ch_ = len([a for a in accords[sec["debut"]:sec["fin"]] if a])
        chg = len(_compresser([a for a in accords[sec["debut"]:sec["fin"]] if a]))
        if ch_:
            L.append(f"Rythme harmonique {_et(sec)} : {chg / n:.1f} changement d'accord par mesure")
    return [x[:300] for x in L][:90], doubl


def _pct(a, b):
    return int(round(100.0 * a / b)) if b else 0


def profil_piste(p, sections, nb_mes, mb):
    """Description EXACTE et abstraite d'une piste, calculée sur tout le fichier : nombre de notes, mesures jouées, plage, répétitions, sauts d'octave,
    mouvement, notes par section. Aucune suite de notes n'est conservée. Retourne une phrase."""
    notes = sorted(p["notes"])
    nom = p.get("instrument") or "Piste"
    par = p.get("_par_mes") or [[] for _ in range(nb_mes)]
    jouees = [m for m in range(nb_mes) if par[m]]
    par_sec = ", ".join(f"{s['lettre']} {sum(len(par[m]) for m in range(s['debut'], s['fin']))}" for s in sections)
    if p.get("batterie"):
        return f"{nom} : {len(notes)} coups sur {len(jouees)} mesures jouées (sur {nb_mes}) ; coups par section : {par_sec}."
    hs = [n[2] for n in notes]
    morceaux = [f"{len(notes)} notes sur {len(jouees)} mesures jouées (sur {nb_mes}), de {_nom_hauteur(min(hs))} à {_nom_hauteur(max(hs))}"]
    # répétition : mesure identique (hauteurs + rythme) et mesure au rythme identique
    sig_exact, sig_rythme = Counter(), Counter()
    for m in jouees:
        dm = m * mb
        sig_exact[tuple((round(n[0] - dm, 2), n[2]) for n in par[m])] += 1
        sig_rythme[tuple(round(n[0] - dm, 2) for n in par[m])] += 1
    if jouees:
        _, ne = sig_exact.most_common(1)[0]
        _, nr = sig_rythme.most_common(1)[0]
        pe, pr = _pct(ne, len(jouees)), _pct(nr, len(jouees))
        if pe >= 60:
            morceaux.append(f"ostinato : la même mesure (mêmes notes, même rythme) revient sur {pe} % des mesures jouées")
        elif pe >= 25:
            morceaux.append(f"un motif de mesure identique revient sur {pe} % des mesures jouées (rythme identique sur {pr} %)")
        elif pr >= 40:
            morceaux.append(f"rythme répété sur {pr} % des mesures, mais les notes changent (motif rythmique sur des notes différentes)")
        else:
            morceaux.append(f"peu de répétition d'une mesure à l'autre ({pe} % de mesures identiques) : partie qui évolue")
    # mouvement
    pas = [(b, a) for a, b in zip(notes, notes[1:]) if b[0] - a[0] > 1e-6]
    if pas:
        iv = [abs(b[2] - a[2]) for b, a in pas]
        nb = len(iv)
        morceaux.append(f"mouvement : {_pct(sum(1 for x in iv if x == 0), nb)} % de notes répétées, {_pct(sum(1 for x in iv if 1 <= x <= 2), nb)} % de pas conjoints, "
                        f"{_pct(sum(1 for x in iv if x >= 5), nb)} % de sauts de quarte ou plus")
        octs = sum(1 for x in iv if x >= 12)
        if octs:
            morceaux.append(f"{octs} sauts d'octave ou plus entre deux notes successives ({_pct(octs, nb)} %)")
    # registre par section
    med = sorted(hs)[len(hs) // 2]
    deplace = []
    for s in sections:
        h_s = sorted(n[2] for m in range(s["debut"], s["fin"]) for n in par[m])
        if len(h_s) >= 4:
            d = h_s[len(h_s) // 2] - med
            if abs(d) >= 5:
                deplace.append(f"{s['lettre']} {'plus aigu' if d > 0 else 'plus grave'} de {abs(d)} demi-tons")
    if deplace:
        morceaux.append("registre qui change selon la section : " + ", ".join(deplace[:5]))
    if len(sections) > 1:
        morceaux.append(f"notes par section : {par_sec}")
    return f"{nom} ({p.get('role', '')}) : " + " ; ".join(morceaux) + "."


def _motifs_sur(data):
    try:
        return motifs_riffs(data)
    except Exception:
        return []


def _empreinte_bloc(notes, m0, m1, mb):
    """Forme d'un bloc de mesures SANS garder les notes : positions rythmiques (doubles-croches) et sens de la mélodie (monte / descend / répète)."""
    sel = [n for n in notes if m0 * mb - 1e-6 <= n[0] < m1 * mb - 1e-6]
    pos = tuple(int(round((n[0] - m0 * mb) * 4)) for n in sel)
    cont = tuple((sel[i + 1][2] > sel[i][2]) - (sel[i + 1][2] < sel[i][2]) for i in range(len(sel) - 1))
    return pos, cont


def _sim_bloc(a, b):
    (pa, ca), (pb, cb) = a, b
    if not pa or not pb:
        return 1.0 if (not pa and not pb) else 0.0
    r = len(set(pa) & set(pb)) / len(set(pa) | set(pb))
    n = min(len(ca), len(cb))
    k = sum(1 for i in range(n) if ca[i] == cb[i]) / n if n else 0.0
    return 0.5 * r + 0.5 * k


def forme_melodique(pistes, mb, nb_mes, seuil=0.8):
    """Forme de la chanson (intro, couplet, refrain, pont, fin) déduite de la RÉPÉTITION de la mélodie : on cherche la piste qui joue une seule note à la fois
    et dont les blocs de 4 mesures reviennent le plus, on repère les blocs qui se ressemblent (rythme + sens de la mélodie), puis on regroupe par paires récurrentes.
    Le refrain est la section répétée la plus dense en instruments. Retourne [{debut, fin, lettre, nom}] ou None si rien de net (l'ancien découpage sert alors)."""
    if nb_mes < 16:
        return None
    meilleur = None
    for p in pistes:
        ns = sorted(p["notes"])
        if p["batterie"] or p.get("role") == "basse" or len(ns) < 40:
            continue
        if len(ns) / max(1, len({round(n[0], 2) for n in ns})) > 1.25:        # trop d'accords : ce n'est pas une ligne mélodique
            continue
        m_deb = int(ns[0][0] // mb)
        g0 = 0 if m_deb < 2 else m_deb
        bornes = [(m, m + 4) for m in range(g0, nb_mes - 3, 4)]
        if len(bornes) < 4:
            continue
        emp = [_empreinte_bloc(ns, a_, b_, mb) for a_, b_ in bornes]
        lab = list(range(len(emp)))                    # regroupement des blocs qui se ressemblent
        for i in range(len(emp)):
            for j in range(i):
                if lab[j] == j and emp[i][0] and _sim_bloc(emp[i], emp[j]) >= seuil:
                    lab[i] = lab[j]
                    break
        compte = Counter(lab)
        score = sum(1 for k in lab if compte[k] > 1) / len(lab)
        if meilleur is None or score > meilleur[0]:
            meilleur = (score, g0, bornes, lab, ns)
    if meilleur is None or meilleur[0] < 0.6:
        return None
    _, g0, bornes, lab, ns = meilleur
    bi = Counter(zip(lab, lab[1:]))
    unites, i = [], 0
    while i < len(lab):                                # regroupement glouton par paires de blocs qui reviennent
        if i + 1 < len(lab) and bi[(lab[i], lab[i + 1])] >= 2:
            unites.append((i, i + 2, (lab[i], lab[i + 1])))
            i += 2
        else:
            unites.append((i, i + 1, (lab[i],)))
            i += 1
    secs = [{"debut": bornes[a_][0], "fin": bornes[b_ - 1][1], "cle": k} for a_, b_, k in unites]
    if secs and secs[-1]["fin"] < nb_mes:              # reste de fin (moins de 4 mesures) : courte fin
        secs.append({"debut": secs[-1]["fin"], "fin": nb_mes, "cle": ("fin", )})
    if g0 >= 1:
        secs.insert(0, {"debut": 0, "fin": g0, "cle": ("intro",)})
    elif secs and secs[0]["debut"] > 0:
        secs[0]["debut"] = 0
    # densité d'instruments de chaque section (hors batterie) : le refrain est la plus dense des sections qui reviennent
    def dens(s):
        return sum(1 for q in pistes if not q["batterie"] for n in q["notes"] if s["debut"] * mb <= n[0] < s["fin"] * mb) / max(1, s["fin"] - s["debut"])
    freq = Counter(s["cle"] for s in secs)
    cles = list(dict.fromkeys(s["cle"] for s in secs))
    rep = [k for k in cles if freq[k] >= 2 and k not in (("intro",), ("fin",))]
    noms = {("intro",): "Intro", ("fin",): "Fin"}
    if rep:
        d_k = {k: sum(dens(s) for s in secs if s["cle"] == k) / freq[k] for k in rep}
        ref = max(rep, key=lambda k: d_k[k])
        noms[ref] = "Refrain"
        autres = [k for k in rep if k != ref]
        for n_, k in enumerate(autres):
            noms[k] = "Couplet" if n_ == 0 else "Pont" if n_ == 1 else f"Pont {n_}"
    for k in cles:
        if k not in noms:
            noms[k] = "Fin" if k == secs[-1]["cle"] and freq[k] == 1 else "Pont"
    lettres = {k: chr(65 + n_) for n_, k in enumerate(cles)}
    vu = Counter()
    out = []
    for s in secs:
        nom = noms[s["cle"]]
        out.append({"debut": s["debut"], "fin": s["fin"], "lettre": lettres[s["cle"]], "nom": nom, "niveau": 1, "e": cles.index(s["cle"])})
    return out



def analyser(data):
    """Analyse d'arrangement d'un MIDI lu par lire_midi_multi. Retourne un dictionnaire sans aucune suite de notes."""
    mb, tempo = data["mb"], data["tempo"]
    ignorees = [p for p in data["pistes"] if len(p["notes"]) < 8]
    pistes = [p for p in data["pistes"] if len(p["notes"]) >= 8]
    if not pistes:
        raise ValueError("Aucune piste exploitable (moins de 8 notes par piste).")
    dernier_debut = max(n[0] for p in pistes for n in p["notes"])
    nb_mes = max(1, min(MAX_MESURES, int(dernier_debut // mb) + 1))
    for p in pistes:
        p["_par_mes"] = [[] for _ in range(nb_mes)]
        for n in p["notes"]:
            m = int(n[0] // mb)
            if 0 <= m < nb_mes:
                p["_par_mes"][m].append(n)
    # --- statistiques par piste
    for p in pistes:
        notes = p["notes"]
        hs = sorted(n[2] for n in notes)
        att = Counter(round(n[0], 2) for n in notes)
        p["stats"] = {"mediane": hs[len(hs) // 2], "bas": hs[0], "haut": hs[-1], "poly": sum(att.values()) / max(1, len(att)),
                      "duree_moy": sum(n[1] for n in notes) / len(notes), "n": len(notes),
                      "par_mesure": len(notes) / nb_mes, "vel": sum(n[3] for n in notes) / len(notes)}
    melodiques = [p for p in pistes if not p["batterie"]]
    plus_aigu = max((p for p in melodiques if p["stats"]["poly"] < 1.8), key=lambda p: p["stats"]["mediane"] * min(1.0, p["stats"]["par_mesure"] / 4.0), default=None)
    for p in pistes:
        p["role"] = _role(p, p["stats"], plus_aigu)
        p["instrument"] = "Batterie / percussions" if p["batterie"] else NOMS_GM[p["programme"] % 128]
    # --- sections : blocs de 4 (ou 2) mesures regroupés par ressemblance de la présence et de la densité
    taille = 4 if nb_mes >= 16 else 2
    moy_globale = sum(len(n) for p in pistes for n in [p["notes"]]) / nb_mes
    blocs = []
    for b in range(0, nb_mes, taille):
        ms = range(b, min(nb_mes, b + taille))
        pres = frozenset(i for i, p in enumerate(pistes) if sum(len(p["_par_mes"][m]) for m in ms) >= 2)
        dens = sum(len(p["_par_mes"][m]) for p in pistes for m in ms) / len(ms)
        niveau = 0 if dens < 0.6 * moy_globale else 2 if dens > 1.3 * moy_globale else 1
        blocs.append((b, min(nb_mes, b + taille), pres, niveau))
    reps, etiquettes = [], []
    for (_, _, pres, niv) in blocs:
        trouve = None
        for k, (rp, rn) in enumerate(reps):
            diff = len(rp ^ pres)
            # même effectif ; ou un seul instrument de différence quand l'ensemble en compte 8 ou plus (l'entrée d'un instrument compte dans une petite formation)
            if rn == niv and (diff == 0 or (diff == 1 and len(rp | pres) >= 8)):
                trouve = k
                break
        if trouve is None:
            reps.append((pres, niv))
            trouve = len(reps) - 1
        etiquettes.append(trouve)
    sections = []
    for (b0, b1, pres, niv), e in zip(blocs, etiquettes):
        if sections and sections[-1]["e"] == e:
            sections[-1]["fin"] = b1
        else:
            sections.append({"e": e, "debut": b0, "fin": b1, "niveau": niv})
    for s in sections:
        s["lettre"] = chr(65 + s["e"] % 26)
    try:                    # forme déduite de la répétition de la mélodie (remplace le découpage par instruments quand elle est nette)
        _f = forme_melodique(pistes, mb, nb_mes)
    except Exception:
        _f = None
    if _f:
        sections = _f
    # --- accords par mesure
    accords = []
    for m in range(nb_mes):
        ns = [(n[2], n[1] * (n[3] / 127.0)) for p in melodiques for n in p["_par_mes"][m]]
        accords.append(accord_de_mesure(ns))
    poids_pc = [0.0] * 12
    for p in melodiques:
        for n in p["notes"]:
            poids_pc[n[2] % 12] += n[1]
    # --- détails par section
    for s in sections:
        ms = list(range(s["debut"], s["fin"]))
        s["accords"] = _compresser([a for a in accords[s["debut"]:min(s["fin"], s["debut"] + 8)] if a])
        s["presence"] = {i: sum(len(p["_par_mes"][m]) for m in ms) / len(ms) for i, p in enumerate(pistes)}
    # --- batterie : motifs par élément et par type de section
    batterie = []
    for p in pistes:
        if not p["batterie"]:
            continue
        for nom, ens in GROUPES_BATTERIE.items():
            sous = [n for n in p["notes"] if n[2] in ens]
            if len(sous) < 4:
                continue
            motifs = {}
            for s in sections:
                motif, n = _motif_frequent(sous, range(s["debut"], s["fin"]), mb)
                if motif:
                    motifs[s["lettre"]] = motif
            batterie.append({"element": nom, "coups_par_mesure": len(sous) / nb_mes, "motifs": motifs})
    # --- basse : rythme et suivi de la fondamentale
    for p in pistes:
        if p["role"] != "basse":
            continue
        suit, tot = 0, 0
        for m in range(nb_mes):
            if not accords[m]:
                continue
            racine = next((i for i, nm in enumerate(NOMS_NOTES) if accords[m].startswith(nm) and not (len(accords[m]) > len(nm) and accords[m][len(nm)] == "#")), None)
            for n in p["_par_mes"][m]:
                tot += 1
                suit += 1 if racine is not None and n[2] % 12 == racine else 0
        p["racine_suivie"] = suit / tot if tot else 0.0
        p["motifs"] = {s["lettre"]: _motif_frequent(p["notes"], range(s["debut"], s["fin"]), mb)[0] for s in sections}
    # --- instruments mélodiques : mouvement et rythme
    for p in pistes:
        if p["batterie"] or p["role"] == "basse":
            continue
        seq = [n for n in sorted(p["notes"]) if True]
        pas_conj = sum(1 for a, b in zip(seq, seq[1:]) if 0 < abs(a[2] - b[2]) <= 2 and b[0] - a[0] > 1e-6) / max(1, len(seq) - 1)
        p["pas_conjoints"] = pas_conj
        p["motifs"] = {s["lettre"]: _motif_frequent(p["notes"], range(s["debut"], s["fin"]), mb)[0] for s in sections}
    for p in pistes:
        p["profil"] = profil_piste(p, sections, nb_mes, mb)
    orch, doubl = _orchestration(pistes, sections, accords, nb_mes, mb)
    return {"tempo": tempo, "mesure": data["mesure"], "mb": mb, "nb_mesures": nb_mes, "tonalite": tonalite_de(poids_pc), "orchestration": orch, "doublures": doubl,
            "ignorees": [f"{p['nom'] or NOMS_GM[p['programme'] % 128]} ({len(p['notes'])} notes)" for p in ignorees],
            "riffs_motifs": _motifs_sur(data),
            "pistes": [{k: v for k, v in p.items() if k in ("nom", "instrument", "role", "stats", "racine_suivie", "pas_conjoints", "motifs", "batterie", "programme", "profil")} for p in pistes],
            "sections": [{k: v for k, v in s.items() if k != "e"} for s in sections], "batterie": batterie,
            "accords_mesures": accords}


def _compresser(accords):
    out = []
    for a in accords:
        if not out or out[-1] != a:
            out.append(a)
    return out


# ------------------------------------------------------------------ transcription en ABC (multi-voix) pour l'atelier de Mila

def libelle_piste(p, deja):
    """Nom lisible d'une piste : « Chant » si son nom l'indique, sinon l'instrument General MIDI ; unique dans la partition."""
    nom = (p.get("nom") or "").strip()
    if re.search(r"vocal|voice|voix|chant|vox|singer|lead v", nom, re.I):
        base = "Chant"
    elif p["batterie"]:
        base = "Batterie"
    else:
        base = NOMS_GM[p["programme"] % 128].split("(")[0].strip()
    base = re.sub(r"[^\w\- ]", "", base).strip() or "Voix"
    k, cand = 2, base
    while cand in deja:
        cand = f"{base} {k}"
        k += 1
    return cand


def nb_mesures_midi(data):
    """Nombre de mesures de la chanson d'un MIDI lu par lire_midi_multi (jusqu'à la fin de la dernière note)."""
    fin = max(n[0] + n[1] for p in data["pistes"] for n in p["notes"])
    return max(1, int(math.ceil(fin / data["mb"] - 1e-6)))


def resume_pistes(data):
    """[{indice, libelle, instrument, role, notes, bas, haut}] pour toutes les pistes (même très courtes)."""
    mb = data["mb"]
    fin = max(n[0] + n[1] for p in data["pistes"] for n in p["notes"])
    nb_mes = max(1, int(math.ceil(fin / mb - 1e-6)))
    out, deja = [], set()
    melodiques = [p for p in data["pistes"] if not p["batterie"] and len(p["notes"]) >= 8]
    for i, p in enumerate(data["pistes"]):
        notes = p["notes"]
        hs = sorted(n[2] for n in notes)
        att = Counter(round(n[0], 2) for n in notes)
        stats = {"mediane": hs[len(hs) // 2], "poly": sum(att.values()) / max(1, len(att)), "duree_moy": sum(n[1] for n in notes) / len(notes)}
        lib = libelle_piste(p, deja)
        deja.add(lib)
        role = "batterie" if p["batterie"] else ("peu de notes" if len(notes) < 8 else _role(p, stats, None))
        out.append({"indice": i, "libelle": lib, "instrument": "Batterie / percussions" if p["batterie"] else NOMS_GM[p["programme"] % 128], "role": role,
                    "notes": len(notes), "bas": hs[0], "haut": hs[-1], "batterie": p["batterie"]})
    return out


def _tonalite_abc(notes_beats):
    try:
        import audio_tools as at
        return at.choisir_tonalite([(a, a + b, h) for (a, b, h, _) in notes_beats])
    except Exception:
        return "C", 0


def piste_vers_abc(notes, mb, m_deb, nb_m, alt, unite=0.25):
    """Corps ABC d'une piste (accords [CEG] compris) sur nb_m mesures à partir de la mesure m_deb (0 = première). Quantification à la double-croche ;
    durée d'un groupe de notes jouées ensemble = jusqu'au prochain départ (ou à la fin de la note la plus longue)."""
    import audio_tools as at
    cases = int(round(mb / unite))
    debut, fin = m_deb * cases, (m_deb + nb_m) * cases
    groupes = {}
    for (d, du, h, v) in notes:
        s = int(round(d / unite))
        e = max(s + 1, int(round((d + du) / unite)))
        if e <= debut or s >= fin:
            continue
        g = groupes.setdefault(max(s, debut), [min(e, fin), set()])
        g[0] = max(g[0], min(e, fin))
        g[1].add(h)
    departs = sorted(groupes)
    pieces, pos = [], debut
    for k, s in enumerate(departs):
        suivant = departs[k + 1] if k + 1 < len(departs) else fin
        e = min(groupes[s][0], suivant)
        if s > pos:
            pieces.append((pos, s - pos, None))
        pieces.append((s, e - s, sorted(groupes[s][1])))
        pos = e
    if pos < fin:
        pieces.append((pos, fin - pos, None))
    lignes, mes, etat = [], [], {}
    for (s, d, hs) in pieces:
        restant, deb = d, s
        while restant > 0:
            fin_m = (deb // cases + 1) * cases
            part = min(restant, fin_m - deb)
            ties = restant - part > 0
            n = str(part) if part > 1 else ""
            if hs is None:
                tok = "z" + n
            elif len(hs) == 1:
                tok = at._epeler(hs[0], alt, etat) + n + ("-" if ties else "")
            else:
                tok = "[" + "".join(at._epeler(h, alt, etat) + ("-" if ties else "") for h in hs[:6]) + "]" + n
            mes.append(tok)
            deb += part
            restant -= part
            if deb % cases == 0:
                lignes.append(" ".join(mes))
                mes, etat = [], {}
    if mes:
        lignes.append(" ".join(mes))
    return lignes


def midi_pistes(data, indices, m_deb=0, nb_m=32):
    """Fichier MIDI (octets) ne contenant que les pistes choisies (batterie comprise), sur l'extrait demandé, avec leur instrument d'origine.
    Sert à écouter chaque instrument d'un MIDI importé avec la SoundFont. Lève ValueError s'il n'y a rien à jouer."""
    import chanson as _ch
    mb = data["mb"]
    z0, z1 = int(m_deb) * mb, (int(m_deb) + max(1, min(150, int(nb_m)))) * mb
    libres = [c for c in range(16) if c != 9]
    couches = []
    for i in indices:
        p = data["pistes"][i]
        ev = [(d - z0, min(du, z1 - d), h, max(0.05, min(1.0, v / 127.0))) for (d, du, h, v) in p["notes"] if z0 - 1e-9 <= d < z1 - 1e-9]
        if not ev:
            continue
        if p["batterie"]:
            couches.append({"canal": 9, "programme": 0, "vol": 0.85, "pan": 0.0, "events": ev})
        elif libres:
            couches.append({"canal": libres.pop(0), "programme": int(p.get("programme") or 0) & 0x7F, "vol": 0.85, "pan": 0.0, "events": ev})
    if not couches:
        raise ValueError("Aucune note dans les pistes cochées sur cet extrait.")
    return _ch.ecrire_midi_pro(couches, data["tempo"])


def carte_presence(data, m_deb=0, nb_m=None):
    """Texte EXACT (calculé sur les notes, pas lu dans l'ABC) : pour chaque piste, les mesures où elle joue et celles où elle se tait.
    Numéros de mesure réels du morceau (1 = première mesure du fichier)."""
    mb = data["mb"]
    total = nb_mesures_midi(data)
    lo = int(m_deb)
    hi = total if nb_m is None else min(total, lo + int(nb_m))
    deja, lig = set(), []
    for p in data["pistes"]:
        mes = set()
        for (d, du, h, v) in p["notes"]:
            a = int(d // mb + 1e-9)
            b = int(max(d, d + du - 1e-6) // mb)
            mes.update(range(max(a, lo), min(b, hi - 1) + 1))
        lib = libelle_piste(p, deja)
        deja.add(lib)
        nom = "Batterie / percussions" if p["batterie"] else NOMS_GM[p["programme"] % 128]
        plages, cur = [], None
        for m in sorted(mes):
            if cur and m == cur[1] + 1:
                cur[1] = m
            else:
                cur = [m, m]
                plages.append(cur)
        jou = ", ".join(f"{a + 1}" if a == b else f"{a + 1}-{b + 1}" for a, b in plages) or "aucune"
        silence = hi - lo - len(mes)
        lig.append(f"- {lib} ({nom}) : joue aux mesures {jou} ; silence total sur {silence} mesure(s) de {hi - lo}")
    return (f"CARTE DE PRÉSENCE EXACTE (calculée par le programme sur le MIDI complet ; mesures {lo + 1} à {hi} du morceau, {total} mesures au total). "
            "Pour savoir qui joue ou se tait à une mesure, FAIS CONFIANCE À CETTE CARTE, jamais à l'ABC (qui peut être coupé ou ne couvrir qu'un extrait).\n" + "\n".join(lig))


# ------------------------------------------------------------------ riffs, motifs et thèmes (description abstraite : jamais de hauteurs)

def _cellules_repetees(toks, longueur, mini, ecart):
    """{motif (tuple de jetons): [débuts sans chevauchement]} pour les suites de `longueur` jetons répétées au moins `mini` fois."""
    pos = {}
    for i in range(len(toks) - longueur + 1):
        pos.setdefault(tuple(toks[i:i + longueur]), []).append(i)
    res = {}
    for g, lst in pos.items():
        gardes, dernier = [], -10 ** 9
        for i in lst:
            if i - dernier >= ecart:
                gardes.append(i)
                dernier = i
        if len(gardes) >= mini:
            res[g] = gardes
    return res


def _trivial(g):
    return len({iv for _, iv in g}) <= 1 and len({io for io, _ in g}) <= 1


def _contour(g):
    out = ""
    for _, iv in g:
        out += "▼" if iv < -2 else "▽" if iv < 0 else "=" if iv == 0 else "△" if iv <= 2 else "▲"
    return out


def motifs_riffs(data, max_lignes=36):
    """Riffs (courtes cellules très répétées) et thèmes (phrases plus longues répétées) de chaque piste mélodique, DÉCRITS sans hauteurs :
    nombre de notes, répétitions, mesures où ils reviennent, rythme en cases de double-croche, contour (▲ grand saut haut, △ pas haut, = même note, ▽ ▼), ambitus."""
    mb = data["mb"]
    lignes = []
    deja = set()
    for p in data["pistes"]:
        if p["batterie"] or len(p["notes"]) < 12:
            continue
        nom = libelle_piste(p, deja)
        deja.add(nom)
        par = {}
        for d, du, h, v in p["notes"]:
            k = int(round(d * 4))
            if k not in par or h > par[k]:
                par[k] = h
        ks = sorted(par)
        if len(ks) < 12:
            continue
        hs = [par[k] for k in ks]
        toks = [(ks[i + 1] - ks[i], hs[i + 1] - hs[i]) for i in range(len(ks) - 1)]

        def decrire(g, debuts, etiquette):
            i0 = debuts[0]
            n = len(g) + 1
            duree = (ks[i0 + len(g)] - ks[i0]) / 4.0
            grille = ["."] * max(1, min(48, ks[i0 + len(g)] - ks[i0] + 1))
            for j in range(i0, i0 + n):
                if ks[j] - ks[i0] < len(grille):
                    grille[ks[j] - ks[i0]] = "x"
            mes = [int((ks[i] / 4.0) // mb) + 1 for i in debuts]
            lst = ", ".join(str(m) for m in mes[:10]) + (f"… ({len(mes)} fois)" if len(mes) > 10 else "")
            haut = [hs[i0 + j] for j in range(n)]
            transpose = len({hs[i] - hs[debuts[0]] for i in debuts} - {0}) > 0
            return (f"- {nom} : {etiquette} de {n} notes (≈ {duree:.1f} temps), répété {len(debuts)} fois, aux mesures {lst}"
                    + (" (parfois transposé)" if transpose else " (à la même hauteur)") + f" ; rythme {''.join(grille)} ; contour {_contour(g)} ; ambitus {max(haut) - min(haut)} demi-tons")
        theme = None
        for L in (24, 16, 12):
            cand = {g: d for g, d in _cellules_repetees(toks, L, 2, L).items() if not _trivial(g) and len({iv for _, iv in g}) >= 3}
            if cand:
                g = max(cand, key=lambda x: (len(cand[x]), -cand[x][0]))
                theme = (g, cand[g])
                break
        riff = None
        for L in (8, 5):
            cand = {g: d for g, d in _cellules_repetees(toks, L, 4, L).items() if not _trivial(g)}
            if cand:
                g = max(cand, key=lambda x: len(cand[x]))
                riff = (g, cand[g])
                break
        if riff:
            lignes.append(decrire(riff[0], riff[1], "riff / motif court"))
        if theme:
            lignes.append(decrire(theme[0], theme[1], "thème / phrase"))
        if not riff and not theme:
            lignes.append(f"- {nom} : pas de riff ni de thème répété nettement (ligne plutôt variée ou en accords)")
        if len(lignes) >= max_lignes:
            break
    return lignes[:max_lignes]


MAX_PISTES_ABC = 15


def transcrire_tout(data, titre="Transcription MIDI"):
    """Transcrit en ABC toutes les pistes mélodiques (batterie exclue ; 15 au plus, les plus fournies) sur TOUTES les mesures (400 au plus).
    Retourne (abc, infos) ; infos['omises'] liste les pistes non transcrites."""
    cand = [(i, p) for i, p in enumerate(data["pistes"]) if not p["batterie"] and len(p["notes"]) >= 1]
    if not cand:
        raise ValueError("Aucune piste mélodique à transcrire (la batterie n'est pas transcrite en ABC).")
    cand.sort(key=lambda x: -len(x[1]["notes"]))
    gardees = sorted(i for i, _ in cand[:MAX_PISTES_ABC])
    omises = [libelle_piste(p, set()) for i, p in cand[MAX_PISTES_ABC:]]
    abc, info = abc_multivoix(data, gardees, 0, nb_mesures_midi(data), titre, cap_mesures=MAX_MESURES)
    info["omises"] = omises
    return abc, info


def ecouter_pistes(data, indices, m_deb=0, nb_m=32):
    """Rendu audio (WAV stéréo, vrais sons via fluidsynth) des pistes choisies, ou None si la SoundFont n'est pas disponible."""
    import chanson as _ch
    return _ch.rendu_soundfont_stereo(midi_pistes(data, indices, m_deb, nb_m))


def abc_multivoix(data, indices, m_deb=0, nb_m=32, titre="Transcription MIDI", cap_mesures=150):
    """Partition ABC à plusieurs voix (V:1, V:2…) des pistes choisies. Retourne (abc, infos). La batterie n'est pas transcrite."""
    choix = [data["pistes"][i] for i in indices if not data["pistes"][i]["batterie"]][:MAX_PISTES_ABC]
    if not choix:
        raise ValueError("Cochez au moins une piste mélodique (la batterie n'est pas transcrite en ABC).")
    mb = data["mb"]
    nb_m = max(1, min(int(cap_mesures), int(nb_m)))
    z0, z1 = int(m_deb) * mb, (int(m_deb) + nb_m) * mb
    dans = [p for p in choix if any(z0 - 1e-9 <= n[0] < z1 - 1e-9 for n in p["notes"])]       # une piste muette sur cet extrait (ex : accord final) n'est pas transcrite
    choix = dans or choix
    tous = [n for p in choix for n in p["notes"]]
    nom_cle, alt = _tonalite_abc(tous)
    num, den = data["mesure"]
    titre_propre = re.sub(r"[\r\n]+", " ", titre)[:80]
    entete = ["X:1", f"T:{titre_propre}", f"M:{num}/{den}", "L:1/16", f"Q:1/4={int(round(data['tempo']))}", f"K:{nom_cle}"]
    deja, corps, noms = set(), [], []
    for k, p in enumerate(choix):
        nom = libelle_piste(p, deja)
        deja.add(nom)
        noms.append(nom)
        lignes = piste_vers_abc(p["notes"], mb, int(m_deb), nb_m, alt)
        corps.append(f'V:{k + 1} name="{nom}"')
        for j in range(0, len(lignes), 4):
            corps.append(" | ".join(lignes[j:j + 4]) + (" |]" if j + 4 >= len(lignes) else " |"))
    return "\n".join(entete + corps) + "\n", {"voix": noms, "tonalite": nom_cle, "mesures": nb_m}


# ------------------------------------------------------------------ rapport lisible (donné à Miley et affiché à l'utilisateur)

def rapport(a, titre=""):
    p = a["pistes"]
    lig = [f"ARRANGEMENT ANALYSÉ{(' : ' + titre) if titre else ''} — usage personnel et éducatif ; aucune mélodie n'est transmise, seulement la manière dont l'ensemble est construit.",
           f"Mesure {a['mesure'][0]}/{a['mesure'][1]}, tempo environ {a['tempo']:.0f}, tonalité probable {a['tonalite']}, {a['nb_mesures']} mesures, {len(p)} pistes.",
           "Forme : " + " – ".join(f"{s['lettre']}{' ' + s['nom'] if s.get('nom') else ''} ({s['fin'] - s['debut']} mes.)" for s in a["sections"]),
           "", "PISTES (instrument · rôle · registre · notes par mesure · force moyenne)"]
    for i, x in enumerate(p):
        st_ = x["stats"]
        reg = "" if x["batterie"] else f" · registre {_nom_hauteur(st_['bas'])}–{_nom_hauteur(st_['haut'])}"
        det = ""
        if x.get("pas_conjoints") is not None:
            det = f" · {round(x['pas_conjoints'] * 100)} % de mouvements conjoints"
        if x.get("racine_suivie") is not None and x["role"] == "basse":
            det = f" · joue la fondamentale de l'accord {round(x['racine_suivie'] * 100)} % du temps"
        lig.append(f"{i + 1}. {x['instrument']}" + (f" (piste « {x['nom']} »)" if x["nom"] else "") + f" · {x['role']}{reg} · {st_['par_mesure']:.1f} notes/mesure · vélocité {st_['vel']:.0f}{det}")
    instr_distincts = {x["instrument"] for x in p if not x["batterie"]}
    if len(instr_distincts) <= 1 and not a["batterie"]:
        lig += ["", "ATTENTION : ce fichier ne contient qu'un seul instrument" + (f" ({next(iter(instr_distincts))})" if instr_distincts else "") +
                " (réduction pour piano ou instrument seul) : la structure et les accords sont exploitables, mais il n'y a PAS d'orchestration à en tirer. "
                "Pour apprendre l'orchestration, utilisez un MIDI du morceau complet (batterie, basse, cordes, synthés…)."]
    if a.get("ignorees"):
        lig += ["", "Pistes ignorées (moins de 8 notes) : " + ", ".join(a["ignorees"])]
    lig += ["", "PRÉSENCE PAR SECTION (notes par mesure ; — = absent)"]
    entete = "| Section | Mesures | Accords | " + " | ".join(str(i + 1) for i in range(len(p))) + " |"
    lig += [entete, "|" + "---|" * (3 + len(p))]
    for s in a["sections"]:
        pres = [f"{s['presence'][i]:.1f}" if s["presence"].get(i, 0) >= 0.25 else "—" for i in range(len(p))]
        lig.append(f"| {s['lettre']} | {s['debut'] + 1}–{s['fin']} | {' '.join(s['accords'][:6])} | " + " | ".join(pres) + " |")
    if a.get("orchestration"):
        lig += ["", "ORCHESTRATION (qui joue quand, textures, doublures, transitions)"] + ["- " + x for x in a["orchestration"]]
    if a["batterie"]:
        lig += ["", "BATTERIE (motif le plus fréquent par section ; une case = une double-croche ; x = coup, X = coup fort)"]
        for b in a["batterie"]:
            lig.append(f"- {b['element']} ({b['coups_par_mesure']:.1f} coups/mesure) : " + " ; ".join(f"{k} {m}" for k, m in list(b["motifs"].items())[:4]))
    if a.get("riffs_motifs"):
        lig += ["", "RIFFS, MOTIFS ET THÈMES (description abstraite, sans hauteurs : nombre de notes, répétitions, rythme, contour)"] + list(a["riffs_motifs"])
    basses = [x for x in p if x["role"] == "basse"]
    for x in basses:
        lig += ["", f"BASSE ({x['instrument']}) : rythme par section : " + " ; ".join(f"{k} {m}" for k, m in list(x["motifs"].items())[:4] if m)]
    autres = [x for x in p if not x["batterie"] and x["role"] != "basse"]
    if autres:
        lig += ["", "RYTHME DES AUTRES INSTRUMENTS (une case = une double-croche, première section où ils jouent)"]
        for x in autres:
            m = next((m for m in x["motifs"].values() if m), "")
            if m:
                lig.append(f"- {x['instrument']} ({x['role']}) : {m}")
    return "\n".join(lig)


def fiche_arrangement(a, titre, hash_source, principes=None):
    """Fiche abstraite pour la bibliothèque : structure, rôles, accords, rythmes ; jamais de mélodie."""
    p = a["pistes"]
    prog = [f"{s['lettre']} : {' '.join(s['accords'][:6])}" for s in a["sections"] if s["accords"]]
    tech = [f"{x['instrument']} ({x['role']}), {x['stats']['par_mesure']:.1f} notes/mesure" for x in p]
    a_reut = [f"Section {s['lettre']} ({s['fin'] - s['debut']} mes.) : instruments présents = " +
              ", ".join(p[i]["instrument"] for i in sorted(s["presence"]) if s["presence"][i] >= 0.25) for s in a["sections"]]
    if principes:
        a_reut = list(principes)[:8] + a_reut
    batt = "; ".join(f"{b['element']} {list(b['motifs'].values())[0]}" for b in a["batterie"][:4] if b["motifs"])
    return {
        "titre": (titre or "Instrumental analysé")[:80],
        "resume": f"Arrangement analysé d'un instrumental ({len(p)} pistes, {a['nb_mesures']} mesures) : structure, rôles, textures et profil de chaque instrument. La mélodie n'est volontairement pas conservée.",
        "style_genre": "arrangement analysé", "tonalite_mode": a["tonalite"],
        "chiffrage_tempo": f"{a['mesure'][0]}/{a['mesure'][1]}, tempo {a['tempo']:.0f}, {a['nb_mesures']} mesures",
        "forme": " – ".join((s["lettre"] + (" " + s["nom"] if s.get("nom") else "")) for s in a["sections"]) + f" ({a['nb_mesures']} mesures)",
        "progression_accords": prog, "rythme": ("batterie : " + batt) if batt else "", "riffs_motifs": list(a.get("riffs_motifs") or []),
        "melodie": "", "techniques": tech, "a_reutiliser": a_reut, "a_eviter": [],
        "orchestration": list(a.get("orchestration") or []), "plan_orchestre": plan_orchestre(a),
        "parties": [{"instrument": x["instrument"], "role": x["role"]} for x in p if not x["batterie"]][:12],
        "profil_instruments": [x["profil"] for x in p if x.get("profil")][:16],
        "source_hash": hash_source, "source_nom": "arrangement analysé (MIDI, usage personnel et éducatif)", "votes": 0,
    }


ROLE_PLAN = {"mélodie": "mélodie", "basse": "basse", "nappe": "nappe", "harmonie (accords)": "harmonie", "contre-chant / ostinato": "contre-chant"}


def plan_orchestre(a):
    """Plan d'orchestration STRUCTURÉ (sans mélodie) tiré de l'analyse : instruments de l'atelier, rôles, doublures, et pour chaque section sa durée,
    son niveau d'énergie (0 à 2) et les instruments présents. Miley peut composer exactement sur ce plan."""
    import chanson as chm
    pistes = a["pistes"]
    mel = [i for i, x in enumerate(pistes) if not x["batterie"]]
    if not mel:
        return None
    absorbe = {}
    for d in a.get("doublures") or []:
        i, j = d["i"], d["j"]
        if i in mel and j in mel and i not in absorbe and j not in absorbe and pistes[j]["role"] != "basse" and pistes[i]["role"] != "basse":
            absorbe[j] = d
    voix, vers = [], {}
    for i in mel:
        if i in absorbe:
            continue
        instr, tim = chm.instrument_gm(pistes[i].get("programme", 0), pistes[i].get("nom", ""), pistes[i].get("role"))
        deja = next((k for k, v in enumerate(voix) if v["instrument"] == instr), None)
        if deja is not None:
            vers[i] = deja
            continue
        voix.append({"instrument": instr, "timbre": tim, "role": ROLE_PLAN.get(pistes[i]["role"], "contre-chant")})
        vers[i] = len(voix) - 1
    for j, d in absorbe.items():
        k = vers.get(d["i"])
        if k is None:
            continue
        instr, tim = chm.instrument_gm(pistes[j].get("programme", 0), pistes[j].get("nom", ""), pistes[j].get("role"))
        if instr != voix[k]["instrument"] and "doublure" not in voix[k]:
            voix[k]["doublure"] = {"instrument": instr, "timbre": tim, "volume": 55, "octave": d["octave"]}
        vers[j] = k
    effs = [sum(1 for v in sec["presence"].values() if v >= 0.25) for sec in a["sections"]]
    denss = [sum(sec["presence"].values()) for sec in a["sections"]]

    def norm(x, L):
        lo, hi = min(L), max(L)
        return (x - lo) / (hi - lo) if hi > lo else 0.5
    secs = []
    for k, sec in enumerate(a["sections"]):
        actifs = sorted({vers[i] for i in mel if i in vers and sec["presence"].get(i, 0) >= 0.25})
        score = 0.5 * norm(effs[k], effs) + 0.5 * norm(denss[k], denss)
        niveau = 0 if score < 0.33 else 2 if score > 0.75 else 1
        secs.append({"lettre": sec["lettre"], "mesures": sec["fin"] - sec["debut"], "niveau": niveau, "actifs": actifs, **({"nom": sec["nom"]} if sec.get("nom") else {})})
    return {"mesure": f"{a['mesure'][0]}/{a['mesure'][1]}", "tempo": int(round(a["tempo"])), "voix": voix, "sections": secs,
            "batterie": bool(a["batterie"])}


def _fusion(anciennes, nouvelles, cap=12):
    out = [str(x) for x in (anciennes or []) if x]
    for x in nouvelles or []:
        if x and str(x) not in out:
            out.append(str(x))
    return out[-cap:]


def enrichir_fiche(token, depot, id_fiche, a, principes=None, presence=None):
    """Ajoute l'orchestration (et les principes retenus) à une fiche EXISTANTE sans toucher à ses autres champs, ses votes ni ses avis.
    Retourne (liste complète, True si la fiche a été trouvée)."""
    trouve = [False]
    orch = list(a.get("orchestration") or [])
    parties = [{"instrument": x["instrument"], "role": x["role"]} for x in a["pistes"] if not x["batterie"]][:12]
    tech = [f"{x['instrument']} ({x['role']}), {x['stats']['par_mesure']:.1f} notes/mesure" for x in a["pistes"]]
    profil = [x["profil"] for x in a["pistes"] if x.get("profil")][:16]

    def f_(liste):
        for k, x in enumerate(liste):
            if x.get("id") == id_fiche and x.get("type") not in ("guide", "preferences"):
                y = dict(x)
                y["orchestration"] = orch
                if presence:
                    y["presence_mesures"] = presence
                if a.get("riffs_motifs"):
                    y["riffs_motifs"] = list(a["riffs_motifs"])
                if profil:
                    y["profil_instruments"] = profil
                y["plan_orchestre"] = plan_orchestre(a)
                if not y.get("parties"):
                    y["parties"] = parties
                y["techniques"] = _fusion(y.get("techniques") if isinstance(y.get("techniques"), list) else [y["techniques"]] if y.get("techniques") else [], tech[:6])
                if principes:
                    y["a_reutiliser"] = _fusion(y.get("a_reutiliser") if isinstance(y.get("a_reutiliser"), list) else [y["a_reutiliser"]] if y.get("a_reutiliser") else [], principes[:8], 16)
                y["orchestration_analysee"] = time.strftime("%Y-%m-%d")
                liste[k] = y
                trouve[0] = True
        return liste
    liste = ap.bib_modifier(token, depot, f_, "Enrichissement d'une fiche : orchestration")
    return liste, trouve[0]


# ------------------------------------------------------------------ Claude : principes et discussion

CAP_RAPPORT_DISCUSSION = 40000      # caractères du rapport transmis à Miley dans la discussion (≈ 12 000 jetons ; relus à prix réduit grâce au cache)
CAP_RAPPORT_PRINCIPES = 24000


def _borne(texte, n):
    """Texte limité à n caractères ; s'il est coupé, une phrase le dit à Miley (elle ne doit jamais croire qu'elle voit tout)."""
    texte = texte or ""
    if len(texte) <= n:
        return texte
    return texte[:n] + f"\n[ATTENTION : le rapport est coupé ici, {len(texte) - n} caractères ne sont pas transmis. Ne décris pas ce que tu ne vois pas.]"


def principes(client, modele, texte_rapport, nom="Miley"):
    rep = ap.creer_message(client, model=modele, max_tokens=3500, messages=[{"role": "user", "content":
        "Voici l'analyse de l'ARRANGEMENT d'un instrumental (sans mélodie). Tu es compositrice : dégage 6 à 8 PRINCIPES d'arrangement réutilisables dans tes propres chansons "
        "(montée d'énergie, entrées et sorties d'instruments, rôle de la basse, motifs de batterie, contraste entre sections, densité), formulés en français, concrets, "
        "sans rien recopier de ce morceau. Chaque principe tient en UNE ou DEUX phrases COMPLÈTES, 350 caractères au plus (ne laisse aucune phrase inachevée). "
        "Réponds uniquement par un objet JSON {\"principes\": [\"...\"]}.\n\n" + _borne(texte_rapport, CAP_RAPPORT_PRINCIPES)}])
    d = ap._extraire_json(ap._texte(rep))
    liste = d.get("principes") if isinstance(d, dict) else None
    return [ap.couper_propre(x, 500) for x in (liste or []) if str(x).strip()][:8]


def discuter(client, modele, historique, texte_rapport, message, nom="Miley"):
    hist = []
    for m in historique[-12:]:
        t = str(m.get("content") or "").strip()
        if t and m.get("role") in ("user", "assistant"):
            if hist and hist[-1]["role"] == m["role"]:
                hist[-1]["content"] += "\n\n" + t
            else:
                hist.append({"role": m["role"], "content": t})
    while hist and hist[0]["role"] != "user":
        hist.pop(0)
    if hist and hist[-1]["role"] == "user":
        hist.pop()
    systeme = (ap.ROLES_AGENTS.get(nom, ap.ROLES_AGENTS["Mira"]) + ". Tu étudies, avec l'utilisateur (qui apprend, parle français), l'arrangement d'un instrumental "
               "décrit ci-dessous (usage personnel et éducatif). Explique ce qui fait fonctionner l'assemblage, compare avec ce que tu écris d'habitude, propose ce que tu "
               "en retiens pour tes chansons. Tu ne recopies aucune mélodie et tu n'en as pas : tu ne vois que la construction. Sois honnête sur les limites d'une analyse automatique "
               "(rôles et sections devinés).\n\nANALYSE\n" + _borne(texte_rapport, CAP_RAPPORT_DISCUSSION))
    for max_tok in (3000, 5000):
        syst_c, msgs_c = ap.avec_cache(systeme, hist + [{"role": "user", "content": message}])
        rep = client.messages.create(model=modele, max_tokens=max_tok, system=syst_c, messages=msgs_c)
        t = ap._texte(rep).strip()
        if t:
            return t
    raise RuntimeError("réponse vide, réessayez")


def _creer_fiche_ins(cfg, ins, ajouts=None, genre=""):
    """Crée la fiche de l'instrumental analysé (analyse, carte de présence, riffs, note d'apprentissage éventuelle) et range la transcription à part.
    ajouts : {"a_reutiliser", "a_eviter", "techniques", "gouts"} retenus d'une discussion (facultatif). Retourne (liste, n_créées, message)."""
    ajouts = ajouts if isinstance(ajouts, dict) else {}
    fiche = fiche_arrangement(ins["a"], ins["titre"], ins["hash"], ins["principes"])
    if genre:
        fiche["genre"] = genre
    if ins.get("presence"):
        fiche["presence_mesures"] = ins["presence"]
    if ins.get("note"):
        fiche["note_apprentissage"] = ins["note"]
    for cle in ("a_reutiliser", "a_eviter", "techniques"):
        nouv = [ap.couper_propre(x, 450) for x in (ajouts.get(cle) or []) if str(x).strip()]
        if nouv:
            actuel = [str(y) for y in ap._vers_lignes(fiche.get(cle))]
            vus = {y.lower() for y in actuel}
            actuel += [x for x in nouv if x.lower() not in vus]
            fiche[cle] = actuel[-24:]
    gouts = [ap.couper_propre(x, 450) for x in (ajouts.get("gouts") or []) if str(x).strip()]
    if gouts:
        fiche["retours"] = [{"d": time.strftime("%Y-%m-%d"), "v": 0, "r": ("discussion : " + g)[:280]} for g in gouts][-30:]
    liste, n = ap.bib_ajouter(*cfg, [fiche])
    msg = "Fiche rangée dans la bibliothèque." if n else "Cette fiche était déjà dans la bibliothèque."
    if n and ins.get("tr"):
        ap.part_enregistrer(*cfg, ap.part_midi_entree(ins["tr"], ins["titre"] or "Transcription MIDI", ins["hash"]))
        msg += " La transcription est gardée à part dans votre dépôt privé."
    return liste, n, msg


def titre_depuis_fichier(nom):
    """Titre par défaut : le nom du fichier MIDI sans extension, « _ » remplacés par des espaces (vide si aucun nom)."""
    t = re.sub(r"\.(mid|midi)$", "", str(nom or "").strip(), flags=re.I)
    t = re.sub(r"[_]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()[:80]


def fusionner_notes(ancienne, nouvelle):
    """Ajoute une lecture complémentaire à la note d'apprentissage existante (au lieu de la remplacer). Retourne (note fusionnée, texte coupé ?)."""
    if not (isinstance(ancienne, dict) and ancienne.get("texte")):
        return nouvelle, False
    voix = list(ancienne.get("voix") or [])
    voix += [v for v in (nouvelle.get("voix") or []) if v not in voix]
    ajout = (f"— Lecture complémentaire du {nouvelle.get('date', '?')} (instruments : {', '.join(nouvelle.get('voix') or [])} ; mesures {nouvelle.get('mesures', '?')}) —\n"
             + str(nouvelle.get("texte", "")))
    total = str(ancienne["texte"]).rstrip() + "\n\n" + ajout
    coupe = len(total) > ap.NOTE_MAX
    fus = dict(nouvelle)
    fus["texte"] = ap.couper_propre(total, ap.NOTE_MAX)
    fus["voix"] = voix
    fus["mesures"] = f"{ancienne.get('mesures', '?')} + {nouvelle.get('mesures', '?')}"
    return fus, coupe


def bloc_ecoute(st, ins):
    """Écoute par instrument (vrais sons) des pistes du MIDI importé, comme dans l'onglet MIDI de Mila : cases par piste, extrait choisi, un seul instrument = solo."""
    dm = ins.get("dm")
    if not dm:
        return
    try:
        resume = resume_pistes(dm)
        total = nb_mesures_midi(dm)
    except Exception:
        return
    st.markdown("**🎧 Écouter les instruments du MIDI (vrais sons)**")
    st.caption("Cochez les instruments à entendre ensemble (un seul = solo), choisissez l'extrait, puis lancez l'écoute. Pratique pour vérifier la transcription à l'oreille.")
    choisis = []
    for r_ in resume:
        lab = f"{r_['libelle']} — {r_['instrument']} · {r_['role']} · {r_['notes']} notes"
        if st.checkbox(lab, value=True, key=f"ins_ec_{r_['indice']}"):
            choisis.append(r_["indice"])
    tout = st.checkbox(f"Tout le morceau ({total} mesures)" if total <= 150 else f"Le début du morceau (150 premières mesures sur {total})", value=False, key="ins_ec_tout")
    c1, c2 = st.columns(2)
    with c1:
        m_deb = int(ap._nb(st, "Première mesure", 1, max(1, total), 1, 1, key="ins_ec_deb") or 1) - 1
    with c2:
        nb_m = int(ap._nb(st, "Nombre de mesures (150 au plus)", 4, 150, 32, 4, key="ins_ec_nb") or 32)
    if tout:
        m_deb, nb_m = 0, max(1, min(150, total))
        st.caption(f"Les réglages ci-dessus sont ignorés : mesures 1 à {nb_m}.")
    if st.button("🎧 Écouter la sélection", key="ins_ec_go", disabled=not choisis):
        try:
            wav = ecouter_pistes(dm, choisis, m_deb, nb_m)
            if wav is None:
                st.warning("Les vrais sons ne sont pas disponibles sur ce serveur (fluidsynth ou SoundFont absents).")
            else:
                ins["wav"] = wav
                ins["wav_info"] = f"mesures {m_deb + 1} à {m_deb + nb_m}"
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"Écoute impossible : {e}")
    if ins.get("wav"):
        st.caption("Dernière écoute : " + str(ins.get("wav_info", "")))
        st.audio(ins["wav"], format="audio/wav")


CAP_FENETRE_LECTURE = 45000     # caractères de notes par appel dans la lecture intégrale (≈ 14 000 jetons)
MAX_APPELS_LECTURE = 6


def plan_lecture_integrale(data, voix_lues):
    """Découpe TOUTES les mesures des voix choisies en fenêtres d'au plus CAP_FENETRE_LECTURE caractères (une fenêtre = un appel).
    Retourne ([(première mesure, dernière mesure, texte)], mesures_non_lues)."""
    entete, voix = ap._voix_abc(data.get("abc"))
    ch = [(n, m) for n, m in voix if n in set(voix_lues)]
    if not ch:
        return [], 0
    entete_s = [l for l in entete if re.match(r"^[MLQK]:", l)]
    nb = min(len(m) for _, m in ch)
    taille = [sum(len(m[k]) + 3 for _, m in ch) for k in range(nb)]
    fen, deb = [], 0
    while deb < nb and len(fen) < MAX_APPELS_LECTURE:
        fin, tot = deb, 0
        while fin < nb and (tot + taille[fin] <= CAP_FENETRE_LECTURE or fin == deb):
            tot += taille[fin]
            fin += 1
        lignes = [f"Partition « {data.get('titre', '?')} » (mesures {deb + 1} à {fin}) — " + " ".join(entete_s)]
        for nom, mes in ch:
            lignes.append(f"  Voix « {nom} » : " + " | ".join(mes[deb:fin]) + " |")
        fen.append((deb + 1, fin, "\n".join(lignes)))
        deb = fin
    return fen, max(0, nb - deb)


def lire_integralement(client, modele, data, voix_lues, titre, fenetres):
    """Miley lit TOUTES les mesures (fenêtre par fenêtre, un appel chacune) ; retourne (note assemblée, première mesure, dernière mesure)."""
    n = max(1, len(fenetres))
    maxcar = int(min(ap.NOTE_MAX // n - 100, 1400 + 450 * len(voix_lues)))
    maxcar = max(1500, maxcar)
    parts = []
    for a, b, txt in fenetres:
        t = ap.apprendre_notes(client, modele, titre, txt, voix_lues, "", maxcar=maxcar)
        parts.append((f"[mesures {a}–{b}]\n" if n > 1 else "") + t)
    return "\n\n".join(parts), fenetres[0][0], fenetres[-1][1]


def bloc_apprentissage(st, client, modele, ins, nom="Miley"):
    """« Miley lit et retient » sous la transcription : une lecture des notes (socle harmonique par défaut) -> note abstraite, que l'utilisateur relit et corrige.
    La note acceptée est rangée avec la fiche (nouvelle ou existante) par les boutons de destination."""
    tr = ins.get("tr")
    if not tr:
        return
    data = {"abc": tr["abc"], "abc_main_gauche": "", "titre": ins.get("titre") or "Morceau"}
    entete, voix = ap._voix_abc(tr["abc"])
    noms = [n for n, _ in voix]
    if not noms:
        return
    st.markdown(f"**🎓 {nom} lit et retient**")
    st.caption(f"{nom} lit les notes de la transcription (l'instrument d'accords et la basse par défaut) et en écrit une note ABSTRAITE : harmonie, rythme, rôles, procédés, "
               "sans recopier de mélodie. Lecture payée une seule fois (le nombre d'appels est annoncé avant). Vous relisez et corrigez la note ; elle est rangée dans la fiche avec le reste (boutons plus bas).")
    sug = ap.socle_probable(entete, voix)
    if sug:
        st.caption("Socle harmonique repéré : " + " ; ".join(f"{n} ({'sûr' if f else 'peu sûr, à vérifier'})" for n, f in sug) + ". Vous pouvez changer le choix.")
    tous_i = st.checkbox("Lire TOUS les instruments (plus complet, plus cher)", value=False, key="ins_app_tous")
    choisis = st.multiselect("Instruments à lire", noms, default=(noms if tous_i else [n for n, _ in sug][:2]), key=f"ins_app_voix_{'t' if tous_i else 's'}")
    ou = st.radio("Quelles mesures lire ?", ["Toutes les mesures (lecture complète)", "La partie la plus riche en notes", "À partir d'une mesure précise (pont, pré-refrain…)"], key="ins_app_ou")
    complet = ou.startswith("Toutes")
    nb, debut = ap.MESURES_APPRENTISSAGE_DEFAUT, None
    fen, reste = [], 0
    if complet:
        fen, reste = plan_lecture_integrale(data, choisis) if choisis else ([], 0)
        if fen:
            nb_car = sum(len(t) for _, _, t in fen)
            st.caption(f"Lecture complète : mesures {fen[0][0]} à {fen[-1][1]}, {len(choisis)} instrument(s), environ {nb_car // 1000} 000 caractères de notes, "
                       f"donc **{len(fen)} appel(s) à Claude**." + (f" ⚠️ {reste} mesure(s) à la fin ne seront pas lues (limite de {MAX_APPELS_LECTURE} appels) : choisissez moins d'instruments." if reste else ""))
    else:
        nb = int(ap._nb(st, "Nombre de mesures à lire", 4, ap.MAX_MESURES_APPRENTISSAGE, ap.MESURES_APPRENTISSAGE_DEFAUT, 4, key="ins_app_nb",
                        help="32 par défaut, 64 au plus.") or ap.MESURES_APPRENTISSAGE_DEFAUT)
        if ou.startswith("À partir"):
            debut = int(ap._nb(st, "Première mesure à lire", 1, 999, 1, 1, key="ins_app_deb") or 1)
    if st.button(f"🎓 {nom} lit et retient", key="ins_app_go", disabled=not choisis or (complet and not fen)):
        try:
            a_av = ap.compteur_instantane()
            if complet:
                with st.spinner(f"{nom} lit toutes les mesures ({len(fen)} lecture(s))…"):
                    t, a, b = lire_integralement(client, modele, data, choisis, data["titre"], fen)
            else:
                texte, a, b = ap.matiere_apprentissage(data, choisis, nb, debut)
                if not texte:
                    st.error("Aucune note lisible pour ces instruments.")
                    return
                with st.spinner(f"{nom} lit les notes…"):
                    t = ap.apprendre_notes(client, modele, data["titre"], texte, choisis, "")
            ins["note_prop"] = {"texte": t, "voix": choisis, "mesures": f"{a}–{b}", "date": time.strftime("%Y-%m-%d"), "voix_chant": False,
                                "cout_txt": ap.texte_cout(ap.compteur_difference(a_av))}
            ins["note"] = None
            st.rerun()
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"Lecture impossible : {e}")
    prop = ins.get("note_prop")
    if prop:
        st.markdown(f"**Ce que {nom} retient (à relire, vous pouvez modifier) :**")
        if prop.get("cout_txt"):
            st.caption(prop["cout_txt"])
        prop["texte"] = st.text_area("Note proposée", prop["texte"], height=220, key="ins_app_texte")
        if st.button("✅ Garder cette note pour la fiche", key="ins_app_garder"):
            ins["note"] = dict(prop, texte=ap.couper_propre(ap.note_sure(prop["texte"]), ap.NOTE_MAX))
            st.success("Note retenue : elle sera rangée dans la fiche (nouvelle ou existante) avec l'analyse et la transcription.")
    if ins.get("note"):
        st.caption("✔️ Une note d'apprentissage est prête à être rangée dans la fiche (mesures " + str(ins["note"].get("mesures", "?")) + ").")


def bloc_retiens(st, client, modele, cfg, ins, dial, nom="Miley"):
    """« Que retiens-tu ? » après la discussion sur l'instrumental : propositions à cocher, à ranger dans une fiche existante ou dans une nouvelle fiche."""
    if st.button("💡 Que retiens-tu ?", key="ins_retiens", disabled=not dial):
        try:
            with st.spinner(f"{nom} résume ce qu'elle retient…"):
                ins["ret_prop"] = ap.propositions_enrichissement(client, modele, dial, nom)
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"Résumé impossible : {e}")
    prop = ins.get("ret_prop")
    if prop is None:
        return
    if not prop:
        st.info("Rien de précis à retenir pour l'instant : continuez la discussion.")
        return
    titres = {"a_reutiliser": "À réutiliser", "a_eviter": "À éviter", "techniques": "Techniques", "gouts": "Vos goûts"}
    choix = {}
    for cle, items in prop.items():
        st.markdown(f"**{titres.get(cle, cle)}**")
        sel = [x for k, x in enumerate(items) if st.checkbox(x, value=True, key=f"ins_ret_{cle}_{k}")]
        if sel:
            choix[cle] = sel
    if not choix:
        return
    if not cfg:
        st.caption("La bibliothèque n'est pas configurée : l'enregistrement durable est indisponible.")
        return
    dest = st.radio("Où ranger ce que " + nom + " retient ?", ["Ajouter à une fiche existante", "Créer une nouvelle fiche"], key="ins_ret_dest")
    if dest.startswith("Ajouter"):
        if st.session_state.get("bib") is None:
            try:
                st.session_state["bib"] = ap.bib_charger(*cfg)[0]
            except ap.BibliothequeErreur as e:
                st.error(str(e))
        cand = [x for x in (st.session_state.get("bib") or []) if x.get("type") not in ("guide", "preferences") and x.get("id")]
        if not cand:
            st.info("Aucune fiche existante : choisissez « Créer une nouvelle fiche ».")
            return
        cle_t = (ins.get("titre") or "").lower()
        cand.sort(key=lambda x: (0 if cle_t and cle_t in str(x.get("titre", "")).lower() else 1, str(x.get("titre", "")).lower()))
        etiq = [f"{x.get('titre', '?')} — {x.get('style_genre', '')}"[:90] for x in cand]
        k_ = st.selectbox("Fiche à enrichir", range(len(cand)), format_func=lambda i: etiq[i], key="ins_ret_cible")
        if st.button("✅ Enregistrer dans la fiche", key="ins_ret_save"):
            try:
                st.session_state["bib"] = ap.bib_enrichir(*cfg, cand[k_]["id"], choix)
                ins.pop("ret_prop", None)
                st.success("La fiche a été enrichie : " + nom + " s'en servira dans ses compositions.")
            except ap.BibliothequeErreur as e:
                st.error(str(e))
    else:
        genre_r = ap.demander_genre(st, "ins_ret_genre")
        if st.button("💾 Créer la fiche avec ces éléments", key="ins_ret_new", disabled=not genre_r):
            try:
                st.session_state["bib"], n, msg_ok = _creer_fiche_ins(cfg, ins, choix, genre_r)
                if n:
                    st.session_state["parts_dispo"] = None
                    ins.pop("ret_prop", None)
                st.success(msg_ok + (" Ce que " + nom + " retient y est ajouté." if n else " Pour y ajouter ces éléments, choisissez « Ajouter à une fiche existante »."))
            except ap.BibliothequeErreur as e:
                st.error(str(e))


# ------------------------------------------------------------------ interface

def interface(st, client, modele, nom="Miley"):
    cfg = ap.config_bibliotheque(st)
    st.caption(f"Importez le fichier MIDI d'une chanson ou d'un instrumental. {nom} est ici en phase d'APPRENTISSAGE : elle (1) transcrit toutes les pistes en ABC, sur toutes les mesures "
               "(la batterie est analysée mais pas transcrite), puis (2) analyse l'arrangement, l'orchestration, les accords, la basse et la batterie, ainsi que les riffs, motifs et thèmes "
               "(décrits sans notes : nombre de notes, répétitions, rythme, contour). Usage personnel et éducatif : la fiche reste abstraite (aucune mélodie dedans). "
               "La transcription, si vous rangez la fiche, est gardée à part dans votre dépôt privé ; le fichier MIDI lui-même n'est pas conservé.")
    f = st.file_uploader("Fichier MIDI", type=["mid", "midi"], key="ins_mid")
    droits = st.checkbox("Je confirme un usage personnel et éducatif de ce fichier.", key="ins_droits")
    titre = st.text_input("Titre ou nom du morceau (facultatif : par défaut, le nom du fichier)", key="ins_titre", max_chars=80)
    if st.button("🎧 Transcription et analyse du MIDI", key="ins_go", disabled=not (f and droits)):
        try:
            octets = f.getvalue()
            titre_eff = titre.strip() or titre_depuis_fichier(getattr(f, "name", ""))
            dm_ = lire_midi_multi(octets)
            a = analyser(dm_)
            ins_new = {"a": a, "titre": titre_eff, "hash": ap.hash_source(hashlib.sha1(octets).hexdigest()), "principes": [], "dial": [], "presence": "", "tr": None, "tr_err": "", "dm": dm_}
            try:
                ins_new["presence"] = carte_presence(dm_)
            except Exception:
                pass
            try:
                abc_t, info_t = transcrire_tout(dm_, titre_eff or "Transcription MIDI")
                ins_new["tr"] = {"abc": abc_t, "voix": list(info_t["voix"]), "mesures": info_t["mesures"], "omises": info_t.get("omises") or [], "hash": ins_new["hash"],
                                 "titre": titre_eff or "Transcription MIDI", "deb": 0}
            except Exception as e_t:
                if type(e_t).__name__ in ("RerunException", "StopException"):
                    raise
                ins_new["tr_err"] = str(e_t)
            st.session_state["ins_a"] = ins_new
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"Analyse impossible : {e}")
    ins = st.session_state.get("ins_a")
    if not ins:
        return
    tr_ = ins.get("tr")
    if tr_:
        st.success(f"Transcription faite : {len(tr_['voix'])} voix ({', '.join(tr_['voix'])}), {tr_['mesures']} mesures (tout le morceau)."
                   + (f" Non transcrites (au-delà de 15 pistes) : {', '.join(tr_['omises'])}." if tr_["omises"] else "")
                   + " Transcription automatique approximative : vérifiez à l'oreille.")
        with st.expander("🎼 Voir la transcription ABC"):
            st.code(tr_["abc"], language=None)
    elif ins.get("tr_err"):
        st.warning(f"Transcription impossible : {ins['tr_err']}")
    bloc_ecoute(st, ins)
    if tr_:
        bloc_apprentissage(st, client, modele, ins, nom)
    txt = rapport(ins["a"], ins["titre"])
    st.markdown(txt.replace("\n", "  \n") if "|" not in txt else txt)
    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button(f"🧠 {nom} dégage les principes à retenir", key="ins_princ"):
            try:
                with st.spinner(f"{nom} réfléchit…"):
                    ins["principes"] = principes(client, modele, txt, nom)
            except Exception as e:
                if type(e).__name__ in ("RerunException", "StopException"):
                    raise
                st.error(f"Impossible : {e}")
    with c2:
        st.caption("Où ranger cette analyse ?")
    mode = st.radio("Destination", ["Créer une nouvelle fiche", "Enrichir une fiche existante"], key="ins_mode", horizontal=True, label_visibility="collapsed", disabled=not cfg)
    if cfg and mode == "Enrichir une fiche existante":
        if st.session_state.get("bib") is None:
            try:
                st.session_state["bib"] = ap.bib_charger(*cfg)[0]
            except ap.BibliothequeErreur as e:
                st.error(str(e))
        cand = [x for x in (st.session_state.get("bib") or []) if x.get("type") not in ("guide", "preferences") and x.get("id")]
        if not cand:
            st.info("Aucune fiche existante à enrichir : créez d'abord une nouvelle fiche.")
        else:
            titre_cle = (ins["titre"] or "").lower()
            cand.sort(key=lambda x: (0 if titre_cle and titre_cle in str(x.get("titre", "")).lower() else 1, str(x.get("titre", "")).lower()))
            etiq = [f"{x.get('titre', '?')} — {x.get('style_genre', '')}"[:90] for x in cand]
            ch_ = st.selectbox("Fiche à enrichir", range(len(cand)), format_func=lambda k: etiq[k], key="ins_cible")
            st.caption(f"Ajoute l'orchestration de ce MIDI à la fiche choisie : ses autres champs, ses votes et vos avis ne bougent pas. {nom} s'en servira pour orchestrer ses chansons.")
            ajout_note = True
            if ins.get("note") and isinstance(cand[ch_].get("note_apprentissage"), dict) and cand[ch_]["note_apprentissage"].get("texte"):
                ajout_note = st.checkbox("Ajouter la nouvelle note à la note d'apprentissage existante de cette fiche (au lieu de la remplacer)", value=True, key="ins_note_ajout")
            if st.button("➕ Enrichir cette fiche avec l'orchestration", key="ins_enrich"):
                try:
                    st.session_state["bib"], ok = enrichir_fiche(*cfg, cand[ch_]["id"], ins["a"], ins["principes"], presence=ins.get("presence") or None)
                    if not ok:
                        st.warning("Fiche introuvable (elle a peut-être été retirée).")
                    else:
                        msg_ok = "Fiche enrichie."
                        if ins.get("note"):
                            note_f, coupe_f = ins["note"], False
                            ancienne_n = cand[ch_].get("note_apprentissage")
                            if ajout_note and isinstance(ancienne_n, dict) and ancienne_n.get("texte"):
                                note_f, coupe_f = fusionner_notes(ancienne_n, ins["note"])
                            st.session_state["bib"] = ap.bib_note_apprentissage(*cfg, cand[ch_]["id"], note_f)
                            if note_f is ins["note"]:
                                msg_ok += " La note d'apprentissage est enregistrée" + (" (elle remplace l'ancienne)." if isinstance(ancienne_n, dict) and ancienne_n.get("texte") else ".")
                            else:
                                msg_ok += " La nouvelle lecture est ajoutée à la note existante." + (" ⚠️ La note a atteint sa taille maximale : la fin a été raccourcie." if coupe_f else "")
                        tr_e = ins.get("tr")
                        if tr_e:
                            cible_ = cand[ch_]
                            h_c = cible_.get("source_hash") or ins["hash"]
                            if not cible_.get("source_hash"):
                                def _poser(liste):
                                    for x in liste:
                                        if x.get("id") == cible_["id"] and not x.get("source_hash"):
                                            x["source_hash"] = h_c
                                    return liste
                                st.session_state["bib"] = ap.bib_modifier(*cfg, _poser, "Rattache la partition transcrite à la fiche")
                            if h_c in ap.part_lister(*cfg):
                                msg_ok += " Cette fiche avait déjà une partition transcrite : elle est conservée."
                            else:
                                ap.part_enregistrer(*cfg, ap.part_midi_entree(tr_e, cible_.get("titre") or ins["titre"] or "Transcription MIDI", h_c))
                                st.session_state["parts_dispo"] = None
                                msg_ok += " La transcription est gardée à part dans votre dépôt privé."
                        st.success(msg_ok)
                except ap.BibliothequeErreur as e:
                    st.error(str(e))
    else:
        genre_s = ap.demander_genre(st, "ins_save_genre")
        if st.button("💾 Créer une fiche dans la bibliothèque de " + nom, key="ins_save", disabled=not cfg or not genre_s,
                     help="Fiche abstraite (structure, orchestration, accords, rythmes), sans mélodie : " + nom + " s'en inspirera pour ses chansons."):
            try:
                st.session_state["bib"], n, msg_ok = _creer_fiche_ins(cfg, ins, None, genre_s)
                if n:
                    st.session_state["parts_dispo"] = None
                st.success(msg_ok)
            except ap.BibliothequeErreur as e:
                st.error(str(e))
    if not cfg:
        st.caption("La bibliothèque n'est pas configurée : l'enregistrement durable est indisponible.")
    if ins["principes"]:
        st.markdown(f"**Ce que {nom} retient**")
        for x in ins["principes"]:
            st.markdown("- " + x)
    st.markdown(f"**💬 Discuter de cet instrumental avec {nom}**")
    dial = ins["dial"]
    for m in dial:
        with st.chat_message("user" if m["role"] == "user" else "assistant"):
            st.markdown(m["content"])
    with st.form("ins_form", clear_on_submit=True):
        msg = st.text_area("Votre message", key="ins_msg", height=80, placeholder="ex : pourquoi l'arrangement paraît-il plus plein au refrain ? que ferais-tu de différent ?")
        ok = st.form_submit_button("Envoyer")
    if ok and msg.strip():
        try:
            with st.spinner(f"{nom} réfléchit…"):
                rep = discuter(client, modele, dial, txt, msg.strip(), nom)
            dial += [{"role": "user", "content": msg.strip()}, {"role": "assistant", "content": rep}]
            ins.pop("ret_prop", None)
            st.rerun()
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"{nom} n'a pas pu répondre : {e}")
    bloc_retiens(st, client, modele, cfg, ins, dial, nom)
