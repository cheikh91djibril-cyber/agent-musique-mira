"""Production (chanson complète) de Miley : plan (sections), une voix par instrument, assemblage, écoute, apprentissage.

Ce module s'appuie sur atelier_partition.py (lecture ABC, synthèse, bibliothèque). Il est chargé seulement quand on ouvre
l'onglet « Production » de Miley.

Principe : on compose UNE FOIS la matière de chaque section (intro, couplet, refrain, pont…) pour chaque instrument, puis on assemble
la chanson dans l'ordre voulu (couplet, refrain, couplet, refrain, pont, refrain…). Ça limite le nombre d'appels à Claude et garantit que
le refrain revient à l'identique.
"""
import copy
import hashlib
from collections import Counter
import json
import os
import re
import time

import numpy as np

import atelier_partition as ap

MAX_MESURES = 150           # longueur maximale de la chanson assemblée (en mesures : environ 4 minutes à 140 BPM en 4/4)
MAX_UNIQUES = 48            # matière musicale distincte maximale (en mesures)
MAX_VOIX = 15
ROLES = ("mélodie", "contre-chant", "harmonie", "ostinato", "nappe", "basse", "accords")
# Instruments supplémentaires : joués avec leur vrai son par la SoundFont (programme General MIDI) ; sans SoundFont, la synthèse interne
# utilise l'instrument le plus proche (repli) : le rendu est alors approximatif.
GM_PLUS = {
    "Voix (chant)": ({"Voix aah": 52, "Voix ooh": 53, "Voix synthé": 54}, "Chœur", "Ooh"),
    "Orgue": ({"Hammond": 16, "Église": 19}, "Piano", "Orgue"),
    "Accordéon": ({"Accordéon": 21}, "Cordes (nappe)", "Chaudes"),
    "Clarinette": ({"Clarinette": 71}, "Flûte", "Classique"),
    "Hautbois": ({"Hautbois": 68}, "Saxophone", "Alto"),
    "Trombone": ({"Trombone": 57}, "Trompette", "Sourdine"),
    "Cor": ({"Cor": 60}, "Trompette", "Sourdine"),
    "Cuivres (ensemble)": ({"Cuivres": 61}, "Trompette", "Brillante"),
    "Violoncelle": ({"Archet": 42, "Pizzicato": 45}, "Violon", "Cordes douces"),
    "Contrebasse": ({"Archet": 43, "Pizzicato": 32}, "Basse", "Doigts"),
    "Vibraphone": ({"Vibraphone": 11}, "Marimba", "Vibraphone"),
    "Synthé (nappe)": ({"Pad chaud": 89, "Pad aérien": 94}, "Cordes (nappe)", "Ensemble"),
    "Synthé (lead)": ({"Carré": 80, "Scie": 81}, "Trompette", "Brillante"),
    "Banjo": ({"Banjo": 105}, "Guitare", "Acier"),
    "Ukulélé": ({"Nylon": 24}, "Guitare", "Nylon"),
    "Steel drum": ({"Steel drum": 114}, "Marimba", "Marimba"),
    "Cloches": ({"Cloches tubulaires": 14}, "Harpe", "Cristalline"),
    "Boîte à musique": ({"Boîte à musique": 10, "Célesta": 8, "Glockenspiel": 9}, "Harpe", "Cristalline"),
    "Guitare électrique": ({"Claire": 27, "Jazz": 26, "Saturée": 29, "Distorsion": 30}, "Guitare", "Acier"),
    "Basse synthé": ({"Synthé 1": 38, "Synthé 2": 39, "Carrée": 87, "808": 38, "808 électrique": 38, "808 douce": 38, "808 sub": 38, "808 grime": 38, "808 courte": 38, "808 glissante": 38, "808 mélodique": 38, "808 mélodique glissée": 38}, "Basse", "Doigts"),
    "Cordes synthé": ({"Cordes synthé": 50, "Cordes synthé 2": 51}, "Cordes (nappe)", "Ensemble"),
}
INSTR_VOIX = [x for x in ap.INSTRUMENTS if x != "Batterie"] + list(GM_PLUS)


def timbres_de(instr):
    return list(GM_PLUS[instr][0]) if instr in GM_PLUS else (ap.TIMBRES.get(instr) or [None])


def timbre_ok(instr, timbre):
    if instr in GM_PLUS:
        return timbre if timbre in GM_PLUS[instr][0] else next(iter(GM_PLUS[instr][0]))
    return ap.timbre_valide(instr, timbre)


def programme_de(instr, timbre):
    if instr in GM_PLUS:
        return GM_PLUS[instr][0][timbre_ok(instr, timbre)]
    return ap._programme(instr, timbre)


def interne(instr, timbre):
    """(instrument, timbre) de la synthèse interne qui représente cet instrument."""
    if instr in GM_PLUS:
        return GM_PLUS[instr][1], GM_PLUS[instr][2]
    return instr, ap.timbre_valide(instr, timbre)
_FAMILLES_GM = {0: "Piano", 1: "Boîte à musique", 2: "Orgue", 3: "Guitare électrique", 4: "Basse", 5: "Violon", 6: "Cordes synthé", 7: "Trompette",
                8: "Saxophone", 9: "Flûte", 10: "Synthé (lead)", 11: "Synthé (nappe)", 12: "Synthé (nappe)", 13: "Guitare", 14: "Steel drum", 15: "Synthé (nappe)"}


_MOTS_VOIX = ("vocal", "vox", "voice", "voix", "chant", "singer", "sing", "lead vo", "lyric", "karaok", "chanteu", "chanteur")
_MOTS_CHOEUR = ("choir", "chorus", "choeur", "chœur", "backing", "bvox", "harmon")


def instrument_gm(prog, nom="", role=None):
    """(instrument, timbre) de l'atelier qui correspond le mieux à un numéro de programme General MIDI (exact si possible, sinon par famille).
    nom : nom de la piste MIDI. Une piste dont le nom parle de chant (« Vocals », « Lead Vox », « Voix »…) est reconnue comme la VOIX DU CHANTEUR
    (« Voix (chant) ») ; un nom de chœur / choristes reste « Chœur ». Sans nom parlant, la voix ne peut pas être devinée de façon fiable."""
    n = str(nom or "").lower()
    if any(m in n for m in _MOTS_CHOEUR):
        return "Chœur", timbre_ok("Chœur", None)
    if any(m in n for m in _MOTS_VOIX) and role not in ("basse", "nappe"):
        return "Voix (chant)", timbre_ok("Voix (chant)", None)
    prog = int(prog) % 128
    for instr in INSTR_VOIX:
        for t in timbres_de(instr):
            try:
                if programme_de(instr, t) == prog:
                    return instr, timbre_ok(instr, t)
            except Exception:
                pass
    if 52 <= prog <= 54:
        instr = "Chœur"
    else:
        instr = _FAMILLES_GM.get(prog // 8, "Piano")
    if instr not in INSTR_VOIX:
        instr = "Piano"
    return instr, timbre_ok(instr, None)


BASES = ("Piano", "Guitare")   # instruments de base par défaut (arrangement automatique de l'atelier)
# instruments qui peuvent porter la mélodie centrale (la « base ») d'une chanson : Miley choisit selon le style
LEADS = ("Piano", "Guitare", "Voix (chant)", "Flûte", "Violon", "Saxophone", "Trompette", "Synthé (lead)", "Guitare électrique", "Marimba",
         "Vibraphone", "Kora", "Xalam", "Accordéon", "Clarinette", "Hautbois", "Harpe", "Boîte à musique", "Banjo", "Ukulélé")
COULEUR = {"Violon", "Flûte", "Saxophone", "Trompette", "Chœur", "Cordes (nappe)", "Harpe", "Clarinette", "Hautbois", "Trombone", "Cor",
           "Cuivres (ensemble)", "Violoncelle", "Accordéon", "Synthé (lead)", "Cloches", "Boîte à musique", "Cordes synthé"}   # instruments rarement présents du début à la fin
# Mixage par instrument (SoundFont) : réverbération (CC91), chorus (CC93), brillance (CC74, 50 = neutre), de 0 à 100.
MIX_ROLE = {"mélodie": (30, 0, 55), "contre-chant": (35, 5, 55), "harmonie": (30, 5, 50), "ostinato": (25, 0, 55), "nappe": (55, 20, 40), "basse": (8, 0, 38), "accords": (30, 5, 50)}
OCTAVES_DOUBLURE = (-12, 0, 12)


# Réglages de départ propres à un instrument (et timbre) : adoucissent les sons bruts de la SoundFont.
# (réverbération, chorus, brillance, attaque) 0 à 100 ; attaque 50 = neutre, plus haut = début de note plus doux. Volume : facteur appliqué au volume du rôle.
MIX_INSTR = {
    ("Synthé (lead)", "Scie"): (30, 25, 28, 62), ("Synthé (lead)", "Carré"): (30, 15, 32, 58),
    ("Synthé (nappe)", None): (55, 25, 40, 70), ("Cordes synthé", None): (45, 20, 40, 68),
    ("Guitare électrique", "Saturée"): (25, 0, 42, 50), ("Guitare électrique", "Distorsion"): (25, 0, 38, 50),
    ("Guitare électrique", "Claire"): (30, 25, 50, 50),
    ("Boîte à musique", None): (45, 10, 42, 50), ("Cloches", None): (50, 5, 40, 50), ("Vibraphone", None): (40, 10, 45, 50),
    ("Violon", None): (40, 0, 48, 60), ("Violoncelle", None): (40, 0, 45, 60), ("Orgue", None): (35, 10, 42, 55),
    ("Trompette", None): (30, 0, 45, 55), ("Cuivres (ensemble)", None): (30, 0, 45, 55), ("Basse synthé", None): (8, 0, 40, 50),
}
VOLUME_INSTR = {("Synthé (lead)", "Scie"): 0.7, ("Synthé (lead)", "Carré"): 0.75, ("Guitare électrique", "Saturée"): 0.75, ("Guitare électrique", "Distorsion"): 0.7,
                ("Boîte à musique", None): 0.7, ("Cloches", None): 0.7, ("Cordes synthé", None): 0.75, ("Orgue", None): 0.75, ("Cuivres (ensemble)", None): 0.8}



# ------------------------------------------------------------------ KITS DE SON : un son de base (programme General MIDI) + un traitement (réverbération, chorus, brillance, égaliseur, compression)
# Un kit ne coûte aucun appel à Claude : ce sont des réglages locaux. Il remplace le programme MIDI de l'instrument (la synthèse interne de secours garde le timbre normal).

def _t(rev=None, cho=None, bri=None, att=None, comp=0, eq=None):
    return {"mix": None if rev is None else (rev, cho, bri, att), "compression": comp, "eq": eq}


_TRAIT_PIANO = {"Nu": _t(10, 0, 45, 50), "Salle chaude": _t(45, 5, 40, 50), "Feutré": _t(30, 0, 22, 45, 0, {"coupe_aigus": 6000}),
                "Studio brillant": _t(25, 0, 70, 55, 25), "Lo-fi": _t(35, 25, 30, 45, 35, {"coupe_graves": 180, "coupe_aigus": 5500})}
_TRAIT_GUITARE = {"Nu": _t(10, 0, 45, 50), "Salle": _t(40, 5, 45, 50), "Chorus large": _t(30, 45, 50, 50), "Radio": _t(20, 0, 55, 55, 35, {"coupe_graves": 120}),
                  "Intime": _t(8, 0, 35, 45), "Ambiance": _t(65, 15, 45, 50)}
_TRAIT_ELEC = {"Studio": _t(25, 10, 50, 50), "Ampli de salle": _t(45, 15, 45, 50)}
_TRAIT_LEAD = {"Sec": _t(10, 0, 50, 60), "Large": _t(40, 35, 50, 55)}
_TRAIT_VOIX = {"Intime": _t(15, 0, 40, 45), "Salle": _t(50, 10, 45, 45)}

KITS_DEF = {
    "Piano": [(f"{son} · {tr}", prog, T) for son, prog in (("Queue classique", 0), ("Queue brillant", 1), ("Honky-tonk", 3), ("Rhodes", 4), ("Électrique chorus", 5), ("Clavinet", 7))
              for tr, T in _TRAIT_PIANO.items()],
    "Guitare": [(f"{son} · {tr}", prog, T) for son, prog in (("Nylon", 24), ("Acier", 25), ("Jazz", 26), ("Claire", 27), ("Étouffée", 28))
                for tr, T in _TRAIT_GUITARE.items()],
    "Guitare électrique": [(f"{son} · {tr}", prog, T) for son, prog in (("Jazz", 26), ("Claire", 27), ("Étouffée", 28), ("Saturée", 29), ("Distorsion", 30))
                           for tr, T in _TRAIT_ELEC.items()],
    "Synthé (lead)": [(f"{son} · {tr}", prog, T) for son, prog in (("Carré", 80), ("Scie", 81), ("Calliope", 82), ("Chiff", 83), ("Charang", 84))
                      for tr, T in _TRAIT_LEAD.items()],
    "Voix (chant)": [(f"{son} · {tr}", prog, T) for son, prog in (("Aah", 52), ("Ooh", 53), ("Voix synthé", 54), ("Voix 2", 85))
                     for tr, T in _TRAIT_VOIX.items()],
    "Basse": [("Doigts · Rond", 33, _t(comp=0, eq={"coupe_aigus": 3500})), ("Doigts · Compressé", 33, _t(comp=35)), ("Médiator · Clair", 34, _t()),
              ("Médiator · Compressé", 34, _t(comp=35)), ("Fretless · Doux", 35, _t(comp=20)), ("Slap · Funk", 36, _t()), ("Slap · Compressé", 37, _t(comp=30)),
              ("Acoustique · Chaud", 32, _t(eq={"coupe_aigus": 5000})), ("Synthé · Profond", 38, _t(comp=30)), ("Synthé · Pincé", 39, _t())],
    "Orgue": [("Hammond · Nu", 16, _t()), ("Hammond · Rotary", 16, _t(30, 50, 45, 55)), ("Percussif · Nu", 17, _t()), ("Rock · Large", 18, _t(40, 30, 50, 55)),
              ("Rock · Sec", 18, _t(10, 0, 50, 55)), ("Église · Cathédrale", 19, _t(80, 10, 40, 40)), ("Église · Chambre", 19, _t(35, 5, 40, 45)), ("Jeu d'anches · Nu", 20, _t())],
}
KITS = {i: [{"nom": n, "prog": pr, "t": T} for n, pr, T in L] for i, L in KITS_DEF.items()}


def kits_de(instr):
    return KITS.get(instr, [])


def kit_de(instr, nom):
    return next((k for k in KITS.get(instr, []) if k["nom"] == nom), None)


def appliquer_kit(v, nom):
    """Applique un kit à une voix du plan / de la chanson (dict). Retourne True si le kit existe pour cet instrument ; nom vide ou inconnu : le kit est retiré."""
    k = kit_de(v.get("instrument"), nom)
    if not k:
        for c in ("kit",):
            v.pop(c, None)
        return False
    v["kit"] = k["nom"]
    t = k["t"]
    if t["mix"] is not None:
        r_, c_, b_, a_ = t["mix"]
        v["mix"] = {"reverb": r_, "chorus": c_, "brillance": b_, "attaque": a_}
    if t["compression"]:
        v["compression"] = int(t["compression"])
    else:
        v.pop("compression", None)
    e_ = eq_propre(t["eq"]) if t["eq"] else None
    if e_:
        v["eq"] = e_
    else:
        v.pop("eq", None)
    return True


def programme_regl(r):
    """Numéro de programme MIDI d'un instrument réglé : celui de son kit s'il en a un, sinon celui de son timbre."""
    k = kit_de(r.get("instrument"), r.get("kit")) if r.get("kit") else None
    return k["prog"] if k else programme_de(r["instrument"], r.get("timbre"))


def texte_kits():
    """Liste compacte des kits, donnée à Miley."""
    out = []
    for i, L in KITS.items():
        sons = list(dict.fromkeys(k["nom"].split(" · ")[0] for k in L))
        trs = list(dict.fromkeys(k["nom"].split(" · ")[1] for k in L))
        out.append(f"{i} ({len(L)} kits « Son · Traitement ») : sons {', '.join(sons)} ; traitements {', '.join(trs)}")
    return " | ".join(out)


def _cle_instr(table, instrument, timbre):
    return table.get((instrument, timbre), table.get((instrument, None)))


def volume_instr(instrument, timbre):
    return _cle_instr(VOLUME_INSTR, instrument, timbre) or 1.0


def mix_defaut(role, instrument=None, timbre=None):
    r, c, b = MIX_ROLE.get(role, (30, 0, 50))
    out = {"reverb": r, "chorus": c, "brillance": b, "attaque": 50}
    p = _cle_instr(MIX_INSTR, instrument, timbre) if instrument and role != "basse" else None
    if p:
        out = {"reverb": p[0], "chorus": p[1], "brillance": p[2], "attaque": p[3]}
    return out


def _entier(x, lo, hi, defaut):
    try:
        return int(max(lo, min(hi, round(float(x)))))
    except Exception:
        return defaut


def mix_propre(m, role="mélodie", instrument=None, timbre=None):
    """Mixage valide (réverbération, chorus, brillance, attaque entre 0 et 100) ; valeurs de départ du rôle et de l'instrument pour ce qui manque."""
    base = mix_defaut(role, instrument, timbre)
    if isinstance(m, dict):
        for k in base:
            if k in m:
                base[k] = _entier(m[k], 0, 100, base[k])
    return base


def doublure_propre(d):
    """Doublure valide {instrument, timbre, volume, octave} ou None. La doublure rejoue EXACTEMENT les notes de l'instrument avec un autre son."""
    if not isinstance(d, dict) or d.get("instrument") not in INSTR_VOIX:
        return None
    oc = _entier(d.get("octave", 0), -12, 12, 0)
    oc = min(OCTAVES_DOUBLURE, key=lambda x: abs(x - oc))
    out = {"instrument": d["instrument"], "timbre": timbre_ok(d["instrument"], d.get("timbre")), "volume": _entier(d.get("volume", 60), 0, 150, 60), "octave": oc}
    if isinstance(d.get("passages"), (list, tuple)) and d["passages"]:
        out["passages"] = [str(x) for x in d["passages"]]      # ex. ["C#2"] : l'instrument ajouté ne joue qu'à ces passages
    return out


VOLUME_VOIX_CHANT = 45     # volume de départ (%) de la voix chantée, quel que soit son rôle (se règle ensuite instrument par instrument)
VOLUME_ROLE = {"mélodie": 1.0, "contre-chant": 0.8, "harmonie": 0.7, "ostinato": 0.7, "nappe": 0.55, "basse": 0.9, "accords": 0.65}
CONSIGNE_ROLE = {
    "contre-chant": "un CONTRE-CHANT : il COMPLÈTE la mélodie sans la doubler. Il joue surtout dans les SILENCES et les notes longues de la mélodie (appel et réponse), "
                    "avec peu de notes (au plus la moitié de celles de la mélodie), sur les notes des accords, et se tait quand la mélodie est dense ; "
                    "une petite phrase de 2 à 4 notes qui revient, plutôt qu'un flot de notes. JUSTESSE : sur chaque temps fort, une note de l'accord en cours (fondamentale, tierce, quinte ou septième) ; "
                    "les notes de passage seulement sur les temps faibles, suivies d'une note de l'accord ; vérifie chaque note contre l'accord de sa mesure.",
    "harmonie": "une voix d'HARMONIE : tierces ou sixtes sous ou sur la mélodie, ou notes des accords en valeurs régulières ; jamais à l'unisson. "
                "Donne-lui un VRAI RYTHME (arpège ou accords syncopés), pas des notes plaquées identiques à chaque mesure : varie la dernière mesure de chaque phrase "
                "et un peu plus de mouvement au refrain. JUSTESSE : sur les temps forts, uniquement des notes de l'accord en cours.",
    "ostinato": "un OSTINATO : une petite cellule rythmique et mélodique répétée (2 à 4 notes), qui suit les accords de chaque section ; la cellule reste reconnaissable "
                "mais change de notes avec l'accord, et s'étoffe légèrement au refrain. Les notes sur les temps forts appartiennent à l'accord en cours ; "
                "il joue en contretemps de la basse pour que les deux se complètent.",
    "nappe": "une NAPPE : notes longues (une ou deux par mesure) qui tiennent les notes des accords, très peu de mouvement.",
    "accords": "un instrument d'ACCORDS : il joue les ACCORDS du plan de chaque section, en plusieurs notes SIMULTANÉES notées entre crochets (voir la règle de cette voix). "
               "Suis fidèlement la progression indiquée pour chaque section (répartis ses accords régulièrement sur ses mesures : 4 accords sur 8 mesures = un accord toutes les 2 mesures ; "
               "1 accord par mesure s'il y en a autant que de mesures). Chaque accord a 3 ou 4 notes (fondamentale, tierce, quinte, éventuellement septième), jamais plus de 4, dans le médium. "
               "Donne-lui un VRAI RYTHME d'accompagnement (accords plaqués sur les temps, syncopés en contretemps, ou arpèges), plus léger et plus simple au couplet, plus plein et plus rythmé au refrain, "
               "et varie la dernière mesure de chaque phrase. Ne double pas la mélodie principale et reste sous elle.",
    "basse": "une LIGNE DE BASSE : fondamentales et quintes des accords avec un rythme porteur, TOUJOURS dans le grave : de C,, à C, (notes MIDI 36 à 48), "
             "la note médiane autour de E,, ou G,, ; jamais au-dessus de C, ni dans le médium, même si l'instrument est un synthé lead, une guitare ou un cuivre. "
             "ANCRAGE : sur le temps 1 de chaque mesure, joue la FONDAMENTALE de l'accord en cours ; au moins 60 % des notes sont la fondamentale ou la quinte, placées sur les temps forts ; "
             "les autres notes (octave, quinte, note de passage vers l'accord suivant) relient les accords en contretemps. Un seul motif rythmique de base, verrouillé sur la grosse caisse (temps 1 et 3), "
             "à peine varié en fin de phrase, plus actif au refrain.",
    "mélodie": "une seconde MÉLODIE qui dialogue avec la première (appel et réponse).",
}
# Consignes propres à un instrument, ajoutées à celle du rôle.
CONSIGNE_INSTR = {
    "Boîte à musique": "Pour la boîte à musique : peu de notes (1 à 3 par mesure), aiguës, longues, qui chantent une petite phrase simple et mémorisable répondant à la mélodie dans ses silences ; "
                       "pas de gammes ni de notes rapides sans logique.",
    "Cloches": "Pour les cloches : notes isolées et longues sur les temps forts, comme des repères.",
    "Guitare": "Pour la guitare : un vrai rythme de jeu (arpège régulier ou accords rythmés), des petites phrases de liaison en fin de phrase, plus présente et plus rythmée au refrain.",
    "Guitare électrique": "Pour la guitare électrique : riffs courts et rythmés, ou accords marqués ; plus de présence au refrain, silence ou notes tenues ailleurs.",
    "Synthé (lead)": "Pour le synthé lead : phrases courtes avec des respirations, pas de longues notes tenues dans le médium aigu (le son est dur) ; préfère des notes courtes ou moyennes.",
    "Cordes synthé": "Pour les cordes : notes longues et liées qui soutiennent, mouvement lent, jamais au même registre que la mélodie.",
}


# ------------------------------------------------------------------ plan

def _mesure_en_croches(mesure):
    n, d = (int(x) for x in str(mesure).split("/"))
    return max(1, round(8 * n / d))


def structure_defaut(cible):
    """(sections [(id, nom, mesures)], ordre) qui atteint à peu près `cible` mesures."""
    if cible >= 50:
        u = min(16, max(8, round((cible - 16) / 5 / 2) * 2))
        return ([("A", "Intro", 4), ("B", "Couplet", u), ("C", "Refrain", u), ("D", "Pont", 8), ("E", "Outro", 4)],
                ["A", "B", "C", "B", "C", "D", "C", "E"])
    u = max(4, round((cible - 8) / 4 / 2) * 2)
    return ([("A", "Intro", 4), ("B", "Couplet", u), ("C", "Refrain", u), ("E", "Outro", 4)], ["A", "B", "C", "B", "C", "E"])


def plan_par_defaut(style, nb_voix, cible):
    """Structure et instruments de départ, toujours utilisables."""
    arr = ap.arrangement_par_defaut(style)
    sections, ordre = structure_defaut(cible)
    base = arr["instrument_melodie"] if arr["instrument_melodie"] in BASES else "Piano"
    voix = [(base, arr["timbre_melodie"], "mélodie"),
            ("Guitare" if base == "Piano" else "Piano", None, "accords"),
            ("Basse", "Doigts", "basse"),
            (arr["contre_chant"], None, "contre-chant")]
    energies = {"Intro": "douce", "Couplet": "moyenne", "Refrain": "forte", "Pont": "moyenne", "Outro": "douce"}
    plan = {
        "titre": "Chanson de Miley", "tonalite": "Automatique",
        "sections": [{"id": i, "nom": n, "mesures": m, "energie": energies.get(n, ""), "accords": [], "actives": []} for i, n, m in sections],
        "ordre": ordre,
        "voix": [{"instrument": i, "timbre": t, "role": r, "description": ""} for i, t, r in voix[:nb_voix]],
        "explication": "Structure habituelle d'une chanson.",
    }
    return normaliser_presence(ajuster_duree(plan, cible))


LIBERTES_REF = ["Fidèle (copie la forme de la fiche)", "Inspirée (même esprit, forme nouvelle)", "Libre (seulement la palette d'instruments)"]


def texte_orchestration_ref(bp, niveau):
    """Description en français d'une orchestration de référence pour guider le plan de Miley sans le recopier.
    niveau 1 = inspirée (énergies, rôles, entrées/sorties) ; niveau 2 = libre (palette d'instruments seulement)."""
    vbp, sbp = list(bp.get("voix") or []), list(bp.get("sections") or [])
    if not vbp:
        return ""
    inst = ", ".join(f"{v['instrument']} ({v.get('role', '?')})" for v in vbp)
    if niveau >= 2 or not sbp:
        return ("PALETTE D'INSTRUMENTS DE RÉFÉRENCE (tu peux les reprendre, en remplacer ou en ajouter ; la FORME de la chanson est entièrement à inventer) : " + inst + ".")
    niv = {0: "douce", 1: "moyenne", 2: "forte"}
    ordre = " → ".join(f"{s['lettre']}({niv.get(s.get('niveau', 1), 'moyenne')})" for s in sbp[:40])
    det = "; ".join(f"{s['lettre']} : {s['mesures']} mesures, joué par " + (", ".join(vbp[k]["instrument"] for k in s.get("actifs", []) if k < len(vbp)) or "?")
                    for s in {s["lettre"]: s for s in sbp}.values())
    return ("ORCHESTRATION DE RÉFÉRENCE, À PRENDRE COMME POINT DE DÉPART ET NON COMME MODÈLE À RECOPIER. Instruments : " + inst + ". "
            f"Enchaînement des sections et énergies de la référence : {ordre}. Détail : {det}. "
            "Garde l'ESPRIT (qui porte la base harmonique et rythmique, qui monte au refrain, comment les instruments entrent et sortent) mais invente une forme DIFFÉRENTE : "
            "autre nombre de sections, autres durées, un vrai refrain identifiable, ordre et ponts à ton idée, quelques instruments remplacés par des cousins, "
            "accords et ambiance propres à cette chanson. Le plan ne doit PAS être le même enchaînement que la référence.")



def plan_depuis_orchestration(bp, style, nb_voix, cible, titre_ref=""):
    """Plan de chanson CALQUÉ sur un plan d'orchestration analysé (fiche) : mêmes sections dans le même ordre, mêmes entrées et sorties d'instruments,
    mêmes doublures. Aucun appel à Claude : le résultat est déterministe. Les durées sont bornées (2 à 16 mesures par section)."""
    defaut = plan_par_defaut(style, nb_voix, cible)
    vbp, sbp = list(bp.get("voix") or []), list(bp.get("sections") or [])
    if not vbp or not sbp:
        return defaut
    pres = [sum(1 for s_ in sbp if k in s_.get("actifs", [])) for k in range(len(vbp))]
    base = next((k for k, v in enumerate(vbp) if v["role"] == "mélodie" and v["instrument"] in LEADS), None)
    if base is None:
        base = next((k for k, v in enumerate(vbp) if v["instrument"] in LEADS), None)
    ordre_k = sorted((k for k in range(len(vbp)) if k != base), key=lambda k: (0 if vbp[k]["role"] == "basse" else 1, -pres[k]))
    choix, entrees = [], []          # voix retenues (dict du plan) et indice d'origine (None = ajoutée)
    if base is None:
        choix.append({"instrument": "Piano", "timbre": timbre_ok("Piano", None), "role": "mélodie", "description": "mélodie centrale"})
        entrees.append(None)
    else:
        choix.append(dict(vbp[base], role="mélodie"))
        entrees.append(base)
    for k in ordre_k:
        if len(choix) >= nb_voix:
            break
        v = dict(vbp[k])
        if v["role"] == "mélodie":
            v["role"] = "contre-chant"
        if v["instrument"] in [c["instrument"] for c in choix]:
            continue
        choix.append(v)
        entrees.append(k)
    for v in choix:
        v.setdefault("description", "d'après l'orchestration de référence")
        if "doublure" in v:
            v["doublure"] = doublure_propre(v["doublure"]) or None
            if v["doublure"] is None:
                v.pop("doublure")
    # sections : une entrée par lettre (première occurrence) et l'ordre des occurrences
    niveaux = {0: "douce", 1: "moyenne", 2: "forte"}
    uniques, ordre = {}, []
    for s_ in sbp:
        ordre.append(s_["lettre"])
        uniques.setdefault(s_["lettre"], s_)
    lettres = list(uniques)
    for sid, u in uniques.items():
        u["_m"] = max(2, min(16, int(u["mesures"])))
    while sum(u["_m"] for u in uniques.values()) > MAX_UNIQUES:
        sid = max(uniques, key=lambda i: uniques[i]["_m"])
        if uniques[sid]["_m"] <= 2:
            break
        uniques[sid]["_m"] -= 2 if uniques[sid]["_m"] > 3 else 1
    while sum(uniques[i]["_m"] for i in ordre) > MAX_MESURES and len(ordre) > 2:
        vus = {}
        for pos_, i in enumerate(ordre):
            vus.setdefault(i, []).append(pos_)
        rep_ = [ps[-1] for ps in vus.values() if len(ps) > 1]
        if not rep_:
            break
        ordre.pop(max(rep_))
    max_niv = max(u.get("niveau", 1) for u in uniques.values())
    refrain = max((i for i in lettres if uniques[i].get("niveau", 1) == max_niv and max_niv >= 1), key=lambda i: ordre.count(i), default=None)
    noms = {}
    for i in lettres:
        pos_ = [k for k, x in enumerate(ordre) if x == i]
        if uniques[i].get("nom"):
            noms[i] = str(uniques[i]["nom"])[:30]        # nom déduit de la mélodie par l'analyse (intro, couplet, refrain, pont, fin)
        elif i == refrain:
            noms[i] = "Refrain"
        elif pos_[0] == 0 and uniques[i].get("niveau", 1) <= 1 and len(pos_) == 1:
            noms[i] = "Intro"
        elif pos_ == [len(ordre) - 1] and uniques[i].get("niveau", 1) == 0:
            noms[i] = "Outro"
        elif len(pos_) == 1 and 0 < pos_[0] < len(ordre) - 1:
            noms[i] = "Pont"
        else:
            noms[i] = "Couplet"
    deja = Counter()
    for i in lettres:
        deja[noms[i]] += 1
        if deja[noms[i]] > 1:
            noms[i] = f"{noms[i]} {deja[noms[i]]}"
    secs = []
    for i in lettres:
        u = uniques[i]
        act = [choix[c]["instrument"] for c, k in enumerate(entrees) if k is not None and k in u.get("actifs", [])]
        secs.append({"id": str(i), "nom": noms[i], "mesures": u["_m"], "energie": niveaux.get(u.get("niveau", 1), "moyenne"), "accords": [], "actives": act})
    brut = {"titre": defaut["titre"], "tonalite": "Automatique", "sections": secs, "ordre": [str(i) for i in ordre],
            "voix": [dict(v, reduit_dans=[]) for v in choix],
            "explication": f"Orchestration calquée sur la fiche « {titre_ref or 'de référence'} » : mêmes sections, mêmes entrées et sorties d'instruments, mêmes doublures."}
    plan = plan_valide(brut, defaut, nb_voix, cible)
    # fidélité à la référence : on rétablit les présences exactes (la base joue partout) et on retire les volumes réduits automatiques
    noms_v = [v["instrument"] for v in plan["voix"]]
    for s_ in plan["sections"]:
        src = next((x for x in secs if x["id"] == s_["id"]), None)
        if src is not None:
            act = [i for i in src["actives"] if i in noms_v]
            if plan["voix"][0]["instrument"] not in act:
                act.insert(0, plan["voix"][0]["instrument"])
            s_["actives"] = act
    for v in plan["voix"]:
        v["reduit"] = []
    return plan


def ajuster_duree(plan, cible):
    """Si le plan est nettement plus court que la durée visée, répète (couplet, refrain) avant l'outro jusqu'à s'en approcher."""
    par = {s["id"]: s for s in plan["sections"]}
    types = {i: type_section(par[i]) for i in par}
    total = lambda: sum(par[i]["mesures"] for i in plan["ordre"])
    cou = next((i for i in plan["ordre"] if types[i] == "couplet"), None)
    ref = next((i for i in plan["ordre"] if types[i] == "refrain"), None)
    paire = [x for x in (cou, ref) if x]
    for _ in range(6):
        if not paire or total() >= 0.85 * cible or total() + sum(par[i]["mesures"] for i in paire) > MAX_MESURES:
            break
        pos = len(plan["ordre"]) - 1 if types[plan["ordre"][-1]] == "outro" else len(plan["ordre"])
        plan["ordre"][pos:pos] = paire
    return plan


def normaliser_presence(plan):
    """Règles d'orchestration : la base est toujours là ; les instruments « couleur » (violon, flûte, cordes…) ne jouent pas toute la
    chanson : absents de l'intro, volume réduit dans les couplets, pleins dans les refrains."""
    voix, secs = plan["voix"], plan["sections"]
    tous = [v["instrument"] for v in voix]
    for v in voix:
        v.setdefault("reduit", [])
    for s in secs:
        act = [i for i in s.get("actives", []) if i in tous]
        if not act:
            s["a_decider"] = True      # aucun instrument indiqué : Miley le décidera (voir completer_presences) ; en attendant, tous jouent
            act = list(tous)
        nm = s["nom"].lower()
        # la mélodie principale est imposée seulement dans les couplets et refrains ; ailleurs (intro, pont, break, fin) Miley peut la laisser se taire
        if voix[0]["instrument"] not in act and any(k in nm for k in ("couplet", "verse", "refrain", "chorus")):
            act.insert(0, voix[0]["instrument"])
        s["actives"] = act
    total = sum(s["mesures"] for s in secs) or 1
    for v in voix[1:]:
        # un instrument « couleur » qui tient le tapis harmonique (harmonie, nappe) peut jouer dès l'intro et dans les couplets : on ne le retire pas
        if v["instrument"] not in COULEUR or v.get("role") in ("harmonie", "nappe"):
            continue
        nom = lambda s: s["nom"].lower()
        if len(secs) > 1 and v["instrument"] in secs[0]["actives"]:
            secs[0]["actives"] = [i for i in secs[0]["actives"] if i != v["instrument"]]
        presents = [s for s in secs if v["instrument"] in s["actives"]]
        if sum(s["mesures"] for s in presents) / total > 0.6:
            for s in presents:
                if ("couplet" in nom(s) or "verse" in nom(s)):
                    s["actives"] = [i for i in s["actives"] if i != v["instrument"]]
                    break
        if not any(v["instrument"] in s["actives"] for s in secs):
            cible = [s for s in secs if "refrain" in nom(s) or "chorus" in nom(s)] or [secs[-1]]
            for s in cible:
                s["actives"].append(v["instrument"])
        for s in secs:
            if v["instrument"] in s["actives"] and ("couplet" in nom(s) or "verse" in nom(s)) and s["id"] not in v["reduit"]:
                v["reduit"].append(s["id"])
    # toute voix doit jouer quelque part : sinon elle se tairait dans TOUTE la chanson et Claude n'écrirait que des silences (« aucune note »)
    for v in voix[1:]:
        if not any(v["instrument"] in s["actives"] for s in secs):
            cible = [s for s in secs if "refrain" in s["nom"].lower() or "chorus" in s["nom"].lower()] or [secs[-1]]
            for s in cible:
                s["actives"].append(v["instrument"])
    return plan


def completer_presences(client, modele, plan):
    """Pour les sections où aucun instrument n'a été indiqué, Miley (Claude) décide lesquels jouent ; en cas d'échec, tous jouent comme avant."""
    a_faire = [s for s in plan["sections"] if s.get("a_decider")]
    if not a_faire or client is None:
        return plan
    noms = [v["instrument"] for v in plan["voix"]]
    desc = "\n".join(f"- {v['instrument']} ({v.get('role', '?')})" for v in plan["voix"])
    secs = "\n".join(f"- {s['id']} : {s['nom']}, {s['mesures']} mesures, énergie : {s.get('energie') or 'non précisée'}"
                     + (f", instruments déjà indiqués : {', '.join(s['actives'])}" if not s.get("a_decider") else ", AUCUN instrument indiqué") for s in plan["sections"])
    consigne = ("Voici le plan d'une chanson instrumentale. Pour chaque section marquée « AUCUN instrument indiqué », décide quels instruments y jouent "
                "(ceux qui servent l'énergie de la section : peu d'instruments pour une section douce, davantage pour une section pleine ; la base harmonique et rythmique "
                "— accords, basse — reste en général présente ; la mélodie principale peut se taire dans un pont, un break ou l'intro).\n"
                f"Instruments :\n{desc}\n\nSections :\n{secs}\n\n"
                "Réponds UNIQUEMENT par un objet JSON {\"id_de_section\": [\"instrument\", ...]} pour les sections sans instrument, avec les noms EXACTS des instruments ci-dessus.")
    try:
        rep = ap.creer_message(client, model=modele, max_tokens=1200, messages=[{"role": "user", "content": consigne}])
        dec = ap._extraire_json(ap._texte(rep))
        if isinstance(dec, dict):
            for s in a_faire:
                liste = [i for i in (dec.get(s["id"]) or []) if i in noms]
                if liste:
                    s["actives"] = liste
                    s["decidee_par_miley"] = True
    except Exception as e_c:
        if type(e_c).__name__ in ("RerunException", "StopException"):
            raise
    for s in a_faire:
        s.pop("a_decider", None)
    return normaliser_presence(plan)


def plan_valide(p, defaut, nb_voix, cible=None):
    """Remplace par les valeurs de départ tout ce qui est inutilisable : le plan retourné est toujours exploitable."""
    if not isinstance(p, dict):
        return defaut
    out = dict(defaut)
    secs = []
    for s in p.get("sections") or []:
        try:
            sid, nom, m = str(s["id"]).strip(), str(s.get("nom") or s["id"]).strip()[:30], int(s["mesures"])
        except Exception:
            continue
        if sid and 2 <= m <= 16 and all(x["id"] != sid for x in secs):
            acc = [str(a)[:12] for a in (s.get("accords") or []) if isinstance(a, (str, int))][:8]
            secs.append({"id": sid, "nom": nom, "mesures": m, "energie": str(s.get("energie") or "")[:60], "accords": acc,
                         "actives": [str(x) for x in (s.get("actives") or [])][:12]})
    ordre = [str(x).strip() for x in (p.get("ordre") or []) if str(x).strip() in {s["id"] for s in secs}]
    if secs and ordre:
        secs = [s for s in secs if s["id"] in ordre]
        par_id = {s["id"]: s["mesures"] for s in secs}
        if sum(s["mesures"] for s in secs) <= MAX_UNIQUES and sum(par_id[i] for i in ordre) <= MAX_MESURES:
            out["sections"], out["ordre"] = secs, ordre
            if cible:
                ajuster_duree(out, cible)
    voix = []
    for v in p.get("voix") or []:
        if not isinstance(v, dict):
            continue
        instr, role = v.get("instrument"), v.get("role")
        if instr in INSTR_VOIX and role in ROLES and len(voix) < nb_voix:
            ent = {"instrument": instr, "timbre": timbre_ok(instr, v.get("timbre")), "role": role,
                   "description": str(v.get("description") or "")[:200]}
            if v.get("kit") and kit_de(instr, str(v["kit"]).strip()):
                appliquer_kit(ent, str(v["kit"]).strip())
            if isinstance(v.get("mix"), dict):
                ent["mix"] = mix_propre(v["mix"], role, instr, ent["timbre"])
            if eq_propre(v.get("egaliseur")):
                ent["eq"] = eq_propre(v["egaliseur"])
            if doublure_propre(v.get("doublure")):
                ent["doublure"] = doublure_propre(v["doublure"])
            voix.append(ent)
    if voix:
        if voix[0]["role"] != "mélodie":
            voix[0]["role"] = "mélodie"
        if voix[0]["instrument"] not in LEADS:      # la base de la chanson : un instrument capable de porter la mélodie
            voix[0]["instrument"], voix[0]["timbre"] = "Piano", timbre_ok("Piano", None)
        for v, brut in zip(voix, [x for x in p.get("voix") if isinstance(x, dict) and x.get("instrument") in INSTR_VOIX and x.get("role") in ROLES]):
            v["reduit"] = [str(i) for i in (brut.get("reduit_dans") or []) if isinstance(i, (str, int))]
        if not any(v["role"] == "accords" for v in voix):
            # au moins un vrai instrument d'accords dans le socle : on convertit la première voix polyphonique d'harmonie / d'ostinato
            for v in voix[1:]:
                if peut_jouer_accords(v["instrument"]) and v["role"] in ("harmonie", "ostinato"):
                    v["role"] = "accords"
                    break
            else:
                # sinon (ex. orchestration copiée d'une fiche sans voix d'harmonie) : un instrument d'accords parmi les nappes et contre-chants, les plus « accords » d'abord
                pref = ["Piano", "Guitare", "Guitare électrique", "Orgue", "Accordéon", "Harpe", "Synthé (nappe)", "Cordes synthé", "Cordes (nappe)", "Marimba", "Vibraphone", "Banjo", "Ukulélé"]
                cand = [v for v in voix[1:] if v["role"] in ("nappe", "contre-chant") and peut_jouer_accords(v["instrument"])]
                if cand:
                    cand.sort(key=lambda v: (0 if v["role"] == "nappe" else 1, pref.index(v["instrument"]) if v["instrument"] in pref else 99))
                    cand[0]["role"] = "accords"
        out["voix"] = voix
    if isinstance(p.get("titre"), str) and p["titre"].strip():
        out["titre"] = re.sub(r"[\r\n]+", " ", p["titre"].strip())[:60]
    if isinstance(p.get("tonalite"), str) and p["tonalite"].strip() in ap.TONALITES:
        out["tonalite"] = p["tonalite"].strip()
    if isinstance(p.get("explication"), str) and p["explication"].strip():
        out["explication"] = p["explication"].strip()[:900]
    for v in out["voix"]:
        v["timbre"] = timbre_ok(v["instrument"], v.get("timbre"))
    ids = {s["id"] for s in out["sections"]}
    for v in out["voix"]:
        v["reduit"] = [i for i in v.get("reduit", []) if i in ids]
    tot_m = mesures_totales(out)
    for brut in [x for x in (p.get("voix") or []) if isinstance(x, dict)]:
        v = next((x for x in out["voix"] if x["instrument"] == brut.get("instrument") and "silences" not in x and "fondus" not in x), None)
        if v is not None:
            if silences_propres(brut.get("silences"), tot_m):
                v["silences"] = silences_propres(brut.get("silences"), tot_m)
            if fondus_propres(brut.get("fondus"), tot_m):
                v["fondus"] = fondus_propres(brut.get("fondus"), tot_m)
    out = retirer_voix_chant(out)
    out["voix"] = out["voix"][:max(1, nb_voix)]
    if montees_propres(p.get("montees"), tot_m):
        out["montees"] = montees_propres(p.get("montees"), tot_m)
    if silences_propres(p.get("silences_batterie"), tot_m):
        out["silences_batterie"] = silences_propres(p.get("silences_batterie"), tot_m)
    if fondus_propres(p.get("fondus_batterie"), tot_m):
        out["fondus_batterie"] = fondus_propres(p.get("fondus_batterie"), tot_m)
    return normaliser_presence(out)


TEMPOS_STYLE = [("drill", 145), ("pop-blues", 92), ("afro trap", 138), ("mbalax", 126), ("gospel", 95), ("amapiano", 112), ("afro-pop", 105), ("afropop", 105), ("trap", 140), ("coupé", 125), ("amapiano", 112), ("funk", 105), ("dancehall", 100), ("reggaeton", 95), ("rap", 92), ("hip", 92),
                ("r&b", 88), ("ballade", 70), ("pop", 110), ("rock", 120), ("jazz", 110), ("afro", 105), ("mbalax", 110), ("reggae", 80)]


def tempo_par_defaut(style):
    h = ap.styles_hybride(style)
    if h:
        return int(round(sum(tempo_par_defaut(s) for s in h) / len(h)))
    st_ = str(style).lower()
    return next((t for k, t in TEMPOS_STYLE if k in st_), 100)


# ------------------------------------------------------------------ règles écrites par genre
# Règles de production tirées de sources publiques de production musicale (tempos, rythme, rôles, structure). Ce sont des TENDANCES :
# les consignes de l'utilisateur et l'ambiance passent toujours avant. Aucune mélodie ni chanson réelle n'est reprise ici.
REGLES_GENRE = [
    (("afro-pop", "afropop", "afrobeats", "afrobeat"),
     "RÈGLES DU GENRE AFRO-POP / AFROBEATS (tendances à adapter) : tempo 95 à 115 (souvent 100 à 108), mesure 4/4. "
     "Rythme porté par la CLAVE 3+3+2 sur 16 doubles-croches (coups aux pas 1, 4, 7 | 9, 12, 15) : la grosse caisse, le rim et les percussions se calent dessus ; "
     "caisse claire discrète ou rim sur les temps 2 et 4 ; charleston en croches douces, shaker en doubles-croches très léger, congas ou tom qui répondent au motif principal "
     "(donne à chaque percussion sa place rythmique, ne double pas). "
     "Basse simple, chaude, calée sur la grosse caisse et sur les fondamentales des accords, jamais au premier plan. "
     "Harmonie : boucle courte de 2 à 4 accords qui tourne (souvent mineure, parfois majeure), accords de 7e ou 9e bienvenus. "
     "Guitare claire, piquée ou en arpèges (esprit highlife), nappe douce (piano, synthé, cordes). Mélodie chantante, répétée, en appel/réponse, refrain accrocheur. "
     "Structure : intro de 4 à 8 mesures (shaker et guitare seuls), couplet modéré, refrain plus plein, pont qui retire des éléments, fin apaisée. Énergie dansante mais détendue. "
     "INSTRUMENTS CONSEILLÉS : Guitare électrique (Claire) en notes piquées ou arpèges, Basse, Piano ou Synthé (nappe) pour les accords, Marimba ou Balafon en contre-chant, Flûte pour une couleur."),
    (("amapiano",),
     "RÈGLES DU GENRE AMAPIANO (tendances à adapter) : tempo 108 à 115 (112 est le point de départ), mesure 4/4. Trois sons le définissent : le LOG DRUM (basse percussive qui joue une mélodie courte syncopée "
     "autour des temps, sur la fondamentale de l'accord avec des notes de passage), un SHAKER continu en doubles-croches (légèrement varié en intensité) et des accords de piano ou de Rhodes jazzy (7e, 9e). "
     "Pour le log drum, utilise « Marimba » joué dans le grave, ou « Basse synthé », avec le rôle « basse » : notes courtes, boisées, syncopées, qui répondent à la grosse caisse. "
     "Grosse caisse douce sur chaque temps, rim ou clap sur les contretemps, congas en clave, peu de caisse claire. Piano en petits motifs répétés (jamais trop chargé), "
     "progression lente et hypnotique de 2 à 4 accords, flûte ou voix en phrases courtes qui arrivent tard. Structure qui se construit progressivement : intro douce (piano + shaker), "
     "montée où les éléments s'ajoutent, puis section où le log drum arrive à pleine force ; les sections sont longues (8 à 16 mesures) et varient peu, c'est l'accumulation qui crée l'énergie. "
     "INSTRUMENTS CONSEILLÉS : Marimba grave ou Basse synthé (log drum), Piano (timbre « Piano électrique » possible) pour les accords jazzy, Flûte, Vibraphone ou Synthé (nappe) en couleur, Voix (chant) en phrases courtes."),
    (("mbalax",),
     "RÈGLES DU GENRE MBALAX, VERSION MODERNE (tendances à adapter) : musique de danse du Sénégal bâtie sur le SABAR. Tempo 110 à 150 (les mbalax rapides vont plus haut), mesure 4/4 ressentie avec des TRIOLETS ROULANTS. "
     "Dans un orchestre mbalax, les instruments reprennent les rôles des tambours : la voix mène comme le nder, la guitare rythmique joue des riffs très syncopés comme le mbëng-mbëng, "
     "le clavier joue en style « marimba » (motifs répétés et boisés), la basse joue comme le tulli (bas et rythmé), les percussions (sabar, tama = tambour parlant) se répondent et interrompent. "
     "Chaque instrument a un rôle rythmique précis et ne comble pas tous les trous : le dialogue des percussions et les « breaks » sabar qui annoncent les changements de section font partie de la musique. "
     "MODERNITÉ : mélange le sabar avec une basse 808 ou synthé, des charlestons roulants façon trap sur la fin de phrase, des accords de clavier ou de pad plus doux et un refrain accrocheur et répété (esprit afro-pop), "
     "sans perdre la syncope de la guitare ni les triolets. Mélodie modale, phrases en appel/réponse avec le chœur, énergie soutenue qui monte vers un break de percussions avant le refrain. "
     "Structure : intro percussive courte, couplet avec guitare + basse, refrain plein avec chœur, break sabar, pont, reprise du refrain, fin sur un break. "
     "INSTRUMENTS CONSEILLÉS : Guitare électrique (Claire) en riff syncopé, Marimba ou Balafon pour le clavier « marimba », Basse synthé ou Basse, Xalam ou Kora en couleur, Chœur et Voix (chant), Synthé (nappe) pour la modernité."),
    (("gospel",),
     "RÈGLES DU GENRE GOSPEL CONTEMPORAIN (tendances à adapter) : tempo 70 à 100 pour le gospel soul et l'adoration, 120 à 160 pour le gospel « shout » très rythmé. Harmonie riche (7e, 9e, 11e) au piano ou à l'orgue (Hammond), "
     "avec des cadences plagales (IV vers I), des montées d'intensité et parfois un changement de tonalité d'un ton vers la fin. Un VAMP (boucle de 2 à 4 mesures) qui tourne sous la voix principale et sous l'appel/réponse avec le chœur. "
     "Caisse claire ou claps sur les temps 2 et 4, tambourin, basse mélodique et chaude qui soutient sans écraser, orgue qui remplit entre les phrases. "
     "Utilise « Chœur » ou « Voix (chant) » pour les réponses, « Orgue » pour le soutien, « Piano » pour les accords. Dynamique : couplet intime (piano + voix, peu de batterie), refrain plein avec chœur, "
     "pont qui retire presque tout avant la montée finale, fin soit apaisée soit en explosion. Évite d'empiler chœur, orgue et batterie à tous les moments : laisse de l'espace entre l'appel et la réponse. "
     "INSTRUMENTS CONSEILLÉS : Orgue (Hammond), Piano, Basse, Chœur, Voix (chant), Guitare électrique claire discrète, Cordes synthé pour les montées."),
    (("drill",),
     "RÈGLES DU GENRE DRILL / RAP (tendances à adapter) : DEUX VOIES selon le tempo ou l'ambiance demandés. "
     "1) DRILL (tempo 138 à 150, 4/4 ressenti en demi-temps, sombre et minimaliste) : charleston en TRESILLO 3+3+2 (coups aux pas 1, 4, 7, 9, 12, 15 de la mesure), "
     "caisse claire sur le temps 3 d'une mesure puis sur le temps 4 de la suivante (ce décalage sur deux mesures est la signature du drill UK), grosse caisse syncopée et nerveuse, "
     "quelques roulements de charleston, basse 808 longue sur la fondamentale (notes graves tenues ; un glissé vers une note voisine de temps en temps), "
     "mélodie froide en mineur par petits motifs de piano, cloche ou cordes, beaucoup d'espace pour la voix. Chicago drill : plus proche du trap (caisse claire sur le temps 3, piano sombre et cloches). "
     "2) RAP BOOM BAP (tempo 80 à 100) : grosse caisse sur 1, la 4e et la 6e croche, caisse claire sur 2 et 4, charleston en croches légèrement swingué, basse ronde, accords mineurs de 7e (Rhodes, piano), "
     "boucle de 2 ou 4 mesures, mélodie courte qui laisse la place au rappeur. "
     "STRUCTURE : intro de 4 mesures, couplets de 8 ou 16 mesures sur la même boucle, refrain de 8 mesures un peu plus plein, pause ou rupture de batterie avant le refrain, fin qui s'allège. "
     "INSTRUMENTS CONSEILLÉS : Basse synthé avec le timbre « 808 » (vraie basse 808 glissante), Piano, Cloches, Boîte à musique ou Cordes synthé en couleur sombre, Synthé (nappe), Vibraphone pour la voie boom bap."),
    (("trap",),
     "RÈGLES DU GENRE TRAP / AFRO TRAP (tendances à adapter) : tempo 130 à 150 (le pouls ressenti est la moitié, 65 à 75), mesure 4/4 joué en DEMI-TEMPS : "
     "caisse claire (ou clap épais) sur le temps 3 seulement, un clap léger sur 2 et 4 peut doubler le vrai tempo. Grosse caisse sur le temps 1 puis syncopée et espacée (« 808 » courte ou longue qui fait aussi la basse, "
     "peu de notes, longues, sur la fondamentale). Charleston = signature du genre : croches ou doubles-croches régulières, puis TRIOLETS et ROULEMENTS rapides (doubles-croches, triples croches) "
     "sur le dernier temps ou une fin de phrase, en variant l'intensité. Beaucoup d'espace et de silences. Mélodie sombre, en mineur, par petits motifs répétés (cloche, piano, nappe) ; "
     "boucle de 4 mesures ; accords mineurs, peu d'accords (2 à 4). Intro courte (4 mesures), couplet allégé (sans caisse claire parfois), refrain avec tout, pause avant le refrain. "
     "INSTRUMENTS CONSEILLÉS : Basse synthé avec le timbre « 808 » (notes longues et graves), Cloches, Boîte à musique ou Piano pour le motif sombre, Synthé (nappe), Voix (chant) en réponses, Harpe ou Cordes synthé en couleur."),
    (("hip-hop", "hip hop", "hiphop", "boom bap", "lo-fi", "lofi", "rap ", "rap(", "rap)"),
     "RÈGLES DU GENRE HIP-HOP / RAP INSTRUMENTAL (tendances à adapter) : tempo 80 à 100 en boom bap (85 à 95 typique), 60 à 85 en lo-fi. Grosse caisse sur 1, la 4e et la 6e croche (soit les positions 0, 1,5 et 2,5 en temps), "
     "caisse claire sur 2 et 4 (« boom » kick, « bap » snare), charleston en croches avec un léger SWING (contretemps un peu en retard) et vélocités variées. Basse ronde et simple qui suit la grosse caisse, "
     "peu de notes. Harmonie : boucle de 2 ou 4 mesures répétée, accords mineurs de 7e ou 9e (couleur jazzy : Rhodes, piano, guitare douce, cordes), mélodie courte et rythmée qui LAISSE LA PLACE à la voix du rappeur "
     "(phrases courtes, silences). Structure : intro de 4 mesures, couplets de 8 ou 16 mesures sur la même boucle, refrain de 8 mesures un peu plus plein, pont court ou rupture de batterie, fin qui s'allège. "
     "INSTRUMENTS CONSEILLÉS : Piano (timbre « Piano électrique » possible) pour les accords jazzy, Basse ou Contrebasse, Vibraphone ou Guitare électrique (Jazz) en couleur, Cordes synthé en nappe, Saxophone ou Trompette en petites phrases."),
]


# Règles écrites pour la famille pop et le R&B : utilisées quand aucune fiche de la bibliothèque n'inspire la chanson (ou en mode public).
# Avec des fiches, la bibliothèque guide déjà Miley : ces règles ne sont alors pas ajoutées pour ne pas changer ce qui marche.
REGLES_SEULES = False     # True : composition sans fiche (règles du genre seulement) ; mis à jour avant chaque composition
MODE_PUBLIC = False       # True : application publique (réglages techniques, bibliothèque et fiches masqués) ; réglé par app.py
REGLES_POP = [
    (("pop-rock",),
     "RÈGLES DU GENRE POP-ROCK (tendances à adapter) : tempo 100 à 140, 4/4, caisse claire bien marquée sur 2 et 4, charleston ouvert dans les refrains, guitares plus présentes (accords plaqués, riff simple), "
     "basse en croches sur les fondamentales. Boucle de 3 ou 4 accords (I-V-vi-IV ou vi-IV-I-V), mélodie simple et chantable, refrain fédérateur. "
     "Structure : intro de 4 mesures, couplet (8) allégé, pré-refrain (8) qui monte, refrain (8) plus plein, deuxième couplet, pont (8) en contraste, refrain final avec tout. "
     "INSTRUMENTS CONSEILLÉS : Guitare électrique (Claire ou Saturée), Basse, Piano ou Orgue en soutien, Cordes synthé pour élargir le refrain."),
    (("pop-blues",),
     "RÈGLES DU GENRE POP-BLUES (tendances à adapter) : tempo 90 à 125, ressenti shuffle/swing léger (triolets si autorisés), mélodie à la gamme blues avec quelques notes « bleues » (tierce et septième abaissées), "
     "phrases en appel et réponse (voix ou guitare). Grille de 12 mesures : I I I I | IV IV I I | V IV I V (en mineur : i i i i | iv iv i i | V iv i V) ; couplets sur cette grille, refrain pop plus ouvert. "
     "Basse en marche ou fondamentale-quinte, batterie en retrait (grosse caisse discrète, claque nette sur 2 et 4), pas de sons trop brillants. "
     "INSTRUMENTS CONSEILLÉS : Guitare électrique (Claire ou Jazz), Piano, Basse, Orgue (Hammond), Saxophone ou Trompette en réponses."),
    (("pop-ballade",),
     "RÈGLES DU GENRE POP-BALLADE (tendances à adapter) : tempo 60 à 85, 4/4 ou 6/8, très peu d'instruments au début (piano ou guitare douce et voix), batterie discrète (rim, grosse caisse rare, pas de charleston chargé), "
     "basse très simple qui entre tard. Mélodie lyrique aux notes longues, progression douce de 4 accords, montée d'intensité vers le dernier refrain (cordes, batterie plus pleine, voix plus haute), fin qui s'apaise. "
     "Structure : intro courte, couplet intime, refrain ample, deuxième couplet un peu plus plein, pont, refrain final le plus large. "
     "INSTRUMENTS CONSEILLÉS : Piano, Guitare (nylon ou arpèges), Cordes synthé ou Violoncelle, Voix (chant), Basse douce."),
    (("r&b", "soul"),
     "RÈGLES DU GENRE R&B / SOUL (tendances à adapter) : tempo 65 à 100 (slow jam en demi-temps) ou 90 à 110 pour le soul dansant. Harmonie riche : accords de 7e, 9e, parfois 11e, enchaînements ii-V-I et I-IV-ii-V, "
     "basse mélodique et chaude, groove laid-back (notes un peu en retard), caisse claire ou claque sur 2 et 4 ou sur le temps 3 en demi-temps. Mélodie expressive, ornée, en appel et réponse avec des chœurs. "
     "Structure : intro, couplet, pré-refrain, refrain, couplet, refrain, pont, refrain avec ad-libs. "
     "INSTRUMENTS CONSEILLÉS : Piano électrique (timbre du Piano), Guitare électrique claire, Basse, Cordes synthé, Saxophone ou Trompette, Chœur et Voix (chant) pour les réponses."),
    (("pop",),
     "RÈGLES DU GENRE POP (tendances à adapter) : tempo 100 à 124 (le « pas de marche »), 4/4, tempo stable. Mélodie simple, chantable, qui s'installe vite ; boucle de 4 accords simples (I-V-vi-IV, vi-IV-I-V, I-vi-IV-V), "
     "durée de chanson 2 min 30 à 3 min 30. Structure classique : intro de 4 mesures, couplet (8), pré-refrain (8) qui resserre le rythme ou monte dans l'aigu, refrain (8) qui est l'arrivée, deuxième couplet, pré-refrain, refrain, pont (8) en contraste, refrain final. "
     "Le couplet reste sobre (voix proche, grosse caisse et caisse claire compactes, une seule couleur d'accords) ; le refrain paraît plus grand sans accélérer : batterie plus active, basse plus ferme, mélodie plus haute, plus d'instruments. Les plus grandes couches sont gardées pour le dernier refrain. "
     "INSTRUMENTS CONSEILLÉS : Piano, Guitare (accords ou arpèges), Basse, Cordes synthé ou Synthé (nappe) pour élargir, Voix (chant)."),
]


# ------------------------------------------------------------------ règles renforcées (version 2, à comparer avec la version de base)
# Compléments ajoutés AUX règles ci-dessus quand REGLES_V2 est vrai : accroche, plan d'énergie section par section, rôles précis, espace pour la voix.
# Ce sont des TENDANCES de production ; aucune mélodie ni chanson réelle n'est reprise.
REGLES_V2 = False
REGLES_V2_TXT = [
    (("afro-pop", "afropop", "afrobeats", "afrobeat"),
     "RENFORT AFRO-POP / AFROBEATS : "
     "1) ACCROCHE : invente UN motif de 2 mesures (3 à 5 notes, dans une gamme pentatonique mineure ou majeure, valeurs rythmiques simples et un peu syncopées) qui sert de « hook » ; il revient au refrain (2 fois par refrain, la 2e avec une variation d'une note ou d'un rythme) "
     "et, plus discret, à l'intro et au pont. La mélodie du refrain tient dans une étendue de 6 notes au plus, avec une note longue en fin de phrase. "
     "2) APPEL / RÉPONSE : une phrase de la mélodie, puis une réponse courte (guitare, marimba ou voix) qui comble le silence. "
     "3) PLAN D'ÉNERGIE : intro = percussions + guitare ; couplet 1 = + basse et nappe discrète, batterie légère ; refrain 1 = + mélodie en avant, percussions pleines ; couplet 2 = comme le 1 avec un contre-chant en plus ; "
     "pont = on retire la batterie et la basse 4 mesures, il reste guitare + percussion ; dernier refrain = tout, avec la réponse doublée. Une mesure de quasi-silence (ou seulement shaker) juste avant le refrain donne l'effet d'arrivée. "
     "4) GROOVE : la basse laisse des trous (jamais de notes sur chaque croche), les percussions ont chacune un motif différent qui tourne sur 1 mesure ; la caisse claire reste discrète ; ajoute 1 ou 2 petites variations de percussion toutes les 4 mesures pour que la boucle respire. "
     "5) HARMONIE : boucle mineure de 4 accords du type i - VI - III - VII ou i - VII - VI - VII ; reste sur la boucle dans le couplet, ouvre sur IV ou VI au refrain."),
    (("mbalax",),
     "RENFORT MBALAX MODERNE : "
     "1) DIALOGUE : la guitare rythmique (riff syncopé, notes courtes) et le clavier « marimba » se répondent, et les percussions (sabar, tama) ponctuent la fin des phrases ; ne les fais pas jouer ensemble tout le temps, chaque instrument parle quand les autres se taisent. "
     "2) TRIOLETS : la pulsation est ternaire (triolets roulants) sur les percussions et le charleston ; la basse reste ronde et syncopée, calée sous le riff de guitare. "
     "3) ACCROCHE : un refrain court (1 à 2 phrases de 2 mesures) très répétitif, facile à chanter en chœur, avec réponse du chœur à chaque phrase ; une phrase mélodique modale (peu de notes, peu de sauts) qui peut se jouer aussi sur le clavier. "
     "4) PLAN D'ÉNERGIE : intro avec percussions et un riff seul (ou une intro plus lente qui accélère ensuite), couplet avec guitare + basse + percussions, refrain avec chœur et tous les instruments, BREAK DE PERCUSSIONS de 1 à 2 mesures avant chaque retour du refrain, "
     "pont plus dépouillé (basse + percussions + nappe), dernier refrain plus dense avec le break final. "
     "5) MODERNITÉ : une basse « Basse synthé » au timbre « 808 » qui double la basse sur les temps forts, un charleston qui roule en fin de phrase, une nappe douce derrière le chœur, sans effacer le riff de guitare ni les triolets. "
     "6) HARMONIE : peu d'accords (2 à 3), modaux, qui tournent ; la couleur vient du rythme et du dialogue plus que des accords."),
    (("drill",),
     "RENFORT DRILL : "
     "1) MOTIF : un seul motif sombre de 2 mesures (3 à 5 notes, piano, cloche ou cordes, en mineur avec la seconde abaissée pour la tension) qui boucle ; il ne change presque pas, la variation vient de la batterie. "
     "2) 808 SIMPLE ET GLISSANTE (signature du drill) : une seule ligne de basse très grave, UNE note longue par mesure sur la fondamentale de l'accord (elle suit juste les accords), entrée tardive à la mesure 2 de chaque phrase, petite montée vers l'octave à la mesure 4 ; des GLISSÉS (slides) vers une note voisine ou un saut d'octave seulement en fin de phrase ; ne superpose pas une autre basse. Pour un drill plus agressif (UK, français), la basse peut être plus mordante et métallique plutôt que ronde. "
     "3) BATTERIE : charleston en tresillo avec des roulements en triolets seulement sur la fin de phrase (toutes les 4 mesures environ) ; la caisse claire reste sur le temps 3 en alternance avec le temps 4 d'une mesure sur deux ; "
     "LE RYTHME VIENT DES CHARLESTONS (15 à 35 notes par mesure, mesures calmes puis chargées, accents sur 1 et 3, notes fantômes, rafale avant la caisse claire) ; la grosse caisse est rare (environ une par mesure), posée sur les attaques de la basse. Varie la batterie toutes les 4 mesures (un roulement, un trou, un changement de grosse caisse) pour que 16 mesures ne sonnent pas pareil. "
     "4) ESPACE : le couplet est dépouillé (motif + 808 + peu de charleston) pour laisser la voix, le refrain ajoute un contre-motif plus aigu ou des cordes ; une coupure nette de la batterie (1 mesure) avant le refrain. "
     "5) STRUCTURE : couplets de 16 mesures, refrain de 8, jamais d'instruments en plus que nécessaire : le genre est minimal, 4 ou 5 instruments suffisent."),
]


def _regles_v2(style):
    """Complément « règles renforcées » pour le style (vide si la version 2 est désactivée ou s'il n'y en a pas)."""
    if not REGLES_V2:
        return ""
    s = str(style or "").lower()
    for mots, txt in REGLES_V2_TXT:
        if any(m in s for m in mots):
            return txt + " "
    return ""


REGLES_DRILL_PUR = (
    "RÈGLES DU GENRE DRILL (style à part ; tendances à adapter ; PAS de boom bap ici) : tempo 138 à 150, mesure 4/4 ressentie en DEMI-TEMPS, ambiance sombre, froide et minimaliste. "
    "RYTHME : charleston en TRESILLO 3+3+2 (coups aux pas 1, 4, 7, 9, 12, 15 de la mesure) avec des roulements en triolets seulement en fin de phrase ; "
    "caisse claire sur le temps 3 d'une mesure puis sur le temps 4 de la suivante (ce décalage sur deux mesures est la signature du drill UK) ; grosse caisse syncopée, nerveuse mais espacée. "
    "Variantes : Brooklyn = plus dur, grosse caisse plus marquée ; Chicago = plus proche du trap (caisse claire sur le temps 3, piano sombre et cloches) ; drill africain/français = même base avec une mélodie plus chantante. "
    "BASSE : « Basse synthé » avec un timbre 808 (une seule ligne, notes longues et graves sur la fondamentale ; la 808 SUIT LES ACCORDS : une note longue sur la fondamentale de chaque accord, tenue presque toute la mesure ; la grosse caisse se pose sur ses attaques, pas l'inverse ; glissés vers une note voisine surtout en fin de phrase). Choix du timbre : « 808 grime » ou « 808 électrique » pour un drill UK dur, « 808 » (ronde) par défaut, « 808 douce » pour un drill mélodique, « 808 courte » pour un afro-drill nerveux, « 808 glissante » si les glissés doivent dominer, « 808 sub » pour un drill très sombre et lourd. Les timbres 808 sobres jouent surtout la FONDAMENTALE de l'accord (une ou deux hauteurs par mesure, longs silences) ; « 808 mélodique » et « 808 mélodique glissée » sont à choisir quand la basse 808 joue une vraie LIGNE mélodique (plusieurs notes, intervalles variés, glissés entre elles). "
    "MÉLODIE : UN motif froid de 2 mesures en mineur (3 à 5 notes, seconde abaissée pour la tension) joué au piano, à la cloche, à la boîte à musique ou aux cordes ; il boucle presque sans changer, la variation vient de la batterie ; beaucoup d'espace pour la voix. "
    "STRUCTURE : intro de 4 mesures (motif seul puis basse), couplets de 16 mesures sur la même boucle, refrain de 8 mesures un peu plus plein (contre-motif plus aigu ou cordes), "
    "une mesure de coupure de batterie avant le refrain, fin qui s'allège. "
    "INSTRUMENTS CONSEILLÉS : Basse synthé (timbre « 808 »), Piano, Cloches, Boîte à musique ou Cordes synthé en couleur sombre, Synthé (nappe) discret ; 4 ou 5 instruments suffisent. "
    "CE QUI FAIT SONNER UN VRAI DRILL (d'après l'écoute et l'analyse de drills de référence ; à respecter) : "
    "a) LE RYTHME EST PORTÉ PAR LES CHARLESTONS, pas par la basse : 15 à 35 notes par mesure, des mesures calmes qui alternent avec des mesures chargées, des accents sur les temps 1 et 3, des notes fantômes plus douces, une petite rafale juste avant la caisse claire. "
    "b) LA BASSE 808 EST SIMPLE : une seule note longue par mesure sur la fondamentale de l'accord (la basse suit juste les accords), jamais de ligne remuante. Sur une phrase de 4 mesures : mesure 1 = racine tenue ; mesure 2 = la basse entre tard (vers le temps 3) ; mesure 3 = racine tenue, parfois coupée avant la fin ; mesure 4 = petite montée serrée de 3 à 4 notes vers l'octave dans la seconde moitié, ou un saut d'octave. "
    "c) LA GROSSE CAISSE EST RARE (environ une par mesure) et tombe sur les attaques de la basse (première note de la mesure, temps 1 et 3) : un claquement sec, puis la 808 s'épanouit. Ne la répète pas sur chaque temps. "
    "d) LA CAISSE CLAIRE est sur le temps 3 d'une mesure puis le temps 4 de la suivante, avec un ou deux petits coups fantômes juste avant. "
    "e) LE MOTIF MÉLODIQUE est clairsemé : 3 à 5 notes avec des silences, pas de notes sur tous les temps ; au couplet il se tait presque (réponse courte en fin de phrase) pour laisser la voix. "
    "f) ACCORDS : deux accords de deux mesures au couplet (par exemple i puis VI, III ou iv), un peu plus de mouvement au refrain ; change de tonalité, d'accords, de place d'entrée de la basse et de densité de charleston d'une chanson à l'autre : deux chansons ne doivent pas se ressembler. "
    "g) TEMPO autour de 145. Le refrain est plus plein (contre-motif, cordes, charleston ouvert) ; une 808 doublée par un pad synthé en scie une octave plus haut, discret au couplet, un peu plus fort au refrain.")


def regles_genre(style):
    """Texte des règles écrites du genre correspondant au style (vide si aucun). Pour un style hybride : les règles de chaque style, avec la consigne de les mêler."""
    h = ap.styles_hybride(style)
    if h:
        blocs = [f"— Style {i + 1} ({s}) : " + regles_genre(s).strip() if regles_genre(s) else f"— Style {i + 1} : {s} (pas de règles écrites : utilise ce que tu sais de ce genre)."
                 for i, s in enumerate(h)]
        return ("STYLE HYBRIDE : mélange de " + " + ".join(h) + ". Garde un tempo et un groove cohérents (celui du premier style sert de base), "
                "emprunte au deuxième (et au troisième) ses instruments, sa couleur d'accords et ses éléments de rythme, sans empiler tous les sons à la fois. "
                "Règles de chaque style (tendances) :\n" + "\n".join(blocs) + "\n")
    s = str(style or "").lower()
    if "hip-hop pop" in s:
        # hip-hop (rythmes et règles du boom bap) joué avec les instruments de la pop : même texte, sans la liste d'instruments propres au hip-hop
        base = next((t for m, t in REGLES_GENRE if "hip-hop" in m and "drill" not in m), "")
        return base.split(" INSTRUMENTS CONSEILLÉS")[0].rstrip() + " INSTRUMENTS : ceux de la pop (piano, guitare, basse, cordes, etc.), sans sons propres au hip-hop.\n"
    if s.strip() == "drill":       # style « Drill » à part : règles du drill seul (le style « Hip-hop / Rap / Drill » garde ses deux voies)
        return REGLES_DRILL_PUR + ("\n" + _regles_v2(s) if _regles_v2(s) else "") + "\n"
    for mots, txt in REGLES_GENRE:
        if any(m in s for m in mots):
            return txt + ("\n" + _regles_v2(s) if _regles_v2(s) else "") + "\n"
    if REGLES_SEULES:
        for mots, txt in REGLES_POP:
            if any(m in s for m in mots):
                return txt + "\n"
    return ""


def choisir_tempo(client, modele, style, ambiance, mesure, consignes=""):
    """Tempo (battements par minute) choisi par Miley selon le style, l'ambiance et les consignes de l'utilisateur ; valeur de repli si la réponse est inutilisable."""
    defaut = tempo_par_defaut(style)
    try:
        rep = client.messages.create(model=modele, max_tokens=300, messages=[{"role": "user", "content":
            f"Choisis le tempo (battements par minute, noire) le plus juste pour une chanson de style « {style} », mesure {mesure}, ambiance : {ambiance or 'libre'}."
            + ("\n" + regles_genre(style) if regles_genre(style) else "")
            + (f"\nConsignes de l'utilisateur à respecter (si elles fixent un tempo, suis-les) :\n{consignes[:1500]}" if consignes else "")
            + "\nRéponds uniquement par un nombre entier entre 50 et 200."}])
        m = re.search(r"\d{2,3}", ap._texte(rep))
        return max(50, min(200, int(m.group(0)))) if m else defaut
    except Exception as e:
        if type(e).__name__ in ("RerunException", "StopException"):
            raise
        return defaut


MODELE_TECHNIQUE = (
    "MÉTHODE DE CONSTRUCTION POUR LA POP ET SES DÉRIVÉS (pop, pop-rock, pop-soul, pop-folk, pop électro…). Ce sont des TENDANCES à adapter : le style précis, l'ambiance et les consignes de "
    "l'utilisateur passent toujours avant. Si le style n'est PAS de la famille pop (hip-hop, jazz, musique traditionnelle…), n'applique que les idées générales (contraste entre sections, "
    "peu de couches à la fois, registres séparés).\n"
    "1. LE SOCLE PORTE LA CHANSON. Le socle harmonique et rythmique = accords et riffs du piano, de la guitare ou de tout autre instrument capable de tenir les accords (orgue, guitare électrique, accordéon, harpe, marimba, vibraphone, kora, xalam, banjo, ukulélé, synthé ou cordes en nappe… seuls ou combinés) (arpèges, rythmes d'accompagnement, power chords, accords syncopés) + basse + batterie, "
    "qui jouent ENSEMBLE (la basse suit les fondamentales des accords, les accords tombent avec la grosse caisse). La mélodie principale (riff / hook instrumental) s'appuie sur lui.\n"
    "2. LA CHANSON MONTE PAR PALIERS : très peu de moyens au début autour d'une idée forte et simple, puis un élément de plus à chaque section ; contraste net entre le moment léger et le moment plein.\n"
    "3. RYTHME : pour une pop dansante, 100 à 120 BPM, 4/4, grosse caisse sur 1 et 3, caisse claire sur 2 et 4 ; la basse rebondit un peu en contretemps sans quitter les fondamentales sur les temps forts. "
    "Un pop-rock peut être plus rapide et plus appuyé, une pop douce plus lente.\n"
    "4. HARMONIE SIMPLE : boucle de 3 à 4 accords dans les couplets et refrains ; au pont, un accord nouveau (souvent un degré mineur) ou un court changement de tonalité.\n"
    "5. CONTRASTE COUPLET / REFRAIN : couplet plus grave, plus simple et resserré ; refrain qui s'ouvre vers l'aigu, plus plein, avec le riff principal le plus affirmé.\n"
    "6. UN ORCHESTRE LISIBLE : à chaque instant 3 ou 4 couches distinctes seulement ; chaque instrument dans sa zone (basse au grave, piano ou guitare au médium, synthés ou cordes à l'aigu) ; "
    "plus il y a d'instruments, moins chacun joue longtemps.\n"
    "7. SE TAIRE POUR MIEUX REVENIR : avant le dernier refrain, couper batterie et basse une mesure (break) pour que le retour paraisse deux fois plus puissant.\n")
MODELE_TECHNIQUE_VOIX = ("- MÉTHODE POP : tu fais partie du socle ou tu le colores ; garde ta place (3 à 4 couches audibles au plus, registre à toi, sans couvrir la mélodie principale) ; "
                         "plus simple et plus léger dans les couplets, plus plein au refrain ; au pont, change de couleur. Si le style n'est pas de la famille pop, n'applique que le contraste entre sections.\n")


VOIX_CHANT_PAR_DEFAUT = False      # Miley ne compose PAS de voix chantée sauf si l'utilisateur l'ajoute lui-même : la mélodie principale est un riff/hook instrumental


VOIX_CHANT_MODE = "instrument"      # "instrument" : pas de voix chantée ; "auto" : Miley choisit entre voix et instrument ; "voix" : la mélodie principale est chantée
TYPE_VOIX = "Miley choisit"
TYPES_VOIX = {"Miley choisit": None,
              "Femme : soprano / mezzo": (60, 81, "de C4 à A5, à l'aise entre E4 et F5"),
              "Femme : alto": (55, 74, "de G3 à D5, à l'aise entre B3 et A4"),
              "Homme : ténor": (48, 69, "de C3 à A4, à l'aise entre E3 et F4"),
              "Homme : baryton": (45, 65, "de A2 à F4, à l'aise entre C3 et D4")}
TESSITURE_LARGE = (48, 81)          # filet de sécurité quand Miley choisit le type de voix elle-même (C3 à A5)


def voix_chant_permise():
    return VOIX_CHANT_MODE != "instrument"


def bornes_voix(type_voix=None):
    t = TYPES_VOIX.get(type_voix or TYPE_VOIX)
    return (t[0], t[1]) if t else TESSITURE_LARGE


def texte_voix(type_voix=None):
    """Ce qu'il faut savoir d'une voix humaine qui chante : tessiture, souffle, syllabes, sauts, registre. Donné à Miley pour toute ligne de chant."""
    t = TYPES_VOIX.get(type_voix or TYPE_VOIX)
    reg = (f"TESSITURE : voix {(type_voix or TYPE_VOIX).split(': ')[-1].lower()}, {t[2]} ; ne sors jamais de cette tessiture. " if t else
           "TESSITURE : choisis un TYPE DE VOIX cohérent avec la chanson (femme soprano/mezzo de C4 à A5, femme alto de G3 à D5, homme ténor de C3 à A4, homme baryton de A2 à F4) et reste dedans ; "
           "dans tous les cas entre C3 et A5. ")
    return ("C'EST UNE VRAIE VOIX HUMAINE QUI CHANTE : " + reg +
            "SOUFFLE : on respire ; phrases de 1 à 2 mesures chantées (6 secondes au plus sans respirer) puis un silence d'au moins un temps (z) ; jamais de chant continu. "
            "SYLLABES : une syllabe par note, donc pas de flot de doubles-croches ni de traits instrumentaux ; pas de notes plus courtes qu'une double-croche, et peu à la suite ; "
            "les notes de fin de phrase sont LONGUES (une voix tient les voyelles). "
            "INTERVALLES : surtout des degrés conjoints (secondes, tierces) ; quartes et quintes pour les départs de phrase ; sixtes et septièmes rares ; JAMAIS plus d'une octave ; "
            "après un grand saut, reviens par degrés conjoints en sens inverse ; pas deux grands sauts de suite ; évite les intervalles augmentés ou diminués difficiles à chanter. "
            "REGISTRE : couplets dans le médium-grave de la voix, refrain plus haut, mais ne reste pas plus de 2 mesures sur les deux notes les plus aiguës ; "
            "une note très aiguë se prépare par degrés et se tient. NOTES RÉPÉTÉES permises (syllabes d'un même mot), départs en anacrouse bienvenus.")


def _bornes_ok(h, lo, hi):
    return lo - 1 <= h <= hi + 1


def controle_voix(mesure, tempo, type_voix=None, principale=False):
    """Contrôle « doux » d'une ligne chantée (tessiture, sauts, vitesse des notes, souffle) : retourne une consigne de correction, ou "" si la ligne est chantable."""
    mb = _mesure_en_croches(mesure) / 2.0
    lo, hi = bornes_voix(type_voix)
    sec_par_temps = 60.0 / max(30.0, float(tempo or 100))

    def f(abc):
        ev = sorted(ap.lire_abc(abc)["events"], key=lambda e: (e[0], -e[2]))
        notes = [e for e in ev if e[1] > 0]
        if len(notes) < 4:
            return ""
        msgs = []
        hors = sum(1 for e in notes if not _bornes_ok(e[2], lo, hi))
        if hors > 0.08 * len(notes):
            msgs.append(f"{hors} notes sur {len(notes)} sortent de la tessiture de la voix (numéros MIDI {lo} à {hi}) : ramène la mélodie dans cette tessiture (réécris en transposant les passages trop hauts ou trop bas).")
        iv = [abs(b[2] - a_[2]) for a_, b in zip(notes, notes[1:]) if b[0] - a_[0] < 2.0 * mb and b[0] > a_[0]]
        if iv:
            gros = sum(1 for x in iv if x > 12)
            larges = sum(1 for x in iv if x >= 8)
            if gros:
                msgs.append(f"{gros} saut(s) de plus d'une octave : une voix ne chante pas ça ; limite les sauts à une octave au plus et reviens par degrés conjoints.")
            elif larges > 0.15 * len(iv):
                msgs.append(f"{larges} sauts de sixte ou plus sur {len(iv)} intervalles : trop pour une voix ; privilégie les degrés conjoints, tierces, quartes et quintes.")
        rapides = sum(1 for e in notes if e[1] * sec_par_temps < 0.11)
        if rapides > 0.12 * len(notes):
            msgs.append(f"{rapides} notes sur {len(notes)} sont trop rapides pour des syllabes chantées : utilise surtout des croches et des noires, une syllabe par note.")
        sonne = {}
        for d, du, h, v in notes:
            for q in range(int(d * 4), int((d + du) * 4 - 0.01) + 1):
                sonne[q] = True
        if sonne:
            run = best = 0
            for q in range(min(sonne), max(sonne) + 1):
                run = run + 1 if q in sonne else 0
                best = max(best, run)
            if best * 0.25 * sec_par_temps > 7.5:
                msgs.append(f"la voix chante {best * 0.25 * sec_par_temps:.0f} secondes sans respirer : place un silence d'au moins un temps toutes les 1 à 2 mesures.")
        if not principale:
            doux = _controle_chant(mesure)(abc)
            if doux:
                msgs.append(doux)
        return " ".join(msgs)
    return f


POUR_VOIX = True     # vrai : la chanson est un SOCLE pour qu'une voix humaine chante dessus (l'instrument d'accroche reste court et laisse la place au chant)


def _txt_pour_voix():
    if not POUR_VOIX:
        return ""
    return ("OBJECTIF DE LA CHANSON : UN SOCLE SUR LEQUEL UNE VRAIE VOIX HUMAINE VA CHANTER (le public s'amuse à chanter ou rapper dessus). "
            "La mélodie principale n'est donc PAS un long chant instrumental : l'instrument d'accroche joue seulement l'intro, un RIFF / HOOK court et mémorable (1 à 2 mesures), "
            "et de brèves réponses entre les phrases ; dans les couplets il se tait presque tout le temps (au plus une petite réponse en fin de phrase) et dans les refrains il joue le début de la phrase puis laisse la place. "
            "Le registre du chant (médium, environ do3 à do5) reste LIBRE : le piano, la guitare et les cordes d'accompagnement jouent des accords tenus, arpèges ou ostinatos réguliers, sans mélodie qui concurrence la voix. "
            "Structure régulière et lisible (phrases de 2 ou 4 mesures, boucle de 4 accords claire, changements d'accord sur le temps fort), tonalité confortable, pas de modulation, "
            "basse et batterie stables qui donnent un tempo facile à suivre. N'utilise jamais « Voix (chant) ». ")


def _txt_instr_lead():
    """Phrase sur l'instrument qui joue la mélodie principale (seulement quand il n'y a pas de voix chantée)."""
    if VOIX_CHANT_MODE != "instrument":
        return ""
    return ("La mélodie principale est jouée le plus souvent au PIANO ou à la GUITARE, mais tu peux la confier à un autre instrument "
            f"si le style et l'ambiance s'y prêtent ({', '.join(x for x in LEADS if x not in BASES and x != 'Voix (chant)')}). ")


def _txt_voix_plan():
    """Passage du plan qui dit à Miley si la mélodie principale est chantée, laissée à son choix, ou instrumentale."""
    if VOIX_CHANT_MODE == "voix":
        return ("LA MÉLODIE PRINCIPALE EST CHANTÉE : la première voix (la BASE, rôle « mélodie ») est OBLIGATOIREMENT « Voix (chant) » (sons « aah / ooh », sans paroles). "
                "Elle chante dans les couplets et les refrains et respire entre les phrases ; les autres instruments l'accompagnent, et un instrument peut la doubler au refrain (flûte, violon, saxophone…). "
                "Écris une mélodie CHANTABLE : " + texte_voix() + " Le socle (accords, basse, batterie) la porte. ")
    if VOIX_CHANT_MODE == "auto":
        return ("CHOIX DE LA MÉLODIE PRINCIPALE : TOI tu décides qui la porte. « Voix (chant) » (mélodie chantée sans paroles, sons « aah / ooh ») est le choix le plus naturel pour une chanson ; "
                "prends plutôt un instrument (piano, guitare, saxophone, flûte, violon, trompette, synthé…) si le style ou l'ambiance l'appelle (instrumental, jazz, électro, ambiance de film…). "
                "Si tu choisis la voix, elle est la première voix (BASE), respire entre les phrases, et un instrument peut la doubler au refrain. Une mélodie chantée doit être CHANTABLE : "
                + texte_voix() + " Le socle (accords, basse, batterie) porte la mélodie. ")
    return ("PAS DE VOIX CHANTÉE : n'utilise pas « Voix (chant) » et n'écris aucune ligne de chant ; la chanson est portée par les instruments : le socle (accords et riffs de piano / guitare, basse, batterie) "
            "est le cœur et la mélodie principale s'appuie dessus. ")


def ajuster_voix_chant(plan):
    """Applique le choix de l'utilisateur sur la voix chantée : retirée (mode instrument), obligatoire en première voix (mode voix), ou laissée au choix de Miley (mode auto)."""
    if VOIX_CHANT_MODE == "instrument":
        return retirer_voix_chant(plan)
    if VOIX_CHANT_MODE != "voix" or not plan.get("voix"):
        return plan
    v = plan["voix"]
    if v[0]["instrument"] == "Voix (chant)":
        v[0]["role"] = "mélodie"
        return plan
    ancien = v[0]["instrument"]
    idx = next((i for i, x in enumerate(v) if x["instrument"] == "Voix (chant)"), None)
    voix = v.pop(idx) if idx is not None else {"instrument": "Voix (chant)", "timbre": timbre_ok("Voix (chant)", None), "description": "mélodie chantée", "reduit": []}
    voix["role"] = "mélodie"
    v[0]["role"] = "contre-chant"
    plan["voix"] = [voix] + v[:MAX_VOIX - 1]
    if all(x["instrument"] != ancien for x in plan["voix"]):
        ancien = None
    for s in plan.get("sections") or []:
        act = [str(x) for x in (s.get("actives") or [])]
        if "Voix (chant)" not in act and (not act or (ancien and ancien in act)):
            s["actives"] = ["Voix (chant)"] + act
    return plan



def retirer_voix_chant(plan):
    """Retire « Voix (chant) » d'un plan quand elle n'est pas voulue (VOIX_CHANT_PAR_DEFAUT faux) ; si c'était la base, le piano la remplace."""
    if VOIX_CHANT_MODE != "instrument" or not plan.get("voix"):
        return plan
    gardes = [v for v in plan["voix"] if v.get("instrument") != "Voix (chant)"]
    if len(gardes) == len(plan["voix"]):
        return plan
    if not gardes or plan["voix"][0].get("instrument") == "Voix (chant)":
        base = {"instrument": "Piano", "timbre": timbre_ok("Piano", None), "role": "mélodie", "description": "mélodie principale (riff)"}
        gardes = [base] + [v for v in gardes if v is not base]
        gardes[1:] = [dict(v, role="harmonie") if v.get("role") == "mélodie" else v for v in gardes[1:]]
    plan["voix"] = gardes
    return plan


LIMITE_VOIX = 13            # nombre maximum d'instruments que Miley peut choisir
DUREE_AUTO_MAX = 3.5        # durée choisie par Miley : toujours moins de 4 minutes
MESURE_AUTO = "Automatique (Miley choisit)"


def choisir_cadre(client, modele, style, ambiance, choisir, consignes=""):
    """Miley choisit ce qui est laissé en automatique : {"mesure", "minutes", "instruments"} (seulement les clés demandées dans `choisir`).
    Valeurs bornées et valeurs de repli si la réponse est inutilisable : mesure parmi METRES, durée de 1,5 à 3,5 min, 3 à 13 instruments."""
    repli = {"mesure": "4/4", "minutes": 3.0, "instruments": 5}
    out = {k: repli[k] for k in choisir}
    if not out:
        return out
    try:
        dem = []
        if "mesure" in out:
            dem.append('"mesure" : une de ' + ", ".join(ap.METRES))
        if "minutes" in out:
            dem.append(f'"minutes" : durée de la chanson en minutes, nombre entre 1.5 et {DUREE_AUTO_MAX} (jamais 4 ou plus)')
        if "instruments" in out:
            dem.append(f'"instruments" : nombre d\'instruments ayant leur propre mélodie, entier entre 3 et {LIMITE_VOIX} (adapté au style : un titre intimiste en demande peu, un titre riche davantage)')
        rep = client.messages.create(model=modele, max_tokens=300, messages=[{"role": "user", "content":
            f"Pour une chanson de style « {style} », ambiance : {ambiance or 'libre'}, choisis le cadre le plus juste.\n"
            + (f"Consignes de l'utilisateur à respecter (si elles fixent une valeur, suis-les) :\n{consignes[:1500]}\n" if consignes else "")
            + "Réponds uniquement par un objet JSON avec les clés : " + " ; ".join(dem) + "."}])
        txt = ap._texte(rep)
        if "mesure" in out:
            m = re.search(r"(\d{1,2}\s*/\s*\d{1,2})", txt)
            if m and m.group(1).replace(" ", "") in ap.METRES:
                out["mesure"] = m.group(1).replace(" ", "")
        if "minutes" in out:
            m = re.search(r'"minutes"\s*:\s*"?(\d+(?:[.,]\d+)?)', txt)
            if m:
                out["minutes"] = max(1.5, min(DUREE_AUTO_MAX, float(m.group(1).replace(",", "."))))
        if "instruments" in out:
            m = re.search(r'"instruments"\s*:\s*"?(\d+)', txt)
            if m:
                out["instruments"] = max(3, min(LIMITE_VOIX, int(m.group(1))))
    except Exception as e:
        if type(e).__name__ in ("RerunException", "StopException"):
            raise
    return out


def minutes_de(cible, tempo, mesure):
    """Durée (en minutes) d'une chanson de `cible` mesures."""
    return cible * (_mesure_en_croches(mesure) / 2.0) * 60.0 / tempo / 60.0


def _palette_tiree(nb_voix, n=4):
    """Quelques instruments tirés au sort (hors base piano/guitare et batterie) pour varier les palettes d'une chanson à l'autre."""
    import random
    pool = [x for x in INSTR_VOIX if x not in BASES and x not in ("Batterie", "Voix (chant)")]
    return random.SystemRandom().sample(pool, min(len(pool), max(2, min(n, int(nb_voix) - 1))))


def _texte_variete(nb_voix):
    mem = MEMOIRE.get("texte") or ""
    mem = ("\nTES DERNIÈRES CHANSONS (palettes et rythmes) — ne les répète pas :\n" + "\n".join(mem.split("\n")[1:-1])[:2200] + "\n") if mem else ""
    return mem + ("2 bis. VARIÉTÉ : l'utilisateur trouve que les chansons se ressemblent par leurs instruments. Ne reprends pas par réflexe la même palette (basse synthé, cordes, chœur, lead synthé…) : "
            "pars du style, de l'ambiance et du GROOVE. Pour cette chanson, voici quelques instruments tirés au sort que tu peux utiliser s'ils conviennent au style (ignore-les sans scrupule s'ils "
            f"nuisent au groove ; au plus un ou deux instruments inhabituels, jamais au détriment de la basse, de la batterie et des accords) : {', '.join(_palette_tiree(nb_voix, 3))}. "
            "Un rôle différent par instrument, et une couleur qui change d'une section à l'autre.\n")


_CONTOURS_HOOK = [
    "contour en ARCHE (monte puis redescend)", "contour DESCENDANT (part haut, retombe par paliers)", "contour ASCENDANT (monte par degrés jusqu'à un sommet tenu)",
    "contour en VAGUE (alterne petit haut / petit bas)", "contour qui tourne autour d'UNE note centrale (notes voisines, puis un seul saut)",
    "contour en ESCALIER qui monte puis un grand saut vers le bas"]
_DEPARTS_HOOK = ["la tonique", "la tierce", "la quinte", "la sixte (ou la quarte)", "la seconde", "une note de passage juste avant la tonique (anacrouse)"]
_RYTHMES_HOOK = [
    "notes courtes et SYNCOPÉES", "valeurs longues et chantantes (une syllabe tenue par mesure)", "mélange croches et noires, sans syncope",
    "rythme parlé, avec beaucoup de répétitions de la même note", "anacrouse à chaque phrase puis un temps fort tenu"]
_PROGRESSIONS_POP = ["I - V - vi - IV", "vi - IV - I - V", "I - vi - IV - V", "I - IV - vi - V", "IV - I - V - vi", "vi - V - IV - V", "I - iii - IV - V",
                     "I - IV - I - V", "vi - IV - V - I", "I - V - IV - V", "ii - V - I - vi", "I - bVII - IV - I"]


def tirer_hook():
    import random
    rd = random.SystemRandom()
    return f"le hook commence sur {rd.choice(_DEPARTS_HOOK)} ; {rd.choice(_CONTOURS_HOOK)} ; {rd.choice(_RYTHMES_HOOK)}"


def contrainte_hook(hook=None):
    """Tirage au sort (différent à chaque chanson) du point de départ du hook du refrain : évite que toutes les chansons aient presque le même air."""
    return ("- POINT DE DÉPART DE CETTE CHANSON (tiré au sort, à respecter pour que l'air ne ressemble pas à celui des autres chansons) : "
            f"{hook or tirer_hook()}.\n")


def contrainte_progression(prog=None):
    import random
    prog = prog or random.SystemRandom().choice(_PROGRESSIONS_POP)
    return (f"- PROGRESSION DU REFRAIN (tirée au sort pour varier d'une chanson à l'autre) : base-toi sur {prog} "
            "(en chiffres romains, à transposer dans la tonalité choisie) ; les couplets peuvent en utiliser une autre.\n")



MODES_ACCORDS = ["Miley décide (boucle de 4 accords tirée au sort pour le refrain)",
                 "Boucle de 4 accords sur TOUTE la chanson",
                 "Boucle de 3 accords sur TOUTE la chanson",
                 "Famille d'accords de la tonalité (aucun accord étranger)",
                 "Mes propres accords (je les écris)"]
_ACC_FAMILLE = ["I", "ii", "iii", "IV", "V", "vi", "bVII"]       # les 6 accords naturels de la tonalité (sans le vii° diminué) + le bVII très courant en pop


def _boucles_3():
    """Toutes les boucles de 3 accords différents de la famille (7 × 6 × 5 = 210 suites, 70 boucles : une boucle qui tourne compte une fois ; on garde la rotation qui commence par l'accord le plus haut placé dans la liste)."""
    import itertools
    vues, out = set(), []
    for t in itertools.permutations(_ACC_FAMILLE, 3):
        rots = [t[i:] + t[:i] for i in range(3)]
        cle = min(rots)
        if cle not in vues:
            vues.add(cle)
            out.append(t)
    return out


_BOUCLES_3 = [" - ".join(t) for t in _boucles_3()]          # 70 boucles
def _boucles_4():
    """Boucles de 4 accords différents de la famille : 7 × 6 × 5 × 4 = 840 suites, 210 boucles (une boucle qui tourne compte une fois)."""
    import itertools
    vues, out = set(), []
    for t in itertools.permutations(_ACC_FAMILLE, 4):
        cle = min(t[i:] + t[:i] for i in range(4))
        if cle not in vues:
            vues.add(cle)
            out.append(t)
    return out


_BOUCLES_4 = [" - ".join(t) for t in _boucles_4()]          # 210 boucles
_DERNIERES_B4 = []
_DERNIERES_B3 = []                                           # les 12 dernières tirées : on évite de les reprendre
_RE_ACC_LETTRE = re.compile(r"^[A-G][#b]?(?:maj|min|dim|aug|sus[24]?|add\d+|m|M)?\d{0,2}(?:/[A-G][#b]?)?$")
_RE_ACC_ROMAIN = re.compile(r"^[b#]?(?:VII|VI|IV|V|III|II|I|vii|vi|iv|v|iii|ii|i)(?:maj7|7|°|dim)?$")


def accords_propres(texte):
    """Accords écrits par l'utilisateur (« C G Am F » ou « I V vi IV ») : liste nettoyée de 2 à 8 accords, ou [] si le texte est inutilisable."""
    mots = [m for m in re.split(r"[\s,;|>\-–→]+", str(texte or "").strip()) if m]
    if not 2 <= len(mots) <= 8:
        return []
    mots = [m[0].upper() + m[1:] if _RE_ACC_LETTRE.match(m[0].upper() + m[1:]) else m for m in mots]
    return mots if all(_RE_ACC_LETTRE.match(m) or _RE_ACC_ROMAIN.match(m) for m in mots) else []


def contrainte_accords(mode, perso="", prog=None):
    """(texte de consigne pour le plan, progression à afficher) selon le choix d'accords de l'utilisateur."""
    import random
    rd = random.SystemRandom()
    mode = int(mode or 0)
    if mode == 1:
        # 40 % : une boucle pop éprouvée (liste de 12) ; 60 % : une des 210 boucles possibles de la famille ; jamais l'une des 12 dernières tirées
        pool = _PROGRESSIONS_POP if rd.random() < 0.4 else _BOUCLES_4
        prog = rd.choice([b for b in pool if b not in _DERNIERES_B4] or pool)
        t4 = prog.split(" - ")
        k4 = rd.randrange(4)                                  # la boucle peut démarrer sur n'importe lequel de ses 4 accords
        prog = " - ".join(t4[k4:] + t4[:k4])
        _DERNIERES_B4.append(prog)
        del _DERNIERES_B4[:-12]
        return (f"- BOUCLE D'ACCORDS IMPOSÉE : TOUTE la chanson (intro, couplets, refrains, pont, fin) repose sur la MÊME boucle de 4 accords {prog} (chiffres romains, à transposer dans la tonalité), "
                "répétée sans cesse, un accord par mesure (ou un par deux mesures dans les sections lentes). Dans CHAQUE section, le champ « accords » est cette boucle (traduite en vrais accords). "
                "La variété vient des instruments, des rythmes, de la mélodie et de l'énergie, pas de l'harmonie ; seul le pont peut démarrer la boucle sur un autre accord (rotation).\n"), prog
    if mode == 2:
        prog = rd.choice([b for b in _BOUCLES_3 if b not in _DERNIERES_B3] or _BOUCLES_3)
        t3 = prog.split(" - ")
        k3 = rd.randrange(3)                                  # la boucle peut démarrer sur n'importe lequel de ses 3 accords
        prog = " - ".join(t3[k3:] + t3[:k3])
        _DERNIERES_B3.append(prog)
        del _DERNIERES_B3[:-12]
        return (f"- BOUCLE DE 3 ACCORDS IMPOSÉE : TOUTE la chanson repose sur la MÊME boucle de 3 accords {prog} (chiffres romains, à transposer dans la tonalité), répétée sans cesse, "
                "un accord par mesure ou par deux mesures. Dans CHAQUE section, le champ « accords » est cette boucle (traduite en vrais accords). La variété vient des instruments, "
                "des rythmes, de la mélodie et de l'énergie, pas de l'harmonie.\n"), prog
    if mode == 3:
        return ("- FAMILLE D'ACCORDS : n'utilise QUE les accords de la famille de la tonalité (I, ii, iii, IV, V, vi, et V7) : aucun accord emprunté, aucune modulation. "
                "Chaque section repose sur une boucle courte de 3 à 4 accords de cette famille qui se répète ; tu peux changer l'ordre d'une section à l'autre.\n"), "famille d'accords de la tonalité"
    if mode == 4:
        acc = accords_propres(perso)
        if acc:
            lettres = all(_RE_ACC_LETTRE.match(x) for x in acc)
            return (f"- ACCORDS IMPOSÉS PAR L'UTILISATEUR : {' '.join(acc)}. Toute la chanson repose sur cette boucle, dans cet ordre, répétée sans cesse, un accord par mesure (ou un par deux mesures). "
                    "N'ajoute AUCUN autre accord. Dans CHAQUE section, le champ « accords » est exactement cette suite."
                    + (" Choisis la tonalité dans laquelle ces accords sont naturels." if lettres else " (chiffres romains : à transposer dans la tonalité.)") + "\n"), " ".join(acc)
    prog = prog or rd.choice(_PROGRESSIONS_POP)
    return contrainte_progression(prog), prog



NUANCES_TXT = ("- NUANCES : écris des nuances ABC entre points d'exclamation au début des phrases importantes, parmi !mp! !mf! !f! (jamais plus fort ni plus doux), "
               "pour que la force change d'une section à l'autre (couplet plus doux, refrain plus fort) ; une nuance par phrase au plus, une nuance au début de chaque section.\n")


def imposer_accords(plan, mode, perso):
    """Accords écrits par l'utilisateur en lettres (« C G Am F ») : ils deviennent d'office les accords de chaque section (Claude ne peut pas s'en écarter)."""
    if int(mode or 0) != 4:
        return plan
    acc = accords_propres(perso)
    if acc and all(_RE_ACC_LETTRE.match(x) for x in acc):
        for s in plan.get("sections") or []:
            s["accords"] = list(acc)
    return plan


_TXT_ECHANTILLON = ("ÉCHANTILLON : ne prépare PAS une chanson entière mais un EXTRAIT de 10 mesures, en 2 sections seulement : « Couplet » (4 mesures : la fin d'un couplet, qui prépare le refrain) "
                    "puis « Refrain » (6 mesures : le passage le plus accrocheur, avec le hook). ordre : [\"A\", \"B\"]. Les règles de style et d'orchestration ci-dessous restent valables.\n")


def plan_echantillon(plan):
    """Force la forme de l'échantillon : Couplet (4 mesures) puis Refrain (6 mesures), sans montée, silence ni fondu qui dépasseraient 10 mesures."""
    secs = plan.get("sections") or []
    noms = [v["instrument"] for v in plan.get("voix", [])]

    def premier(t):
        return next((s for s in secs if type_section(s) == t), None)

    def fabriquer(base, sid, nom, m, energie):
        b = base or {}
        return {"id": sid, "nom": nom, "mesures": m, "energie": b.get("energie") or energie, "accords": [str(a) for a in (b.get("accords") or [])][:4],
                "actives": [i for i in (b.get("actives") or noms) if i in noms] or list(noms)}

    sa, sb = fabriquer(premier("couplet"), "A", "Couplet", 4, "moyenne"), fabriquer(premier("refrain"), "B", "Refrain", 6, "forte")
    out = dict(plan, sections=[sa, sb], ordre=["A", "B"], montees=[], silences_batterie=[], fondus_batterie=[], modulation=0, dernier_refrain_fort=False)
    out["voix"] = [dict(v, reduit=[i for i in (v.get("reduit") or []) if i in ("A", "B")], silences=[], fondus=[]) for v in plan.get("voix", [])]
    return normaliser_presence(out)


def planifier_chanson(client, modele, style, tempo, mesure, tonalite, ambiance, cible, nb_voix, inspiration="", accords_mode=0, accords_perso="", echantillon=False):
    import random
    txt_acc, prog_tiree = contrainte_accords(accords_mode, accords_perso, random.SystemRandom().choice(_PROGRESSIONS_POP))
    defaut = plan_par_defaut(style, nb_voix, cible)
    consigne = (
        f"Tu es compositeur et arrangeur. Prépare le PLAN d'une chanson complète de style « {style} », mesure {mesure}, tempo {int(tempo)}, "
        f"tonalité : {'au choix' if tonalite == 'Automatique' else tonalite}, ambiance : {ambiance or 'libre'}.\n"
        + (_TXT_ECHANTILLON if echantillon else
           (f"Durée visée : environ {minutes_de(cible, tempo, mesure):.1f} minutes, soit environ {cible} mesures au total (sections répétées comprises), jamais plus de {MAX_MESURES}. "
            "Une vraie chanson : intro, plusieurs couplets et refrains, un pont, une fin.\n"))
        + regles_genre(style) + txt_acc +
        f"- sections : la liste des sections DISTINCTES (id court A, B, C…, nom : Intro, Couplet, Refrain, Pont, Outro…, mesures : de 2 à 16, "
        f"energie : douce, moyenne ou forte, accords : 2 à 4 symboles par section (« C », « Am », « F », « G7 »…), "
        f"actives : les instruments qui jouent dans cette section). La somme des mesures des sections distinctes ne dépasse pas {MAX_UNIQUES}.\n"
        "- ordre : la suite des id de sections qui forme la chanson (un refrain qui revient se répète en reprenant le même id).\n"
        f"- voix : de 2 à {nb_voix} instruments (c'est un MAXIMUM : TOI tu décides lesquels et combien, selon le style, la durée et l'ambiance ; "
        f"plus il y en a, plus chacun doit avoir un rôle distinct et ne jouer que par moments), chacun avec SA ligne. Instruments possibles : {', '.join(x for x in INSTR_VOIX if x != 'Voix (chant)' or voix_chant_permise())}. "
        f"Rôles : {', '.join(ROLES)}. Le rôle « accords » est pour un instrument polyphonique ({', '.join(POLY_ACCORDS)}) qui joue de VRAIS ACCORDS (plusieurs notes à la fois) sous la mélodie : mets-en au moins un dans le socle ; "
        "les nappes (cordes, orgue, synthé, chœur) jouent aussi des accords tenus.\n"
        "RÈGLES D'ORCHESTRATION (importantes) :\n"
        "1. La première voix est la BASE : l'instrument qui joue la mélodie principale (rôle « mélodie »), présente dans les couplets et les refrains ; elle peut se taire dans l'intro, un pont, un break ou la fin pour laisser respirer le socle ou mettre un autre instrument en avant. Cette mélodie est un RIFF / HOOK : une phrase courte, rythmée et mémorable, "
        "posée sur un SOCLE HARMONIQUE ET RYTHMIQUE solide. Le socle n'est PAS seulement la basse et la batterie : il est aussi fait des instruments harmoniques avec leurs ACCORDS, "
        "leurs RIFFS, leurs arpèges et leurs rythmes d'accompagnement (boucle de 3 à 4 accords, basse et batterie qui se verrouillent avec eux). Pour construire ce socle, ÉLARGIS ton choix : piano ou guitare bien sûr, mais aussi orgue, guitare électrique, accordéon, harpe, marimba, vibraphone, kora, xalam, banjo, ukulélé, synthé ou cordes en nappe, seuls ou à deux ou trois ensemble, selon le style. "
        + _txt_instr_lead()         + _txt_voix_plan() + _txt_pour_voix() +
        "Les autres instruments gravitent autour de la base (accompagnement, contre-chants, harmonies, basse) ; la batterie est ajoutée automatiquement.\n"
        "2. Choisis les autres instruments pour qu'ensemble ils soient agréables à l'oreille et adaptés au style (pas deux instruments qui jouent le même registre avec le même rôle).\n"
        + _texte_variete(nb_voix) +
        "3. Un violon, une flûte, des cordes ou des cuivres ne jouent presque jamais toute la chanson : absents de l'intro, plutôt dans les refrains, "
        "parfois dans les couplets mais à volume réduit (indique alors les id de ces sections dans « reduit_dans »).\n"
        "4. La structure (sections, ordre, durées) est entièrement libre : adapte-la à la chanson.\n"
        "5. PRODUCTION (palette de sons) : pense en couches de timbres. Un son principal peut être DOUBLÉ par un autre timbre qui joue les mêmes notes "
        "(ex. piano clair + lead synthé « Scie », guitare claire + cordes synthé) : indique-le avec « doublure ». Sépare les REGISTRES : basse dans le grave, nappe au milieu, "
        "ligne principale cristalline (boîte à musique, cloches, lead) dans l'aigu, sans que deux instruments occupent la même zone. Une guitare saturée ajoute du poids dans le refrain. "
        "Règle la réverbération, le chorus et la brillance (0 à 100) de chaque instrument avec « mix » : nappe très réverbérée, basse sèche et sombre, lead plus brillant. "
        "Tu peux aussi donner un « egaliseur » (facultatif) à un instrument pour le séparer d'un autre dans le même registre : {\"coupe_graves\": 120, \"coupe_aigus\": 0, \"grave\": 0, \"medium\": -3, \"aigu\": 2} "
        "(Hz et dB de -9 à +9).\n"
        "6. VARIATIONS : fais monter l'énergie (intro douce, couplet moyen, refrain fort) ; un refrain qui revient peut être une variante "
        "(nouvel id, même idée musicale) ; un pont ou un break apporte du contraste ; le dernier refrain peut être le plus plein.\n"
        + MODELE_TECHNIQUE
        + (f"\nInspiration (principes seulement, à ne pas recopier) :\n{inspiration}\n" if inspiration else "") +
        "\nTONALITÉ : si elle est « au choix », choisis EXACTEMENT l'une de ces valeurs (varie d'une chanson à l'autre, ne reviens pas toujours à C, G ou D ; les modes comme « D dor » donnent une couleur "
        f"dorienne, mixolydienne ou lydienne) : {', '.join(t for t in ap.TONALITES if t != 'Automatique')}.\n"
        '\nRéponds uniquement par un objet JSON : {"titre": "...", "tonalite": "C", "sections": [{"id": "A", "nom": "Intro", "mesures": 4, '
        '"energie": "douce", "accords": ["C", "G"], "actives": ["Piano"]}], "ordre": ["A", "B"], '
        '"voix": [{"instrument": "Piano", "timbre": "", "role": "mélodie", "description": "…", "reduit_dans": [], '
        '"mix": {"reverb": 30, "chorus": 0, "brillance": 55}, "doublure": {"instrument": "Synthé (lead)", "timbre": "Scie", "volume": 50, "octave": 0}}], "explication": "…"} '
        '("mix" et "doublure" sont facultatifs ; octave : -12, 0 ou 12)\n'
        f"KITS DE SON (facultatifs : clé \"kit\" dans une voix, nom exact « Son · Traitement ») : un kit règle d'un coup le son de base et le traitement (réverbération, brillance, égaliseur, compression) ; "
        f"à utiliser pour varier la couleur d'une chanson à l'autre, par exemple un Rhodes ou un piano feutré plutôt que toujours le même piano. Kits : {texte_kits()}\n"
        "MONTÉE EN PUISSANCE (facultative, SELON LE STYLE, L'AMBIANCE ET LE TEMPO : jamais systématique ; une ballade intimiste ou un morceau planant n'en a pas besoin, une pop ou un morceau porteur en profite) : "
        "pense la chanson comme une progression où le dernier passage est le plus explosif et le plus mémorable. Moyens : (a) ajouter des instruments au fil des sections avec \"actives\" "
        "(ex. un instrument de plus au 2e couplet, tous au dernier refrain) ; (b) \"montees\": [{\"mesure\": m, \"demi_tons\": 0 à 3, \"plus_fort\": true|false}] (4 au plus) : à partir de la mesure m "
        "(numérotée de 1 sur la chanson entière, reprises comprises ; mets m au DÉBUT d'une section de la chanson jouée), tout est relevé du nombre TOTAL de demi-tons indiqué (cumulatif jusqu'à la fin, jamais décroissant) ; "
        "ATTENTION : la chanson reste dans la MÊME tonalité de bout en bout, aucun changement de tonalité : mets toujours \"demi_tons\": 0 ; la montée passe par les instruments qui s'ajoutent, la force (\"plus_fort\") et le tempo. Option \"tempo_plus\": 0 à 8 BPM en plus au TOTAL à partir de cette mesure (cumulatif, jamais décroissant) : une légère accélération (3 à 6 BPM) au dernier refrain convient au rock, à la pop live et aux ballades qui s'emballent ; PAS aux styles à tempo de machine (dance, trap, hip-hop, funk programmé). Ne l'utilise que si la mélodie ne monte pas déjà très haut. Omets \"montees\" si le morceau n'en a pas besoin.\n"
        "SILENCES ET FONDUS (facultatifs, avec parcimonie : 0 à 3 dans toute la chanson, seulement là où ça a un sens musical, par ex. un break juste avant le dernier refrain, "
        "un fondu d'entrée d'une nappe, une sortie en fondu à la fin) : sur une voix, \"silences\": [[mesure, de_secondes, à_secondes]] (secondes écoulées depuis le début de la mesure ; "
        "ex. [12, 2.0, 3.5]) et \"fondus\": [{\"type\": \"in\" ou \"out\", \"mesure\": m, \"duree\": secondes}] (in : commence au début de la mesure ; out : finit à la fin de la mesure) ; "
        "pour la batterie, au niveau de l'objet : \"silences_batterie\" et \"fondus_batterie\" (même forme). Les mesures sont numérotées de 1 à la fin de la chanson entière (reprises comprises).")
    for max_tok in (6000, 12000):       # si la réponse est coupée ou illisible, une 2e chance avec plus de marge avant d'abandonner
        try:
            rep = ap.creer_message(client, model=modele, max_tokens=max_tok, messages=[{"role": "user", "content": consigne}])
            return dict(imposer_accords(completer_presences(client, modele, plan_valide(ap._extraire_json(ap._texte(rep)), defaut, nb_voix, cible)), accords_mode, accords_perso), progression_tiree=prog_tiree, accords_mode=int(accords_mode or 0))
        except Exception as e_p:
            if type(e_p).__name__ in ("RerunException", "StopException"):
                raise
    return dict(imposer_accords(defaut, accords_mode, accords_perso), plan_defaut=True, progression_tiree=prog_tiree, accords_mode=int(accords_mode or 0))


def decalages(plan):
    """[(section, début, fin)] dans la matière distincte (mesures numérotées à partir de 0)."""
    out, pos = [], 0
    for s in plan["sections"]:
        out.append((s, pos, pos + s["mesures"]))
        pos += s["mesures"]
    return out


def mesures_totales(plan):
    par = {s["id"]: s["mesures"] for s in plan["sections"]}
    return sum(par[i] for i in plan["ordre"])


def texte_plan(plan, mesure):
    """Description du plan donnée aux voix (numéros de mesures de la matière distincte)."""
    lignes = []
    for s, a, b in decalages(plan):
        lignes.append(f"- Mesures {a + 1} à {b} : {s['nom']} ({s['energie'] or 'énergie libre'})"
                      + (f", accords {' '.join(s['accords'])}" if s["accords"] else "")
                      + (f" ; instruments qui jouent : {', '.join(s['actives'])}" if s["actives"] else ""))
    return "\n".join(lignes)


# ------------------------------------------------------------------ voix

REGLE_TRIOLETS = (". Les triolets sont autorisés : « (3abc » = trois notes qui durent ensemble 2 croches (un temps) quand L:1/8 ; "
                  "compte-les ainsi dans la durée de la mesure, et n'en mets que pour un vrai groove ternaire ou une petite ornementation")


def _avec_triolets(systeme):
    return systeme.replace(", pas de (3 triolets", REGLE_TRIOLETS)


def _systeme_voix(instrument, role, triolets=False):
    grave = " Écris dans le grave (de C,, à c)." if instrument == "Basse" else ""
    return (_avec_triolets(ap.SYSTEME_ABC) if triolets else ap.SYSTEME_ABC
            .replace("1. Une seule voix mélodique.", f"1. Une seule voix ({role}).")
            .replace("5. Tessiture chantable (environ de C4 à G5).", f"5. Tessiture adaptée à l'instrument demandé ({instrument}).{grave}"))


# instruments capables de jouer plusieurs notes à la fois (accords) ; style d'accompagnement propre à chacun
POLY_ACCORDS = {
    "Piano": "accords plaqués (3 à 4 notes) sur les temps ou en contretemps, ou arpèges main gauche-main droite ; registre médium (C3 à C5)",
    "Guitare": "accords de guitare gratté (rythme de strum : accords plaqués courts sur les temps et les contretemps) ou arpèges de 4 à 6 notes",
    "Guitare électrique": "power chords (fondamentale + quinte, éventuellement octave) ou accords rythmiques courts et appuyés, ou arpèges clairs",
    "Orgue": "accords TENUS (une ou deux notes de durée par accord, 3 à 4 notes), très peu de mouvement, avec parfois un petit remplissage en fin de phrase",
    "Accordéon": "accords plaqués en contretemps (style musette / folk) : accord sur les temps faibles, basse sur les temps forts",
    "Harpe": "arpèges larges et ouverts (5 à 8 notes qui montent ou descendent) sur chaque accord, notes liées dans la même mesure",
    "Marimba": "accords de 2 à 3 notes frappés (rythme court), ou arpèges rebondissants",
    "Vibraphone": "accords de 2 à 3 notes laissés sonner, ou petits arpèges lents",
    "Kora": "arpèges entrelacés en boucle sur les accords, rythme régulier et dansant",
    "Xalam": "arpèges / motifs d'accords en boucle, rythme régulier et un peu syncopé",
    "Banjo": "arpèges roulés rapides (roll) ou accords courts plaqués sur les temps",
    "Ukulélé": "accords courts grattés (rythme de strum léger) sur 3 à 4 notes aiguës",
    "Balafon": "accords de 2 notes frappés (tierces, quintes) en rythme régulier",
    "Steel drum": "accords de 2 à 3 notes en rythme caribéen syncopé",
    "Synthé (nappe)": "accords TENUS (3 à 4 notes) qui durent une mesure entière ou plus",
    "Cordes (nappe)": "accords TENUS et larges (4 notes) sur une mesure ou plus, avec des changements doux",
    "Cordes synthé": "accords TENUS (3 à 4 notes), éventuellement en rythme de croches répétées au refrain",
    "Chœur": "accords TENUS à 3 ou 4 voix (« aah »), valeurs longues",
    "Cuivres (ensemble)": "accords COURTS et appuyés (stabs) sur les contretemps ou sur les temps forts, 3 à 4 notes",
    "Boîte à musique": "accords de 2 à 3 notes en notes brèves, ou petits arpèges légers",
    "Cloches": "accords de 2 à 3 notes laissés sonner, en valeurs longues",
}


def peut_jouer_accords(instrument):
    return instrument in POLY_ACCORDS


def consigne_accords(instrument, role):
    """Texte ajouté à la consigne d'une voix d'un instrument polyphonique dont le rôle est accords (ou harmonie / nappe)."""
    if instrument not in POLY_ACCORDS or role not in ("accords", "harmonie", "nappe"):
        return ""
    return (f" JOUE DE VRAIS ACCORDS : plusieurs notes SIMULTANÉES notées entre crochets, la durée après le crochet, par exemple [CEG]2 (accord de do majeur, 2 croches) "
            f"ou [C,G,CE]4 ; toutes les notes d'un accord ont la même durée ; les arpèges s'écrivent note après note. Style de cet instrument : {POLY_ACCORDS[instrument]}. ")


def _accord_de_mesure(plan, num_mes):
    """Symbole d'accord prévu au début de la mesure `num_mes` (0 = première) de la matière distincte, d'après les accords de sa section ; None si inconnu."""
    for s, a, b in decalages(plan):
        if a <= num_mes < b:
            acc = [x for x in (s.get("accords") or []) if x]
            if not acc:
                return None
            k, m = len(acc), b - a
            return acc[min(k - 1, ((num_mes - a) * k) // m)]
    return None


def _controle_accords_voix(plan, mesure):
    """Contrôle local (sans appel à Claude) d'une voix d'accords : sur chaque mesure, les notes jouées appartiennent-elles à l'accord prévu par le plan ?
    Retourne une consigne de correction si trop de mesures s'en écartent, sinon ""."""
    mb = _mesure_en_croches(mesure) / 2.0

    def f(abc):
        a = ap.lire_abc(abc)
        ev = a["events"]
        if not ev:
            return ""
        total = sum(s["mesures"] for s in plan["sections"])
        faux, verifiees = [], 0
        for k in range(total):
            sym = _accord_de_mesure(plan, k)
            pcs = ap._pcs_accord(sym) if sym else set()
            if not pcs:
                continue
            w = ap._poids_pc(ev, k * mb, (k + 1) * mb)
            tot = sum(w)
            if tot < 0.5:
                continue                      # mesure silencieuse ou presque
            verifiees += 1
            dedans = sum(w[p] for p in pcs)
            if dedans / tot < 0.7:
                faux.append((k + 1, sym))
        if verifiees >= 4 and len(faux) > 0.3 * verifiees:
            ex = ", ".join(f"mesure {m} : {s}" for m, s in faux[:6])
            return (f"{len(faux)} mesures sur {verifiees} ne jouent pas les notes de l'accord prévu par le plan ({ex}…). Écris dans chaque mesure les notes de l'accord indiqué "
                    "(fondamentale, tierce, quinte, septième), en suivant la progression de la section.")
        return ""
    return f



def _regles_voix(instrument, role):
    """Les deux règles du système ABC qui dépendent de la voix (le système lui-même reste identique pour toutes les voix, pour que le cache serve)."""
    grave = " Écris dans le grave (de C,, à c)." if instrument == "Basse" else ""
    if instrument == "Voix (chant)":
        grave = (" C'est la VOIX DU CHANTEUR. " + texte_voix() + " NE CHANTE PAS TOUT LE LONG : au moins 30 % de silences ; tu n'as pas à suivre chaque note de la mélodie principale "
                 "(ne garde que les notes clés, retire les notes de passage) et tu peux te taire plusieurs mesures (intro, fin de couplet, pont) pendant que les autres instruments jouent.")
    if peut_jouer_accords(instrument) and role in ("accords", "harmonie", "nappe"):
        return (f"règle 1 : une seule voix ({role}) qui peut jouer des ACCORDS : plusieurs notes simultanées entre crochets, durée après le crochet ([CEG]2) ; "
                f"règle 5 : tessiture adaptée à l'instrument demandé ({instrument}), plutôt dans le médium pour les accords (C3 à C5).{grave}")
    return f"règle 1 : une seule voix ({role}) ; règle 5 : tessiture adaptée à l'instrument demandé ({instrument}).{grave}"


_RYTHMES_MOTIF = [
    "attaques sur les CONTRETEMPS (le « et » de chaque temps), jamais sur le temps lui-même",
    "rythme POINTÉ (croche pointée + double croche) à chaque temps fort, puis une note longue",
    "SYNCOPE : une note qui commence sur le « et » du temps 2 et dure jusqu'au temps 3 ; le reste de la mesure en silence",
    "cycle de 3 croches qui tourne sur la mesure de 4 temps (accents qui se décalent d'une mesure à l'autre)",
    "une note LONGUE (2 temps) suivie d'un petit trait rapide de 3 ou 4 notes en fin de mesure",
    "APPEL ET RÉPONSE : une mesure de motif, une mesure presque vide, en alternance",
    "notes RÉPÉTÉES (même note, 3 ou 4 fois) puis un saut vers l'accord suivant",
    "départ en ANACROUSE : la mesure commence par un silence d'un temps, le motif tombe sur les temps 2 à 4",
    "ARPÈGE montant sur 4 notes puis descente en notes longues",
    "motif en deux gestes : deux croches rapprochées, un silence, puis une noire",
]
_INTERVALLES_MOTIF = ["la SECONDE (notes voisines, mouvement par degrés)", "la TIERCE", "la QUARTE", "la QUINTE (saut franc)", "la SIXTE", "l'OCTAVE (saut d'octave qui rebondit)"]


def contrainte_motif(role, instrument):
    """Tirage au sort (différent à chaque chanson) d'un rythme et d'un intervalle caractéristiques imposés aux instruments d'accompagnement mélodique,
    pour que le même motif de synthé ne revienne pas de chanson en chanson. Gratuit : seulement quelques mots de plus dans la consigne."""
    if role not in ("ostinato", "contre-chant", "harmonie") and not (instrument == "Synthé (lead)" and role != "mélodie"):
        return ""
    import random
    rd = random.SystemRandom()
    return (f"- CONTRAINTE DE LA CHANSON (tirée au sort, à respecter pour que ce motif ne ressemble pas à ceux des autres chansons) : rythme de base = {rd.choice(_RYTHMES_MOTIF)} ; "
            f"intervalle caractéristique du motif = {rd.choice(_INTERVALLES_MOTIF)}. Adapte-les aux accords de chaque section.\n")


def _controle_chant(mesure):
    """Contrôle « doux » d'une ligne de chant : trop continue (peu de silences) ? Retourne une consigne de correction, ou "" si la ligne respire assez."""
    mb = _mesure_en_croches(mesure) / 2.0

    def f(abc):
        ev = ap.lire_abc(abc)["events"]
        if not ev:
            return ""
        nb_m = max(1, int(max(d + du for d, du, h, v in ev) // mb) + 1)
        sonne = [False] * int(nb_m * mb * 4)
        for d, du, h, v in ev:
            for q in range(int(d * 4), min(len(sonne), int((d + du) * 4 - 0.01) + 1)):
                sonne[q] = True
        taux = sum(sonne) / float(len(sonne))
        pauses = 0     # fenêtres de 2 mesures qui contiennent un silence d'au moins 1 temps
        fen = 0
        w = int(2 * mb * 4)
        for i in range(0, len(sonne) - w + 1, w):
            fen += 1
            seg = sonne[i:i + w]
            run = best = 0
            for x in seg:
                run = 0 if x else run + 1
                best = max(best, run)
            if best >= 4:
                pauses += 1
        if taux > 0.68 or (fen >= 4 and pauses < 0.6 * fen):
            return (f"la voix chante presque en continu ({round(taux * 100)} % du temps, et seulement {pauses} phrases de 2 mesures sur {fen} contiennent un vrai silence d'un temps ou plus). "
                    "Un chanteur chante par PHRASES : écris 1 à 2 mesures chantées puis un silence (z) d'un à deux temps, laisse au moins 30 % de silences au total, "
                    "ne chante pas toutes les notes de la mélodie principale (retire les notes de passage, garde les notes clés), et tais-toi quelques mesures entières "
                    "(intro, fin de couplet, pont) pendant que les autres instruments jouent.")
        return ""
    return f


CAP_INSPI_VOIX = 36000   # 4 fiches au maximum x 8000 caractères : chaque fiche choisie est lue en entier


def inspi_equitable(inspiration, cap=CAP_INSPI_VOIX):
    """Texte d'inspiration réduit à `cap` caractères pour les lignes d'instruments : la consigne d'utilisation est gardée en entier et chaque fiche
    reçoit une part égale du reste (avant : les 3 500 premiers caractères, donc presque seulement la première fiche)."""
    t = str(inspiration or "")
    if len(t) <= cap:
        return t
    morceaux = t.split("\n* ")
    tete, fiches = morceaux[0], ["* " + m for m in morceaux[1:]]
    if not fiches:
        return t[:cap]
    part = max(600, (cap - len(tete)) // len(fiches))
    out = [tete]
    for f in fiches:
        out.append(f if len(f) <= part else f[:part].rstrip() + " […]")
    return "\n".join(out)


def composer_voix(client, modele, lead_abc, plan, voix, style, mesure, tempo, tonalite, nb_unique, tentatives=3, inspiration="", richesse="Moyenne", triolets=False,
                 notes_texte="", refs_copie=None, n_copie=ap.N_COPIE_DEFAUT):
    """Écrit la voix d'un instrument sur toute la matière distincte. Retourne le résultat de _boucle_verifiee.
    notes_texte : extraits de partitions étudiées (à transformer, jamais à recopier) ; refs_copie : jetons de ces partitions pour le contrôle anti-copie."""
    croches = _mesure_en_croches(mesure)
    silence = f"z{croches}"
    se_tait = []
    for s, a, b in decalages(plan):
        if s["actives"] and voix["instrument"] not in s["actives"]:
            se_tait.append(f"mesures {a + 1} à {b} ({s['nom']})")
    # Bloc commun à toutes les voix (mélodie, plan, inspiration, notes étudiées) : mis en cache, relu à prix réduit par les voix suivantes et les reprises.
    commun = (
        f"Voici la mélodie principale d'une chanson de style {style} (instrument : {plan['voix'][0]['instrument']}) :\n```abc\n{lead_abc}\n```\n"
        f"Plan de la matière musicale ({nb_unique} mesures en tout, chaque section n'est écrite qu'une seule fois) :\n{texte_plan(plan, mesure)}"
        + (f"\n\nIdées d'orchestration tirées de pièces étudiées (principes seulement) :\n{inspi_equitable(inspiration)}" if inspiration else "")
        + (f"\n\n{notes_texte}" if notes_texte else ""))
    propre = (
        f"Adaptation des règles ABC pour cette voix : {_regles_voix(voix['instrument'], voix['role'])}\n\n"
        f"Écris pour {voix['instrument']} {CONSIGNE_ROLE.get(voix['role'], '')}" + (f" {CONSIGNE_INSTR[voix['instrument']]}" if voix["instrument"] in CONSIGNE_INSTR else "") + consigne_accords(voix["instrument"], voix["role"]) + (f" Idée : {voix['description']}" if voix.get("description") else "") + "\n"
        f"- Richesse : {richesse} (simple = peu de notes, valeurs longues ; riche = plus de notes, syncopes, ornements).\n"
        f"- Même tonalité et même chiffrage ({mesure}) que la mélodie, exactement {nb_unique} mesures, sans levée, mêmes sections, même découpage.\n"
        + (f"- L'instrument se TAIT pendant : {', '.join(se_tait)}. Écris dans ces mesures des mesures entières de silence ({silence}).\n" if se_tait else "")
        + contrainte_motif(voix["role"], voix["instrument"])
        + MODELE_TECHNIQUE_VOIX
        + NUANCES_TXT
        + ("- VARIÉTÉ DES MOTIFS : n'utilise PAS la même cellule rythmique et mélodique dans toutes les sections. Chaque type de section (intro, couplet, pré-refrain, refrain, pont) a son propre motif ; "
           "un motif peut revenir d'une section à l'autre mais TRANSFORMÉ (autre rythme, autres notes de l'accord, autre registre, plus ou moins dense), et change au moins la dernière mesure de chaque phrase.\n"
           if voix["role"] in ("ostinato", "harmonie", "contre-chant", "accords") else "")
        + "- Pas de liaison (-) entre la dernière mesure d'une section et la première de la suivante. Pas de reprises. Pas de symboles d'accords écrits entre guillemets (les accords se jouent en notes).\n"
        "- Ne recopie pas la mélodie à l'unisson ni à l'octave ; reste cohérent avec ses accords.")
    consigne = [ap.bloc_cache(commun), {"type": "text", "text": propre}]
    r = ap._boucle_verifiee(client, modele, _avec_triolets(ap.SYSTEME_ABC) if triolets else ap.SYSTEME_ABC, consigne, nb_unique, mesure, tempo, tonalite, max(int(tentatives or 3), 4),
                            controle=(controle_voix(mesure, tempo) if voix["instrument"] == "Voix (chant)" and voix["role"] != "mélodie" else None if voix["instrument"] == "Voix (chant)" else _controle_accords_voix(plan, mesure) if voix["role"] == "accords" else None))      # une voix de plus ne coûte qu'un petit appel : 4 essais avant de l'abandonner
    r["copie_directe"] = 0
    if refs_copie and r.get("ok"):
        r["copie_directe"] = ap.controler_copie_directe(client, modele, r, refs_copie, n_copie, nb_unique, tempo, mesure, tonalite, style)
    return r


# ------------------------------------------------------------------ assemblage

def _avec_nuances(a, instrument):
    """Applique les nuances écrites (!p! !mf! !f!) d'une voix à la force des notes ; en cas de problème, la partition est rendue telle quelle.
    Pour la voix chantée, filet de sécurité : une note hors de la tessiture humaine large (C3 à A5) est ramenée dans la tessiture par octaves."""
    try:
        if instrument == "Voix (chant)" and a.get("events"):
            lo, hi = TESSITURE_LARGE

            def _plie(h):
                while h > hi:
                    h -= 12
                while h < lo:
                    h += 12
                return h
            if any(not (lo <= e[2] <= hi) for e in a["events"]):
                a = dict(a, events=[(e[0], e[1], _plie(e[2]), e[3]) for e in a["events"]])
        return ap.appliquer_expression(a, instrument)
    except Exception:
        return a


def appliquer_respirations(events, mb, plan, decal=0.0, phrase=2, fort=False):
    """Respirations d'une ligne chantée : (début, durée, hauteur, vélocité) -> mêmes notes, mais la fin de chaque phrase de `phrase` mesures est raccourcie d'une croche
    (un chanteur doit respirer), et un vrai blanc (1 temps, 1,5 avant un refrain) est ménagé avant chaque nouvelle section. Les notes qui tombent dans ces blancs sont retirées."""
    if not events or mb <= 0:
        return events
    par = {s_["id"]: s_ for s_ in plan["sections"]}
    coupes, pos = {}, 0.0
    total = sum(par[i]["mesures"] for i in plan["ordre"]) * mb
    for sid in plan["ordre"]:
        sec = par[sid]
        deb = pos
        for k in range(1, int(sec["mesures"] // phrase) + 1):
            t = deb + k * phrase * mb
            if t < deb + sec["mesures"] * mb - 1e-9:
                coupes[round(t, 6)] = max(coupes.get(round(t, 6), 0), 1.0 if fort else 0.5)
                if fort and int(k * phrase) % 4 == 0:
                    coupes[round(t, 6)] = 2.0        # fin d'une ligne de 4 mesures : vrai silence
        pos += sec["mesures"] * mb
        if pos < total - 1e-9:
            coupes[round(pos, 6)] = max(coupes.get(round(pos, 6), 0), 2.0 if fort else 1.0)
    # blanc plus long avant un refrain
    pos = 0.0
    ordre = plan["ordre"]
    for n, sid in enumerate(ordre):
        pos += par[sid]["mesures"] * mb
        if n + 1 < len(ordre) and any(m_ in str(par[ordre[n + 1]].get("nom") or "").lower() for m_ in ("refrain", "chorus")):
            coupes[round(pos, 6)] = 2.5 if fort else 1.5
    out = list(events)
    for t, gap in sorted(coupes.items()):
        t -= decal
        if t <= 0:
            continue
        fin_ = t - gap
        nouveau = []
        for (d, du, h, v) in out:
            if d >= t - 1e-9 or d + du <= fin_ + 1e-9:
                nouveau.append((d, du, h, v))
            elif d >= fin_ - 1e-9:
                continue                      # la note commence dans le blanc : retirée
            else:
                nouveau.append((d, max(0.1, fin_ - d), h, v))
        out = nouveau
    if fort:
        # articulation « syllabique » : chaque note se détache de la suivante (petit blanc d'une double croche) au lieu d'un son lié et continu
        out.sort(key=lambda e: e[0])
        for i in range(len(out) - 1):
            d, du, h, v = out[i]
            d2 = out[i + 1][0]
            if d2 - d > 0.01 and d + du > d2 - 0.12:
                out[i] = (d, max(0.1, d2 - d - 0.12), h, v)
    return out


def decouper_mesures(abc):
    """(lignes d'entête, liste de mesures sous forme de texte) d'une partition ABC écrite mesure par mesure."""
    lignes = [l.strip() for l in abc.replace("\r", "").split("\n") if l.strip() and not l.strip().startswith("%")]
    entete = [l for l in lignes if re.match(r"^[A-Za-z]:", l)]
    corps = " ".join(l for l in lignes if not re.match(r"^[A-Za-z]:", l))
    corps = re.sub(r"\|\]|\|\||:\||\|:", "|", corps)
    return entete, [m.strip() for m in corps.split("|") if m.strip()]


def assembler(abc, plan, titre=None, muets=(), croches=8):
    """Assemble la voix dans l'ordre de la chanson. Retourne (abc final, nombre de mesures) ou lève ValueError."""
    entete, mesures = decouper_mesures(abc)
    attendu = sum(s["mesures"] for s in plan["sections"])
    if len(mesures) != attendu:
        raise ValueError(f"{len(mesures)} mesures lues au lieu de {attendu}")
    par_id = {s["id"]: mesures[a:b] for s, a, b in decalages(plan)}
    final = []
    for sid in plan["ordre"]:
        seg = list(par_id[sid])
        if sid in muets:
            seg = [f"z{croches}"] * len(seg)
        seg[-1] = re.sub(r"-\s*$", "", seg[-1])        # pas de liaison à travers une jonction de sections
        final += seg
    tete = []
    for l in entete:
        if l.startswith("T:") and titre:
            l = "T:" + titre
        tete.append(l)
    if not any(l.startswith("T:") for l in tete) and titre:
        tete.insert(1, "T:" + titre)
    lignes = [" | ".join(final[i:i + 4]) for i in range(0, len(final), 4)]
    corps = "\n".join(l + (" |]" if k == len(lignes) - 1 else " |") for k, l in enumerate(lignes))
    return "\n".join(tete) + "\n" + corps + "\n", len(final)


# ------------------------------------------------------------------ mélodie principale, section par section

SYSTEME_SECTION = ap.SYSTEME_ABC.replace("5. Tessiture chantable (environ de C4 à G5).",
                                         "5. Tessiture : celle demandée pour la section dans la consigne (entre G3 et C6 au maximum).")

# Caractère mélodique imposé à chaque type de section : c'est ce qui fait « sentir » les parties de la chanson.
PROFILS = {
    "intro": ("registre médium, très peu de notes (2 à 4 par mesure), notes longues et silences, ambitus d'une quinte au plus ; "
              "expose en version douce et simplifiée l'idée du refrain ; atmosphère suspendue",
              "termine en suspens, qui appelle le couplet"),
    "couplet": ("registre MÉDIUM-GRAVE (autour de G3 à G4, ambitus d'une sixte au plus), mouvement surtout par degrés conjoints, rythme posé avec des respirations "
                "(silences) entre les phrases de 2 mesures en appel et réponse ; mélodie narrative qui raconte ; n'utilise PAS le motif du refrain",
                "termine sur une demi-cadence (dominante) qui appelle le refrain"),
    "refrain": ("registre AIGU (autour de D4 à C6, ambitus d'au moins une octave), grands intervalles (quartes, quintes, sixtes) au début des phrases, rythme nettement "
                "plus dense et plus rythmé (syncopes) que le couplet (au moins 1,3 fois plus de notes par mesure, hauteur moyenne au moins 4 demi-tons au-dessus du couplet) ; "
                "un HOOK de 2 mesures très mémorisable, répété deux fois avec une variation à la fin ; "
                "la note la plus haute de toute la chanson tombe ici",
                "termine de façon conclusive sur la tonique"),
    "pont": ("CONTRASTE complet : autre rythme que le couplet et le refrain, commence sur un autre degré (IV ou vi), tension qui monte progressivement "
             "(notes de plus en plus hautes ou rythme qui s'accélère) ; aucune citation du hook",
             "termine en suspens sur la dominante pour relancer le dernier refrain"),
    "outro": ("reprend le hook du refrain en valeurs plus longues et plus douces, redescend vers le registre médium-grave, ralentit",
              "termine de façon conclusive sur la tonique, note longue"),
}


def type_section(sec):
    nom = (sec.get("nom") or "").lower()
    for cle, mots in (("intro", ("intro", "prélude", "prelude")), ("refrain", ("refrain", "chorus", "hook")),
                      ("couplet", ("couplet", "verse", "strophe")), ("pont", ("pont", "bridge", "break", "interlude", "solo")),
                      ("outro", ("outro", "fin", "coda", "conclusion"))):
        if any(m in nom for m in mots):
            return cle
    return "refrain" if niveau_energie(sec.get("energie") or "") == 2 else "couplet"


def profil_mesures(abc, nb):
    """Moyenne des hauteurs, ambitus et notes par mesure d'une section écrite."""
    ev = ap.lire_abc(abc)["events"]
    if not ev:
        return {"moy": 0.0, "amb": 0, "dens": 0.0}
    h = [e[2] for e in ev]
    return {"moy": sum(h) / len(h), "amb": max(h) - min(h), "dens": len(ev) / max(1, nb)}


def contraste_suffisant(pc, pr):
    """Le refrain doit se distinguer du couplet : plus aigu d'au moins 3 demi-tons ET plus dense ou plus étendu ; ou nettement plus dense (1,4 à 1,6 fois)."""
    ecart = pr["moy"] - pc["moy"]
    rapport = pr["dens"] / pc["dens"] if pc["dens"] > 0 else 9.0
    return (ecart >= 3.0 and (rapport >= 1.1 or pr.get("amb", 0) >= pc.get("amb", 0) + 3)) or (ecart >= 1.5 and rapport >= 1.4) or rapport >= 1.6


def _en_tete_et_mesures(abc):
    ent, mes = decouper_mesures(abc)
    return ent, mes


def composer_melodie_sections(client, modele, plan, p, inspiration="", empreintes=None, suivi=None):
    """Compose la mélodie principale SECTION PAR SECTION, chacune avec son caractère (couplet grave et posé, refrain aigu et dense,
    pont contrasté…), en commençant par le refrain. Contrôle ensuite que couplet et refrain se distinguent vraiment (un seul essai de correction).
    Retourne {abc (matière distincte complète), ok, problemes, critique, ressemblance, reecrit_copie, contraste, profils}."""
    def dire(t):
        if suivi:
            suivi(t)
    secs = plan["sections"]
    types = {s["id"]: type_section(s) for s in secs}
    refr = next((s for s in secs if types[s["id"]] == "refrain"), None) or max(secs, key=lambda s: niveau_energie(s.get("energie")))
    ordre_calc = [refr] + [s for s in secs if s is not refr]
    ton = p["tonalite"] if p["tonalite"] != "Automatique" else (plan.get("tonalite") if plan.get("tonalite") in ap.TONALITES else "Automatique")
    res, sim_max, copie, copie_dir = {}, 0.0, False, [0, None]
    hook_txt = tirer_hook()
    hook_tire = contrainte_hook(hook_txt)

    lead_voix = bool(plan.get("voix")) and plan["voix"][0].get("instrument") == "Voix (chant)"

    def ecrire(s, extra=""):
        nonlocal ton, sim_max, copie
        t = types[s["id"]]
        if lead_voix:
            extra = ("MÉLODIE CHANTÉE PAR UNE VOIX. " + texte_voix() + "\n" + extra).strip()
        elif POUR_VOIX:
            consigne = {"intro": "Intro : expose le riff d'accroche (1 à 2 mesures répétées).", "refrain": "Refrain : le riff d'accroche seulement sur la première moitié de chaque phrase, puis des mesures vides (notes z) pour laisser chanter.",
                        "pont": "Pont : presque que des silences, une petite relance à la fin."}.get(t, "Couplet : presque uniquement des silences (z) ; au plus une courte réponse de 2 temps en fin de phrase.")
            extra = ("SOCLE POUR VOIX HUMAINE : cette ligne ne doit PAS occuper la place du chant. Phrases courtes, peu de notes, beaucoup de silences. " + consigne + "\n" + extra).strip()
        profil, cadence = PROFILS.get(t, PROFILS["couplet"])
        ctx = ""
        if s is not refr and refr["id"] in res:
            _, mr = _en_tete_et_mesures(res[refr["id"]]["abc"])
            ctx = ("\nThème du refrain déjà écrit (même univers musical et même tonalité, "
                   + ("reprends-en l'idée sous une forme simplifiée" if t in ("intro", "outro") else "mais ne le recopie pas") + ") :\n"
                   + " | ".join(mr)[:1400])
        ambiance = ((p["ambiance"] + "\n") if p["ambiance"] else "") + (
            f"Cette pièce est la section « {s['nom']} » ({t}, {s['mesures']} mesures) d'une chanson plus longue ; énergie : {s.get('energie') or 'libre'}.\n"
            f"CARACTÈRE MÉLODIQUE IMPOSÉ : {profil}.\n"
            + (f"Accords prévus : {' '.join(s['accords'])}.\n" if s.get("accords") else "")
            + f"Fin de section : {cadence}." + ctx + "\n" + NUANCES_TXT + (("\n" + hook_tire) if s is refr else "") + (("\n" + extra) if extra else ""))
        structure = f"Structure : suis le caractère imposé ci-dessus ; fin de section : {cadence} (cette consigne remplace toute cadence finale par défaut)."
        for _ in range(2):
            r = ap.composer_abc(client, modele, s["mesures"], p["tempo"], p["style"], p["mesure"], ton, ambiance, p["richesse"], True,
                                autocritique=False, inspiration=inspiration + (("\n\n" + p["notes_texte"]) if p.get("notes_texte") else ""), empreintes=empreintes,
                                systeme=_avec_triolets(SYSTEME_SECTION) if p.get("triolets") else SYSTEME_SECTION, structure=structure,
                                refs_copie=p.get("refs_copie"), n_copie=p.get("n_copie") or ap.N_COPIE_DEFAUT,
                                controle=(controle_voix(p["mesure"], p["tempo"], principale=True) if lead_voix else None))
            if r["ok"]:
                break
        if not r["ok"]:
            raise ValueError(f"la section « {s['nom']} » n'a pas pu être vérifiée (mesures fausses) : " + " ".join(r["problemes"]))
        if ton == "Automatique":
            ton = ap._tonalite_de(r["abc"])
        sim_max = max(sim_max, r.get("ressemblance", 0.0))
        copie = copie or r.get("reecrit_copie", False)
        if r.get("copie_directe", 0) > copie_dir[0]:
            copie_dir[:] = [r["copie_directe"], s["nom"]]
        r["profil"] = profil_mesures(r["abc"], s["mesures"])
        return r

    for k, s in enumerate(ordre_calc):
        dire(f"Miley compose la section « {s['nom']} » ({k + 1}/{len(ordre_calc)}), caractère : {types[s['id']]}…")
        res[s["id"]] = ecrire(s)

    # contrôle de contraste couplet / refrain
    contraste = {}
    cou = next((s for s in secs if types[s["id"]] == "couplet"), None)
    if cou and refr["id"] != cou["id"]:
        pc, pr = res[cou["id"]]["profil"], res[refr["id"]]["profil"]
        if not contraste_suffisant(pc, pr):
            dire("Couplet et refrain se ressemblent trop : Miley réécrit le couplet pour mieux les distinguer…")
            cible_moy = pr["moy"] - 4
            try:
                r2 = ecrire(cou, f"CORRECTION : le couplet précédent était trop proche du refrain. Écris-le nettement plus GRAVE (hauteur moyenne vers "
                                 f"{round(cible_moy)} en numéro MIDI, soit environ 4 demi-tons sous le refrain), plus SPARSE (moins de notes par mesure : "
                                 f"{pr['dens']:.1f} dans le refrain) et plus conjoint.")
                if r2["profil"]["moy"] < pc["moy"] or r2["profil"]["dens"] < pc["dens"]:
                    res[cou["id"]] = r2
                    pc = r2["profil"]
            except ValueError:
                pass
        if not contraste_suffisant(pc, pr):
            dire("Le refrain ne se détache pas assez du couplet : Miley réécrit le refrain plus aigu et plus dense…")
            try:
                r3 = ecrire(refr, f"CORRECTION : le refrain précédent ne se distinguait pas assez du couplet. Écris-le nettement plus AIGU (hauteur moyenne vers "
                                  f"{round(pc['moy'] + 5)} en numéro MIDI), plus DENSE (au moins {pc['dens'] * 1.4:.1f} notes par mesure) avec des syncopes, "
                                  "un hook de 2 mesures répété, et un ambitus d'au moins une octave.")
                if r3["profil"]["moy"] > pr["moy"] or r3["profil"]["dens"] > pr["dens"]:
                    res[refr["id"]] = r3
                    pr = r3["profil"]
            except ValueError:
                pass
        contraste = {"couplet": pc, "refrain": pr, "ecart_hauteur": round(pr["moy"] - pc["moy"], 1),
                     "rapport_densite": round(pr["dens"] / pc["dens"], 2) if pc["dens"] else 0.0,
                     "suffisant": contraste_suffisant(pc, pr)}
    entete = _en_tete_et_mesures(res[ordre_calc[0]["id"]]["abc"])[0]
    mesures = []
    for s in secs:
        mesures += _en_tete_et_mesures(res[s["id"]]["abc"])[1]
    lignes = [" | ".join(mesures[i:i + 4]) for i in range(0, len(mesures), 4)]
    abc = "\n".join(entete) + "\n" + "\n".join(l + (" |]" if k == len(lignes) - 1 else " |") for k, l in enumerate(lignes)) + "\n"
    return {"abc": abc, "ok": True, "problemes": [], "critique": [], "ressemblance": sim_max, "reecrit_copie": copie, "copie_directe": tuple(copie_dir),
            "contraste": contraste, "profils": {i: r["profil"] for i, r in res.items()}, "hook_tire": hook_txt}


# ------------------------------------------------------------------ composition complète

# ------------------------------------------------------------------ composition par GABARITS (sans Miley : aucun appel à l'IA, donc gratuite)
# Fabrique localement une chanson complète (plan, accroche, basse, accords, contre-chant, nappe) à partir de modèles par genre.
# Pensée comme un SOCLE pour qu'une voix humaine chante dessus : l'instrument d'accroche ne joue que l'intro, des réponses entre les phrases et le début des phrases du refrain.
# La musique est moins variée et moins fine que celle de Miley : tonalité, motif, rythmes et basse sont tirés au hasard à chaque chanson.

_GAB_TONS = {   # tonalité -> noms des 7 degrés de la gamme (naturelle mineure ou majeure)
    "Am": "A B C D E F G", "Em": "E F# G A B C D", "Dm": "D E F G A Bb C", "Gm": "G A Bb C D Eb F", "Bm": "B C# D E F# G A",
    "Cm": "C D Eb F G Ab Bb", "F#m": "F# G# A B C# D E",
    "C": "C D E F G A B", "G": "G A B C D E F#", "D": "D E F# G A B C#", "F": "F G A Bb C D E", "Bb": "Bb C D Eb F G A"}
_GAB_QUALITE = {"min": ["m", "dim", "", "m", "m", "", ""], "maj": ["", "m", "m", "", "", "m", "dim"]}
_GAB_PENTA = {"min": [0, 2, 3, 4, 6, 7, 9], "maj": [0, 1, 2, 4, 5, 7, 8]}
_GAB_LETTRES = "CDEFGAB"
# famille : tonalités, mode, progression couplet, progression refrain, rythmes du motif, motif de basse, motif d'accords, voix (instrument, timbre, rôle, sections où elle joue)
_GAB_FAM = {
    "drill": dict(tons=["Cm", "F#m", "Am", "Gm", "Dm", "Em"], mode="min", pc=[0, 5, 0, 6], pr=[0, 5, 6, 0], ryt="drill", basse="drill", acc="tenu",
                  voix=[("Piano", "Doux", "mélodie", "ABCD"), ("Basse synthé", "808", "basse", "BCD"), ("Cloches", "", "contre-chant", "AC"), ("Cordes synthé", "", "nappe", "CD"), ("Synthé (lead)", "Scie", "nappe", "BC")]),
    "afro": dict(tons=["Am", "Em", "Dm", "Gm", "Bm"], mode="min", pc=[0, 5, 2, 6], pr=[5, 2, 6, 0], ryt="afro", basse="afro", acc="strum",
                 voix=[("Guitare", "Électrique claire", "mélodie", "ABCD"), ("Piano", "Piano électrique", "accords", "BCD"), ("Basse", "Doigts", "basse", "BCD"),
                       ("Marimba", "", "contre-chant", "BC"), ("Cordes synthé", "", "nappe", "CD")]),
    "mbalax": dict(tons=["Dm", "Em", "Gm", "Am"], mode="min", pc=[0, 6, 0, 6], pr=[0, 3, 0, 6], ryt="mbalax", basse="mbalax", acc="ostinato",
                   voix=[("Guitare", "Électrique claire", "mélodie", "ABCD"), ("Xalam", "", "ostinato", "ABCD"), ("Basse", "Doigts", "basse", "BCD"),
                         ("Marimba", "", "contre-chant", "BC"), ("Cordes synthé", "", "nappe", "CD")]),
    "amapiano": dict(tons=["Am", "Dm", "Em", "Gm"], mode="min", pc=[0, 5, 2, 6], pr=[5, 6, 0, 0], ryt="afro", basse="amapiano", acc="piano",
                     voix=[("Piano", "Brillant", "mélodie", "ABCD"), ("Basse synthé", "808 courte", "basse", "BCD"), ("Orgue", "", "accords", "BCD"),
                           ("Marimba", "", "contre-chant", "BC"), ("Synthé (nappe)", "", "nappe", "CD")]),
    "hiphop": dict(tons=["Am", "Dm", "Gm", "Cm"], mode="min", pc=[0, 3, 0, 6], pr=[0, 5, 3, 6], ryt="drill", basse="hiphop", acc="stab",
                   voix=[("Piano", "Classique", "mélodie", "ABCD"), ("Basse", "Synthé", "basse", "BCD"), ("Vibraphone", "", "contre-chant", "BC"), ("Cordes synthé", "", "nappe", "CD")]),
    "rnb": dict(tons=["Dm", "Gm", "Am", "Em"], mode="min", pc=[0, 5, 3, 6], pr=[3, 6, 0, 0], ryt="afro", basse="rnb", acc="long",
                voix=[("Piano", "Piano électrique", "mélodie", "ABCD"), ("Guitare", "Nylon", "accords", "BCD"), ("Basse", "Synthé", "basse", "BCD"),
                      ("Vibraphone", "", "contre-chant", "BC"), ("Cordes synthé", "", "nappe", "CD")]),
    "pop": dict(tons=["C", "G", "D", "F"], mode="maj", pc=[0, 4, 5, 3], pr=[3, 0, 4, 5], ryt="afro", basse="pop", acc="strum",
                voix=[("Piano", "Brillant", "mélodie", "ABCD"), ("Guitare", "Acier", "accords", "BCD"), ("Basse", "Doigts", "basse", "BCD"),
                      ("Violon", "", "contre-chant", "BC"), ("Cordes (nappe)", "", "nappe", "CD")]),
    "rock": dict(tons=["G", "D", "C", "F"], mode="maj", pc=[0, 3, 4, 3], pr=[0, 4, 5, 3], ryt="rock", basse="rock", acc="power",
                 voix=[("Guitare électrique", "", "mélodie", "ABCD"), ("Orgue", "", "accords", "BCD"), ("Basse", "Doigts", "basse", "BCD"), ("Cordes synthé", "", "nappe", "CD")]),
    "blues": dict(tons=["G", "C", "D", "F"], mode="maj", pc=[0, 3, 0, 4], pr=[0, 3, 4, 0], ryt="rock", basse="blues", acc="shuffle",
                  voix=[("Guitare", "Électrique claire", "mélodie", "ABCD"), ("Piano", "Classique", "accords", "BCD"), ("Basse", "Doigts", "basse", "BCD"),
                        ("Saxophone", "", "contre-chant", "BC"), ("Orgue", "", "nappe", "CD")]),
    "ballade": dict(tons=["C", "G", "F", "D"], mode="maj", pc=[0, 4, 5, 3], pr=[3, 0, 4, 5], ryt="ballade", basse="ballade", acc="arp",
                    voix=[("Piano", "Doux", "mélodie", "ABCD"), ("Guitare", "Nylon", "accords", "BCD"), ("Basse", "Doigts", "basse", "CD"),
                          ("Violon", "", "contre-chant", "C"), ("Cordes (nappe)", "", "nappe", "CD")]),
}
_GAB_SECTIONS = [("A", "Intro", 4, "douce"), ("B", "Couplet", 8, "moyenne"), ("C", "Refrain", 8, "forte"), ("D", "Pont", 4, "moyenne")]
_GAB_ORDRE = ["A", "B", "C", "B", "C", "D", "C"]
_GAB_RYTHMES = {
    "drill": [[3, 1, 4, 3, 1, 4], [2, 2, 4, 2, 2, 4], [4, 2, 2, 4, 4]],
    "afro": [[3, 3, 2, 3, 3, 2], [2, 1, 3, 2, 3, 3, 2], [3, 1, 2, 2, 3, 3, 2]],
    "mbalax": [[2, 1, 1, 2, 2, 2, 2, 2, 2], [1, 1, 2, 1, 1, 2, 2, 2, 2, 2], [3, 1, 2, 2, 3, 1, 2, 2]],
    "rock": [[2, 2, 2, 2, 2, 2, 2, 2], [3, 1, 2, 2, 3, 1, 2, 2], [2, 2, 4, 2, 2, 4]],
    "ballade": [[4, 2, 2, 4, 4], [2, 2, 4, 4, 4], [6, 2, 4, 4]],
}


def _gab_famille(style):
    s = str(style or "").lower()
    if s.startswith("hybride"):
        s = s.split(":", 1)[-1].split("+")[0].strip()
    for mots, f in ((("drill", "trap"), "drill"), (("mbalax",), "mbalax"), (("amapiano",), "amapiano"), (("hip-hop", "hip hop", "rap"), "hiphop"),
                    (("r&b", "soul", "rnb"), "rnb"), (("blues",), "blues"), (("ballade",), "ballade"), (("rock",), "rock"), (("afro",), "afro")):
        if any(m in s for m in mots):
            return f
    return "pop" if s.startswith("pop") else "afro"


def _gab_note(tonique, deg, oct_t):
    """Note ABC du degré `deg` (0 = tonique, peut être négatif ou > 6) de la gamme de la tonalité ; oct_t = octave (en C-based) de la tonique.
    L'armure de la tonalité (K:) fait le reste : aucune altération à écrire."""
    t0 = _GAB_LETTRES.index(tonique[0])
    p = t0 + deg
    lettre, o = _GAB_LETTRES[p % 7], oct_t + p // 7
    if o >= 5:
        return lettre.lower() + "'" * (o - 5)
    return lettre + "," * (4 - o)


def _gab_bar16(items, tonique, oct_t):
    """Comme _gab_bar mais les durées sont en doubles-croches (somme 16) : les notes tombent sur les pas de 16 des motifs de batterie."""
    def dur(du):
        return "/2" if du == 1 else (str(du // 2) if du % 2 == 0 else f"{du}/2")
    out = []
    for d, du in items:
        out.append(f"z{dur(du)}" if d is None else f"{_gab_note(tonique, d, oct_t)}{dur(du)}")
    return " ".join(out)


def _gab_bar(items, tonique, oct_t):
    """items : liste de (degré | None | liste de degrés = accord, durée en croches) ; la somme des durées doit faire 8."""
    out = []
    for d, du in items:
        if d is None:
            out.append(f"z{du}")
        elif isinstance(d, (list, tuple)):
            out.append("[" + "".join(_gab_note(tonique, x, oct_t) for x in d) + f"]{du}")
        else:
            out.append(f"{_gab_note(tonique, d, oct_t)}{du}")
    return " ".join(out)


def _gab_hook(rd, fam):
    """Motif d'accroche de 2 mesures : liste de (degré, durée) sur 16 croches, gamme pentatonique du mode."""
    pent = _GAB_PENTA[_GAB_FAM[fam]["mode"]]
    ryt = rd.choice([r for r in _GAB_RYTHMES.get(_GAB_FAM[fam]["ryt"], _GAB_RYTHMES["afro"]) if sum(r) == 16] or [[4, 4, 4, 4]])
    k = rd.randrange(len(pent))
    notes = []
    for du in ryt:
        k = max(0, min(len(pent) - 1, k + rd.choice([-2, -1, -1, 0, 1, 1, 2])))
        notes.append((pent[k], du))
    notes[-1] = (rd.choice([0, 4, 7]), notes[-1][1])       # la phrase retombe sur la tonique ou la quinte
    if fam == "drill" and HOOK_AERE:       # drill : une accroche clairsemée, avec au moins un vide par mesure (la basse et la voix remplissent les trous)
        aere = []
        for i, (d_, du_) in enumerate(notes):
            if i < len(notes) - 1 and du_ >= 3 and (len(aere) % 2 == 0 or du_ >= 4):
                aere += [(d_, du_ - 1), (None, 1)]
            else:
                aere.append((d_, du_))
        notes = aere
    return notes


def _gab_deux_mesures(notes):
    """Découpe une liste (degré, durée) de 16 croches en 2 mesures de 8."""
    m1, m2, tot = [], [], 0
    for d, du in notes:
        if tot + du <= 8:
            m1.append((d, du))
        elif tot < 8:
            m1.append((d, 8 - tot))
            m2.append((d, tot + du - 8))
        else:
            m2.append((d, du))
        tot += du
    return m1, m2


def _gab_basse(motif, b, r):
    """Une mesure de basse (liste (degré, durée)) pour la mesure b de la phrase, sur la racine r."""
    q = b % 4
    if motif == "drill":
        return [(r, 6), (r, 2)] if q == 0 else [(r, 5), (r - 1 if r > 0 else r + 2, 3)] if q == 3 else [(r, 8)]
    if motif == "mbalax":
        return [(r, 2), (None, 1), (r, 1), (r, 2), (None, 1), (r + 4, 1)]
    if motif == "amapiano":       # basse de « log drum » : notes courtes, syncopées, avec saut d'octave
        return [(r, 2), (None, 1), (r, 1), (r + 7, 1), (None, 1), (r, 2)] if q % 2 == 0 else [(r, 3), (r + 7, 1), (None, 2), (r + 4, 2)]
    if motif == "hiphop":
        return [(r, 3), (None, 1), (r, 2), (None, 2)] if q % 2 == 0 else [(r, 3), (None, 1), (r, 1), (r + 4, 1), (None, 2)]
    if motif == "rnb":
        return [(r, 5), (None, 1), (r + 4, 2)] if q % 2 == 0 else [(r, 3), (r + 4, 3), (r, 2)]
    if motif == "pop":
        return [(r, 2), (r, 2), (r + 4, 2), (r, 2)]
    if motif == "rock":
        return [(r, 1)] * 8
    if motif == "blues":
        return [(r, 2), (r + 2, 2), (r + 4, 2), (r + 5, 2)] if q % 2 == 0 else [(r, 2), (r + 2, 2), (r + 4, 2), (r + 2, 2)]
    if motif == "ballade":
        return [(r, 8)] if q % 2 == 0 else [(r, 4), (r + 4, 4)]
    return [(r, 3), (r, 3), (r + 4, 2)] if b % 2 == 0 else [(r, 3), (None, 1), (r, 2), (r + 4, 2)]       # afro


# Identité de la chanson : à chaque composition, progression d'accords et lignes de basse tirées dans des réserves, pour que deux chansons du même genre ne partagent pas le même air.
_GAB_PC_MIN = [[0, 5, 0, 6], [0, 0, 5, 6], [0, 2, 5, 6], [0, 6, 5, 6], [0, 3, 5, 6], [0, 5, 2, 6], [0, 3, 0, 6]]
_GAB_PR_MIN = [[5, 6, 0, 0], [0, 5, 6, 0], [5, 2, 6, 0], [2, 6, 0, 0], [0, 6, 5, 6], [3, 5, 6, 0], [5, 6, 2, 0]]
_GAB_PC_MAJ = [[0, 4, 5, 3], [0, 5, 3, 4], [0, 3, 0, 4], [0, 2, 3, 4], [0, 4, 3, 4], [0, 5, 1, 4]]
_GAB_PR_MAJ = [[3, 0, 4, 5], [0, 4, 5, 3], [5, 3, 0, 4], [3, 4, 0, 0], [3, 4, 5, 0], [0, 3, 5, 4]]
_GAB_CELLULES = {    # famille -> cellules de basse d'une mesure de 8 croches : (décalage de degré par rapport à l'accord, durée) ; None = silence
    "drill": [[(0, 5), (0, 1), (None, 2)], [(0, 3), (0, 1), (None, 1), (0, 3)], [(0, 4), (0, 1), (None, 1), (0, 1), (None, 1)], [(0, 2), (0, 1), (None, 1), (0, 4)],
              [(0, 8)], [(0, 6), (0, 2)], [(0, 4), (0, 4)], [(0, 5), (None, 1), (0, 2)], [(0, 3), (0, 5)], [(0, 6), (None, 1), (0, 1)],
              [(0, 2), (0, 6)], [(0, 4), (None, 1), (0, 3)], [(0, 7), (None, 1)], [(0, 3), (None, 1), (0, 4)]],
    "drill_melo": [[(0, 3), (None, 1), (0, 2), (2, 2)], [(0, 4), (None, 1), (0, 1), (-1, 2)], [(0, 1), (None, 1), (0, 2), (None, 2), (0, 1), (4, 1)],
                   [(0, 3), (None, 1), (-3, 2), (0, 2)], [(0, 2), (None, 2), (-1, 2), (0, 2)], [(0, 2), (2, 2), (4, 2), (2, 2)], [(0, 3), (2, 1), (4, 2), (3, 2)],
                   [(0, 2), (None, 1), (4, 1), (3, 2), (2, 2)]],
    "hiphop": [[(0, 3), (None, 1), (0, 2), (None, 2)], [(0, 3), (None, 1), (0, 1), (4, 1), (None, 2)], [(0, 2), (None, 2), (0, 2), (-1, 2)], [(0, 1), (None, 2), (0, 1), (0, 2), (None, 2)],
               [(0, 4), (None, 1), (0, 1), (2, 2)], [(0, 2), (4, 1), (None, 1), (0, 4)], [(0, 6), (None, 2)]],
    "amapiano": [[(0, 2), (None, 1), (0, 1), (7, 1), (None, 1), (0, 2)], [(0, 3), (7, 1), (None, 2), (4, 2)], [(0, 1), (None, 1), (0, 2), (7, 2), (None, 2)], [(0, 2), (None, 2), (4, 2), (0, 2)],
                 [(0, 3), (None, 1), (0, 1), (-3, 3)], [(0, 1), (7, 1), (0, 1), (None, 1), (4, 2), (None, 2)]],
    "afro": [[(0, 3), (0, 3), (4, 2)], [(0, 3), (None, 1), (0, 2), (4, 2)], [(0, 2), (None, 1), (0, 1), (0, 2), (2, 2)], [(0, 1), (None, 1), (0, 2), (4, 1), (None, 1), (0, 2)],
             [(0, 4), (4, 2), (2, 2)], [(0, 2), (4, 2), (0, 2), (-3, 2)], [(0, 3), (2, 1), (4, 2), (None, 2)]],
    "mbalax": [[(0, 2), (None, 1), (0, 1), (0, 2), (None, 1), (4, 1)], [(0, 1), (None, 1), (0, 2), (None, 1), (0, 1), (4, 2)], [(0, 3), (None, 1), (0, 1), (-3, 1), (None, 1), (0, 1)],
               [(0, 2), (4, 1), (None, 1), (0, 2), (None, 2)], [(0, 1), (0, 1), (None, 1), (0, 2), (4, 1), (None, 1), (2, 1)]],
    "rnb": [[(0, 5), (None, 1), (4, 2)], [(0, 3), (4, 3), (0, 2)], [(0, 2), (None, 2), (0, 2), (2, 2)], [(0, 4), (None, 1), (-3, 1), (0, 2)], [(0, 1), (None, 1), (0, 3), (4, 1), (None, 2)]],
}


def _gab_identite(rd, fam, mode, melodique=False):
    """Tire l'identité de la chanson : progressions d'accords et cellules de basse (couplet / refrain)."""
    F = _GAB_FAM[fam]
    ident = {"pc": F["pc"], "pr": F["pr"], "cel": None}
    if fam not in ("blues", "mbalax"):
        ident["pc"] = rd.choice(_GAB_PC_MIN if mode == "min" else _GAB_PC_MAJ)
        ident["pr"] = rd.choice(_GAB_PR_MIN if mode == "min" else _GAB_PR_MAJ)
    elif fam == "mbalax":
        ident["pc"] = rd.choice([[0, 6, 0, 6], [0, 6, 0, 3], [0, 0, 6, 6], [0, 5, 0, 6]])
        ident["pr"] = rd.choice([[0, 3, 0, 6], [0, 6, 3, 0], [5, 6, 0, 0], [0, 3, 6, 6]])
    pool = _GAB_CELLULES.get("drill_melo" if (melodique and fam == "drill") else fam)
    if pool:
        cc, cr = rd.sample(pool, 3), rd.sample(pool, 3)
        ident["cel"] = {"couplet": cc, "refrain": cr}
    return ident


def _gab_basse_ident(ident, typ, b, r):
    """Mesure de basse de l'identité de la chanson (typ : couplet / refrain) pour la mesure b, accord de racine r."""
    c3 = ident["cel"]["refrain" if typ == "refrain" else "couplet"]
    k = [0, 0, 1, 0, 0, 0, 1, 2][b % 8]
    return [((r + (o + 7 if o < 0 else o)) if o is not None else None, d) for o, d in c3[k]]       # pas sous la tonique : le grave reste lisible



# ------------------------------------------------------------------ « poche » de drill : kick, caisse claire, charleston et 808 écrits ENSEMBLE sur 2 mesures
# D'après les guides de production drill : charleston en tresillo 3+3+2 (pas 1, 4, 7, 9, 12, 15) ; caisse claire sur le temps 3 puis décalée sur le temps 4 de la 2e mesure ;
# grosse caisse syncopée ; la 808 DOUBLE le motif de la grosse caisse (mêmes attaques, sur la fondamentale), notes tenues jusqu'à la suivante, glissé de fin de phrase.
_DRILL_POCHES = [
    {"k1": [0, 10], "k2": [0, 6, 10], "s1": [8], "s2": [12], "g2": [14]},
    {"k1": [0, 6, 12], "k2": [0, 2, 10], "s1": [8], "s2": [8], "g2": [15]},
    {"k1": [0, 7, 10], "k2": [0, 3, 6, 10], "s1": [8], "s2": [12], "g2": [6]},
    {"k1": [0, 11], "k2": [0, 5, 11, 14], "s1": [8], "s2": [8], "g2": [14]},
    {"k1": [0, 4, 10], "k2": [0, 6, 10, 13], "s1": [8], "s2": [12], "g2": [15]},
    {"k1": [0, 8], "k2": [0, 6, 11], "s1": [8], "s2": [8], "g2": [13]},
    {"k1": [0, 5, 11], "k2": [0, 8, 14], "s1": [8], "s2": [12], "g2": [10]},
    {"k1": [0, 3, 10], "k2": [0, 6, 12], "s1": [8], "s2": [12], "g2": [15]},
]
_DRILL_HAT = [0, 3, 6, 8, 11, 14]
_DRILL_HATS = [[0, 3, 6, 8, 11, 14], [0, 3, 6, 8, 11, 14], [0, 2, 4, 6, 8, 11, 14], [0, 3, 6, 8, 10, 12, 14], [0, 2, 6, 8, 11, 14]]       # grilles de charleston : tresillo (le plus fréquent) et quelques variantes

import threading as _thr
_PFL = _thr.local()          # profil de la chanson gabarit en cours de fabrication (un par fil d'exécution)


def _pf(cle, defaut=None):
    return (getattr(_PFL, "pf", None) or {}).get(cle, defaut)


def _gab_profil(rd):
    """Profil tiré au hasard pour une chanson drill gabarit : chaque chanson a sa propre structure, ses accords, l'entrée et la montée de sa basse, la densité de ses hi-hats et ses instruments."""
    return {
        "ordre": rd.choice([["A", "B", "C", "B", "C", "D", "C"], ["A", "B", "C", "B", "C", "D", "C"], ["A", "C", "B", "C", "B", "D", "C"], ["A", "B", "C", "D", "B", "C", "C"],
                            ["A", "B", "B", "C", "D", "C", "C"], ["A", "B", "C", "B", "D", "C", "C"]]),
        "pc": rd.choice(["xx", "xx", "alt", "trois", "va"]),
        "pr": rd.choice(["std", "std", "dec", "mont", "fin"]),
        "hat": rd.choice(_DRILL_HATS),
        "dens": rd.choice([0, 1, 1, 2, 2]),
        "entree": rd.choice([6, 8, 8, 10]),
        "montee": rd.choice(["montee", "montee", "octave", "tierce"]),
        "q2": rd.choice(["tenue", "tenue", "coupe"]),
        "lead": rd.choice([("Piano", "Doux"), ("Piano", "Doux"), ("Piano", "Classique"), ("Boîte à musique", "")]),
        "contre": rd.choice(["Cloches", "Cloches", "Boîte à musique", "Vibraphone"]),
        "nappe": rd.choice(["Cordes synthé", "Cordes synthé", "Synthé (nappe)"]),
        "pause": rd.choice(["pont", "couplet_debut", "couplet_fin", "pont+debut", "pont+fin", "aucune"]),          # où la basse (et le pad qui la double) se tait : dans les drills de référence elle joue 56 à 88 % des mesures
    }


def _poche_808(ks):
    """Pas de la 808 pour une mesure : les attaques de grosse caisse, en gardant au moins 3 pas entre deux notes."""
    out = []
    for k in ks:
        if not out or k - out[-1] >= 3:
            out.append(k)
    return out


def _grille(pas, car="X", n=16):
    return "".join(car if i in pas else "." for i in range(n))


_AFRO_POCHES = [     # afrobeats : grosse caisse courte et nette ; la basse suit la grosse caisse, syncopée, avec des anticipations (« n » = racine de la mesure suivante, « 5 » = quinte)
    {"k1": [0, 6, 10], "k2": [0, 6, 10, 14], "s1": [4, 12], "s2": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14],
     "p1": {"rim": "x..x..x.x..x..x."}, "p2": {"rim": "x..x..x.x..x.x.x"}, "plus": {"shaker": "xxxxxxxxxxxxxxxx", "conga_high": "..x..x....x..x.."},
     "bass1": [(0, 3, 0), (6, 2, 0), (10, 3, 0), (14, 2, "n")], "bass2": [(0, 3, 0), (6, 2, "5"), (10, 2, 0), (13, 1, 0), (14, 2, "n")]},
    {"k1": [0, 3, 10], "k2": [0, 3, 8, 11], "s1": [4, 12], "s2": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14],
     "p1": {"rim": "x..x..x.x..x..x."}, "p2": {"rim": "x..x..x.x..x..x."}, "plus": {"shaker": "xxxxxxxxxxxxxxxx", "cowbell": "x..x..x.x..x..x."},
     "bass1": [(0, 2, 0), (3, 2, 0), (10, 3, 0), (14, 2, "n")], "bass2": [(0, 2, 0), (3, 2, 0), (8, 2, "5"), (11, 3, 0), (15, 1, "n")]},
    {"k1": [0, 5, 8, 11], "k2": [0, 5, 8, 14], "s1": [4, 12], "s2": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14],
     "p1": {"rim": "..x..x..x..x..x."}, "p2": {"rim": "..x..x..x..x..x."}, "plus": {"shaker": "xxxxxxxxxxxxxxxx", "conga_low": "..x...x...x...x."},
     "bass1": [(0, 3, 0), (5, 2, 0), (8, 3, 0), (11, 3, 0), (15, 1, "n")], "bass2": [(0, 3, 0), (5, 2, "5"), (8, 3, 0), (14, 2, "n")]},
]
_MBALAX_POCHES = [   # mbalax : la basse joue le rôle du « tulli » (grosse caisse soliste du sabar) : elle suit la grosse caisse et anticipe les temps forts ; sabar et tama dialoguent au-dessus
    {"k1": [0, 6, 8, 14], "k2": [0, 6, 8, 11, 14], "s1": [4, 12], "s2": [4, 12], "g": [7, 15], "hat": [0, 2, 4, 6, 8, 10, 12, 14],
     "p1": {"sabar": "x.xx.xx.x.xx.xx.", "tama": "..x.......x..x.."}, "p2": {"sabar": "x.xx.xx.x.xx.x.x", "tama": "..x...x...x..x.."},
     "plus": {"djembe_basse": "X.....X.X.....X.", "shaker": "oooooooooooooooo"},
     "bass1": [(0, 2, 0), (5, 1, "5"), (6, 2, 0), (8, 2, 0), (13, 1, "5"), (14, 2, 0)], "bass2": [(0, 2, 0), (5, 1, "5"), (6, 2, 0), (8, 2, 0), (11, 2, 0), (14, 1, 0), (15, 1, "n")]},
    {"k1": [0, 3, 6, 10, 14], "k2": [0, 3, 6, 10, 12], "s1": [4, 12], "s2": [4, 12], "g": [7, 15], "hat": [0, 2, 4, 6, 8, 10, 12, 14],
     "p1": {"sabar": "x..x.xx.x..x.xx.", "djembe": "..x...x...x....."}, "p2": {"sabar": "x..x.xx.x..x.x.x", "djembe": "..x...x...x...x."},
     "plus": {"tama": "x...x...x...x...", "shaker": "oooooooooooooooo"},
     "bass1": [(0, 2, 0), (3, 2, 0), (6, 2, "5"), (10, 2, 0), (14, 1, 0), (15, 1, "n")], "bass2": [(0, 2, 0), (3, 2, 0), (6, 2, 0), (10, 2, "5"), (12, 2, 0), (15, 1, "n")]},
]
_POCHES_FAM = {"drill": _DRILL_POCHES, "afro": _AFRO_POCHES, "mbalax": _MBALAX_POCHES}
_H8 = [0, 2, 4, 6, 8, 10, 12, 14]
_AUTRES_POCHES = {
    # amapiano : kick doux sur chaque temps, shaker en doubles-croches, rim aux pas 4, 7, 11, 15, « log drum » (basse percussive mélodique) autour du temps ; son punch vient du glissé
    "amapiano": [
        {"k1": [0, 4, 8, 12], "k2": [0, 4, 8, 12], "kick_car": "x", "s1": [], "s2": [], "hat": [2, 6, 10, 14], "p1": {"rim": "...x..x...x...x.", "shaker": "xoxoxoxoxoxoxoxo"}, "p2": {"rim": "...x..x...x...xx", "shaker": "xoxoxoxoxoxoxoxo"},
         "plus": {"clap": "....o.......X...", "conga_high": "..x..x...x..x..."},
         "bass1": [(0, 2, 0), (3, 2, "o"), (7, 2, "5"), (10, 2, 0), (13, 2, "t")], "bass2": [(0, 2, 0), (3, 2, 0), (7, 2, "o"), (10, 2, "5"), (13, 2, "n")]},
        {"k1": [0, 4, 8, 12], "k2": [0, 4, 8, 12, 15], "kick_car": "x", "s1": [], "s2": [], "hat": [2, 6, 10, 14], "p1": {"rim": "..x..x...x..x...", "shaker": "xoxoxoxoxoxoxoxo"}, "p2": {"rim": "..x..x...x..x.x.", "shaker": "xoxoxoxoxoxoxoxo"},
         "plus": {"clap": "....o.......X...", "cowbell": "x..x..x.x..x..x."},
         "bass1": [(0, 3, 0), (4, 2, "o"), (8, 2, "5"), (11, 3, 0)], "bass2": [(0, 3, 0), (4, 2, 0), (8, 2, "o"), (11, 2, "5"), (14, 2, "n")]},
    ],
    # hip-hop boom bap : caisse claire sur 2 et 4, grosse caisse aux 1re, 4e et 6e croches ; la basse suit la grosse caisse (racine - quinte) ou groupe les croches en 3+3+2
    "hiphop": [
        {"k1": [0, 6, 10], "k2": [0, 6, 10], "s1": [4, 12], "s2": [4, 12], "hat": _H8, "p1": {}, "p2": {"hat_open": "..............x."}, "plus": {"clap": "....x.......x..."},
         "bass1": [(0, 5, 0), (6, 3, 0), (10, 4, "5")], "bass2": [(0, 5, 0), (6, 3, "5"), (10, 4, 0)]},
        {"k1": [0, 3, 10], "k2": [0, 3, 6, 10], "s1": [4, 12], "s2": [4, 12], "g": [15], "hat": _H8, "p1": {}, "p2": {}, "plus": {"clap": "....x.......x..."},
         "bass1": [(0, 3, 0), (3, 3, 0), (10, 4, "5")], "bass2": [(0, 3, 0), (6, 3, 0), (12, 4, "n")]},
    ],
    # R&B / soul : kick espacé, caisse claire sur 2 et 4 avec notes fantômes ; basse en notes longues qui glissent vers l'accord suivant
    "rnb": [
        {"k1": [0, 10], "k2": [0, 7, 10], "s1": [4, 12], "s2": [4, 12], "g": [7, 15], "hat": _H8, "p1": {}, "p2": {}, "plus": {"shaker": "oooooooooooooooo"},
         "bass1": [(0, 6, 0), (10, 4, "5"), (14, 2, "n")], "bass2": [(0, 6, 0), (7, 3, 0), (10, 4, 0), (14, 2, "n")]},
        {"k1": [0, 6, 10], "k2": [0, 10], "s1": [4, 12], "s2": [4, 12], "g": [14], "hat": _H8, "p1": {"rim": "..x...x...x...x."}, "p2": {"rim": "..x...x...x...x."}, "plus": {"shaker": "oooooooooooooooo"},
         "bass1": [(0, 5, 0), (6, 3, "5"), (10, 4, 0)], "bass2": [(0, 8, 0), (10, 4, "5"), (14, 2, "n")]},
    ],
    # pop : grosse caisse sur 1 et 3, caisse claire sur 2 et 4, croches au charleston ; basse racine-quinte ou croches régulières
    "pop": [
        {"k1": [0, 8], "k2": [0, 8, 10], "s1": [4, 12], "s2": [4, 12], "hat": _H8, "p1": {}, "p2": {}, "plus": {"tambourin": "x.x.x.x.x.x.x.x.", "hat_open": "..x...x...x...x."},
         "bass1": [(0, 4, 0), (4, 4, "5"), (8, 4, 0), (12, 4, "5")], "bass2": [(0, 4, 0), (4, 4, "5"), (8, 2, 0), (10, 2, 0), (12, 4, "n")]},
        {"k1": [0, 8], "k2": [0, 6, 8], "s1": [4, 12], "s2": [4, 12], "hat": _H8, "p1": {}, "p2": {}, "plus": {"clap": "....x.......x...", "hat_open": "..x...x...x...x."},
         "bass1": [(i * 2, 2, 0) for i in range(8)], "bass2": [(i * 2, 2, ("5" if i == 6 else 0)) for i in range(8)]},
    ],
    # pop-rock : mêmes appuis, charleston plus dur, basse en croches droites
    "rock": [
        {"k1": [0, 8], "k2": [0, 6, 8], "s1": [4, 12], "s2": [4, 12], "hat": _H8, "p1": {}, "p2": {}, "plus": {"crash": "X...............", "tom_low": "..............x."},
         "bass1": [(i * 2, 2, 0) for i in range(8)], "bass2": [(i * 2, 2, ("5" if i == 7 else 0)) for i in range(8)]},
    ],
    # pop-ballade : très peu de grosse caisse, rim sur 2 et 4 ; basse en notes tenues
    "ballade": [
        {"k1": [0], "k2": [0, 10], "s1": [4, 12], "s2": [4, 12], "hat": [0, 4, 8, 12], "p1": {}, "p2": {}, "plus": {"tom": "..........o....."},
         "bass1": [(0, 8, 0), (8, 8, "5")], "bass2": [(0, 6, 0), (8, 4, "5"), (12, 4, "n")]},
    ],
    # pop-blues : basse qui marche (racine - tierce - quinte - tierce), ride en croches
    "blues": [
        {"k1": [0, 10], "k2": [0, 10], "s1": [4, 12], "s2": [4, 12], "hat": _H8, "p1": {"ride": "x.x.x.x.x.x.x.x."}, "p2": {"ride": "x.x.x.x.x.x.x.x."}, "plus": {"hat_pedal": "....x.......x..."},
         "bass1": [(0, 4, 0), (4, 4, "t"), (8, 4, "5"), (12, 4, "t")], "bass2": [(0, 4, 0), (4, 4, "t"), (8, 4, "5"), (12, 4, "n")]},
    ],
}
_POCHES_FAM.update(_AUTRES_POCHES)


def _basse_explicite(po, b, r, r_suiv):
    """Mesure de basse (degré, durée en doubles-croches) écrite à la main pour la poche : suit la grosse caisse, avec silences, quintes et anticipations de la racine suivante."""
    def pli(x):
        return x - 7 if x % 7 >= 4 else x
    r, rs = pli(r), pli(r_suiv)
    items, pos = [], 0
    for st, du, kd in po["bass%d" % (1 if b % 2 == 0 else 2)]:
        if st > pos:
            items.append((None, st - pos))
        items.append(((rs if kd == "n" else (r + 4 if kd == "5" else (r + 7 if kd == "o" else (r + 2 if kd == "t" else r)))), du))
        pos = st + du
    if pos < 16:
        items.append((None, 16 - pos))
    return items


def _poche_motifs(po, plein=False, fam="drill"):
    """Motifs de batterie (mesure 1, mesure 2) de la poche ; plein = version refrain (plus de charleston, charleston ouvert, clap sur la caisse claire)."""
    out = []
    if fam != "drill":
        for b in (1, 2):
            m = {"kick": _grille(po["k%d" % b], po.get("kick_car", "X")), "snare": "".join(("X" if i in po["s%d" % b] else ("o" if i in po.get("g", []) else ".")) for i in range(16)),
                 "hat": "".join(("x" if i in po["hat"] else ".") for i in range(16))}
            m.update(po.get("p%d" % b, {}))
            if plein:
                m.update(po.get("plus", {}))
                m["hat_open"] = _grille([14], "x")
            out.append(m)
        return out
    for b in (1, 2):
        k = po["k%d" % b]
        n808 = set(_poche_808(k))
        m = {"kick_sec": _grille(n808, "X"), "snare": _grille(po["s%d" % b], "X"),
             "hat": "".join(("x" if i in _pf("hat", _DRILL_HAT) else ("o" if plein else ".")) for i in range(16))}
        if HAT_VARIE:       # accents sur les appuis (1 et 3), notes fantômes plus douces au refrain, petit roulement de 2 doubles-croches juste avant la caisse claire principale de la 2e mesure
            h_ = [("X" if i in (0, 8) else "x") if i in _pf("hat", _DRILL_HAT) else ("o" if plein else ".") for i in range(16)]
            if b == 2 and po["s2"]:
                for j in (po["s2"][0] - 2, po["s2"][0] - 1):
                    if 0 <= j < 16 and h_[j] == ".":
                        h_[j] = "o"
            if HAT_DENSE:       # d'après l'analyse de 7 drills : le rythme est porté par les hi-hats ; mesure 1 calme (~10 notes), mesure 2 chargée (~15 notes, rafale avant la caisse claire)
                dens_ = _pf("dens", 2)          # 0 = clairsemé, 1 = normal, 2 = dense (le plus proche des drills de référence)
                fant_ = [1, 5, 9, 13] if b == 1 else [1, 2, 4, 5, 9, 10, 12, 13]
                if plein and b == 1:
                    fant_ = [1, 2, 4, 5, 9, 10, 12, 13]
                if dens_ == 1:
                    fant_ = [5, 13] if (b == 1 and not plein) else [1, 5, 9, 13]
                elif dens_ == 0:
                    fant_ = [] if not plein else [5, 13]
                for j in fant_:
                    if h_[j] == ".":
                        h_[j] = "o"
                if b == 2 and po["s2"] and dens_ >= 1:
                    for j in (po["s2"][0] - 3, po["s2"][0] - 2, po["s2"][0] - 1):
                        if 0 <= j < 16 and h_[j] in (".", "o") and j not in po["s2"]:
                            h_[j] = "x"
            m["hat"] = "".join(h_)
        fant = [x for x in k if x not in n808]
        if fant:
            m["kick"] = _grille(fant, "x")
        if b == 2 and po.get("g2"):
            m["snare"] = "".join(("X" if i in po["s2"] else ("o" if i in po["g2"] else ".")) for i in range(16))
        if HAT_DENSE and b == 2 and po["s2"]:       # un ou deux petits coups de caisse claire juste avant la caisse principale de la mesure 2
            sn_ = list(m["snare"])
            for j in (po["s2"][0] - 2, po["s2"][0] - 1):
                if 0 <= j < 16 and sn_[j] == ".":
                    sn_[j] = "o"
            m["snare"] = "".join(sn_)
        if plein:
            m["clap"] = _grille(po["s%d" % b], "x")
            m["hat_open"] = _grille([14], "x")
        out.append(m)
    return out


def _pas_depuis_accroche(hook):
    """Attaques de la 808 (pas de doubles-croches) pour les 2 mesures de l'accroche : la basse joue le RYTHME de l'accroche de la chanson (liste de (degré, durée en croches) sur 16 croches).
    Retourne [pas mesure 1, pas mesure 2] ; au plus 4 attaques par mesure (on enlève d'abord celles sur les contretemps faibles)."""
    ons, t = [], 0
    for d, du in hook:
        ons.append(t)
        t += du
    out = []
    for m in (0, 1):
        pas = [2 * (o - 8 * m) for o in ons if 8 * m <= o < 8 * m + 8]
        if 0 not in pas:
            pas = [0] + pas
        pas = [p_ for i, p_ in enumerate(pas) if i == 0 or p_ - pas[i - 1] >= 2]
        while len(pas) > 4:
            faibles = [p_ for p_ in pas if p_ % 4 == 2 and p_ != 0]
            pas.remove(faibles[-1] if faibles else pas[-1])
        out.append(pas)
    return out


def _basse_silhouette(po, b, r, r_suiv, style, typ="couplet", nb=8, pas_h=None):
    """Basse 808 de drill « en phrase de 4 mesures » (d'après les guides de production) : mesures 1 à 3 = une grosse fondamentale, un grand silence, parfois une seconde note ;
    mesure 4 = remplissage serré (octave / quinte / tierce puis quarte) qui retombe sur la racine suivante. Les kicks (qui suivent les attaques de la 808) renforcent ces notes.
    style = {"glisse": vrai/faux, "geste": "octave" | "quinte" | "tierce"} : avec glissés, les notes du remplissage s'enchaînent sans silence (la 808 glisse) ;
    sans glissé, un court silence les sépare : chaque note est frappée nette."""
    pas = list(pas_h[b % 2]) if pas_h else _poche_808(po["k%d" % (1 if b % 2 == 0 else 2)])
    q = b % 4
    if r % 7 >= 4:
        r -= 7
    rs = r_suiv - 7 if r_suiv % 7 >= 4 else r_suiv
    if BASSE_SIMPLE:
        # la basse suit juste les accords : UNE note longue par mesure sur la fondamentale ; le rythme vient des hi-hats et de la caisse claire.
        # Avec glissés : la note tient toute la mesure et glisse vers la racine suivante ; sans glissé : un tout petit silence avant la nouvelle racine.
        if typ == "couplet" and b == nb - 1:
            return [(r, 10), (None, 6)]
        if BASSE_CONTRASTE and typ in ("couplet", "refrain"):
            # d'après l'analyse de 7 drills : mesure 1 = racine tenue ; mesure 2 = la basse entre tard (temps 3) ; mesure 4 de la phrase = petite montée jusqu'à l'octave sur la 2e moitié
            if q == 1:
                e_ = int(_pf("entree", 8))
                return [(None, e_), (r, 16 - e_)]
            if q == 2 and _pf("q2", "tenue") == "coupe":
                return [(r, 12), (None, 4)]
            if q == 3:
                mt_ = _pf("montee", "montee")
                if mt_ == "octave":
                    return [(r, 10), (r + 7, 6)] if style.get("glisse") else [(r, 10), (None, 1), (r + 7, 5)]
                if mt_ == "tierce":
                    return [(r, 8), (r + 2, 4), (r + 4, 4)] if style.get("glisse") else [(r, 8), (r + 2, 3), (None, 1), (r + 4, 3), (None, 1)]
                if style.get("glisse"):
                    return [(r, 8), (r, 2), (r + 2, 2), (r + 4, 2), (r + 7, 2)]
                return [(r, 8), (r, 1), (None, 1), (r + 2, 1), (None, 1), (r + 4, 1), (None, 1), (r + 7, 1), (None, 1)]
        if style.get("glisse") or rs == r:
            return [(r, 16)]
        return [(r, 15), (None, 1)]
    if typ == "couplet" and b == nb - 1:
        return [(r, 10), (None, 6)]           # dernière mesure avant le refrain : une seule note tenue, puis le silence (la basse « coupe » avant le retour du refrain)
    if typ == "refrain" and q != 3:
        # refrain : 808 complète, elle double toutes les attaques de la grosse caisse ; à l'entrée du refrain, elle part de l'octave au-dessus et retombe sur la racine
        items, pos = [], 0
        for i, p_ in enumerate(pas):
            suiv = pas[i + 1] if i + 1 < len(pas) else 16
            du = suiv - p_
            if p_ > pos:
                items.append((None, p_ - pos))
            if b == 0 and i == 0 and du >= 6:
                if style.get("glisse"):
                    items += [(r + 7, 3), (r, du - 3)]
                else:
                    items += [(r + 7, 2), (None, 1), (r, du - 3)]
            else:
                items.append((r, du))
            pos = suiv
        return items
    if q == 3:
        k = pas[-3:] if len(pas) >= 3 else list(pas)
        geste = {"octave": [r, r + 7, r], "quinte": [r, r + 4, r + 4], "tierce": [r + 2, r + 3, r + 2]}.get(style.get("geste"), [r, r + 7, r])
        pitchs = [r] * (len(pas) - len(k)) + geste[len(geste) - len(k):]
        gardes = list(zip(pas, pitchs))
    else:
        if len(pas) >= 3 and q != 1:
            gardes = [(pas[0], r), (pas[-1], r)]
        elif len(pas) >= 2 and q == 1:
            gardes = [(pas[0], r), (pas[1], r)]
        else:
            gardes = [(pas[0], r)]
    items, pos = [], 0
    for i, (p_, h) in enumerate(gardes):
        if p_ > pos:
            items.append((None, p_ - pos))
        suiv = gardes[i + 1][0] if i + 1 < len(gardes) else 16
        du = suiv - p_
        if q != 3 and du > 8:
            du = 8 if i + 1 == len(gardes) else min(du, 10)         # le grand silence : la note ne tient pas toute la mesure
        pos = p_ + du
        suivant_h = gardes[i + 1][1] if i + 1 < len(gardes) else (rs if pos >= 16 else None)
        if (not style.get("glisse")) and suivant_h is not None and suivant_h != h and pos >= (suiv if i + 1 < len(gardes) else 16) and du >= 3:
            items.append((h, du - 1))                 # sans glissé : un court silence sépare les deux hauteurs
            items.append((None, 1))
        else:
            items.append((h, du))
    if pos < 16:
        items.append((None, 16 - pos))
    return items


def _basse_poche(po, b, r, r_suiv, ligne_fin, style=None, typ="couplet", nb=8, pas_h=None):
    """Mesure de basse 808 (liste (degré, durée en doubles-croches), somme 16) : la 808 double la grosse caisse de la poche, notes tenues jusqu'à la suivante.
    ligne_fin : dernière mesure d'une phrase : la dernière note s'allonge et glisse vers l'accord suivant."""
    if style:
        return _basse_silhouette(po, b, r, r_suiv, style, typ, nb, pas_h)
    pas = _poche_808(po["k%d" % (1 if b % 2 == 0 else 2)])
    if r % 7 >= 4:
        r -= 7           # la racine reste à portée de la tonique : pas de saut d'octave d'un accord à l'autre
    items = []
    if pas[0] > 0:
        items.append((None, pas[0]))
    for i, p_ in enumerate(pas):
        fin = pas[i + 1] if i + 1 < len(pas) else 16
        items.append((r, fin - p_))
    if ligne_fin and len(items) >= 1 and items[-1][0] is not None and items[-1][1] >= 4:
        pass       # le glissé vient du changement de racine à la mesure suivante (note tenue >= 1 temps, enchaînée sans silence)
    return items


def _gab_accords(motif, r, b):
    ch_ = [r, r + 2, r + 4]
    if motif == "strum":
        return [(ch_, 2), (None, 1), (ch_, 2), (None, 1), (ch_, 2)]
    if motif == "ostinato":
        return [(r, 1), (r + 2, 1), (r + 4, 1), (r + 2, 1)] * 2
    if motif == "piano":          # amapiano : dyades syncopées
        return [([r + 2, r + 4], 3), (None, 1), ([r + 2, r + 4], 2), ([r + 4, r + 7], 2)]
    if motif == "stab":
        return [(ch_, 3), (None, 1), (ch_, 2), (None, 2)] if b % 2 == 0 else [(None, 2), (ch_, 2), (None, 4)]
    if motif == "long":
        return [(ch_, 6), (None, 1), (ch_, 1)]
    if motif == "power":
        return [([r, r + 4], 1)] * 8
    if motif == "shuffle":
        return [(ch_, 3), (None, 1), (ch_, 3), (None, 1)]
    if motif == "arp":
        return [(r, 1), (r + 2, 1), (r + 4, 1), (r + 7, 1), (r + 4, 1), (r + 2, 1), (r + 4, 1), (r + 2, 1)]
    return [(ch_, 8)]


# ------------------------------------------------------------------ batterie « signature » : la batterie fait partie du thème de la chanson
# Chaque famille de style a plusieurs grooves écrits à la main (grilles de 16 doubles-croches) : un motif de couplet, un motif de refrain plus plein
# (la signature la plus reconnaissable), une variante qui respire, un remplissage de fin de phrase. Même format que les motifs de Miley.
_GR = {   # famille -> liste de (base, refrain+, variante)   ; chaque motif = {son: grille}
    "pop": [   # esprit « Shake It Off » : grosse caisse sur chaque temps, clap décalé qui répond à l'accroche, charleston ouvert à contretemps
        ({"kick": "X...X...X...X...", "clap": "....X.......X...", "hat": "x.x.x.x.x.x.x.x.", "hat_open": "..o...o...o...o."},
         {"clap": "....X..o....X.xo", "tambourin": "x.x.x.x.x.x.x.x.", "hat_open": "..x...x...x...x."}, {"kick": "X...X...X..xX...", "clap": "....X.......X.o."}),
        ({"kick": "X.....x.X.....x.", "snare": "....X.......X...", "hat": "xxxxxxxxxxxxxxxx", "clap": "....o.......o..."},
         {"clap": "....X.......X...", "hat_open": "..x...x...x...x.", "tambourin": "x.x.x.x.x.x.x.x."}, {"kick": "X.....x.X..x....", "snare": "....X.......X.o."})],
    "rock": [   # esprit « Roar » : pas martelés, toms qui scandent, caisse claire pleine sur 2 et 4
        ({"kick": "X.....X.X.......", "snare": "....X.......X...", "hat": "x.x.x.x.x.x.x.x."},
         {"kick": "X.x...X.X.x.X...", "tom_high": "..........o.o.x.", "hat": "X.x.X.x.X.x.X.x."}, {"kick": "X.....X.X..X....", "snare": "....X.......X..x"}),
        ({"kick": "X.......X.X.....", "snare": "....X.......X...", "ride": "x.x.x.x.x.x.x.x."},
         {"kick": "X..x....X.X.x...", "tom_low": "x...x...x...x...", "tom_high": "..x...x...x...x.", "crash": "X..............."}, {"kick": "X.......X.X..X..", "snare": "....X.......X.x."})],
    "blues": [({"kick": "X.....x...X.....", "snare": "....X.......X...", "ride": "x.x.x.x.x.x.x.x.", "hat_pedal": "....x.......x..."},
               {"snare": "....X.o.....X.o.", "ride": "X.x.X.x.X.x.X.x."}, {"kick": "X.....x...X..x..", "snare": "....X.......X..."})],
    "ballade": [({"kick": "X.......x.......", "rim": "....x.......x...", "hat": "x...x...x...x..."},
                 {"snare": "....X.......X...", "hat": "x.x.x.x.x.x.x.x.", "kick": "X.......x.x....."}, {"kick": "X.........x.....", "rim": "....x.......x.o."}),
                ({"kick": "X.......X.......", "rim": "....x.......x...", "shaker": "oooooooooooooooo"},
                 {"snare": "....X.......X...", "tom": "..........o.o...", "kick": "X.....x.X......."}, {"kick": "X.......X.x.....", "rim": "....x.......x..."})],
    "hiphop": [({"kick": "X.....x...x.....", "snare": "....X.......X...", "hat": "x.x.x.x.x.x.x.xo"},
                {"kick": "X.....x..xx.....", "hat_open": "..............x.", "clap": "....o.......o..."}, {"kick": "X.....x...x..x..", "snare": "....X.......X.o."}),
               ({"kick": "X..x..x...X.....", "snare": "....X.......X...", "hat": "x.xxx.x.x.xxx.x."},
                {"clap": "....X.......X...", "hat_open": "......x.......x."}, {"kick": "X..x..x...X..x..", "snare": "....X.......X.o."})],
    "rnb": [({"kick": "X.......x.x.....", "rim": "....X.......X...", "hat": "x.x.x.x.x.x.x.x.", "snare": "...o.......o...."},
             {"snare": "....X.......X...", "hat_open": "..............x.", "shaker": "oooooooooooooooo"}, {"kick": "X.......x.x..x..", "rim": "....X.......X.o.", "snare": "...o.......o...."}),
            ({"kick": "X.....x.....X...", "snare": "....X.......X...", "hat": "x.xxx.xxx.xxx.xx"},
             {"clap": "....X.......X...", "hat_open": "..x...x...x...x."}, {"kick": "X.....x.....X.x.", "snare": "....X.......X.o."})],
    "afro": [   # afrobeats : clave 3-3-2 au rim, kick syncopé, shaker continu
        ({"kick": "X.....x...x.....", "snare": "....X.......X...", "rim": "x..x..x.x..x..x.", "shaker": "ooooooooooooooo."},
         {"hat_open": "..x...x...x...x.", "clap": "....o.......o...", "conga_high": "..x..x....x..x.."}, {"kick": "X.....x...x..x..", "snare": "....X.......X.o."}),
        ({"kick": "X..x..X...x.....", "clap": "....X.......X...", "hat": "x.xxx.xxx.xxx.xx", "cowbell": "x..x..x.x..x..x."},
         {"snare": "....o.......o...", "shaker": "xxxxxxxxxxxxxxxx", "conga_low": "..x...x...x...x."}, {"kick": "X..x..X...x..x..", "clap": "....X.......X.o."})],
    "mbalax": [   # mbalax : tama/sabar au rim et aux toms, grosse caisse sautillante, caisse claire fantôme
        ({"kick": "X.....X.X.....X.", "snare": "....o..o....X..o", "sabar": "x.xx.xx.x.xx.xx.", "hat": "x.x.x.x.x.x.x.x."},
         {"tama": "..x.x...x.x....x", "djembe": "x.xx.x.xx.xx.x.x", "snare": "....X..o....X..o"}, {"kick": "X.....X.X..X..X.", "rim": "x.xx.xx.x.xx.x.x"}),
        ({"kick": "X..x..X...X.X...", "snare": "....X.......X..o", "djembe": "..x..x..x..x..x.", "shaker": "ooooooooooooooo."},
         {"tama": "x.x...x.x.x...x.", "sabar": "x.xx.xx.x.xx.xx.", "djembe_basse": "X.....X...X....."}, {"kick": "X..x..X...X.X.X.", "snare": "....X.o.....X..o"})],
    "amapiano": [({"kick": "X...X...X...X...", "clap": "....o.......X...", "shaker": "xoxoxoxoxoxoxoxo", "hat_open": "..x...x...x...x."},
                  {"rim": "..x....x..x....x", "conga_high": "..x..x...x..x...", "clap": "....X.......X..."}, {"kick": "X...X...X...X..x", "clap": "....o.......X.o.", "rim": "..x....x..x....."})],
    "drill": [   # drill : demi-temps (caisse sur le 3e temps), charleston en roulements, grosse caisse décalée
        ({"kick": "X.......x..X....", "snare": "........X.......", "hat": "x.x.x.x.x.x.xxxx"},
         {"hat": "x.xxx.xxx.xxx.xx", "rim": "......x.......x.", "kick": "X.....x.x..X..x."}, {"kick": "X.......x..X..x.", "snare": "........X.......", "hat": "xxx.x.x.xxx.xxxx"}),
        ({"kick": "X..x....x...X...", "snare": "........X.......", "hat": "x.x.x.x.x.x.x.x.", "hat_open": "..............x."},
         {"hat": "xxxxxxxxxxxxxxxx", "rim": "....o.......o...", "kick": "X..x..x.x...X.x."}, {"kick": "X..x....x..xX...", "snare": "........X.......", "clap": "........o......."})],
}
_GR_FILL = {   # remplissage de la dernière mesure d'une section (les toms descendent : aigu, médium, grave)
    "pop": {"clap": "........x.x.XXXX", "tom_high": "..............x.", "kick": "X...X...X.......", "splash": "...............x"},
    "rock": {"snare": "........x.x.....", "tom_high": "..........x.x...", "tom": "............x.x.", "tom_low": "..............XX", "kick": "X.....X........."},
    "blues": {"snare": "........x..xxXXX", "tom_low": "..............xX", "kick": "X..............."},
    "ballade": {"snare": "..............xx", "tom": "..........o.x...", "tom_low": "............o.xx", "kick": "X..............."},
    "hiphop": {"snare": "..........x.x.XX", "tom_low": "..............xX", "kick": "X.....x........."},
    "rnb": {"snare": "..............xX", "tom_low": "..............x.", "kick": "X..............."},
    "afro": {"snare": "..........x.xxXX", "tom_high": "........x.x.....", "tom": "............x.x.", "conga_high": "x.x.x.x........."},
    "mbalax": {"sabar": "x.xx.xx.xxxxXXXX", "tama": "........x.x.x...", "djembe_basse": "X.......X......."},
    "amapiano": {"snare": "..........x.x.XX", "rim": "..x..x..x..x....", "tom_low": "..............xX"},
    "drill": {"snare": "........o.o.xxXX", "hat": "xxxxxxxxxxxxxxxx", "tom_low": "..............xX", "kick": "X..............."},
}


def _fusion(a, b):
    """Superpose deux motifs : pour un même son, le plus fort de chaque pas l'emporte."""
    out = dict(a)
    for k, g in b.items():
        if k in out:
            out[k] = "".join(max(x, y, key=lambda c: ".oxX".index(c)) for x, y in zip(out[k], g))
        else:
            out[k] = g
    return out


def batterie_signature(plan, style, mb=4.0, poche=None):
    """{id_section: {"motif","variante","fin"}} : batterie signature du genre, un groove tiré au hasard par chanson, qui évolue de section en section.
    4/4 seulement (vide sinon). Intro : charleston/shaker/rim seuls ; couplet : le groove ; refrain : le groove plus plein ; pont : demi-temps ; outro : comme l'intro."""
    import random
    if abs(mb - 4) > 1e-6:
        return {}
    rd = random.SystemRandom()
    fam = _gab_famille(style)
    base, plus, var = rd.choice(_GR.get(fam) or _GR["afro"])
    fill = _GR_FILL.get(fam, _GR_FILL["afro"])
    if poche is not None:
        m1, m2 = _poche_motifs(poche, False, fam)
        p1, p2 = _poche_motifs(poche, True, fam)
        leg = {"hat": "x.x.x.x.x.x.x.x.", "kick": "X..............."} if fam == "drill" else dict(poche.get("p1", {}), hat="x.x.x.x.x.x.x.x.", kick="X...............")
        out = {}
        for s in plan["sections"]:
            t = type_section(s)
            if t in ("intro", "outro"):
                e = {"motif": leg}
            elif t == "pont":
                e = {"motif": ({"kick_sec": "X.......", "snare": "........X.......", "hat": "x...x...x...x..."} if fam == "drill" else
                               {"kick": "X.......X.......", "snare": "........X.......", "hat": "x...x...x...x..."}), "fin": fill}
            elif t == "refrain":
                e = {"motif": p1, "variante": p2, "fin": fill}
            else:
                e = {"motif": m1, "variante": m2, "fin": fill}
            out[s["id"]] = e
        return motifs_propres(out, plan, mb, 4)
    leger = {k: g for k, g in base.items() if k in ("hat", "hat_open", "shaker", "rim", "ride", "tambourin", "cowbell", "conga_high")} or {"hat": "x.x.x.x.x.x.x.x."}
    leger = dict(leger, kick="X.......X.......") if fam not in ("drill",) else dict(leger, kick="X...............")
    pont = {"kick": "X.......X.......", "snare": "........X.......", "ride": "x...x...x...x..."} if fam not in ("ballade",) else {"kick": "X...............", "rim": "........x......."}
    out = {}
    for s in plan["sections"]:
        t = type_section(s)
        if t in ("intro", "outro"):
            e = {"motif": leger, "fin": fill} if t == "intro" else {"motif": leger}
        elif t == "pont":
            e = {"motif": pont, "variante": _fusion(pont, {"tom": "..............xx"}), "fin": fill}
        elif t == "refrain":
            m = _fusion(base, plus)
            e = {"motif": m, "variante": _fusion(m, var), "fin": fill}
        else:
            e = {"motif": base, "variante": _fusion(base, var), "fin": fill}
        out[s["id"]] = e
    return motifs_propres(out, plan, mb, 4)


def _regle_signature(style):
    """Texte donné à Miley : la batterie fait partie du thème de la chanson (4/4)."""
    fam = _gab_famille(style)
    base, plus, _ = (_GR.get(fam) or _GR["afro"])[0]
    return ("LA BATTERIE FAIT PARTIE DU THÈME, elle n'est pas un simple métronome : comme dans « Shake It Off » (kick sur chaque temps, claps décalés qui répondent à l'accroche) "
            "ou « Roar » (pas martelés, toms qui scandent le refrain), elle a une SIGNATURE reconnaissable dès l'intro. Écris un groove propre à cette chanson qui dialogue avec le riff d'accroche et avec la basse : "
            "la grosse caisse tombe avec les attaques de la basse, les claps / rim / toms reprennent le rythme du riff, des notes fantômes (o) et des syncopes donnent le mouvement. "
            "Chaque section a SON motif (intro : charleston / shaker / rim seuls ; couplet : le groove sans tout dire ; refrain : la signature complète avec plus de sons et un charleston ouvert ou un tambourin ; pont : demi-temps ou toms), "
            "avec une variante qui change toutes les deux mesures et un vrai remplissage dans la dernière mesure : les toms DESCENDENT (tom_high, puis tom, puis tom_low) ; "
            "sons en plus : hat_pedal (pied, jazz / blues), splash (ponctuation), china (accent), ride_bell (cloche de ride), et pour mbalax / afro : sabar, tama, djembe, djembe_basse. "
            f"Point de départ pour le genre (à TRANSFORMER, pas à recopier) : couplet {json.dumps(base)}, refrain en plus {json.dumps(plus)}.\n")


def composer_gabarit(p, suivi=None):
    """Chanson complète fabriquée localement (sans IA). p : style, tempo, tonalite, cible, nb_voix, richesse, ambiance… Même format de retour que composer_chanson.
    p["pour_voix"] (vrai par défaut) : socle pour une voix humaine (l'accroche se tait pendant les couplets et la seconde moitié des phrases du refrain)."""
    import random
    rd = random.SystemRandom()
    fam = _gab_famille(p.get("style"))
    F = _GAB_FAM[fam]
    pour_voix = bool(p.get("pour_voix", POUR_VOIX))
    if suivi:
        suivi("Fabrication de la chanson à partir d'un gabarit…")
    mode = F["mode"]
    cle = p.get("tonalite") if p.get("tonalite") in _GAB_TONS and (p.get("tonalite").endswith("m") == (mode == "min")) else rd.choice(F["tons"])
    noms = _GAB_TONS[cle].split()
    tonique = noms[0]
    pf = _gab_profil(rd) if fam == "drill" else {}
    _PFL.pf = pf
    t808 = rd.choice(["808 électrique", "808 électrique", "808 électrique", "808 grime", "808 mélodique", "808 mélodique glissée"])
    ident = _gab_identite(rd, fam, mode, melodique=t808.startswith("808 mélodique"))
    style808 = {"glisse": rd.choice([True, False]), "geste": rd.choice(["octave", "quinte", "tierce"])} if (fam == "drill" and not t808.startswith("808 mélodique")) else None
    if style808:       # drill : deux accords de deux mesures au couplet (la 808 porte le mouvement), un peu plus de mouvement au refrain
        x1, x2 = rd.sample([5, 3, 6, 2], 2)
        ident["pc"] = {"xx": [0, 0, x1, x1], "alt": [0, x1, 0, x1], "trois": [0, 0, 0, x1], "va": [0, x1, x2, x1]}[pf.get("pc", "xx")]
        y1, y2 = rd.sample([5, 3, 6], 2)
        ident["pr"] = {"std": [0, y1, 0, y2], "dec": [x1, 0, y1, 0], "mont": [0, 0, y1, y2], "fin": [0, y1, y2, 0]}[pf.get("pr", "std")]
    prog_c, prog_r = ident["pc"], ident["pr"]

    def accord_nom(deg):
        d = deg % 7
        return noms[d] + _GAB_QUALITE[mode][d]
    voix_def = [v_ for v_ in F["voix"] if not (fam == "drill" and not style808 and v_[0] in ("Synthé (lead)", "Guitare électrique"))]
    if pf:       # instruments de la chanson : mélodie, contre-chant et nappe tirés dans le profil
        if pf["contre"] == pf["lead"][0]:
            pf["contre"] = "Cloches"
        _sub = {"Piano": pf["lead"], "Cloches": (pf["contre"], ""), "Cordes synthé": (pf["nappe"], "")}
        voix_def = [((_sub[v_[0]][0], _sub[v_[0]][1]) + tuple(v_[2:]) if (v_[0] in _sub and v_[2] in ("mélodie", "contre-chant", "nappe")) else v_) for v_ in voix_def]       # le pad qui double la 808 n'existe que pour la 808 sobre
    brut = {"titre": rd.choice(["Nuit de Dakar", "Sur la route", "Mon étoile", "Pas à pas", "Chaleur du soir", "Rien à prouver", "Chante avec moi", "Demain nous appartient"]),
            "tonalite": cle,
            "sections": [{"id": i, "nom": n, "mesures": m, "energie": e, "accords": [accord_nom(d) for d in (prog_r if n == "Refrain" else prog_c)],
                          "actives": [v[0] for v in voix_def if i in v[3]]} for i, n, m, e in _GAB_SECTIONS],
            "ordre": list(pf.get("ordre") or _GAB_ORDRE),
            "voix": [{"instrument": i, "timbre": (t808 if t == "808" else t), "role": r, "description": "gabarit", "reduit": []}
                     for i, t, r, _ in voix_def],
            "explication": "Socle instrumental fabriqué à partir d'un gabarit du genre (sans IA), prévu pour qu'une voix chante dessus."
                           + ((" Basse 808 : " + ("avec glissés" if style808["glisse"] else "sans glissé") + (", une note longue par accord." if BASSE_SIMPLE else ", remplissage en " + style808["geste"] + " en fin de phrase.")) if style808 else ""), "accords_mode": 0, "progression_tiree": "", "batterie_motifs": {}}
    plan = normaliser_presence(ajuster_duree(brut, int(p.get("cible") or 48)))
    poche = rd.choice(_POCHES_FAM[fam]) if (fam in _POCHES_FAM and not (fam == "drill" and t808.startswith("808 mélodique"))) else None
    plan["batterie_motifs"] = batterie_signature(plan, p.get("style"), poche=poche)
    if style808 and poche is not None:       # drill : le kick n'est plus écrit dans la batterie, il est posé seulement quand la 808 attaque (il suit la basse et les accords)
        for sec_ in plan["batterie_motifs"].values():
            for forme_ in sec_.values():
                if isinstance(forme_, dict):
                    forme_.pop("kick", None)
                    forme_.pop("kick_sec", None)
    hook = _gab_hook(rd, fam)
    h1, h2 = _gab_deux_mesures(hook)
    pas_hook = _pas_depuis_accroche(hook) if (style808 and BASSE_RYTHME_ACCROCHE) else None       # drill : la basse (donc le kick) joue le rythme de l'accroche
    var_fin = rd.choice([0, 2, 4, 7])
    _nn = [h_[0] for h_ in hook if h_[0] is not None]
    d0, d1 = _nn[0], _nn[min(1, len(_nn) - 1)]

    def lead_section(nom, n):
        bars = []
        for b in range(n):
            q = b % 4
            if nom == "Intro":
                m = (h1 if b % 2 == 0 else h2) if b >= n - 2 else [(None, 8)]
            elif nom == "Pont":
                m = ([(0, 4), (None, 2), (2, 2)] if b % 2 == 0 else [(4, 8)]) if not pour_voix else ([(None, 8)] if q < 3 else [(d0, 4), (d1, 4)])
            elif nom == "Refrain":
                if pour_voix and q >= 2:
                    m = [(None, 8)]                                            # le chant prend la place de l'accroche
                else:
                    m = h1 if b % 2 == 0 else h2
                    if q == 3 and not pour_voix:
                        m = list(m[:-1]) + [(var_fin, m[-1][1])]
            else:   # couplet
                if pour_voix:
                    m = [(None, 4), (d0, 2), (d1, 2)] if q == 3 else [(None, 8)]       # seulement une courte réponse en fin de phrase
                else:
                    m = [(None, 8)] if q == 3 else (h1 if b % 2 == 0 else h2)
            bars.append(_gab_bar(m, tonique, 5))
        return bars

    def basse_section(nom, n, prog, octv=2):
        bars = basse_section0(nom, n, prog, octv)
        ps_ = str(pf.get("pause") or "") if (pf and style808) else ""
        if not ps_ or ps_ == "aucune":
            return bars
        if nom == "Pont" and "pont" in ps_:
            return ["z8"] * n
        if nom == "Couplet" and n >= 6:
            if "debut" in ps_:
                bars = ["z8"] * 4 + list(bars[4:])
            if "fin" in ps_:
                bars = list(bars[:n - 4]) + ["z8"] * 4
        return bars

    def basse_section0(nom, n, prog, octv=2):
        if poche is not None and "bass1" in poche and nom not in ("Intro", "Pont"):
            return [_gab_bar16(_basse_explicite(poche, b, prog[b % 4], prog[(b + 1) % 4]), tonique, 2) for b in range(n)]
        if poche is not None and style808 and nom == "Intro":
            return ["z8"] * n                                                   # intro : la mélodie seule, pas de 808
        if poche is not None and nom not in ("Intro", "Pont"):
            return [_gab_bar16(_basse_poche(poche, b, prog[b % 4], prog[(b + 1) % 4], b % 4 == 3, style808, "refrain" if nom == "Refrain" else "couplet", n, pas_hook), tonique, octv) for b in range(n)]
        if ident["cel"] and nom not in ("Intro", "Pont"):
            return [_gab_bar(_gab_basse_ident(ident, "refrain" if nom == "Refrain" else "couplet", b, prog[b % 4]), tonique, 2) for b in range(n)]
        return [_gab_bar(_gab_basse(F["basse"], b, prog[b % 4]), tonique, 2) for b in range(n)]

    def accords_section(nom, n, prog):
        return [_gab_bar(_gab_accords(F["acc"], prog[b % 4], b), tonique, 4) for b in range(n)]

    def contre_section(nom, n, prog, haut):
        bars = []
        for b in range(n):
            r = prog[b % 4]
            m = [(None, 4), (r + 4, 1), (r + 2, 1), (r + 4, 2)] if b % 2 == 1 else [(None, 8)]
            bars.append(_gab_bar(m, tonique, 6 if haut else 5))
        return bars

    def nappe_section(nom, n, prog):
        return [_gab_bar([([prog[b % 4], prog[b % 4] + 2, prog[b % 4] + 4], 8)], tonique, 4) for b in range(n)]
    rest = "z8"
    voix_ok = []
    for v in plan["voix"]:
        chiffres = []
        for s in plan["sections"]:
            n = s["mesures"]
            prog = prog_r if s["nom"] == "Refrain" else prog_c
            if v["instrument"] not in s["actives"]:
                bars = [rest] * n
            elif v["role"] == "mélodie":
                bars = lead_section(s["nom"], n)
                bars = [f'"{s["accords"][i % len(s["accords"])]}"{b_}' if b_ != rest and not b_.startswith("z8") else b_ for i, b_ in enumerate(bars)]
            elif v["role"] == "basse":
                bars = basse_section(s["nom"], n, prog)
            elif fam == "drill" and style808 and v["instrument"] in ("Synthé (lead)", "Guitare électrique") and v["role"] in ("nappe", "ostinato"):
                bars = basse_section(s["nom"], n, prog, 3)          # pad polysynthé : il double la ligne de la 808 une octave plus haut (comme dans les drills de référence)
            elif v["role"] in ("accords", "ostinato"):
                bars = accords_section(s["nom"], n, prog)
            elif v["role"] == "contre-chant":
                bars = contre_section(s["nom"], n, prog, fam in ("drill", "ballade"))
            else:
                bars = nappe_section(s["nom"], n, prog)
            chiffres += bars
        corps = " |\n".join(" | ".join(chiffres[i:i + 4]) for i in range(0, len(chiffres), 4)) + " |]"
        abc_u = f"X:1\nT:{plan['titre']}\nM:4/4\nL:1/8\nQ:1/4={int(p['tempo'])}\nK:{cle}\n" + corps
        abc_f, _ = assembler(abc_u, plan, plan["titre"])
        extra = {"mix": {"reverb": 15, "chorus": 40, "brillance": 85, "attaque": 45}} if (fam == "drill" and style808 and v["instrument"] == "Synthé (lead)" and v["role"] == "nappe") else {}
        voix_ok.append(dict(v, abc=abc_f, abc_unique=abc_u, ok=True, probleme="", **extra))
    total = mesures_totales(plan)
    _PFL.pf = {}
    return {"profil_gab": pf, "plan": plan, "voix": voix_ok, "tempo": p["tempo"], "mesure": "4/4", "style": p["style"], "total": total, "avertissements": [], "accords": {},
            "critique": [], "ressemblance": 0.0, "reecrit_copie": False, "copie_directe": 0, "notes_lues": [], "contraste": {}, "hook_tire": "", "tonalite": cle,
            "ambiance": p.get("ambiance", ""), "richesse": p.get("richesse", "Moyenne"), "triolets": False, "inspi_texte": "", "plan_reference": "", "liberte_ref": 0,
            "voix_chant": "instrument", "type_voix": "Miley choisit", "gabarit": True, "kick_mode": ("accent" if style808 else ""), "pour_voix": pour_voix, "uid": hashlib.md5(str(time.time()).encode()).hexdigest()[:6]}


def composer_chanson(client, modele, p, inspiration="", empreintes=None, suivi=None):
    """p : style, tempo, mesure, tonalite, ambiance, richesse, cible, nb_voix. suivi(texte) : message d'avancement facultatif.
    Retourne un dict : plan, voix [{instrument, timbre, role, abc, ok, probleme}], avertissements, accords."""
    def dire(t):
        if suivi:
            suivi(t)

    if p.get("gabarit"):        # composition par gabarits : aucun appel à Miley, aucun coût
        return composer_gabarit(p, suivi)
    global VOIX_CHANT_MODE, TYPE_VOIX
    VOIX_CHANT_MODE = p.get("voix_chant") if p.get("voix_chant") in ("auto", "voix", "instrument") else "instrument"
    TYPE_VOIX = p.get("type_voix") if p.get("type_voix") in TYPES_VOIX else "Miley choisit"
    lib = int(p.get("liberte_ref") or 0) if p.get("blueprint") else 0
    if p.get("blueprint") and lib == 0:
        dire("Miley construit le plan sur l'orchestration de référence…")
        plan = plan_depuis_orchestration(p["blueprint"], p["style"], p["nb_voix"], p["cible"], p.get("blueprint_titre", ""))
    else:
        dire("Miley prépare le plan de la chanson…")
        insp_plan = inspiration
        if lib:
            insp_plan = (inspiration + "\n\n" if inspiration else "") + texte_orchestration_ref(p["blueprint"], lib)
        plan = planifier_chanson(client, modele, p["style"], p["tempo"], p["mesure"], p["tonalite"], p["ambiance"], p["cible"], p["nb_voix"], insp_plan,
                                accords_mode=p.get("accords_mode", 0), accords_perso=p.get("accords_perso", ""), echantillon=bool(p.get("echantillon")))
    if p.get("echantillon"):
        plan = plan_echantillon(plan)
    plan = ajuster_voix_chant(plan)
    try:
        mb_b = _mesure_en_croches(p["mesure"]) / 2.0
    except Exception:
        mb_b = 4.0
    dire("Miley écrit la batterie, section par section…")
    mots_b = composer_batterie(client, modele, plan, p["style"], p["tempo"], p["mesure"], mb_b)
    sig_b = batterie_signature(plan, p["style"], mb_b)       # batterie signature du genre : relève Miley si elle échoue ou oublie une section
    mots_b = dict(sig_b, **mots_b) if sig_b else mots_b
    plan = dict(plan, batterie_motifs=mots_b)
    nb_u, total = sum(s["mesures"] for s in plan["sections"]), mesures_totales(plan)
    avert = []
    if plan.get("plan_defaut"):
        avert.append("⚠️ Le plan de Miley n'a pas pu être lu (réponse coupée ou invalide, même après un 2e essai) : le plan par défaut a été utilisé. Relancez la composition.")
    dire(f"Miley compose la mélodie principale section par section ({nb_u} mesures distinctes, {total} au total)…")
    lead = composer_melodie_sections(client, modele, plan, p, inspiration, empreintes, suivi)
    ton_final = ap._tonalite_de(lead["abc"])
    voix_ok, copie_voix = [], [0, None]
    v0 = plan["voix"][0]
    abc0, _ = assembler(lead["abc"], plan, plan["titre"])
    voix_ok.append(dict(v0, abc=abc0, abc_unique=lead["abc"], ok=True, probleme=""))
    for v in plan["voix"][1:]:
        dire(f"Miley écrit la voix de {v['instrument']} ({v['role']})…")
        try:
            r = composer_voix(client, modele, lead["abc"], plan, v, p["style"], p["mesure"], p["tempo"], ton_final, nb_u, inspiration=inspiration, richesse=p["richesse"],
                             triolets=bool(p.get("triolets")), notes_texte=p.get("notes_texte") or "", refs_copie=p.get("refs_copie"),
                             n_copie=p.get("n_copie") or ap.N_COPIE_DEFAUT)
            if not r["ok"]:
                raise ValueError(" ".join(r["problemes"]))
            if r.get("copie_directe", 0) > copie_voix[0]:
                copie_voix[:] = [r["copie_directe"], f"{v['instrument']} ({v['role']})"]
            abc_v, _ = assembler(r["abc"], plan, plan["titre"])
            voix_ok.append(dict(v, abc=abc_v, abc_unique=r["abc"], ok=True, probleme=""))
        except Exception as e:
            avert.append(f"La voix de {v['instrument']} ({v['role']}) n'a pas pu être vérifiée et n'est pas ajoutée : {e}")
            voix_ok.append(dict(v, abc="", abc_unique="", ok=False, probleme=str(e)))
    cd = [lead.get("copie_directe", (0, None))[0], lead.get("copie_directe", (0, None))[1] or "mélodie"]
    if copie_voix[0] > cd[0]:
        cd = copie_voix
    if cd[0] >= (p.get("n_copie") or ap.N_COPIE_DEFAUT):
        avert.append(f"Attention : un passage de {cd[0]} notes ({cd[1]}) garde les mêmes intervalles et le même rythme qu'une partition étudiée malgré la réécriture demandée. "
                     "Écoute-le, et demande à Miley de le retravailler (Retoucher une section).")
    accords = {}
    try:
        autres = [ap.lire_abc(v["abc"])["events"] for v in voix_ok[1:] if v["ok"] and v["abc"]]
        pseudo = {"events": [e for ev in autres for e in ev]} if autres else None
        accords = ap.controle_accords(ap.lire_abc(abc0), pseudo)
    except Exception:
        pass
    return {"plan": plan, "voix": voix_ok, "tempo": p["tempo"], "mesure": p["mesure"], "style": p["style"], "total": total,
            "avertissements": avert, "accords": accords, "critique": lead.get("critique") or [], "ressemblance": lead.get("ressemblance", 0.0),
            "reecrit_copie": lead.get("reecrit_copie", False), "copie_directe": cd[0], "notes_lues": list(p.get("notes_titres") or []),
            "contraste": lead.get("contraste") or {}, "hook_tire": lead.get("hook_tire", ""), "tonalite": ton_final, "ambiance": p["ambiance"],
            "richesse": p["richesse"], "triolets": bool(p.get("triolets")), "inspi_texte": inspiration, "plan_reference": p.get("blueprint_titre", "") if p.get("blueprint") else "", "liberte_ref": lib, "voix_chant": VOIX_CHANT_MODE, "type_voix": TYPE_VOIX, "uid": hashlib.md5(str(time.time()).encode()).hexdigest()[:6]}


# ------------------------------------------------------------------ écoute

# ------------------------------------------------------------------ batterie par section

# Kits supplémentaires : nom -> (kit dont on prend les sons, motif d'une mesure en 4/4 [(sorte, positions en temps, vélocité)]).
# Les motifs sont simplifiés : ils donnent la couleur du genre sans reproduire un rythme traditionnel exact.
KITS_PLUS = {
    "Pop": ("Rock", [("kick", [0, 2.5], 0.9), ("snare", [1, 3], 0.85), ("hat", [i * 0.5 for i in range(8)], 0.4)]),
    "Rock dur": ("Rock", [("kick", [0, 0.5, 2, 2.5], 0.95), ("snare", [1, 3], 0.95), ("hat", [i * 0.5 for i in range(8)], 0.5), ("hat_open", [3.5], 0.5)]),
    "Gospel (shuffle)": ("Funk", [("kick", [0, 2], 0.85), ("snare", [1, 3], 0.85), ("hat", [0, 0.667, 1, 1.667, 2, 2.667, 3, 3.667], 0.4)]),
    "Zouk": ("Ballade", [("kick", [0, 1, 2, 3], 0.7), ("rim", [1, 3], 0.55), ("hat", [i * 0.5 for i in range(8)], 0.3),
                         ("shaker", [0.25 + 0.5 * i for i in range(8)], 0.3)]),
    "Salsa (simplifiée)": ("Latin (congas)", [("kick", [0, 2], 0.6), ("cowbell", [0, 1, 2, 3], 0.4), ("conga_low", [1.5, 3], 0.65),
                                              ("conga_high", [0.5, 1, 2.5, 3.5], 0.6), ("rim", [0, 1.5, 3], 0.4)]),
    "Afrobeat": ("Afro", [("kick", [0, 0.75, 2, 2.5], 0.9), ("snare", [1, 3], 0.7), ("hat", [i * 0.25 for i in range(16)], 0.3),
                          ("conga_high", [0.5, 1.5, 2.5, 3.5], 0.5), ("cowbell", [0, 1.5, 3], 0.35)]),
    "Coupé-décalé": ("Électronique (808)", [("kick", [0, 0.75, 1.5, 2, 2.75, 3.5], 0.9), ("clap", [1, 3], 0.7), ("hat_open", [1.5, 3.5], 0.4),
                                           ("shaker", [i * 0.25 for i in range(16)], 0.25)]),
    "Trap": ("Électronique (808)", [("kick", [0, 1.75, 2.5], 0.95), ("snare", [2], 0.9), ("hat", [i * 0.5 for i in range(8)], 0.35),
                                    ("hat", [3.5, 3.625, 3.75, 3.875], 0.3)]),
    "Pop dansante (four on the floor)": ("Rock", [("kick", [0, 1, 2, 3], 0.9), ("clap", [1, 3], 0.75), ("hat", [i * 0.5 for i in range(8)], 0.35),
                                                  ("hat_open", [0.5, 1.5, 2.5, 3.5], 0.4), ("tambourin", [1, 3], 0.4)]),
    "Pop backbeat (couplets)": ("Rock", [("kick", [0, 2], 0.85), ("snare", [1, 3], 0.85), ("hat", [i * 0.5 for i in range(8)], 0.38)]),
    "Pop half-time (power ballad)": ("Ballade", [("kick", [0, 2.5], 0.8), ("snare", [2], 0.9), ("hat", [0, 1, 2, 3], 0.35), ("rim", [3.5], 0.3)]),
    "Ska / calypso": ("Rock", [("kick", [0, 2], 0.75), ("rim", [1, 3], 0.55), ("hat_open", [0.5, 1.5, 2.5, 3.5], 0.45), ("hat", [0, 1, 2, 3], 0.3)]),
    "Reggaeton (dembow)": ("Hip-hop", [("kick", [0, 1, 2, 3], 0.9), ("snare", [0.75, 1.5, 2.75, 3.5], 0.8), ("hat", [i * 0.5 for i in range(8)], 0.3)]),
    # --- pop (le 3e élément, facultatif, est le motif de la 2e mesure de chaque paire : il évite la répétition à l'identique)
    "Pop syncopé": ("Rock", [("kick", [0, 0.75, 2, 2.5], 0.9), ("snare", [1, 3], 0.85), ("hat", [i * 0.5 for i in range(8)], 0.4)],
                    [("kick", [0, 0.75, 2, 3.25], 0.9), ("snare", [1, 3], 0.85), ("hat", [i * 0.5 for i in range(8)], 0.4)]),
    "Pop électro (clap)": ("Électronique (808)", [("kick", [0, 2, 2.75], 0.9), ("clap", [1, 3], 0.8), ("hat", [i * 0.5 for i in range(8)], 0.33), ("hat_open", [3.5], 0.4)],
                           [("kick", [0, 1.5, 2], 0.9), ("clap", [1, 3], 0.8), ("hat", [i * 0.5 for i in range(8)], 0.33), ("hat_open", [1.5, 3.5], 0.4)]),
    "Pop ballade (rim)": ("Ballade", [("kick", [0, 2.5], 0.7), ("rim", [1, 3], 0.5), ("hat", [i * 0.5 for i in range(8)], 0.25)],
                          [("kick", [0, 2, 3.5], 0.7), ("rim", [1, 3], 0.5), ("hat", [i * 0.5 for i in range(8)], 0.25)]),
    "Pop-rock (charleston ouvert)": ("Rock", [("kick", [0, 2, 2.5], 0.9), ("snare", [1, 3], 0.9), ("hat", [i * 0.5 for i in range(8)], 0.4), ("hat_open", [3.5], 0.5)]),
    "Pop funky (16es)": ("Funk", [("kick", [0, 0.75, 2, 2.5], 0.85), ("snare", [1, 3], 0.85), ("snare", [1.75, 3.75], 0.2), ("hat", [i * 0.25 for i in range(16)], 0.3)],
                         [("kick", [0, 0.75, 2, 3.25], 0.85), ("snare", [1, 3], 0.85), ("snare", [0.5, 2.75], 0.2), ("hat", [i * 0.25 for i in range(16)], 0.3)]),
    "Pop acoustique (rim + shaker)": ("Ballade", [("kick", [0, 2], 0.6), ("rim", [1, 3], 0.5), ("shaker", [i * 0.5 for i in range(8)], 0.3), ("tambourin", [1, 3], 0.3)]),
    # --- hip-hop / rap
    # --- Amapiano (kick doux sur chaque temps, rim, shaker continu, conga en clave ; le log drum est joué par un instrument de basse : Marimba grave ou Basse synthé)
    "Amapiano (clave + shaker)": ("Hip-hop", [("kick", [0, 1, 2, 3], 0.55), ("rim", [0.75, 1.5, 2.5, 3.5], 0.42), ("shaker", [i * 0.25 for i in range(16)], 0.24),
                                             ("conga_high", [1, 1.75, 2.5, 3], 0.4), ("clap", [3], 0.4)],
                                  [("kick", [0, 1, 2, 3], 0.55), ("rim", [0.75, 1.5, 2.75, 3.5], 0.42), ("shaker", [i * 0.25 for i in range(16)], 0.24),
                                   ("conga_low", [1.5, 2.5], 0.4), ("hat_open", [3.5], 0.3)]),
    "Amapiano (profond)": ("Hip-hop", [("kick", [0, 1, 2, 3], 0.5), ("rim", [0.75, 2.5], 0.4), ("shaker", [i * 0.25 for i in range(16)], 0.2), ("hat_open", [1.5, 3.5], 0.25)],
                           [("kick", [0, 1, 2, 3], 0.5), ("rim", [0.75, 1.5, 3.5], 0.4), ("shaker", [i * 0.25 for i in range(16)], 0.2), ("conga_high", [2.75], 0.35)]),
    "Amapiano (léger, piano)": ("Hip-hop", [("kick", [0, 2], 0.45), ("rim", [1.5, 3.5], 0.35), ("shaker", [i * 0.5 for i in range(8)], 0.22), ("hat", [0.5, 1.5, 2.5, 3.5], 0.2)]),
    # --- Mbalax moderne : triolets roulants façon sabar/tama (positions en tiers de temps), 808 + charleston moderne, clavier/guitare syncopés (rythmes simplifiés, pas une copie d'un rythme de sabar précis)
    "Mbalax moderne (sabar + 808)": ("Électronique (808)", [("kick", [0, 1.5, 2.5], 0.92), ("clap", [1, 3], 0.5), ("conga_high", [0.333, 0.667, 1.667, 2.333, 3.0, 3.667], 0.5),
                                                          ("conga_low", [0, 1.0, 2.0, 3.0], 0.5), ("tom", [1.333, 3.333], 0.4), ("shaker", [i * 0.25 for i in range(16)], 0.22)],
                                    [("kick", [0, 1.75, 2.5], 0.92), ("clap", [1, 3], 0.5), ("conga_high", [0.5, 1.333, 1.667, 2.667, 3.333, 3.667], 0.5),
                                     ("conga_low", [0, 1.5, 2.0, 3.0], 0.5), ("tom", [2.333, 3.5], 0.4), ("shaker", [i * 0.25 for i in range(16)], 0.22)]),
    "Mbalax moderne (hi-hat roulants)": ("Électronique (808)", [("kick", [0, 0.75, 2, 2.75, 3.5], 0.92), ("clap", [1, 3], 0.55), ("hat", [i * 0.5 for i in range(8)], 0.3),
                                                               ("hat", [3.5, 3.625, 3.75, 3.875], 0.28), ("conga_high", [0.333, 0.667, 2.333, 2.667], 0.45), ("tom", [1.667, 3.333], 0.4)],
                                         [("kick", [0, 1.5, 2, 3.25], 0.92), ("clap", [1, 3], 0.55), ("hat", [i * 0.5 for i in range(8)], 0.3),
                                          ("hat", [1.5, 1.667, 1.833], 0.28), ("conga_high", [0.5, 1.333, 3.0, 3.667], 0.45), ("tom", [2.667, 3.5], 0.4)]),
    "Mbalax fusion (afro)": ("Afro", [("kick", [0, 0.75, 2, 2.75], 0.88), ("snare", [1, 3], 0.55), ("conga_high", [0.5, 1.5, 2.5, 3.333, 3.667], 0.5), ("conga_low", [0, 1.25, 2.25, 3.0], 0.5),
                                      ("shaker", [i * 0.25 for i in range(16)], 0.24), ("hat", [i * 0.5 for i in range(8)], 0.25)]),
    # --- Gospel contemporain (claps / caisse claire sur 2 et 4, tambourin, charleston ouvert pour les montées)
    "Gospel contemporain (groove)": ("Funk", [("kick", [0, 1.75, 2.5], 0.85), ("snare", [1, 3], 0.85), ("clap", [1, 3], 0.4), ("hat", [i * 0.5 for i in range(8)], 0.35),
                                              ("tambourin", [0.5, 1.5, 2.5, 3.5], 0.3)],
                                     [("kick", [0, 1.5, 2.75], 0.85), ("snare", [1, 3], 0.85), ("clap", [1, 3], 0.4), ("hat", [i * 0.5 for i in range(8)], 0.35),
                                      ("hat_open", [3.5], 0.4), ("tambourin", [0.5, 1.5, 2.5, 3.5], 0.3)]),
    "Gospel shout (rapide)": ("Funk", [("kick", [0, 2, 2.5], 0.9), ("snare", [1, 3], 0.92), ("clap", [1, 3], 0.5), ("hat", [i * 0.5 for i in range(8)], 0.4),
                                       ("tambourin", [i * 0.5 for i in range(8)], 0.35)],
                              [("kick", [0, 1.5, 2, 3.5], 0.9), ("snare", [1, 3], 0.92), ("clap", [1, 3], 0.5), ("hat", [i * 0.5 for i in range(8)], 0.4),
                               ("tambourin", [i * 0.5 for i in range(8)], 0.35), ("hat_open", [3.5], 0.45)]),
    "Gospel worship (doux)": ("Ballade", [("kick", [0, 2.5], 0.7), ("snare", [2], 0.6), ("rim", [1, 3], 0.4), ("hat", [0, 1, 2, 3], 0.28), ("tambourin", [1, 3], 0.25)],
                              [("kick", [0, 2, 3.5], 0.7), ("snare", [2], 0.6), ("rim", [1, 3], 0.4), ("hat", [i * 0.5 for i in range(8)], 0.25)]),
    # --- Drill : UK/Brooklyn = charleston en tresillo 3+3+2 (pas 1,4,7,9,12,15), caisse claire sur le temps 3 puis le temps 4 d'une mesure à l'autre ; Chicago = demi-temps proche du trap
    "Drill (UK, tresillo)": ("Électronique (808)", [("kick", [0, 1.75, 2.75], 0.95), ("snare", [2], 0.9), ("hat", [0, 0.75, 1.5, 2, 2.75, 3.5], 0.32)],
                             [("kick", [0, 1.25, 2.5], 0.95), ("snare", [3], 0.9), ("hat", [0, 0.75, 1.5, 2, 2.75, 3.5], 0.32), ("hat", [3.625, 3.75, 3.875], 0.28)]),
    "Drill (Brooklyn, dur)": ("Électronique (808)", [("kick", [0, 0.75, 2.5, 3.25], 0.97), ("snare", [2], 0.9), ("clap", [2], 0.5), ("hat", [0, 0.75, 1.5, 2, 2.75, 3.5], 0.32),
                                                    ("hat", [1.5, 1.667, 1.833], 0.28)],
                              [("kick", [0, 1.5, 2.25, 3.25], 0.97), ("snare", [3], 0.9), ("clap", [3], 0.5), ("hat", [0, 0.75, 1.5, 2, 2.75, 3.5], 0.32),
                               ("hat", [3.5, 3.625, 3.75, 3.875], 0.28)]),
    "Drill (Chicago, demi-temps)": ("Électronique (808)", [("kick", [0, 2.75], 0.95), ("snare", [2], 0.9), ("hat", [i * 0.5 for i in range(8)], 0.3), ("hat", [3.5, 3.75], 0.28)],
                                    [("kick", [0, 1.5, 2.75], 0.95), ("snare", [2], 0.9), ("hat", [i * 0.5 for i in range(8)], 0.3), ("hat_open", [3.5], 0.3)]),
    # --- Trap / hip-hop (sources de production : trap = demi-temps, caisse claire sur le temps 3, 808, charleston en croches avec triolets et roulements ; boom bap = swing)
    "Trap (roulements)": ("Électronique (808)", [("kick", [0, 1.75, 2.5], 0.95), ("snare", [2], 0.9), ("clap", [1, 3], 0.3), ("hat", [0, 0.5, 1, 1.5, 2, 2.5, 3], 0.32),
                                                 ("hat", [3.5, 3.625, 3.75, 3.875], 0.3)],
                         [("kick", [0, 1.25, 2.75], 0.95), ("snare", [2], 0.9), ("clap", [1, 3], 0.3), ("hat", [0, 0.5, 1, 1.25, 1.5, 1.75, 2, 2.5, 3], 0.3),
                          ("hat", [3.333, 3.667], 0.3)]),
    "Trap (triolets)": ("Électronique (808)", [("kick", [0, 1.5, 2.25], 0.95), ("snare", [2], 0.9), ("hat", [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5], 0.3),
                                               ("hat", [1.5, 1.667, 1.833], 0.28)],
                        [("kick", [0, 1.75, 2.75], 0.95), ("snare", [2], 0.9), ("hat", [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5], 0.3),
                         ("hat", [3.0, 3.333, 3.667], 0.28), ("hat_open", [1.5], 0.35)]),
    "Trap sombre (drill léger)": ("Électronique (808)", [("kick", [0, 0.75, 2.5, 3.25], 0.95), ("snare", [2.5], 0.85), ("hat", [i * 0.5 for i in range(8)], 0.3),
                                                        ("hat", [1.75, 3.75], 0.28)]),
    "Hip-hop boom bap (swing)": ("Hip-hop", [("kick", [0, 1.5, 2.5], 0.95), ("snare", [1, 3], 0.9), ("hat", [0, 1, 2, 3], 0.4), ("hat", [0.58, 1.58, 2.58, 3.58], 0.28)],
                                 [("kick", [0, 1.5, 3.25], 0.95), ("snare", [1, 3], 0.9), ("hat", [0, 1, 2, 3], 0.4), ("hat", [0.58, 1.58, 2.58, 3.58], 0.28), ("hat_open", [3.58], 0.3)]),
    "Hip-hop boom bap": ("Hip-hop", [("kick", [0, 1.75, 2.5], 0.95), ("snare", [1, 3], 0.9), ("hat", [i * 0.5 for i in range(8)], 0.35)],
                         [("kick", [0, 1.75, 3.25], 0.95), ("snare", [1, 3], 0.9), ("hat", [i * 0.5 for i in range(8)], 0.35), ("hat_open", [3.5], 0.3)]),
    "Hip-hop lo-fi": ("Hip-hop", [("kick", [0, 1.5, 2.75], 0.8), ("snare", [1, 3], 0.6), ("snare", [2.25], 0.2), ("hat", [0.5, 1, 1.5, 2, 2.5, 3, 3.5], 0.25)],
                      [("kick", [0, 1.5, 2.5], 0.8), ("snare", [1, 3], 0.6), ("snare", [3.75], 0.2), ("hat", [0.5, 1, 1.5, 2, 2.5, 3, 3.5], 0.25)]),
    "Hip-hop trap-soul (half-time)": ("Électronique (808)", [("kick", [0, 1.75, 2.5], 0.9), ("snare", [2], 0.9), ("hat", [i * 0.5 for i in range(7)], 0.3),
                                                           ("hat", [3.5, 3.75], 0.3)]),
    "Rap old school": ("Hip-hop", [("kick", [0, 1.5, 2.5], 0.95), ("snare", [1, 3], 0.9), ("hat", [i * 0.5 for i in range(8)], 0.3)],
                       [("kick", [0, 0.5, 2.5], 0.95), ("snare", [1, 3], 0.9), ("hat", [i * 0.5 for i in range(8)], 0.3)]),
    # --- R&B / soul
    "R&B slow jam (half-time)": ("Ballade", [("kick", [0, 1.75, 2.75], 0.8), ("snare", [2], 0.85), ("hat", [i * 0.5 for i in range(8)], 0.25), ("rim", [3.5], 0.25)],
                                 [("kick", [0, 1.75, 3.25], 0.8), ("snare", [2], 0.85), ("hat", [i * 0.5 for i in range(8)], 0.25)]),
    "R&B groove (ghost notes)": ("Funk", [("kick", [0, 0.75, 2.25], 0.85), ("snare", [1, 3], 0.8), ("snare", [1.75, 2.75, 3.75], 0.2), ("hat", [i * 0.25 for i in range(16)], 0.27)],
                                 [("kick", [0, 1.5, 2.25], 0.85), ("snare", [1, 3], 0.8), ("snare", [0.75, 2.75], 0.2), ("hat", [i * 0.25 for i in range(16)], 0.27)]),
    "R&B clap mid-tempo": ("Hip-hop", [("kick", [0, 2.5], 0.85), ("clap", [1, 3], 0.75), ("hat", [i * 0.5 for i in range(8)], 0.3), ("hat_open", [3.5], 0.3)],
                           [("kick", [0, 1.75, 2.5], 0.85), ("clap", [1, 3], 0.75), ("hat", [i * 0.5 for i in range(8)], 0.3)]),
    "Neo-soul (swing)": ("Jazz (balais)", [("kick", [0, 2.667], 0.7), ("snare", [1, 3], 0.55), ("hat", [0, 0.667, 1, 1.667, 2, 2.667, 3, 3.667], 0.3), ("rim", [1.667], 0.2)]),
    # --- rock doux / ballade
    "Soft rock (rim)": ("Ballade", [("kick", [0, 2], 0.7), ("rim", [1, 3], 0.55), ("hat", [i * 0.5 for i in range(8)], 0.3), ("tambourin", [3.5], 0.25)]),
    "Rock medium (ride)": ("Rock", [("kick", [0, 2, 2.5], 0.85), ("snare", [1, 3], 0.85), ("ride", [i * 0.5 for i in range(8)], 0.4)]),
    "Rock ballade (toms)": ("Ballade", [("kick", [0, 2.5], 0.8), ("snare", [1, 3], 0.7), ("hat", [0, 1, 2, 3], 0.35)],
                            [("kick", [0, 2.5], 0.8), ("snare", [1, 3], 0.7), ("hat", [0, 1, 2, 3], 0.35), ("tom", [3.5], 0.4)]),
    # --- autres genres
    "Reggae (steppers)": ("Reggae (one drop)", [("kick", [0, 1, 2, 3], 0.8), ("rim", [2], 0.75), ("hat", [0.5, 1.5, 2.5, 3.5], 0.5)]),
    "Reggae (rockers)": ("Reggae (one drop)", [("kick", [0, 2], 0.85), ("rim", [1, 3], 0.7), ("hat", [i * 0.5 for i in range(8)], 0.4)]),
    "Funk (16es)": ("Funk", [("kick", [0, 0.75, 1.5, 2.75], 0.9), ("snare", [1, 3], 0.9), ("snare", [1.75, 2.25, 3.75], 0.22), ("hat", [i * 0.25 for i in range(16)], 0.35)],
                    [("kick", [0, 0.75, 2, 3.25], 0.9), ("snare", [1, 3], 0.9), ("snare", [0.5, 2.75], 0.22), ("hat", [i * 0.25 for i in range(16)], 0.35)]),
    # Afro-pop : clave 3+3+2 sur 16 pas = coups aux positions 0, 0.75, 1.5 | 2, 2.75, 3.5 (en temps) ; rim sur la clave, caisse claire discrète sur 2 et 4
    "Afro-pop (clave 3+3+2)": ("Afro", [("kick", [0, 1.5, 2.75], 0.88), ("snare", [1, 3], 0.55), ("rim", [0.75, 2, 3.5], 0.5), ("hat", [i * 0.5 for i in range(8)], 0.27),
                                        ("shaker", [i * 0.25 for i in range(16)], 0.2), ("conga_high", [1.5, 3.5], 0.42)],
                               [("kick", [0, 0.75, 2.75], 0.88), ("snare", [1, 3], 0.55), ("rim", [0.75, 2, 3.5], 0.5), ("hat", [i * 0.5 for i in range(8)], 0.27),
                                ("shaker", [i * 0.25 for i in range(16)], 0.2), ("conga_low", [1.5, 3.25], 0.4)]),
    "Afro-pop (léger, rim)": ("Afro", [("kick", [0, 2.75], 0.8), ("rim", [0.75, 2, 3.5], 0.55), ("shaker", [i * 0.25 for i in range(16)], 0.2), ("hat", [0.5, 1.5, 2.5, 3.5], 0.25)],
                              [("kick", [0, 1.5], 0.8), ("rim", [0.75, 2, 3.5], 0.55), ("shaker", [i * 0.25 for i in range(16)], 0.2), ("hat", [0.5, 1.5, 2.5, 3.5], 0.25)]),
    "Afro-pop (dansant)": ("Afro", [("kick", [0, 1.5, 2, 2.75], 0.9), ("clap", [1, 3], 0.6), ("rim", [0.75, 3.5], 0.5), ("hat", [i * 0.5 for i in range(8)], 0.3),
                                    ("shaker", [i * 0.25 for i in range(16)], 0.22), ("conga_high", [0.5, 2.5], 0.4)]),
    "Afrobeat léger": ("Afro", [("kick", [0, 2.25], 0.8), ("rim", [1, 3], 0.6), ("hat", [i * 0.5 for i in range(8)], 0.3), ("conga_high", [0.5, 2.5], 0.45)]),
    "Trap lourd": ("Électronique (808)", [("kick", [0, 1.25, 2.75], 0.95), ("snare", [2], 0.9), ("hat", [i * 0.5 for i in range(7)], 0.3), ("hat", [3.5, 3.625, 3.75, 3.875], 0.3)]),
    "Amapiano (shaker)": ("Hip-hop", [("kick", [0, 1, 2, 3], 0.7), ("clap", [3], 0.55), ("shaker", [i * 0.25 for i in range(16)], 0.28), ("hat_open", [0.5, 1.5, 2.5, 3.5], 0.3)]),
    "Blues (shuffle)": ("Jazz (balais)", [("kick", [0, 2], 0.7), ("snare", [1, 3], 0.7), ("hat", [0, 0.667, 1, 1.667, 2, 2.667, 3, 3.667], 0.4)]),
    "Gospel (backbeat)": ("Funk", [("kick", [0, 2.5], 0.8), ("snare", [1, 3], 0.9), ("hat", [i * 0.5 for i in range(8)], 0.4), ("tambourin", [0.5, 1.5, 2.5, 3.5], 0.3)]),
}
NOTES_PERC = dict(ap.NOTES_PERCUSSION, crash=49, tambourin=54)


# ---- kits pop générés : 40 combinaisons choisies (grosse caisse x caisse claire / clap x charleston), chacune avec un motif de 2e mesure différent
_POP_KICKS = {"simple": ([0, 2.5], [0, 2, 3.5]), "doublée": ([0, 2, 2.5], [0, 2, 3.5]), "syncopée": ([0, 0.75, 2, 2.5], [0, 0.75, 2, 3.25]),
              "décalée": ([0, 1.5, 2.5], [0, 1.5, 3.25]), "sur chaque temps": ([0, 1, 2, 3], [0, 1, 2, 2.75, 3]), "lourde": ([0, 1.75, 2.5], [0, 1.75, 3.25]),
              "marchante": ([0, 0.5, 2, 2.75], [0, 0.5, 2, 3.5]), "aérée": ([0, 2.25], [0, 2.25, 3.5]), "en rebond": ([0, 1.5, 2, 3.25], [0, 1.5, 2, 2.75]),
              "contretemps": ([0, 0.75, 2.5], [0, 0.75, 2.25, 3.5])}
_POP_BACKS = {"caisse claire": ("snare", [1, 3], 0.85), "clap": ("clap", [1, 3], 0.78), "rimshot": ("rim", [1, 3], 0.6), "demi-temps": ("snare", [2], 0.88)}
_POP_HATS = {"croches": [("hat", [i * 0.5 for i in range(8)], 0.37)],
             "noires": [("hat", [0, 1, 2, 3], 0.35)],
             "doubles-croches": [("hat", [i * 0.25 for i in range(16)], 0.27)],
             "ouvert sur les contretemps": [("hat", [0, 1, 2, 3], 0.3), ("hat_open", [0.5, 1.5, 2.5, 3.5], 0.38)],
             "croches + ouvert en fin": [("hat", [i * 0.5 for i in range(7)], 0.37), ("hat_open", [3.5], 0.45)],
             "ride": [("ride", [i * 0.5 for i in range(8)], 0.38)],
             "shaker + tambourin": [("shaker", [i * 0.5 for i in range(8)], 0.3), ("tambourin", [1, 3], 0.3)]}


def _kits_pop_generes():
    """([(nom, (kit sonore, motif, motif 2e mesure))], [(nom, tempo min, tempo max)]) : 40 kits pop numérotés à partir de 11."""
    combos = []
    for kk in _POP_KICKS:
        for bb in _POP_BACKS:
            for hh in _POP_HATS:
                if bb == "demi-temps" and kk in ("sur chaque temps", "marchante", "contretemps", "en rebond"):
                    continue          # grosse caisse trop chargée pour un demi-temps
                if kk == "sur chaque temps" and bb == "rimshot":
                    continue
                if hh == "doubles-croches" and kk in ("marchante", "en rebond", "contretemps"):
                    continue          # trop dense avec des charlestons en doubles-croches
                combos.append((kk, bb, hh))
    # sélection régulière et reproductible de 40 combinaisons, en variant d'abord la caisse claire puis le charleston
    pas = len(combos) / 40.0
    choisis = [combos[int(i * pas)] for i in range(40)]
    kits, liste = [], []
    for n, (kk, bb, hh) in enumerate(choisis, 11):
        k1, k2 = _POP_KICKS[kk]
        sorte, pos, v = _POP_BACKS[bb]
        base = [("snare" if sorte == "snare" else sorte, pos, v)] + _POP_HATS[hh]
        nom = f"Pop {n} ({kk}, {bb}, charleston {hh})" if hh not in ("ride", "shaker + tambourin") else f"Pop {n} ({kk}, {bb}, {hh})"
        son = "Électronique (808)" if sorte == "clap" else "Ballade" if bb in ("rimshot", "demi-temps") else "Rock"
        kits.append((nom, (son, [("kick", k1, 0.9)] + base, [("kick", k2, 0.9)] + base)))
        if bb == "demi-temps":
            tmin, tmax = 50, 95
        elif kk == "sur chaque temps":
            tmin, tmax = 105, 135
        elif hh == "doubles-croches":
            tmin, tmax = 85, 125
        elif bb == "rimshot":
            tmin, tmax = 60, 115
        else:
            tmin, tmax = 70, 140
        liste.append((nom, tmin, tmax))
    return kits, liste


_KITS_POP, _LISTE_POP = _kits_pop_generes()
KITS_PLUS.update(dict(_KITS_POP))


# kit de batterie proposé d'office selon le style (parmi tous les kits, y compris ceux propres à la chanson complète)
# plusieurs kits (motifs) par style : (kit, tempo minimum, tempo maximum). Le premier est le kit « classique » du style ; pour une nouvelle chanson, le kit est tiré parmi ceux
# qui vont avec le tempo, de façon stable pour une chanson donnée (même chanson = même kit). On peut toujours le changer dans « Style de batterie ».
KITS_PAR_STYLE = {
    "Pop": [("Pop", 60, 160), ("Pop backbeat (couplets)", 75, 140), ("Pop syncopé", 85, 140), ("Pop dansante (four on the floor)", 105, 135), ("Pop électro (clap)", 95, 135),
            ("Pop funky (16es)", 90, 125), ("Pop-rock (charleston ouvert)", 95, 150), ("Pop acoustique (rim + shaker)", 65, 115),
            ("Pop half-time (power ballad)", 50, 90), ("Pop ballade (rim)", 45, 90)],
    "Rock": [("Rock dur", 90, 200), ("Rock medium (ride)", 80, 160), ("Pop-rock (charleston ouvert)", 95, 150), ("Rock ballade (toms)", 45, 90), ("Soft rock (rim)", 55, 110)],
    "Ballade": [("Pop ballade (rim)", 40, 100), ("Soft rock (rim)", 50, 100), ("Pop half-time (power ballad)", 45, 95), ("Rock ballade (toms)", 45, 95), ("Ballade", 40, 100)],
    "Blues": [("Blues (shuffle)", 60, 150), ("Jazz (balais)", 50, 160)],
    "Gospel": [("Gospel contemporain (groove)", 80, 130), ("Gospel shout (rapide)", 120, 165), ("Gospel worship (doux)", 55, 95), ("Gospel (shuffle)", 60, 150), ("Gospel (backbeat)", 70, 140), ("Pop half-time (power ballad)", 50, 90)],
    "Hip-hop (instrumental)": [("Hip-hop boom bap (swing)", 80, 105), ("Hip-hop boom bap", 70, 110), ("Hip-hop lo-fi", 60, 95), ("Hip-hop trap-soul (half-time)", 120, 170), ("Hip-hop", 60, 120)],
    "Rap (instrumental)": [("Hip-hop boom bap (swing)", 80, 105), ("Hip-hop boom bap", 70, 110), ("Rap old school", 80, 110), ("Hip-hop lo-fi", 60, 95), ("Hip-hop", 60, 120)],
    "Trap": [("Trap (roulements)", 125, 160), ("Trap (triolets)", 125, 160), ("Trap sombre (drill léger)", 135, 160), ("Trap", 100, 180), ("Trap lourd", 120, 180), ("Hip-hop trap-soul (half-time)", 120, 170)],
    "R&B / Soul": [("R&B slow jam (half-time)", 50, 90), ("R&B groove (ghost notes)", 70, 110), ("R&B clap mid-tempo", 70, 105), ("Neo-soul (swing)", 60, 100)],
    "Funk": [("Funk", 90, 130), ("Funk (16es)", 90, 125), ("Pop funky (16es)", 90, 125)],
    "Reggae": [("Reggae (one drop)", 60, 100), ("Reggae (steppers)", 70, 110), ("Reggae (rockers)", 70, 110)],
    "Dancehall": [("Reggaeton (dembow)", 80, 115), ("Reggae (steppers)", 80, 110)],
    "Reggaeton": [("Reggaeton (dembow)", 80, 110)],
    "Coupé-décalé": [("Coupé-décalé", 105, 140)],
    "Amapiano": [("Amapiano (clave + shaker)", 105, 122), ("Amapiano (profond)", 105, 118), ("Amapiano (léger, piano)", 105, 118), ("Amapiano (shaker)", 100, 120), ("Coupé-décalé", 105, 125)],
    "Afro-pop": [("Afro-pop (clave 3+3+2)", 95, 118), ("Afro-pop (léger, rim)", 90, 112), ("Afro-pop (dansant)", 100, 120)],
    "Afrobeat": [("Afrobeat", 95, 130), ("Afrobeat léger", 90, 125), ("Afro", 90, 130)],
    "Mbalax (Sénégal)": [("Mbalax (sabar)", 90, 160), ("Afro", 90, 140)],
    "Mbalax moderne": [("Mbalax moderne (sabar + 808)", 110, 170), ("Mbalax moderne (hi-hat roulants)", 110, 170), ("Mbalax fusion (afro)", 100, 135), ("Mbalax (sabar)", 90, 160)],
    "Zouk": [("Zouk", 60, 110), ("Ballade", 55, 100)],
    "Salsa / latin": [("Salsa (simplifiée)", 90, 200), ("Latin (congas)", 90, 200)],
}
KITS_PAR_STYLE["Pop"] = KITS_PAR_STYLE["Pop"] + _LISTE_POP
KITS_PAR_STYLE["Gospel contemporain"] = KITS_PAR_STYLE["Gospel"]
KITS_PAR_STYLE["Hip-hop Pop"] = KITS_PAR_STYLE["Hip-hop (instrumental)"]
KITS_PAR_STYLE["Pop-rock"] = [("Pop-rock (charleston ouvert)", 95, 150)] + KITS_PAR_STYLE["Rock"]
KITS_PAR_STYLE["Pop-blues"] = KITS_PAR_STYLE["Blues"] + [("Pop backbeat (couplets)", 75, 140)]
KITS_PAR_STYLE["Pop-ballade"] = KITS_PAR_STYLE["Ballade"]
KITS_PAR_STYLE["Drill"] = [("Drill (UK, tresillo)", 130, 152), ("Drill (Brooklyn, dur)", 132, 152), ("Drill (Chicago, demi-temps)", 120, 160), ("Trap sombre (drill léger)", 135, 160)]
KITS_PAR_STYLE["Hip-hop / Rap / Drill"] = [("Drill (UK, tresillo)", 130, 152), ("Drill (Brooklyn, dur)", 132, 152), ("Drill (Chicago, demi-temps)", 120, 160)] + KITS_PAR_STYLE["Hip-hop (instrumental)"]
KITS_PAR_STYLE["Highlife"] = [("Afro-pop (léger, rim)", 90, 112), ("Afro-pop (clave 3+3+2)", 95, 118), ("Afro", 85, 130)]
KIT_STYLE = {st_: kk[0][0] for st_, kk in KITS_PAR_STYLE.items()}      # kit classique de chaque style


def _liste_kits(style):
    """Kits (nom, tempo min, tempo max) d'un style ; pour un hybride, les kits de chaque style en alternance."""
    h = ap.styles_hybride(style)
    if not h:
        return KITS_PAR_STYLE.get(style, [])
    listes = [KITS_PAR_STYLE.get(s, []) for s in h]
    out = []
    for i in range(max((len(x) for x in listes), default=0)):
        for x in listes:
            if i < len(x) and x[i] not in out:
                out.append(x[i])
    return out


def kits_du_style(style):
    return [k for k, _, _ in _liste_kits(style)]


def kit_defaut(ch, arr=None):
    """Kit de batterie d'une chanson : celui choisi (ch["kit_batterie"]) sinon tiré parmi les kits du style qui vont avec le tempo (stable pour une chanson)."""
    voulu = ch.get("kit_batterie")
    if voulu and voulu in tous_les_kits():
        return voulu
    liste = _liste_kits(ch.get("style"))
    if not liste:
        return (arr or ap.arrangement_par_defaut(ch.get("style")))["kit"]
    try:
        t = float(ch.get("tempo") or 100)
    except Exception:
        t = 100.0
    ok = [k for k, a, b in liste if a <= t <= b] or [liste[0][0]]
    return ok[int(hashlib.md5(str(ch.get("uid", "")).encode()).hexdigest()[:6], 16) % len(ok)]


def tous_les_kits():
    return list(ap.TIMBRES.get("Batterie") or []) + list(KITS_PLUS)


def kit_son(kit):
    return KITS_PLUS[kit][0] if kit in KITS_PLUS else kit


def niveau_energie(texte):
    t = (texte or "").lower()
    if any(m in t for m in ("douce", "faible", "calme", "légère", "legere", "intim")):
        return 0
    if any(m in t for m in ("forte", "intense", "pleine", "puissante", "explos")):
        return 2
    return 1


FACTEUR_ENERGIE = {0: 0.8, 1: 0.92, 2: 1.0}


# ------------------------------------------------------------------ batterie composée par Miley
SORTES_MILEY = ("kick", "snare", "hat", "hat_open", "rim", "clap", "tom", "ride", "crash", "shaker", "tambourin", "cowbell", "conga_high", "conga_low") + ap.SONS_NOUVEAUX
_VEL_MILEY = {"X": 0.95, "x": 0.75, "o": 0.4}


def pas_par_mesure(mb):
    """Nombre de doubles-croches d'une mesure (16 en 4/4, 12 en 3/4 et 6/8, 8 en 2/4, 24 en 12/8)."""
    return max(4, min(48, int(round(float(mb) * 4))))


def motif_propre(m, n, plafond=2):
    """Motif d'une mesure écrit par Miley : {sorte: grille de n caractères « X » fort, « x » normal, « o » fantôme, « . » silence}.
    Retourne le motif nettoyé, ou None s'il est inutilisable (mauvaise longueur, rien à jouer, bien trop chargé)."""
    if not isinstance(m, dict):
        return None
    out, total = {}, 0
    for k, g in m.items():
        k = str(k).strip().lower().replace(" ", "_").replace("-", "_")
        if k == "charleston":
            k = "hat"
        if k not in SORTES_MILEY or not isinstance(g, str):
            continue
        g = g.strip().replace(" ", "").replace("|", "")
        if len(g) != n or any(ch_ not in ".xXo" for ch_ in g):
            continue
        if "x" in g or "X" in g or "o" in g:
            out[k] = g
            total += sum(1 for ch_ in g if ch_ != ".")
    if total < 2 or total > plafond * n or not any(k in out for k in ("kick", "snare", "hat", "ride", "rim", "clap", "tom", "conga_low", "conga_high") + ap.SONS_NOUVEAUX):
        return None
    return out


def motifs_propres(brut, plan, mb, plafond=2):
    """{id_section: {"motif":…, "variante":…, "fin":…}} : ne garde que les sections du plan dont le motif principal est valide."""
    n = pas_par_mesure(mb)
    ids = {s["id"] for s in plan.get("sections") or []}
    out = {}
    if not isinstance(brut, dict):
        return out
    for sid, d in brut.items():
        if str(sid) not in ids or not isinstance(d, dict):
            continue
        m = motif_propre(d.get("motif"), n, plafond)
        if not m:
            continue
        e = {"motif": m}
        for cle in ("variante", "fin"):
            x = motif_propre(d.get(cle), n, plafond)
            if x:
                e[cle] = x
        out[str(sid)] = e
    return out


def composer_batterie(client, modele, plan, style, tempo, mesure, mb, kit=""):
    """Miley (Claude) écrit la batterie de la chanson : un motif par section (+ une variante et un remplissage de fin facultatifs).
    Retourne {id_section: {...}} ; vide en cas d'échec (les motifs automatiques prennent alors le relais)."""
    if client is None or not plan.get("sections"):
        return {}
    n = pas_par_mesure(mb)
    secs = "\n".join(f"- {s['id']} : {s['nom']}, {s['mesures']} mesures, énergie : {s.get('energie') or 'non précisée'}, accords : {', '.join(s.get('accords') or []) or '?'}"
                     for s in plan["sections"])
    instr = ", ".join(f"{v['instrument']} ({v.get('role', '?')})" for v in plan.get("voix") or [])
    exemple = "x...X...x...X..." if n == 16 else "x" + "." * (n - 1)
    consigne = (
        f"Tu es batteur-compositeur. Écris la BATTERIE d'une chanson de style « {style} », mesure {mesure}, tempo {int(tempo)}.\n"
        f"Instruments de la chanson : {instr}.\n" + regles_genre(style) + (_regle_signature(style) if n == 16 else "") + f"Sections :\n{secs}\n\n"
        f"FORMAT : une mesure = une grille de EXACTEMENT {n} caractères (un caractère = une double-croche ; le premier est le temps 1). "
        "« X » = coup fort, « x » = coup normal, « o » = note fantôme (très douce), « . » = silence. "
        f"Exemple pour une grosse caisse : \"{exemple}\" (longueur {n}). Sons permis : " + ", ".join(SORTES_MILEY) + ".\n"
        "Pour chaque section, donne : \"motif\" (la mesure de base, 2 à 5 sons superposés), et, si cela sert la musique, \"variante\" "
        "(jouée une mesure sur deux pour que le rythme respire) et \"fin\" (la DERNIÈRE mesure de la section : remplissage ou ponctuation vers la suite).\n"
        "RÈGLES MUSICALES : la batterie est le moteur de la chanson mais elle SERT les autres instruments. Varie vraiment d'une section à l'autre : "
        "intro et couplet doux = peu de sons (rim, charleston léger, grosse caisse espacée) ; refrain = plus plein (caisse claire ou clap, charleston ouvert, crash au début) ; "
        "pont = changement net (demi-temps, ride, toms) ; fin = apaisée. Adapte-toi au style et au tempo (un tempo lent ne demande pas de doubles-croches partout), "
        "ne répète pas toujours le même motif pop kick-snare-kick-snare, invente un groove propre à CETTE chanson (syncopes, décalages, notes fantômes) "
        "tout en gardant un pouls stable. Évite de tout remplir : le silence fait partie du rythme. Une grosse caisse sur le temps 1 des mesures importantes aide la basse.\n"
        "Réponds UNIQUEMENT par un objet JSON : {\"id_de_section\": {\"motif\": {\"kick\": \"…\", \"snare\": \"…\"}, \"variante\": {…}, \"fin\": {…}}, …} avec TOUTES les sections.")
    try:
        rep = ap.creer_message(client, model=modele, max_tokens=4000, messages=[{"role": "user", "content": consigne}])
        return motifs_propres(ap._extraire_json(ap._texte(rep)), plan, mb)
    except Exception as e_b:
        if type(e_b).__name__ in ("RerunException", "StopException"):
            raise
    return {}


def pattern_miley(entree, nbm, mb):
    """[(début en temps, sorte, vélocité)] d'une section à partir des motifs écrits par Miley."""
    n = pas_par_mesure(mb)
    pas = mb / n
    ev = []
    for m in range(nbm):
        if m == nbm - 1 and nbm >= 2 and entree.get("fin"):
            mo = entree["fin"]
        elif m % 2 == 1 and entree.get("variante"):
            mo = entree["variante"]
        else:
            mo = entree["motif"]
        for sorte, g in mo.items():
            ev += [(m * mb + i * pas, sorte, _VEL_MILEY[ch_]) for i, ch_ in enumerate(g) if ch_ != "."]
    return sorted(ev, key=lambda x: x[0])



def pattern_section(kit, beats, mb):
    """[(début, sorte, vélocité)] pour une section, avec le motif du kit."""
    if kit in KITS_PLUS and abs(mb - 4) < 1e-6:
        ev = []
        entree = KITS_PLUS[kit]
        for m in range(int(np.ceil(beats / mb))):
            motif = entree[2] if len(entree) > 2 and m % 2 == 1 else entree[1]
            for sorte, pos, v in motif:
                ev += [(m * mb + x, sorte, v) for x in pos]
        return sorted([e for e in ev if e[0] < beats - 1e-9], key=lambda e: e[0])
    return ap._pattern_batterie(beats, mb, kit_son(kit))


def _variations_batterie(out, typ, e, nbm, mb, calee):
    """Fait vivre le motif d'une section (4/4) : crash toutes les 4 mesures et charleston ouvert au refrain, demi-temps et ride au pont,
    petits remplissages en fin de phrase (4 et 8 mesures), notes fantômes au couplet. `calee` = la grosse caisse suit déjà la basse (on n'y touche pas)."""
    ev, ajout = list(out), []
    a_kick = any(s_ == "kick" for _, s_, _ in ev)
    a_hat = any(s_ == "hat" for _, s_, _ in ev)
    for m in range(nbm):
        o = m * mb
        p4, p8 = m % 4, m % 8
        if typ == "pont":
            ev = [x for x in ev if not (o - 1e-9 <= x[0] < o + mb - 1e-9 and x[1] in ("snare", "clap", "rim", "hat", "hat_open"))]
            mont = m / max(1, nbm - 1)
            ajout.append((o + 2.0, "snare", round(0.65 + 0.3 * mont, 2)))
            ajout += [(o + b, "ride", round(0.35 + 0.3 * mont, 2)) for b in (0, 1, 2, 3)]
            if m % 2 == 1 and m < nbm - 1:
                ajout.append((o + 3.5, "tom_high" if (m // 2) % 2 else "tom", 0.5))
        elif typ == "refrain" and e >= 2:
            if a_hat:
                ev = [(d, ("hat_open" if (abs(d - (o + 3.5)) < 1e-9 and s_ == "hat") else s_), (0.55 if (abs(d - (o + 3.5)) < 1e-9 and s_ == "hat") else v))
                      for d, s_, v in ev]
            if p4 == 0 and m > 0:
                ajout.append((o, "crash", 0.7))
            if a_kick and not calee and m % 2 == 1:
                ajout.append((o + 1.5, "kick", 0.7))
            if p4 == 3 and m < nbm - 1:
                if p8 == 7:
                    ajout += [(o + 3.0, "snare", 0.5), (o + 3.25, "snare", 0.58), (o + 3.5, "tom_high", 0.72), (o + 3.75, "tom", 0.82)]
                else:
                    ajout += [(o + 3.5, "snare", 0.55), (o + 3.75, "snare", 0.7)]
        elif typ in ("couplet", "intro", "outro"):
            if p8 == 7 and m < nbm - 1 and typ == "couplet":
                ajout += [(o + 3.5, "tom", 0.5), (o + 3.75, "tom_low", 0.6)]
            if typ == "couplet" and nbm >= 8 and m >= nbm // 2 and m % 2 == 0 and any(s_ == "snare" for _, s_, _ in ev):
                ajout.append((o + 1.75, "snare", 0.28))          # note fantôme : le couplet se tend vers le refrain
    return sorted(ev + ajout, key=lambda x: x[0])


def _caler_kick(out, attaques, nbm, mb, tol=0.13):
    """La grosse caisse suit la basse : on garde les coups sur les temps, on retire les coups en syncope que la basse ne joue pas,
    et on ajoute (2 par mesure au plus) les attaques de basse tombant sur une croche, hors des temps de caisse claire."""
    kicks = [x for x in out if x[1] == "kick"]
    if not kicks or not attaques:
        return out
    vk = max(v for _, _, v in kicks)
    reste = [x for x in out if x[1] != "kick"]
    snares = [d for d, s_, _ in reste if s_ in ("snare", "clap")]
    nouveaux = []
    for m in range(nbm):
        o = m * mb
        att = [b - o for b in attaques if o - 1e-9 <= b < o + mb - 1e-9]
        if not att:
            nouveaux += [x for x in kicks if o - 1e-9 <= x[0] < o + mb - 1e-9]
            continue
        deja = []
        for d, s_, v in kicks:
            if not (o - 1e-9 <= d < o + mb - 1e-9):
                continue
            rel = d - o
            if abs(rel - round(rel)) < 1e-6 or any(abs(rel - a_) <= tol for a_ in att):
                nouveaux.append((d, s_, v))
                deja.append(rel)
        ajouts = 0
        for a_ in sorted(att):
            a2 = round(a_ * 2) / 2.0
            if abs(a_ - a2) > tol or any(abs(a2 - r_) < 0.2 for r_ in deja) or ajouts >= 2:
                continue
            if any(abs((o + a2) - sd) < 0.2 for sd in snares):
                continue
            nouveaux.append((o + a2, "kick", round(vk * 0.85, 2)))
            deja.append(a2)
            ajouts += 1
    return sorted(reste + nouveaux, key=lambda x: x[0])


def _notes_accord_final(tonalite):
    """Notes MIDI de l'accord final (triade majeure ou mineure de la tonalité + tonique grave), ou [] si la tonalité n'est pas lisible."""
    m = re.match(r"\s*([A-Ga-g])([#b♯♭]?)\s*(m|min|minor|mineur|maj|major|majeur|dor|phr|mix|lyd)?\s*$", str(tonalite or ""), re.I)
    if not m:
        return []
    pc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1).upper()]
    pc += 1 if m.group(2) in ("#", "♯") else -1 if m.group(2) in ("b", "♭") else 0
    reste = (m.group(3) or "").lower()
    mineur = reste in ("m", "min", "minor", "mineur", "dor", "phr")
    r = 48 + (pc % 12)
    return [36 + (pc % 12), r, r + (3 if mineur else 4), r + 7]


def _fin_batterie(out, beats, mb):
    """Dernière section : remplissage au dernier temps de l'avant-dernière mesure, puis un seul coup (grosse caisse + crash) sur le 1er temps de la dernière mesure."""
    deb = beats - mb
    garde = [x for x in out if x[0] < deb - 1e-9]
    if deb - 1.0 >= 0:
        garde = [x for x in garde if x[0] < deb - 1.0 - 1e-9 or x[1] in ("crash", "ride")]
        garde += [(deb - 1.0 + i * 0.25, "snare", round(0.45 + 0.1 * i, 2)) for i in range(4)]
    garde += [(deb, "kick", 0.95), (deb, "crash", 0.95)]
    return sorted(garde, key=lambda x: x[0])


HATS_VIVANTS = True     # drill gabarit : charleston « vivant » (roulements en triolets / triples croches en fin de phrase, coupures, légères irrégularités d'humain)


def _hats_vivants(out, sec, typ, suivant, ch, k):
    """Drill gabarit : donne du mouvement aux charlestons d'une section (événements en temps, relatifs au début de la section).
    - fin de chaque phrase de 4 mesures : roulement en triolets ou en triples croches qui monte en force vers la caisse claire ;
    - dernière mesure avant un refrain : le charleston se tait sur les 2 derniers temps (la caisse claire reste), comme dans les drills de référence ;
    - de temps en temps, une mesure de couplet sans charleston (respiration) ;
    - irrégularités d'humain : léger décalage et force variable des charlestons, notes fantômes un peu en retard ; la grosse caisse et la 808 ne bougent pas."""
    import random
    rd = random.Random(hashlib.md5((str(ch.get("uid", "")) + "hv" + str(k)).encode()).hexdigest())
    n = int(sec["mesures"])
    est_hat = lambda s_: s_ in ("hat", "hat_open")
    res = list(out)
    suiv_refrain = bool(suivant) and ("refrain" in suivant["nom"].lower() or "chorus" in suivant["nom"].lower())

    def couper(b0, b1):
        nonlocal res
        res = [e_ for e_ in res if not (est_hat(e_[1]) and b0 - 1e-9 <= e_[0] < b1 - 1e-9)]
    if typ in ("couplet", "refrain") and n >= 4:
        for m in range(n):
            if m % 4 == 3:
                style = rd.choice(["triolets", "triples", "triolets", "double"])
                if style == "triolets":
                    b0 = m * 4 + 3.0
                    couper(b0, b0 + 1.0)
                    res += [(b0 + i / 3.0, "hat", round(0.32 + 0.09 * i, 2)) for i in range(3)]
                elif style == "triples":
                    b0 = m * 4 + 3.0
                    couper(b0, b0 + 1.0)
                    res += [(b0 + i * 0.125, "hat", round(0.30 + 0.05 * i, 2)) for i in range(8)]
                else:
                    b0 = m * 4 + 2.5
                    couper(b0, b0 + 1.5)
                    res += [(b0 + i * 0.25, "hat", round(0.3 + 0.06 * i, 2)) for i in range(6)] + [(m * 4 + 3.75, "hat_open", 0.5)]
        if typ == "couplet" and suiv_refrain and rd.random() < 0.7:
            couper((n - 1) * 4 + 2.0, n * 4.0)                       # la dernière mesure avant le refrain : le charleston se tait sur les 2 derniers temps
        if typ == "couplet" and n >= 8 and rd.random() < 0.4:
            m = rd.choice([1, 5]) if n > 5 else 1
            couper(m * 4 + 0.0, m * 4 + 4.0)                         # une mesure qui respire
    sortie = []
    for d, s_, v in res:
        if est_hat(s_):
            d = d + rd.uniform(-0.012, 0.012) + (0.02 if v < 0.3 else 0.0)
            v = min(1.0, v * rd.uniform(0.86, 1.0))
        elif s_ in ("snare", "clap", "rim"):
            d = d + rd.uniform(0.0, 0.01)                              # caisse claire très légèrement derrière le temps
        sortie.append((max(0.0, d), s_, v))
    return sorted(sortie, key=lambda e_: e_[0])


def construire_batterie(ch, kit, mb, percussions=False, tambourin=False, roulement=False, break_pont=False, variations=False, basse=None, fin=False, miley=True):
    """Piste de batterie qui suit la structure : douce dans l'intro, pleine dans les refrains, avec des roulements aux changements
    de section et une cymbale crash quand l'énergie monte. Retourne ([(temps, sorte, vélocité)], nombre de temps total).
    variations : motifs qui changent selon la section (crash/charleston ouvert au refrain, demi-temps et ride au pont, remplissages de fin de phrase) ;
    basse : liste des attaques de la basse (en temps) -> la grosse caisse les suit ; fin : vraie fin (dernier remplissage puis coup final)."""
    plan = ch["plan"]
    par = {s["id"]: s for s in plan["sections"]}
    ev, pos, prec = [], 0.0, None
    ordre = plan["ordre"]
    for k, sid in enumerate(ordre):
        sec = par[sid]
        beats = sec["mesures"] * mb
        e = niveau_energie(sec.get("energie") or sec.get("nom"))
        mot = (plan.get("batterie_motifs") or {}).get(sid) if miley else None
        base = pattern_miley(mot, sec["mesures"], mb) if mot else pattern_section(kit, beats, mb)
        suivant = par[ordre[k + 1]] if k + 1 < len(ordre) else None
        fill = bool(suivant) and (niveau_energie(suivant.get("energie") or suivant.get("nom")) > e or "refrain" in suivant["nom"].lower()
                                  or "chorus" in suivant["nom"].lower()) and beats >= 2 * mb
        if mot and mot.get("fin"):
            fill = False                    # Miley a écrit elle-même le remplissage de fin de section
        out = []
        for d, sorte, v in base:
            if mot:
                pass
            elif e == 0:
                sorte = "rim" if sorte in ("snare", "clap") else "hat" if sorte == "hat_open" else sorte
                v *= 0.65
            elif e == 1:
                v *= 0.85
            if fill and d >= beats - min(mb, 1.0) - 1e-9:
                continue
            out.append((d, sorte, min(1.0, v)))
        quatre = abs(mb - 4) < 1e-6
        typ = type_section(sec)
        calee = False
        if basse and quatre and not mot:
            rel = [b - pos for b in basse if pos - 1e-9 <= b < pos + beats - 1e-9]
            if rel:
                out = _caler_kick(out, rel, sec["mesures"], mb)
                calee = True
        if variations and quatre and sec["mesures"] >= 2 and not mot:
            out = _variations_batterie(out, typ, e, sec["mesures"], mb, calee)
        est_break = break_pont and any(m_ in sec["nom"].lower() for m_ in ("pont", "bridge", "break"))
        if est_break:
            out = [(d, sorte, v) for d, sorte, v in out if d >= mb - 1e-9]      # silence de batterie sur la première mesure
        if fill and roulement and abs(mb - 4) < 1e-6:
            out = [x for x in out if x[0] < beats - 2.0 - 1e-9]
            out += [(beats - 2.0 + i * 0.25, "snare", round(0.4 + 0.07 * i, 2)) for i in range(8)]       # montée de caisse claire en doubles-croches
        elif fill:
            f = beats - 1.0 if mb >= 3 else beats - 0.5
            out += [(f, "snare", 0.55), (f + 0.25, "snare", 0.65), (f + 0.5, "tom", 0.75), (f + 0.75, "tom_low", 0.85)] if mb >= 3 \
                else [(f, "tom", 0.75), (f + 0.25, "tom_low", 0.85)]
        if e == 2 and (prec is None or prec < 2) and not est_break:
            out.append((0.0, "crash", 0.8))
        if tambourin and e >= 1:
            pas_t = 0.5 if (e == 2 and abs(mb - 4) < 1e-6) else 1.0
            out += [(x, "tambourin", 0.35 if e == 2 else 0.25) for x in np.arange(0, beats, pas_t)]
        if percussions and e >= 1:
            pas = 0.5 if abs(mb - 4) < 1e-6 else 1.0
            out += [(x, "shaker", 0.22) for x in np.arange(0, beats, pas)]
            if e == 2 and abs(mb - 4) < 1e-6:
                out += [(m * mb + x, "conga_high", 0.4) for m in range(sec["mesures"]) for x in (1.5, 3.5)]
        if fin and k == len(ordre) - 1 and quatre and beats >= mb:
            out = _fin_batterie(out, beats, mb)
        if HATS_VIVANTS and quatre and ch.get("kick_mode"):
            out = _hats_vivants(out, sec, typ, suivant, ch, k)
        ev += [(pos + d, sorte, v) for d, sorte, v in out]
        pos += beats
        prec = e
    return sorted(ev, key=lambda x: x[0]), pos


def _crash(vel):
    n = int(1.6 * ap.SR)
    t = np.arange(n) / ap.SR
    return np.diff(ap._RNG.standard_normal(n + 1)) * np.exp(-t * 3.2) * 0.35 * vel


def _tambourin(vel):
    """Tambourin synthétique : bruit aigu très bref avec léger tintement."""
    n = int(0.12 * ap.SR)
    t = np.arange(n) / ap.SR
    bruit = np.diff(ap._RNG.standard_normal(n + 1))
    return (bruit * np.exp(-t * 38) * 0.28 + np.sin(2 * np.pi * 6200 * t) * np.exp(-t * 60) * 0.06) * vel


def audio_batterie(evs, tempo, n_total, kit):
    """Signal mono de la batterie (synthèse interne)."""
    spb = 60.0 / tempo
    tampon = np.zeros(max(n_total, int(max((e[0] for e in evs), default=0) * spb * ap.SR) + 3 * ap.SR), dtype=np.float64)
    for d, sorte, v in evs:
        son = _crash(v) if sorte == "crash" else _tambourin(v) if sorte == "tambourin" else ap.synth_batterie(sorte, v * 0.7, kit_son(kit))
        a = int(d * spb * ap.SR)
        son = np.asarray(son, dtype=np.float64)[:max(0, len(tampon) - a)]
        tampon[a:a + len(son)] += son
    return tampon


# ------------------------------------------------------------------ réglages, mixage, rendu

def _cb_kit(ch, k, nom, instr):
    """Bouton « Appliquer » d'un kit de son : règle la voix k de la chanson, puis fait recharger les curseurs."""
    v = ch["voix"][k]
    if v["instrument"] != instr:
        return
    appliquer_kit(v, None if nom == "(aucun)" else nom)
    ch["mixv"] = ch.get("mixv", 0) + 1


def _est_pad_drill(ch, v):
    return bool(ch.get("kick_mode") and v["instrument"] == "Synthé (lead)" and v["role"] == "nappe")


def _est_guitare_drill(ch, v):
    return bool(ch.get("kick_mode") and v["instrument"] == "Guitare électrique" and v["role"] == "ostinato")


def _fondus_pad_drill(ch, v):
    """Pad polysynthé du drill (gabarit) : un fondu de sortie de 2 s à la fin de chaque section où il joue."""
    if not (ch.get("kick_mode") and v["instrument"] == "Synthé (lead)" and v["role"] == "nappe"):
        return []
    secs = {s["id"]: s for s in ch["plan"]["sections"]}
    m, out = 0, []
    for i in ch["plan"]["ordre"]:
        s = secs.get(i)
        if not s:
            continue
        m += s["mesures"]
        if v["instrument"] in s["actives"]:
            out.append({"type": "out", "mesure": m, "duree": 2.0})
    return out


def reglages_defaut(ch):
    """Réglages modifiables après la composition (instrument, timbre, volume, sections où l'instrument joue / est réduit, batterie)."""
    ids = [s["id"] for s in ch["plan"]["sections"]]
    arr = ap.arrangement_par_defaut(ch["style"])
    return {"voix": [{"instrument": v["instrument"], "timbre": v.get("timbre"),
                      "volume": (VOLUME_VOIX_CHANT if v["instrument"] == "Voix (chant)" else (23 if _est_pad_drill(ch, v) else 6 if _est_guitare_drill(ch, v) else int(100 * VOLUME_ROLE.get(v["role"], 0.8) * volume_instr(v["instrument"], v.get("timbre"))))),
                      "joue": [i for i in ids], "reduit": (["B"] if _est_pad_drill(ch, v) else list(v.get("reduit", []))), **({"reduit_pct": 53} if _est_pad_drill(ch, v) else {}),
                      "mix": mix_propre(v.get("mix"), v["role"], v["instrument"], v.get("timbre")), "doublure": doublure_propre(v.get("doublure")),
                      "eq": eq_propre(v.get("eq")), "compression": max(0, min(100, int(v.get("compression") or 0))), "silences": silences_propres(v.get("silences")), "fondus": fondus_propres(v.get("fondus") or _fondus_pad_drill(ch, v)),
                      "respirations": bool(v.get("respirations", v["instrument"] == "Voix (chant)")),
                      "expression": bool(v.get("expression", v["instrument"] == "Voix (chant)")),
                      "kit": (v.get("kit") if kit_de(v["instrument"], v.get("kit")) else None)} for v in ch["voix"]],
            "silences_batterie": silences_propres((ch.get("plan") or {}).get("silences_batterie")),
            "fondus_batterie": fondus_propres((ch.get("plan") or {}).get("fondus_batterie")),
            "batterie": True, "batterie_miley": True, "kit": kit_defaut(ch, arr), "vol_batterie": 100, "batterie_puissante": True, "mix_batterie": {"kick": 1.15, "snare": 1.2}, "percussions": False, "nuances": True,
            "basse_auto": True, "accords_auto": True, "variations": True, "kick_basse": True, "vraie_fin": True,
            "modulation": max(0, min(3, int((ch.get("plan") or {}).get("modulation") or 0))), "dernier_refrain_fort": bool((ch.get("plan") or {}).get("dernier_refrain_fort")),
            "montees": montees_propres((ch.get("plan") or {}).get("montees"), mesures_totales(ch["plan"])), "montees_actives": True}


_CHAMPS_VOIX_REGL = ("timbre", "reduit", "mix", "doublure", "eq", "compression", "silences", "fondus", "respirations", "expression", "kit")
_CHAMPS_PLAN_REGL = ("silences_batterie", "fondus_batterie", "modulation", "dernier_refrain_fort", "montees")


def _jsonable(o):
    return json.loads(json.dumps(o, ensure_ascii=False, default=str))


def reglages_depart(ch):
    """Réglages affichés au départ : ceux de la composition, recouverts par ceux que l'utilisateur a ENREGISTRÉS avec la chanson (bouton « Enregistrer »)."""
    b = reglages_defaut(ch)
    sv = ch.get("reglages_sauves")
    if isinstance(sv, dict):
        for k_, v_ in sv.items():
            if k_ == "voix":
                for i, rv in enumerate(v_ or []):
                    if i < len(b["voix"]) and isinstance(rv, dict) and rv.get("instrument") and b["voix"][i]["instrument"] == rv.get("instrument", b["voix"][i]["instrument"]):
                        b["voix"][i].update({kk: vv for kk, vv in rv.items()})
                    elif i < len(b["voix"]) and isinstance(rv, dict):
                        b["voix"][i].update({kk: vv for kk, vv in rv.items() if kk != "timbre"})
            elif k_ in b and k_ not in ("section", "solo"):
                b[k_] = v_
    return b


def instantane_initial(ch):
    """Photographie des réglages tels qu'ils sont à la composition (prise une seule fois), pour « Revenir à la version initiale »."""
    if "_init_reg" not in ch:
        ch["_init_reg"] = _jsonable({"voix": [{c: v.get(c) for c in _CHAMPS_VOIX_REGL if c in v} for v in ch["voix"]],
                                     "plan": {c: (ch.get("plan") or {}).get(c) for c in _CHAMPS_PLAN_REGL if c in (ch.get("plan") or {})}})
    return ch["_init_reg"]


def revenir_version_initiale(ch):
    """Remet tous les réglages dans l'état de la composition (réglages enregistrés, kits, mix, silences, fondus, compression, montées…). Les notes ne changent pas."""
    ini = instantane_initial(ch)
    ch.pop("reglages_sauves", None)
    if len(ini.get("voix", [])) == len(ch["voix"]):
        for v, iv in zip(ch["voix"], ini["voix"]):
            for c in _CHAMPS_VOIX_REGL:
                if c in iv:
                    v[c] = json.loads(json.dumps(iv[c]))
                else:
                    v.pop(c, None)
    pl = ch.get("plan") or {}
    for c in _CHAMPS_PLAN_REGL:
        if c in (ini.get("plan") or {}):
            pl[c] = json.loads(json.dumps(ini["plan"][c]))
        else:
            pl.pop(c, None)
    ch["rvers"] = int(ch.get("rvers", 0)) + 1      # tous les curseurs de réglage sont recréés à leur valeur de départ


def occurrences(plan):
    """[{sid, rang, nb, cle, nom, debut_m, fin_m}] : chaque passage de la chanson (couplet 1, couplet 2, refrain 1…). cle = id de section s'il passe une seule fois, sinon « id#rang »."""
    par = {s_["id"]: s_ for s_ in plan["sections"]}
    nb = {}
    for sid in plan["ordre"]:
        nb[sid] = nb.get(sid, 0) + 1
    vus, out, pos = {}, [], 1
    for sid in plan["ordre"]:
        vus[sid] = vus.get(sid, 0) + 1
        sec = par[sid]
        nom_ = str(sec.get("nom") or sid)
        out.append({"sid": sid, "rang": vus[sid], "nb": nb[sid], "cle": sid if nb[sid] == 1 else f"{sid}#{vus[sid]}",
                    "nom": f"{nom_} {vus[sid]}" if nb[sid] > 1 else nom_, "debut_m": pos, "fin_m": pos + sec["mesures"] - 1})
        pos += sec["mesures"]
    return out


def _vise(sel, sid, rang):
    """Une sélection (ids de section et/ou clés « id#rang ») vise-t-elle ce passage ? Un id seul vise tous les passages de la section."""
    return bool(sel) and (sid in sel or f"{sid}#{rang}" in sel)


def _developper(tokens, plan):
    """Ids de section seuls -> clés de chaque passage (pour l'affichage) ; les clés « id#rang » restent."""
    cles = []
    oc = occurrences(plan)
    for t in tokens or []:
        for o in oc:
            if (t == o["sid"] or t == o["cle"]) and o["cle"] not in cles:
                cles.append(o["cle"])
    return cles


def debuts_mesures(plan, tempo, mb, plus_tempo=()):
    """([début de chaque mesure en secondes] + [fin], [nom du passage de chaque mesure]) : sert au compteur de mesures du lecteur.
    plus_tempo = [(temps de départ, BPM en plus au total)] : les accélérations de la montée."""
    oc = occurrences(plan)
    total = sum(o["fin_m"] - o["debut_m"] + 1 for o in oc)
    pal = sorted(plus_tempo or [])
    deb, t = [], 0.0
    for m in range(total + 1):
        deb.append(round(t, 3))
        b0 = m * mb
        bpm = tempo
        for bb, p in pal:
            if bb <= b0 + 1e-9:
                bpm = tempo + p
        t += mb * 60.0 / bpm
    noms = []
    for o in oc:
        noms += [o["nom"]] * (o["fin_m"] - o["debut_m"] + 1)
    return deb, noms


def lecteur_avec_mesures(st, audio, fmt, plan, tempo, mb, plus_tempo=()):
    """Lecteur audio avec, sous la barre de lecture, un compteur « Mesure 5 / 32 · Couplet 1 » qui suit l'écoute (et les déplacements dans la barre)."""
    import base64 as _b64
    import json as _json
    try:
        if len(audio) > 14_000_000:
            raise ValueError("fichier trop gros pour le lecteur à compteur")
        import streamlit.components.v1 as _cp
        deb, noms = debuts_mesures(plan, tempo, mb, plus_tempo)
        src = "data:%s;base64,%s" % (fmt, _b64.b64encode(audio).decode("ascii"))
        html = ("<div style='font-family:sans-serif'><audio id='a' controls style='width:100%%' src='%s'></audio>"
                "<div id='c' style='text-align:center;font-size:20px;font-weight:600;margin-top:6px;color:#444'>Mesure 1 / %d</div></div>"
                "<script>var D=%s,N=%s,T=%d,a=document.getElementById('a'),c=document.getElementById('c');"
                "function maj(){var t=a.currentTime,m=0;while(m<T-1&&D[m+1]<=t)m++;"
                "c.textContent=(t>=D[T]?'Fin':'Mesure '+(m+1)+' / '+T)+(t<D[T]&&N[m]?' \u00b7 '+N[m]:'');}"
                "a.addEventListener('timeupdate',maj);a.addEventListener('seeked',maj);a.addEventListener('play',maj);"
                "setInterval(function(){if(!a.paused)maj();},150);</script>") % (src, len(noms), _json.dumps(deb), _json.dumps(noms), len(noms))
        _cp.html(html, height=110)
        return True
    except Exception as e:
        if type(e).__name__ in ("RerunException", "StopException"):
            raise
        st.audio(audio, format=fmt)
        return False


def _intervalles_gain(ch, mb, reduit, nuances=True, pct=50, augmente=(), pct_aug=30):
    """[(début_temps, fin_temps, facteur)] pour chaque section de la chanson (facteur = nuance de la section × réduction éventuelle)."""
    plan = ch["plan"]
    par = {s["id"]: s for s in plan["sections"]}
    out, pos, vus = [], 0.0, {}
    for sid in plan["ordre"]:
        sec = par[sid]
        vus[sid] = vus.get(sid, 0) + 1
        f = (FACTEUR_ENERGIE[niveau_energie(sec.get("energie") or sec.get("nom"))] if nuances else 1.0) * ((1.0 - max(0, min(100, pct)) / 100.0) if _vise(reduit, sid, vus[sid]) else 1.0) \
            * ((1.0 + max(0, min(100, pct_aug)) / 100.0) if _vise(augmente, sid, vus[sid]) else 1.0)
        out.append((pos, pos + sec["mesures"] * mb, f))
        pos += sec["mesures"] * mb
    return out


def _facteur(intervalles, d):
    for a, b, f in intervalles:
        if a - 1e-9 <= d < b - 1e-9:
            return f
    return intervalles[-1][2] if intervalles else 1.0


def _courbe(n, intervalles, tempo):
    g = np.ones(n, dtype=np.float64)
    for a, b, f in intervalles:
        g[int(a * 60.0 / tempo * ap.SR):min(n, int(b * 60.0 / tempo * ap.SR))] = f
    k = max(1, int(0.04 * ap.SR))
    return np.convolve(g, np.ones(k) / k, mode="same")


def _pan_gains(pan):
    ang = (pan + 1) * np.pi / 4
    return float(np.cos(ang)), float(np.sin(ang))


PANS = [0.0, -0.35, 0.35, -0.6, 0.6, -0.2, 0.2, -0.8, 0.8, -0.45, 0.45, 0.0]
MAX_FONDUS, MAX_SILENCES = 6, 5


def _zones_silence(sil, mb, tempo, decal=0.0):
    """[(mesure, de_s, à_s)] -> [(début, fin)] en temps. mesure : numéro (à partir de 1) dans la chanson entière ; de_s / à_s : secondes écoulées depuis le début de cette
    mesure (un silence peut déborder sur les mesures suivantes). decal = temps à retrancher (écoute d'une section seule)."""
    out = []
    k = tempo / 60.0
    for z in (sil or [])[:MAX_SILENCES]:
        try:
            m, t0, t1 = int(z[0]), float(z[1]), float(z[2])
        except Exception:
            continue
        if m < 1:
            continue
        if t0 > t1:
            t0, t1 = t1, t0
        if t1 - t0 < 1e-6:
            continue
        a, b = (m - 1) * mb + t0 * k - decal, (m - 1) * mb + t1 * k - decal
        if b > 1e-9:
            out.append((max(0.0, a), b))
    return out


def silences_propres(lst, total=None):
    """Silences valides [[mesure, de_s, à_s], ...] (5 au plus) ; mesure de 1 à total si connu."""
    out = []
    for z in (lst or []) if isinstance(lst, (list, tuple)) else []:
        try:
            m, t0, t1 = int(z[0]), round(float(z[1]), 2), round(float(z[2]), 2)
        except Exception:
            continue
        if t0 > t1:
            t0, t1 = t1, t0
        if m < 1 or (total and m > total) or t0 < 0 or t1 - t0 < 0.05 or t1 > 60:
            continue
        out.append([m, t0, t1])
    return out[:MAX_SILENCES]


def fondus_propres(lst, total=None):
    """Fondus valides [{"type": "in"|"out", "mesure": m, "duree": s}, ...] (3 au plus)."""
    out = []
    for f in (lst or []) if isinstance(lst, (list, tuple)) else []:
        try:
            m, du = int(f["mesure"]), round(float(f.get("duree") or 2.0), 2)
        except Exception:
            continue
        sens = "out" if str(f.get("type", "")).lower() in ("out", "sortie", "fade out", "fade_out") else "in"
        if m < 1 or (total and m > total) or not 0.5 <= du <= 60:
            continue
        out.append({"type": sens, "mesure": m, "duree": du})
    return out[:MAX_FONDUS]


def _fenetres_fondu(fondus, mb, tempo, decal=0.0):
    """[{"type": "in"|"out", "mesure": m, "duree": s}] -> [(début, fin, sens)] en temps.
    Entrée : commence au début de la mesure m ; sortie : finit à la fin de la mesure m. Hors de ces fenêtres, le volume n'est pas touché."""
    out = []
    k = tempo / 60.0
    for f in (fondus or [])[:MAX_FONDUS]:
        try:
            m, du = int(f["mesure"]), max(0.1, float(f.get("duree") or 2.0))
            sens = "out" if f.get("type") == "out" else "in"
        except Exception:
            continue
        if m < 1:
            continue
        if sens == "in":
            a = (m - 1) * mb - decal
            b = a + du * k
        else:
            b = m * mb - decal
            a = b - du * k
        if b > 1e-9:
            out.append((max(0.0, a), b, sens))
    return sorted(out)


def _sans_silence(events, zones, coupures=()):
    """Retire les notes qui commencent dans un silence ; une note commencée avant est raccourcie à l'entrée du silence.
    coupures : instants où les notes en cours sont aussi coupées (bords des fondus, pour éviter un saut de volume sur une note tenue)."""
    if not zones and not coupures:
        return list(events)
    pts = [a for a, _ in zones] + list(coupures)
    out = []
    for e in events:
        d, du = e[0], e[1]
        if any(a - 1e-9 <= d < b - 1e-9 for a, b in zones):
            continue
        for a in pts:
            if d < a - 1e-9 < d + du:
                du = max(0.02, a - d)
        out.append((d, du) + tuple(e[2:]))
    return out


def _gain_fondu(fen, d):
    """Facteur (0 à 1) des fondus au temps d (1 hors des fenêtres)."""
    for a, b, sens in fen:
        if a - 1e-9 <= d <= b + 1e-9 and b > a:
            x = (d - a) / (b - a)
            return max(0.0, min(1.0, x if sens == "in" else 1.0 - x))
    return 1.0


def _env_fondu(fen, n, tempo):
    """Enveloppe d'amplitude (n échantillons) des fondus."""
    g = np.ones(n, dtype=np.float64)
    ech = lambda t: int(round(t * 60.0 / tempo * ap.SR))
    for a, b, sens in fen:
        i0, i1 = ech(a), min(n, ech(b))
        if i1 > i0:
            g[i0:i1] = np.linspace(0.0, 1.0, i1 - i0) if sens == "in" else np.linspace(1.0, 0.0, i1 - i0)
    return g


def expression_voix(events, tempo, fondu=None):
    """Expression d'une voix chantée, en messages MIDI (aucune note n'est changée ; sert au SoundFont et au fichier MIDI).
    1. VIBRATO : sur les notes tenues (1 temps ou plus), la hauteur ondule (≈ 5,5 Hz, ±25 centièmes de ton) après un court délai, de plus en plus fort.
    2. SOUFFLE : le volume (CC11) monte doucement vers la note la plus haute de chaque phrase puis redescend à la fin.
    3. GLISSÉS : début de phrase attaqué un peu en dessous puis rejoint ; fin de phrase sur une note tenue qui retombe légèrement.
    Renvoie [(tick, ordre, [type, a, b])] avec type 'bend' (a = 0..16383) ou 'cc' (a = numéro, b = valeur) ; le canal est ajouté par l'appelant.
    fondu = [(début, fin, 'in'|'out')] : les fondus de la voix sont combinés au souffle (même contrôleur de volume)."""
    import math
    tpq = 480
    ev = sorted((float(d), float(du), int(h)) for (d, du, h, _v) in events if du > 0)
    if not ev:
        return []
    out = []
    CENTRE = 8192
    st_ = 4096.0                                   # unités de pitch bend par demi-ton (plage ±2 demi-tons)

    def bend(t, demi, ordre):
        out.append((int(round(t * tpq)), ordre, ["bend", int(max(0, min(16383, round(CENTRE + demi * st_)))), 0]))
    bend(0.0, 0.0, 0)
    # phrases : suite de notes séparées de moins de 0,4 temps
    phrases, cur = [], [ev[0]]
    for e in ev[1:]:
        fin_prec = max(x[0] + x[1] for x in cur)
        if e[0] - fin_prec >= 0.4:
            phrases.append(cur)
            cur = [e]
        else:
            cur.append(e)
    phrases.append(cur)
    cyc = 5.5 * 60.0 / max(40.0, float(tempo))      # cycles de vibrato par temps
    pas_v = 1.0 / (cyc * 8.0)
    for ph in phrases:
        for i, (d, du, h) in enumerate(ph):
            fin = d + du
            suivante = ph[i + 1][0] if i + 1 < len(ph) else None
            chevauche = suivante is not None and suivante < fin - 1e-6
            t_vib0, t_vib1 = d, fin
            if i == 0 and du >= 0.5:                 # glissé d'attaque : un demi-ton moins un peu, rejoint en 0,12 temps
                for k_, f_ in enumerate((-0.7, -0.45, -0.2, 0.0)):
                    bend(d + 0.04 * k_, f_, 0.8)
                t_vib0 = d + 0.16
            fin_phrase = i == len(ph) - 1
            if fin_phrase and du >= 1.0:             # chute légère de fin de phrase sur la dernière note tenue
                t_vib1 = fin - 0.3
            if du >= 1.0 and not chevauche:
                debut_v = max(t_vib0, d + 0.45)
                t = debut_v
                while t < t_vib1 - 1e-9:
                    ampl = 0.25 * min(1.0, (t - debut_v) / 0.6 + 0.25)
                    bend(t, ampl * math.sin(2 * math.pi * cyc * (t - debut_v)), 0.8)
                    t += pas_v
                bend(min(max(t_vib1, debut_v), fin), 0.0, 0.8)
            if fin_phrase and du >= 1.0 and not chevauche:
                for k_, f_ in enumerate((-0.15, -0.35, -0.6)):
                    bend(fin - 0.3 + 0.1 * k_ + 0.05, f_, 0.8)
            if suivante is None or suivante >= fin - 1e-6:
                bend(fin, 0.0, 0.5)                  # remise à zéro après la fin de note, avant l'attaque suivante
    # souffle (CC11) : monte vers la note la plus haute de la phrase, redescend à la fin
    def souffle(t):
        for ph in phrases:
            d0, d1 = ph[0][0], max(x[0] + x[1] for x in ph)
            if d0 - 1e-9 <= t <= d1 + 1e-9:
                pic = max(ph, key=lambda x: (x[2], -x[0]))
                tp = min(max(pic[0], d0 + 0.3 * (d1 - d0)), d0 + 0.8 * (d1 - d0))
                if t <= tp:
                    return 0.78 + 0.22 * ((t - d0) / max(1e-6, tp - d0))
                return 1.0 - 0.2 * ((t - tp) / max(1e-6, d1 - tp))
        return 1.0

    def fade(t):
        for fa, fb, sens in (fondu or []):
            if fb > fa and fa - 1e-9 <= t < fb:
                x = (t - fa) / (fb - fa)
                return x if sens == "in" else 1.0 - x
        return 1.0
    pts = set()
    for ph in phrases:
        t = ph[0][0]
        fin = max(x[0] + x[1] for x in ph)
        while t < fin:
            pts.add(round(t * 4) / 4.0)
            t += 0.25
        pts.add(fin)
    for fa, fb, sens in (fondu or []):
        t = fa
        while fb > fa and t < fb - 1e-9:
            pts.add(round(t, 4))
            t += 0.25
        pts.add(fb)
    for t in sorted(pts):
        x = max(0.0, min(1.0, souffle(t) * fade(t)))
        out.append((int(round(t * tpq)), 0.6, ["cc", 11, int(max(0, min(127, round(127 * x ** 0.5))))]))
    return out


def lignes_exportables(export):
    """[(indice, nom)] des lignes que l'on peut sortir seules (la batterie et les doublures sont exclues). « Voix (chant) » en premier."""
    if not export:
        return []
    res = [(i, c.get("nom_export") or f"Instrument {i + 1}") for i, c in enumerate(export["couches"])
           if c.get("canal") != 9 and c["events"] and c.get("nom_export") and "(doublure)" not in c["nom_export"]]
    return sorted(res, key=lambda x: (x[1] != "Voix (chant)", x[0]))


def phrases_de(events, ecart=0.4):
    """Notes de la ligne (triées) regroupées en phrases : [[(début, durée, hauteur, vel), …], …] ; une phrase se termine à un silence d'au moins `ecart` temps."""
    ev = sorted(events, key=lambda e: (e[0], e[2]))
    out, cur, fin = [], [], 0.0
    for e in ev:
        if cur and e[0] - fin >= ecart:
            out.append(cur)
            cur = []
        if not cur:
            fin = e[0] + e[1]
        else:
            fin = max(fin, e[0] + e[1])
        cur.append(e)
    if cur:
        out.append(cur)
    return out


def _nom_passage(export, debut_temps):
    m = int(debut_temps // export["mb"]) + 1
    for o in occurrences(export["plan"]):
        if o["debut_m"] <= m <= o["fin_m"]:
            return o["nom"], m
    return "", m


def ecrire_paroles(client, modele, export, idx, langue="Français", theme="", ambiance=""):
    """Paroles ORIGINALES écrites par Claude pour la ligne `idx` : une syllabe par note. Retourne (liste de syllabes par phrase, texte lisible par passage).
    Une seule demande à Claude ; les phrases dont le nombre de syllabes ne tombe pas juste sont ajustées (syllabes « ah » ajoutées ou fin retirée)."""
    phr = phrases_de(export["couches"][idx]["events"])
    if not phr:
        return [], ""
    lignes = []
    for i, ph in enumerate(phr):
        nom, m = _nom_passage(export, ph[0][0])
        durs = " ".join(f"{e[1]:g}" for e in ph[:24])
        sens = "".join("↑" if b[2] > a[2] else ("↓" if b[2] < a[2] else "=") for a, b in zip(ph, ph[1:]))
        lignes.append(f"{i + 1}. [{nom}, mesure {m}] {len(ph)} notes ; durées en temps : {durs} ; contour : {sens or '-'}")
    consigne = (f"Écris les PAROLES ORIGINALES (langue : {langue}) d'une chanson intitulée « {export.get('titre') or 'sans titre'} », thème : {theme or 'libre, cohérent avec le titre'}, ambiance : {ambiance or 'libre'}. "
                "Les paroles sont CHANTÉES sur les phrases musicales ci-dessous. Règles : exactement UNE syllabe par note (le nombre de notes de chaque phrase est donné) ; "
                "les syllabes accentuées tombent sur les notes longues ; des images simples et concrètes, pas de clichés ; tous les refrains reprennent les MÊMES paroles (et les phrases qui reviennent à l'identique dans un même refrain aussi) ; "
                "les couplets ont des paroles différentes ; rimes souples en fin de phrases paires. Rien de copié d'une chanson existante.\n"
                "Pour chaque phrase, réponds par une chaîne où les mots sont séparés par des espaces et les syllabes d'un même mot par des tirets (ex. « Dans la nuit les sou-ve-nirs »).\n"
                'Réponds uniquement par un objet JSON : {"phrases": ["…", "…"]} avec EXACTEMENT ' + str(len(phr)) + " chaînes, dans l'ordre.\n\n" + "\n".join(lignes))
    rep = ap.creer_message(client, model=modele, max_tokens=6000, messages=[{"role": "user", "content": consigne}])
    data = ap._extraire_json(ap._texte(rep))
    brutes = [str(x) for x in (data.get("phrases") if isinstance(data, dict) else data) or []]
    syll, texte, dernier = [], [], None
    for i, ph in enumerate(phr):
        b = brutes[i] if i < len(brutes) else ""
        mots = [m_ for m_ in re.split(r"\s+", b.strip()) if m_]
        sy = [x for m_ in mots for x in m_.split("-") if x]
        n = len(ph)
        sy = (sy + ["ah"] * n)[:n]
        syll.append(sy)
        nom, m = _nom_passage(export, ph[0][0])
        if nom != dernier:
            texte.append(("\n" if texte else "") + f"[{nom}]")
            dernier = nom
        texte.append(" ".join(sy))
    return syll, "\n".join(texte)


def midi_voix_seule(export, idx, syllabes=None):
    """MIDI de la ligne `idx` seule (sans effets d'expression), avec les paroles en messages « lyric » si `syllabes` est donné."""
    c = dict(export["couches"][idx], canal=0, programme=export["couches"][idx].get("programme", 0))
    c.pop("expr_voix", None)
    c["vol"], c["pan"] = 0.9, 0.0
    if syllabes:
        c["paroles"] = [x for ph in syllabes for x in ph]
        # les phrases viennent de phrases_de sur les mêmes notes : même ordre que le tri de l'écriture
    return ecrire_midi_pro([c], export["tempo"], ralenti=None, plus=export.get("plus"))


def midi_sans_voix(export, idx):
    """MIDI de tout sauf la ligne `idx` (instrumental pour chanter dessus)."""
    cs = [c for i, c in enumerate(export["couches"]) if i != idx and not c.get("groupe")]
    return ecrire_midi_pro(cs, export["tempo"], ralenti=export.get("ralenti"), plus=export.get("plus"))


def ecrire_midi_pro(couches, tempo, ralenti=None, plus=None):
    """Comme ap.ecrire_midi, avec en plus le volume (CC7) et le panoramique (CC10) de chaque instrument.
    ralenti = (temps_début, temps_fin, facteur_final) : ralentissement progressif du tempo (ritardando) en fin de chanson."""
    import struct
    tpq = 480
    vlq = ap._vlq
    plus = sorted((float(b_), float(p_)) for b_, p_ in (plus or []))       # accélération par paliers : [(temps, BPM en plus au total)]

    def plus_a(x):
        n = 0.0
        for b_, p_ in plus:
            if x >= b_ - 1e-9:
                n = p_
        return n
    cartes = {0: tempo + plus_a(0.0)}
    for b_, p_ in plus:
        cartes[int(round(b_ * tpq))] = tempo + p_
    if ralenti and ralenti[1] > ralenti[0]:
        b0, b1, f1 = ralenti
        x = b0
        while x < b1 - 1e-9:
            f = 1.0 - (1.0 - f1) * ((x - b0) / (b1 - b0))
            cartes[int(round(x * tpq))] = (tempo + plus_a(x)) * f
            x += 0.5
    t0, prec_t = b"", 0
    for tk in sorted(cartes):
        t0 += vlq(tk - prec_t) + b"\xff\x51\x03" + int(60000000 / cartes[tk]).to_bytes(3, "big")
        prec_t = tk
    pistes = [t0 + vlq(0) + b"\xff\x2f\x00"]
    for c in couches:
        canal, ev = c["canal"], []
        if canal != 9:
            ev.append((0, 0, bytes([0xC0 | canal, c["programme"] & 0x7F])))
        ev.append((0, 0, bytes([0xB0 | canal, 7, int(max(0, min(127, round(c.get("vol", 0.8) * 100))))])))
        ev.append((0, 0, bytes([0xB0 | canal, 10, int(max(0, min(127, round(64 + 63 * c.get("pan", 0.0)))))])))
        mx = c.get("mix")
        if mx and canal != 9:
            for cc, cle in ((91, "reverb"), (93, "chorus"), (74, "brillance"), (73, "attaque")):
                ev.append((0, 0, bytes([0xB0 | canal, cc, int(max(0, min(127, round(_entier(mx.get(cle), 0, 100, 50) * 1.27))))])))
        if canal != 9:
            def cc11(t, x, ordre=0, ev=ev, canal=canal):      # volume d'expression : amplitude ~ linéaire (racine du contrôleur)
                ev.append((int(round(t * tpq)), ordre, bytes([0xB0 | canal, 11, int(max(0, min(127, round(127 * max(0.0, min(1.0, x)) ** 0.5))))])))
            for (fa, fb, sens) in ([] if c.get("expr_voix") else (c.get("fondu") or [])):
                if fb <= fa:
                    continue
                t = fa
                while t < fb - 1e-9:
                    x = (t - fa) / (fb - fa)
                    cc11(t, x if sens == "in" else 1.0 - x)
                    t += 0.25
                cc11(fb, 1.0 if sens == "in" else 0.0)
                if sens == "out":
                    cc11(fb, 1.0, 0.5)        # après les fins de notes, avant les nouvelles attaques de la mesure suivante
        if c.get("expr_voix") and canal != 9 and c["events"]:
            for (tk_e, ord_e, m_e) in expression_voix(c["events"], tempo, c.get("fondu")):
                if m_e[0] == "bend":
                    ev.append((tk_e, ord_e, bytes([0xE0 | canal, m_e[1] & 0x7F, (m_e[1] >> 7) & 0x7F])))
                else:
                    ev.append((tk_e, ord_e, bytes([0xB0 | canal, m_e[1], m_e[2]])))
        if c.get("paroles"):
            for (d_, _du, _h, _v), mot in zip(sorted(c["events"], key=lambda e_: (e_[0], e_[2])), c["paroles"]):
                tb = str(mot).encode("utf-8")
                ev.append((int(round(d_ * tpq)), 0.9, b"\xff\x05" + vlq(len(tb)) + tb))
        for (d, du, h, v) in c["events"]:
            h = int(max(0, min(127, h)))
            vv = int(max(1, min(127, v * 127)))
            a = int(round(d * tpq))
            b = a + max(1, int(round(du * tpq)))
            ev.append((a, 1, bytes([0x90 | canal, h, vv])))
            ev.append((b, 0, bytes([0x80 | canal, h, 0])))
        ev.sort(key=lambda x: (x[0], x[1]))
        data, prec = b"", 0
        for (tk, _, msg) in ev:
            data += vlq(tk - prec) + msg
            prec = tk
        pistes.append(data + vlq(0) + b"\xff\x2f\x00")
    out = b"MThd" + struct.pack(">IHHH", 6, 1, len(pistes), tpq)
    for p in pistes:
        out += b"MTrk" + struct.pack(">I", len(p)) + p
    return out


def wav_stereo(g, d, sr=None):
    """Signal stéréo (échantillons gauche, droite) -> octets WAV 16 bits."""
    import io
    import wave
    st = np.empty((len(g), 2), dtype=np.result_type(np.asarray(g).dtype, np.float32))       # copies réduites au minimum (mémoire du serveur)
    st[:, 0], st[:, 1] = g, d
    np.clip(st, -1, 1, out=st)
    st *= 32767
    i16 = st.astype("<i2")
    del st
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr or ap.SR)
        w.writeframes(i16.tobytes())
    return buf.getvalue()


def _trace_memoire(etape):
    """Écrit dans le journal du serveur (Manage app) la mémoire utilisée : sert à repérer l'étape qui fait planter l'appli."""
    try:
        import resource
        rss = 0
        with open("/proc/self/status") as fh:
            for l_ in fh:
                if l_.startswith("VmRSS"):
                    rss = int(l_.split()[1]) // 1024
        enf = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024
        print(f"[MIRA-MEM] {etape} : appli {rss} Mo ; pic du plus gros sous-processus (fluidsynth/ffmpeg) {enf} Mo", flush=True)
    except Exception:
        pass


def _sf_brut(midi_octets, delai=240):
    """MIDI -> (signal stéréo float (n, 2), fréquence) avec fluidsynth, SANS normalisation (pour pouvoir mélanger plusieurs rendus). None si indisponible."""
    import os
    import shutil
    import subprocess
    import tempfile
    import wave
    exe, sf = shutil.which("fluidsynth"), ap.chemin_soundfont()
    if not exe or not sf:
        return None
    try:
        with tempfile.TemporaryDirectory() as dossier:
            mid, sortie = os.path.join(dossier, "in.mid"), os.path.join(dossier, "out.wav")
            with open(mid, "wb") as fh:
                fh.write(midi_octets)
            _trace_memoire("avant fluidsynth")
            r = subprocess.run([exe, "-ni", "-g", "1.0", "-r", "44100", "-F", sortie, sf, mid], capture_output=True, timeout=delai)
            _trace_memoire("après fluidsynth")
            if r.returncode != 0 or not os.path.exists(sortie):
                return None
            with wave.open(sortie, "rb") as w:
                nch, larg, fr, nb = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
                brut = w.readframes(nb)
        if larg != 2 or nb < 100:
            return None
        y = np.frombuffer(brut, dtype="<i2").astype(np.float32).reshape(-1, nch) / np.float32(32768.0)
        del brut
        if nch == 1:
            y = np.repeat(y, 2, axis=1)
        actif = np.where(np.abs(y).max(axis=1) > 0.002)[0]
        if len(actif) == 0:
            return None
        return y[:min(len(y), int(actif[-1]) + int(1.5 * fr))], fr
    except Exception:
        return None


def rendu_soundfont_stereo(midi_octets, delai=240):
    """MIDI -> WAV stéréo 44,1 kHz avec de vrais échantillons d'instruments (fluidsynth). Retourne des octets WAV ou None."""
    r = _sf_brut(midi_octets, delai)
    if r is None:
        return None
    y, fr = r
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
    return wav_stereo(y[:, 0], y[:, 1], fr)


def eq_propre(e):
    """Égaliseur valide ou None s'il ne change rien. Clés : coupe_graves (Hz, 0 = aucune, 20 à 500), coupe_aigus (Hz, 0 = aucune, 2000 à 20000),
    grave, medium, aigu (dB, -9 à +9 ; grave < 250 Hz, médium autour de 1 kHz, aigu > 4 kHz)."""
    if not isinstance(e, dict):
        return None

    def nb(c, lo, hi, zero_ok=False):
        try:
            v = float(e.get(c) or 0)
        except (TypeError, ValueError):
            return 0
        if zero_ok and v <= 0:
            return 0
        return max(lo, min(hi, v))
    out = {"coupe_graves": int(nb("coupe_graves", 20, 500, True)), "coupe_aigus": int(nb("coupe_aigus", 2000, 20000, True)),
           "grave": round(nb("grave", -9, 9), 1), "medium": round(nb("medium", -9, 9), 1), "aigu": round(nb("aigu", -9, 9), 1)}
    return out if any(out.values()) else None


def egaliser(x, sr, eq):
    """Égaliseur (par FFT, sans décalage de phase) : filtre passe-haut et passe-bas (12 dB par octave) et trois bandes (grave, médium, aigu) en dB.
    x : signal mono (n,) ou stéréo (n, 2). Retourne x inchangé si l'égaliseur est neutre.
    Calcul en simple précision (float32 / complex64), une voie à la fois, avec des longueurs de FFT « rondes » : moitié moins de mémoire qu'en double précision."""
    eq = eq_propre(eq)
    if not eq or len(x) < 16:
        return x
    n = x.shape[0]
    try:
        import scipy.fft as sf
        rfft, irfft = sf.rfft, sf.irfft
        N = sf.next_fast_len(n, real=True)
    except Exception:
        rfft, irfft, N = np.fft.rfft, np.fft.irfft, n
    f = np.fft.rfftfreq(N, 1.0 / sr).astype(np.float32)
    fs = np.maximum(f, np.float32(1.0))
    del f
    g_db = eq["grave"] / (1.0 + (fs / 250.0) ** 2) + eq["aigu"] / (1.0 + (4000.0 / fs) ** 2) \
        + eq["medium"] * np.exp(-(np.log2(fs / 1000.0) ** 2) / (2 * 1.2 ** 2))
    gain = (10 ** (g_db / 20.0)).astype(np.float32)
    del g_db
    if eq["coupe_graves"]:
        gain = gain / np.sqrt(1.0 + (eq["coupe_graves"] / fs) ** 4)
        gain[0] = 0.0
    if eq["coupe_aigus"]:
        gain = gain / np.sqrt(1.0 + (fs / eq["coupe_aigus"]) ** 4)
    del fs
    gain = gain.astype(np.float32)

    def une_voie(v):
        sp = rfft(np.ascontiguousarray(v, dtype=np.float32), n=N)
        sp *= gain
        r = irfft(sp, n=N)
        del sp
        return r[:n]
    if x.ndim == 2:      # une voie à la fois
        out = np.empty(x.shape, dtype=np.float32)
        for v_ in range(x.shape[1]):
            out[:, v_] = une_voie(x[:, v_])
        return out
    return une_voie(x)


def compresser(x, sr, k):
    """Compresseur de dynamique (k de 0 à 100 ; 0 = aucun) : réduit l'écart entre notes fortes et faibles, puis relève le niveau moyen (gain de compensation).
    x : signal mono (n,) ou stéréo (n, 2) ; la stéréo est traitée avec un même gain pour les deux voies. Seuil placé sous le pic du signal
    (de 6 dB à 18 dB selon k), rapport de 1:1 à 6:1, attaque ~10 ms, relâchement ~120 ms."""
    k = max(0.0, min(100.0, float(k or 0)))
    if k <= 0 or len(x) < 10:
        return x
    niv = np.abs(x).max(axis=1) if x.ndim == 2 else np.abs(x)
    hop = max(1, int(sr * 0.002))
    nh = len(niv) // hop + 1
    pics = np.pad(niv, (0, nh * hop - len(niv))).reshape(nh, hop).max(axis=1)
    utiles = pics[pics > 1e-5]
    if len(utiles) == 0:
        return x
    ref_db = 20 * np.log10(np.percentile(utiles, 99))
    seuil = ref_db - (6.0 + 12.0 * k / 100.0)
    rapport = 1.0 + 5.0 * k / 100.0
    niv_db = 20 * np.log10(pics + 1e-9)
    red = np.where(niv_db > seuil, (niv_db - seuil) * (1.0 - 1.0 / rapport), 0.0)
    a_att, a_rel = 1 - np.exp(-1 / 5.0), 1 - np.exp(-1 / 60.0)
    lisse, g = np.zeros(nh), 0.0
    for i in range(nh):
        t = red[i]
        g += (a_att if t > g else a_rel) * (t - g)
        lisse[i] = g
    compensation = 0.6 * (ref_db - seuil) * (1.0 - 1.0 / rapport)
    gain = 10 ** ((compensation - lisse) / 20.0)
    g_ech = np.interp(np.arange(len(niv)), (np.arange(nh) + 0.5) * hop, gain)
    if x.ndim == 2:
        out = np.array(x, dtype=np.float32)
        out *= g_ech.astype(np.float32)[:, None]
        return out
    return x * g_ech


DELAI_DEMARREUR_808 = 0.05                      # secondes : la 808 attend la fin du claquement du kick sec avant de démarrer
SIDECHAIN_808_SEC = 0.95                         # creux de la 808 sous un kick sec de drill (la grosse caisse sort devant)
SIDECHAIN_808 = 0.5                              # creux de volume de la 808 à chaque grosse caisse (0 = aucun, 0.5 = environ -6 dB)
BAT_COMPRESSION = 45                              # compression de la batterie « puissante »
BAT_EQ = {"grave": 3.0, "medium": 1.0, "aigu": 2.0}   # égaliseur de la batterie « puissante » (dB)
SON_808 = True     # True : le timbre « 808 » de « Basse synthé » est une vraie basse 808 fabriquée par le programme (avec SoundFont) ; False : simple basse synthé General MIDI


def _carte_secondes(tempo, ralenti=None, plus=None):
    """Fonction temps (en temps musicaux) -> secondes, avec la même carte de tempo que le fichier MIDI (accélérations par paliers, ralentissement final)."""
    plus = sorted((float(b_), float(p_)) for b_, p_ in (plus or []))

    def plus_a(x):
        n = 0.0
        for b_, p_ in plus:
            if x >= b_ - 1e-9:
                n = p_
        return n
    pts = {0.0: tempo + plus_a(0.0)}
    for b_, p_ in plus:
        pts[round(b_, 6)] = tempo + p_
    if ralenti and ralenti[1] > ralenti[0]:
        b0, b1, f1 = ralenti
        x = b0
        while x < b1 - 1e-9:
            pts[round(x, 6)] = (tempo + plus_a(x)) * (1.0 - (1.0 - f1) * ((x - b0) / (b1 - b0)))
            x += 0.5
    cles = sorted(pts)
    cum = [0.0]
    for i in range(1, len(cles)):
        cum.append(cum[-1] + (cles[i] - cles[i - 1]) * 60.0 / pts[cles[i - 1]])

    def sec(b):
        i = max(0, int(np.searchsorted(cles, b, side="right")) - 1)
        return cum[i] + (b - cles[i]) * 60.0 / pts[cles[i]]
    return sec


TIMBRES_808 = {"808": "ronde", "808 électrique": "electrique", "808 douce": "douce", "808 sub": "sub", "808 grime": "grime", "808 courte": "courte", "808 glissante": "glisse", "808 mélodique": "douce", "808 mélodique glissée": "glisse"}
SATURATION_808 = 1.45
PARALLELE_808 = False                                                     # True : sub sinus propre (< 100 Hz) + saturation seulement au-dessus (mélange en parallèle)
COUPURE_PARA_808 = 100.0
MIX_PARA_808 = (0.9, 0.55)                                                # (sub propre, harmoniques saturés)       # multiplicateur de la saturation de toutes les formes de 808
PLAFOND_808 = 40          # note la plus haute jouée (MIDI) : la 808 reste dans le registre grave (28 à 40, soit 41 à 82 Hz)
PLANCHER_808 = 28          # note la plus grave jouée (MIDI) : en dessous, on remonte d'une octave (les notes sous 40 Hz ne s'entendent pas sur un téléphone)
FORMES_808 = {
    # drive = saturation ; mord/mord_tau/mord_max = harmoniques mordantes à l'attaque ; tau = durée de résonance ; dive = plongeon de hauteur ; gl_min = durée mini (temps) d'une note qui glisse ; gl_tps = durée du glissé (s)
    "ronde":      dict(drive=2.4, mord=0.0,  mord_tau=0.28, mord_max=7,  tau=(1.5, 0.25), dive=0.8, gl_min=1.0, gl_tps=0.22),
    "electrique": dict(drive=4.85, mord=0.35, mord_tau=0.28, mord_max=7,  tau=(1.5, 0.25), dive=0.8, gl_min=1.0, gl_tps=0.22),
    "douce":      dict(drive=3.0, mord=0.25, mord_tau=0.22, mord_max=6,  tau=(1.5, 0.25), dive=0.8, gl_min=1.0, gl_tps=0.22),
    "sub":        dict(drive=1.3, mord=0.0,  mord_tau=0.28, mord_max=7,  tau=(2.2, 0.50), dive=0.5, gl_min=1.0, gl_tps=0.25),
    "grime":      dict(drive=6.5, mord=0.95, mord_tau=0.60, mord_max=11, tau=(1.5, 0.25), dive=0.9, gl_min=1.0, gl_tps=0.22),
    "courte":     dict(drive=3.2, mord=0.30, mord_tau=0.15, mord_max=6,  tau=(0.55, 0.10), dive=1.3, gl_min=1.0, gl_tps=0.18),
    "glisse":     dict(drive=2.8, mord=0.15, mord_tau=0.25, mord_max=6,  tau=(1.8, 0.30), dive=0.7, gl_min=0.4, gl_tps=0.34),
}


def synthese_808(events, sec, sr, longueur, forme="ronde", sub_propre=None):
    """Basse 808 : sinus grave avec plongeon de hauteur à l'attaque, longue résonance, saturation (pour s'entendre aussi sur un petit haut-parleur),
    et GLISSÉS : une note longue suivie sans silence d'une autre note proche glisse vers elle. Une seule note à la fois. Retourne un signal mono float32."""
    P = dict(FORMES_808.get(forme) or FORMES_808["ronde"])
    P["drive"] = P["drive"] * SATURATION_808                                  # plus de saturation : harmoniques, la 808 s'entend mieux
    if forme != "sub":
        P["mord"] = max(P["mord"], 0.12)                                      # un peu de mordant à l'attaque : la hauteur de la note est plus lisible
        P["mord_max"] = max(P["mord_max"], 6)
    y = np.zeros(int(longueur), dtype=np.float32)
    ev = sorted(((d, du, h, v) for (d, du, h, v) in events), key=lambda e: (e[0], e[2]))

    def plie(h):
        while h > 52:
            h -= 12
        while h < PLANCHER_808:
            h += 12
        while h > PLAFOND_808:
            h -= 12
        return h
    ev = [(d, du, plie(int(h)), v) for (d, du, h, v) in ev]
    glisse_prec = False
    if sub_propre is None:
        sub_propre = PARALLELE_808
    yc = np.zeros(int(longueur), dtype=np.float32) if sub_propre else None
    for i, (d, du, h, v) in enumerate(ev):
        t0, t1 = sec(d), sec(d + du)
        suiv = ev[i + 1] if i + 1 < len(ev) else None
        rel = 0.07
        if suiv is not None:
            tn = sec(suiv[0])
            if t1 > tn:
                t1 = tn
            if tn - t1 < 0.05:
                rel = 0.012
        glisse0 = bool(suiv is not None and du >= P["gl_min"] and suiv[0] - (d + du) < 0.06 and suiv[2] != h and abs(suiv[2] - h) <= 12)
        if forme != "courte" and not glisse0 and du >= 1.0:       # une 808 sonne : la note est tenue jusqu'à la suivante (au moins 2 temps), pas coupée net à sa durée écrite
            fin_t = sec(d + max(du, 2.0))
            if suiv is not None:
                fin_t = min(fin_t, sec(suiv[0]))
            if fin_t > t1:
                t1 = fin_t
                rel = 0.05
        dur = max(0.05, t1 - t0)
        n = int((dur + rel) * sr)
        s0 = int(t0 * sr)
        if n < 8 or s0 >= len(y):
            continue
        n = min(n, len(y) - s0)
        t = np.arange(n) / sr
        f0 = 440.0 * 2.0 ** ((h - 69) / 12.0)
        semis = np.zeros(n)
        glisse = bool(suiv is not None and du >= P["gl_min"] and suiv[0] - (d + du) < 0.06 and suiv[2] != h and abs(suiv[2] - h) <= 12)
        if glisse:
            tg = min(P["gl_tps"], 0.45 * dur)
            x = np.clip((t - (dur - tg)) / tg, 0.0, 1.0)
            semis = (suiv[2] - h) * (x * x * (3 - 2 * x))
        freq = f0 * 2.0 ** (semis / 12.0)
        if not glisse_prec:
            freq = freq * (1.0 + P["dive"] * np.exp(-t / 0.02))       # plongeon de hauteur : l'attaque percutante de la 808
        ph = 2.0 * np.pi * np.cumsum(freq) / sr
        w = np.sin(ph)
        tau = dur * P["tau"][0] + P["tau"][1]
        env = np.exp(-t / tau)
        env = env * np.minimum(1.0, t / 0.004)
        fin = np.clip((dur + rel - t) / rel, 0.0, 1.0)
        env = env * fin
        if P["mord"] > 0:
            # attache mordante (harmoniques de type dent de scie) qui claque à l'attaque puis s'éteint, sur le sub qui reste
            mord = sum(np.sin(k_ * ph) / k_ for k_ in range(2, P["mord_max"] + 1)) * P["mord"] * np.exp(-t / P["mord_tau"])
            w = w + mord
        if yc is not None:
            yc[s0:s0 + n] += (np.sin(ph) * env * max(0.05, min(1.0, float(v)))).astype(np.float32)
        w = np.tanh(P["drive"] * w) / np.tanh(P["drive"])
        y[s0:s0 + n] += (w * env * max(0.05, min(1.0, float(v)))).astype(np.float32)
        glisse_prec = glisse
    if yc is not None and len(y) > 16:
        F = np.fft.rfft(y.astype(np.float64))
        fr = np.fft.rfftfreq(len(y), 1.0 / sr)
        haut = np.clip((fr - COUPURE_PARA_808 * 0.8) / (COUPURE_PARA_808 * 0.4), 0.0, 1.0)   # passe-haut doux autour de la coupure
        y = (MIX_PARA_808[0] * yc + MIX_PARA_808[1] * np.fft.irfft(F * haut, len(y))).astype(np.float32)
    return y


MOTIFS_KICK_808 = ("chaque", "premier", "temps_forts", "alterne", "synco", "double")
_AUTO_KICK_808 = ("chaque",)       # en drill le kick tombe surtout en contretemps


def _kick_sec_808(attaques, mb, mode):
    """Kick sec posé à l'attaque de certaines notes de la basse 808 (comme sur les vrais drill : claquement net, puis la 808 s'épanouit).
    attaques : débuts des notes 808 (en temps). Motifs : chaque note ; première note de chaque mesure ; temps forts (1 et 3) ; une note sur deux ; contretemps + temps 1.
    Retourne [(temps, "kick_sec", vélocité)]."""
    att = sorted(set(round(a, 4) for a in attaques))
    out, par_mesure = [], {}
    for k, a in enumerate(att):
        m = int(a // mb + 1e-9)
        pos = a - m * mb
        par_mesure.setdefault(m, 0)
        premier = par_mesure[m] == 0
        par_mesure[m] += 1
        if mode == "chaque":
            ok = True
        elif mode == "premier":
            ok = premier
        elif mode == "temps_forts":
            ok = min(abs(pos - 0.0), abs(pos - 2.0)) < 0.13
        elif mode == "accent":       # clairsemé : la première note de chaque mesure, et les notes qui tombent sur le temps 1 ou 3
            ok = premier or min(abs(pos - 0.0), abs(pos - 2.0)) < 0.13
        elif mode == "alterne":
            ok = k % 2 == 0
        elif mode == "double":       # double kick avant la première note de chaque mesure : la basse attend le 2e kick pour démarrer ; les autres notes, un kick une fois sur deux
            ok = premier or k % 2 == 0
        else:       # synco
            ok = premier or abs(pos - round(pos)) > 0.2
        if ok:
            out.append((a, "kick_sec", 0.9 if premier else 0.75))
    return out


COMBOS_DEMARRAGE = [(1, 0.0), (1, 1.0), (2, 0.5), (1, 2.0), (3, 1.0), (2, 1.0), (1, 0.0), (3, 0.75)]       # (nombre de kicks successifs, attente en temps avant que la basse parte)


def _demarrage_808(couches808, ks, mb, attente="auto", salve="auto", graine="", mode_k=""):
    """Départ de la basse 808 par rapport aux kicks secs : avec le kick (attente 0), ou après 1 ou 2 temps ; s'il y a 2 ou 3 kicks successifs, la basse part sur le DERNIER.
    ks : kicks secs choisis [(temps, "kick_sec", vél)] (un par note 808 concernée). Décale les notes 808 concernées (elles raccourcissent d'autant) et ajoute les kicks de la salve.
    Auto : un cycle de départs tiré par chanson, un départ par mesure (la 1re note de chaque mesure) ; les autres notes gardent un kick simple avec la basse.
    Retourne la liste complète des kicks (avec la salve)."""
    import random
    rd = random.Random(int(hashlib.md5(("dem" + str(graine)).encode()).hexdigest()[:8], 16))
    cycle = rd.sample(COMBOS_DEMARRAGE, 4)
    if mode_k == "double" and salve == "auto":
        salve = "2"
    out, vus = [], set()
    for (a, _s, v) in sorted(ks):
        m = int(a // mb + 1e-9)
        premier = m not in vus
        vus.add(m)
        if attente == "auto" and salve == "auto":
            n, w = 1, 0.0               # par défaut : le kick et la 808 partent ensemble (simple, comme sur un vrai beat) ; les autres départs se choisissent à la main
        else:
            n = int(salve) if salve != "auto" else 1
            w = float(attente) if attente != "auto" else 0.0
        if n == 1 and w <= 0:
            out.append((a, "kick_sec", v))
            continue
        pas = (w / (n - 1)) if (n > 1 and w > 0) else 0.25
        s_tot = pas * (n - 1) if n > 1 else w
        cible = None
        for c_ in couches808:
            for i_, e_ in enumerate(c_["events"]):
                if abs(e_[0] - a) < 1e-3 and e_[1] - s_tot >= 0.5:
                    cible = (c_, i_, e_)
                    break
            if cible:
                break
        if cible is None:        # pas la place de décaler cette note : kick simple
            out.append((a, "kick_sec", v))
            continue
        c_, i_, e_ = cible
        c_["events"][i_] = (e_[0] + s_tot, e_[1] - s_tot) + tuple(e_[2:])
        if n == 1:
            out.append((a, "kick_sec", v))                       # un kick, la basse attend w temps
        else:
            out += [(a + j * pas, "kick_sec", v if j == n - 1 else v * 0.8) for j in range(n)]
    return out


def _stem_808(couches_808, sec, fr, n, kicks=None):
    """Basse 808 fabriquée ici (mono, longueur n) avec « sidechain » : la 808 baisse à chaque grosse caisse, pour que l'attaque du kick passe devant.
    kicks : débuts (en temps) des grosses caisses ; un élément peut être (temps, True) pour un kick sec (drill) : la 808 s'efface alors presque entièrement un instant,
    pour que le kick sorte en clair, comme sur une batterie, au lieu d'être noyé dans la basse."""
    stem = np.zeros(n, dtype=np.float32)
    ks = {round(b_[0], 3) for b_ in (kicks or []) if isinstance(b_, tuple) and b_[1]}
    sec0 = sec

    def sec(d):         # effet « démarreur » : sous un kick sec, la note 808 ne démarre qu'un instant après (le kick claque seul, puis le moteur prend)
        return sec0(d) + (DELAI_DEMARREUR_808 if round(d, 3) in ks else 0.0)
    for c in couches_808:
        st_ = synthese_808(c["events"], sec, fr, n, forme=c.get("forme808", "ronde"), sub_propre=c.get("sub_propre"))
        pic = float(np.max(np.abs(st_))) + 1e-9
        stem += st_ / pic * np.float32(NIVEAU_808 * 0.62 * max(0.0, min(2.0, float(c.get("vol", 0.8)) / 0.8)))     # le curseur de volume de la 808 agit sur toute son étendue
    if kicks:
        dip = np.zeros(len(stem), dtype=np.float32)
        tt = np.arange(int(0.4 * fr), dtype=np.float32) / np.float32(fr)
        c_norm = (SIDECHAIN_808 * np.exp(-tt / 0.09)).astype(np.float32)
        x_ = np.clip((tt - 0.5 * DELAI_DEMARREUR_808) / 0.07, 0.0, 1.0)
        c_sec = (SIDECHAIN_808_SEC * (0.5 + 0.5 * np.cos(np.pi * x_))).astype(np.float32)       # creux tenu un instant (le kick seul), puis la 808 monte doucement
        for b_ in kicks:
            b_t, sec_k = (b_ if isinstance(b_, tuple) else (b_, False))
            i0 = int(sec(b_t) * fr)
            courbe = c_sec if sec_k else c_norm
            if 0 <= i0 < len(dip):
                seg = dip[i0:i0 + len(courbe)]
                np.maximum(seg, courbe[:len(seg)], out=seg)
        stem *= (1.0 - dip)
    return stem


VOL_KICK_SEC = 0.14                   # 0,7 x 0,4 x 0,5 : kick sec (−60 % puis −50 %)
BATTERIE_DRILL = 1.3               # drill gabarit : le reste de la batterie (hats, caisse claire…) +30 %
NIVEAU_808 = 0.16                  # niveau général de la basse 808 dans le rendu final (1,0 = avant ; 0,4 = 60 % de moins)
HOOK_AERE = True                   # drill gabarit : accroche avec des silences
HAT_DENSE = True                   # drill gabarit : charleston plus dense, mesure 1 calme / mesure 2 chargée
HAT_VARIE = True                   # drill gabarit : charleston avec accents, notes douces et petit roulement avant la caisse claire
BASSE_CONTRASTE = True             # drill gabarit : mesure 2 = entrée tardive, mesure 4 = petite montée (d'après l'analyse de drills de référence)
BASSE_SIMPLE = True                # drill gabarit : une note longue par accord (le rythme est porté par les hi-hats)
BASSE_RYTHME_ACCROCHE = False       # drill gabarit : la 808 joue le rythme de l'accroche (sinon : le dessin de la « poche »)


def _ajouter_kicks_sec(wav_octets, kicks, tempo, ralenti, plus, gain=1.0):
    """Kick sec fabriqué ici (synthèse interne, hors SoundFont) et posé PAR-DESSUS le rendu : il ne dépend plus du kit de la SoundFont (qui le jouait faiblement ou le noyait).
    kicks : [(temps en battements, vélocité)]. Retourne de nouveaux octets WAV, ou l'original si impossible."""
    import io
    import wave
    try:
        with wave.open(io.BytesIO(wav_octets), "rb") as w:
            nch, fr, nb = w.getnchannels(), w.getframerate(), w.getnframes()
            brut = w.readframes(nb)
        base = np.frombuffer(brut, dtype="<i2").astype(np.float32).reshape(-1, nch) / np.float32(32768.0)
        if nch == 1:
            base = np.repeat(base, 2, axis=1)
        sec = _carte_secondes(tempo, ralenti, plus)
        stem = np.zeros(len(base), dtype=np.float32)
        cache = {}
        for d, v in kicks:
            vq = round(float(v), 2)
            if vq not in cache:
                s_ = np.asarray(ap.synth_batterie("kick_sec", vq, "standard"), dtype=np.float64)
                if fr != ap.SR and len(s_):
                    s_ = np.interp(np.arange(int(len(s_) * fr / ap.SR)) * ap.SR / fr, np.arange(len(s_)), s_)
                cache[vq] = s_.astype(np.float32)
            s_ = cache[vq]
            a = int(sec(d) * fr)
            if 0 <= a < len(stem):
                seg = s_[:len(stem) - a]
                stem[a:a + len(seg)] += seg
        out = base + (stem * np.float32(0.75 * gain))[:, None]
        out *= np.float32(min(1.0, 0.9 / (float(np.max(np.abs(out))) + 1e-9)))
        return wav_stereo(out[:, 0], out[:, 1], fr)
    except Exception:
        return wav_octets


def _ajouter_808(wav_octets, couches_808, tempo, ralenti, plus, kicks=None):
    """Mélange la basse 808 (fabriquée ici) au rendu SoundFont déjà fait (octets WAV stéréo). Retourne de nouveaux octets WAV, ou l'original si impossible."""
    import io
    import wave
    try:
        with wave.open(io.BytesIO(wav_octets), "rb") as w:
            nch, fr, nb = w.getnchannels(), w.getframerate(), w.getnframes()
            brut = w.readframes(nb)
        base = np.frombuffer(brut, dtype="<i2").astype(np.float32).reshape(-1, nch) / np.float32(32768.0)
        if nch == 1:
            base = np.repeat(base, 2, axis=1)
        sec = _carte_secondes(tempo, ralenti, plus)
        stem = _stem_808(couches_808, sec, fr, len(base), kicks)
        out = base + stem[:, None]
        out *= np.float32(0.9 / (float(np.max(np.abs(out))) + 1e-9))
        return wav_stereo(out[:, 0], out[:, 1], fr)
    except Exception:
        return wav_octets



def _rendu_sf_compresse(couches, comp, tempo, ralenti, k_glob, plus=None):
    """Rendu SoundFont avec compression : chaque instrument à compresser est rendu SEUL (même fluidsynth), compressé, puis remixé avec le reste ;
    ensuite compression d'ensemble éventuelle. Retourne (octets WAV, nombre d'instruments compressés) ou None.
    Chaque rendu est ajouté au mélange puis libéré tout de suite (une chanson de 4 minutes pèse ~75 Mo par rendu stéréo : tout garder fait dépasser la mémoire du serveur)."""
    import gc
    reste = [c for c in couches if not any(c is x for x in comp)]
    etat = {"tot": None, "fr": None}

    def ajouter(y_, f_):
        if etat["fr"] is None:
            etat["fr"] = f_
        if f_ != etat["fr"]:
            return False
        t_ = etat["tot"]
        if t_ is None:
            etat["tot"] = np.array(y_, dtype=np.float32)
        else:
            if len(y_) > len(t_):
                nv = np.zeros((len(y_), 2), dtype=np.float32)
                nv[:len(t_)] = t_
                t_ = etat["tot"] = nv
            t_[:len(y_)] += y_
        return True
    for g in sorted({c.get("groupe", 0) for c in reste}):
        b_ = _sf_brut(ecrire_midi_pro([c for c in reste if c.get("groupe", 0) == g], tempo, ralenti, plus))
        if b_ is not None:
            ajouter(b_[0], b_[1])
        b_ = None
        gc.collect()
    nb_stems = 0
    for c in comp:
        r_ = _sf_brut(ecrire_midi_pro([c], tempo, ralenti, plus))
        if r_ is not None:
            y_ = compresser(egaliser(r_[0], r_[1], c.get("eq")), r_[1], c.get("compression", 0))
            if ajouter(y_, r_[1]):
                nb_stems += 1
            y_ = r_ = None
            gc.collect()
    tot, fr = etat["tot"], etat["fr"]
    if tot is None:
        return None
    if k_glob:
        tot = compresser(tot, fr, k_glob)
    tot *= np.float32(0.9 / (float(np.max(np.abs(tot))) + 1e-9))
    return wav_stereo(tot[:, 0], tot[:, 1], fr), nb_stems


def _groove(couches, swing=0.0, humanise=0.0):
    """Swing (croches de contretemps retardées, 1 = triolet complet) et humanisation (petits décalages de temps et de vélocité), sur les couches MIDI.
    Reproductible : le même réglage donne toujours le même résultat. Ne s'applique qu'au MIDI et au rendu SoundFont."""
    import random
    if swing <= 0 and humanise <= 0:
        return couches
    rng = random.Random(12345)
    out = []
    for c in couches:
        evs = []
        for (d, du, h, v) in c["events"]:
            if swing > 0 and abs((d % 1.0) - 0.5) < 0.07:
                d += swing / 6.0
            if humanise > 0:
                d = max(0.0, d + rng.uniform(-0.03, 0.03) * humanise)
                v = max(0.05, min(1.0, v * (1 + rng.uniform(-0.12, 0.12) * humanise)))
            evs.append((d, du, h, v))
        out.append(dict(c, events=evs))
    return out


def _plages_beats(plan, mb):
    """{id de section : [(début, fin) en temps]} dans la chanson jouée (une section répétée a plusieurs plages)."""
    par = {s["id"]: s["mesures"] for s in plan["sections"]}
    out, pos = {}, 0.0
    for sid in plan["ordre"]:
        out.setdefault(sid, []).append((pos, pos + par[sid] * mb))
        pos += par[sid] * mb
    return out


_NOTES_SYM = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_PC_SYM = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _transposer_symbole(sym, n):
    """Symbole d'accord (« Am7 », « D/F# »…) transposé de n demi-tons ; inchangé s'il n'est pas lisible."""
    def un(t):
        m = re.match(r"^([A-Ga-g])([#b♯♭]?)(.*)$", t)
        if not m:
            return t
        pc = _PC_SYM[m.group(1).upper()] + (1 if m.group(2) in ("#", "♯") else -1 if m.group(2) in ("b", "♭") else 0)
        return _NOTES_SYM[(pc + n) % 12] + m.group(3)
    try:
        bas = str(sym).split("/")
        return "/".join([un(bas[0])] + [un(x) for x in bas[1:]])
    except Exception:
        return sym


def plage_dernier_refrain(plan, mb):
    """(début, fin) en temps de la DERNIÈRE occurrence d'un refrain (section dont le nom contient « refrain », sinon d'énergie forte) ; None s'il n'y en a pas."""
    ids = [x["id"] for x in plan["sections"] if "refrain" in str(x.get("nom", "")).lower()] or [x["id"] for x in plan["sections"] if x.get("energie") == "forte"]
    pl = _plages_beats(plan, mb)
    occ = [pl_ for i in ids for pl_ in pl.get(i, [])]
    return max(occ) if occ else None


MODULATION_ACTIVE = False   # False : jamais de changement de tonalité (tout reste dans la même tonalité de bout en bout)


def montees_propres(val, tot_m=None):
    """Montée en puissance : [{"mesure": m, "demi_tons": 0 à 3 (relevé TOTAL à partir de cette mesure, jamais décroissant, 4 au plus), "plus_fort": bool, "tempo_plus": 0 à 8 BPM en plus au total, jamais décroissant}] (4 paliers au plus,
    triés par mesure ; mesures numérotées de 1 sur la chanson entière, reprises comprises). Liste vide si rien d'exploitable."""
    out, cur = [], 0
    if not isinstance(val, (list, tuple)):
        return out
    for e in val:
        if not isinstance(e, dict):
            continue
        try:
            m = int(float(e.get("mesure")))
            d = int(float(e.get("demi_tons") or 0))
            tp = int(float(e.get("tempo_plus") or 0))
        except (TypeError, ValueError):
            continue
        if m < 2 or (tot_m and m > tot_m) or not 0 <= d <= 3 or not 0 <= tp <= 8:
            continue
        if not MODULATION_ACTIVE:
            d = 0
        out.append({"mesure": m, "demi_tons": d, "plus_fort": bool(e.get("plus_fort")), "tempo_plus": tp})
    out.sort(key=lambda x: x["mesure"])
    res, cur_t = [], 0
    for e in out:
        if any(r_["mesure"] == e["mesure"] for r_ in res):
            continue
        e["demi_tons"] = max(cur, e["demi_tons"])
        cur = e["demi_tons"]
        e["tempo_plus"] = max(cur_t, e["tempo_plus"])
        cur_t = e["tempo_plus"]
        if e["demi_tons"] or e["plus_fort"] or e["tempo_plus"]:
            res.append(e)
    return res[:4]


def paliers_de_montee(plan, mb, montees=None, modulation=0, fort=False):
    """(paliers [(début en temps, demi-tons totaux)], zones plus fortes [(début, fin)]) pour le rendu. Les paliers de Miley (plan) et le réglage « dernier refrain » s'ajoutent."""
    pl = _plages_beats(plan, mb)
    occ = sorted(x for v in pl.values() for x in v)
    paliers, zones = [], []
    for e in montees_propres(montees, mesures_totales(plan)):
        deb = (e["mesure"] - 1) * mb
        if e["demi_tons"]:
            paliers.append((deb, e["demi_tons"]))
        if e["plus_fort"]:
            fin = next((b_ for a_, b_ in occ if a_ - 1e-9 <= deb < b_ - 1e-9), deb + 4 * mb)
            zones.append((deb, fin))
    if not MODULATION_ACTIVE:
        modulation = 0
    dr = plage_dernier_refrain(plan, mb) if (modulation or fort) else None
    if dr:
        if modulation:
            paliers.append((dr[0], int(modulation)))
        if fort:
            zones.append(dr)
    paliers.sort()
    return paliers, zones


def paliers_tempo(plan, mb, montees=None):
    """[(début en temps, BPM en plus au total)] des paliers d'accélération choisis dans la montée (rendu MIDI / SoundFont seulement)."""
    return [((e["mesure"] - 1) * mb, e["tempo_plus"]) for e in montees_propres(montees, mesures_totales(plan)) if e["tempo_plus"]]


def moduler_analyse(a, paliers, zones=(), fin=None):
    """Applique la montée à une partie lue : à partir de chaque palier, notes (et notes d'agrément) relevées du total de demi-tons (au-delà de si 6, une octave plus bas),
    accords transposés ; dans chaque zone « plus fort », force des notes +12 %."""
    if not paliers and not zones:
        return a

    def decal(d):
        n = 0
        for deb, t in paliers:
            if d >= deb - 1e-9:
                n = max(n, t)
        return n

    def haut(h, n):
        h2 = int(h) + n
        return h2 - 12 if h2 > 96 else h2
    ev = []
    for (d, du, h, v) in a["events"]:
        n = decal(d)
        if n:
            h = haut(h, n)
        if any(x <= d < y for x, y in zones):
            v = min(1.0, v * 1.12)
        ev.append((d, du, h, v))
    out = dict(a, events=ev)
    if paliers:
        out["accords"] = [(d, _transposer_symbole(sy, decal(d)) if decal(d) else sy) for d, sy in (a.get("accords") or [])]
        out["graces"] = [(d, du, haut(h, decal(d)) if decal(d) else h, v) for (d, du, h, v) in (a.get("graces") or [])]
    return out


def _section_seule(ch, sid):
    """Copie de la chanson qui ne contient que la section sid (pour l'écouter isolément)."""
    import copy
    c2 = copy.deepcopy(ch)
    plan = c2["plan"]
    plan["ordre"] = [sid]
    sec = next(x for x in plan["sections"] if x["id"] == sid)
    c2["total"] = sec["mesures"]
    for v in c2["voix"]:
        if v.get("ok") and v.get("abc_unique"):
            v["abc"] = assembler(v["abc_unique"], plan, plan["titre"])[0]
    return c2


import threading as _threading
_TL = _threading.local()


def rendre_chanson(ch, reglages=None, soundfont=False):
    """Fabrique l'audio de toute la chanson (voir _rendre_chanson) ; ajoute au résultat « export » : les notes de chaque instrument, pour sortir la voix ou l'instrumental."""
    _TL.export = None
    r = _rendre_chanson(ch, reglages, soundfont)
    if isinstance(r, dict) and "export" not in r:
        r["export"] = getattr(_TL, "export", None)
    return r


def _rendre_chanson(ch, reglages=None, soundfont=False):
    """Fabrique l'audio de toute la chanson. Retourne un dict : wav (stéréo), midi, avert, tempo, source.
    - avec SoundFont : vrais sons d'instruments, stéréo 44,1 kHz (nécessite fluidsynth sur le serveur) ;
    - sinon : synthèse interne, stéréo 22 kHz."""
    reg = reglages or reglages_defaut(ch)
    ch_complet = ch
    _trace_memoire("début du rendu de la chanson")
    mode_sf = bool(soundfont and ap.soundfont_disponible())     # avec SoundFont, le son des instruments n'est PAS gardé en mémoire (seul le MIDI compte) : économise beaucoup de mémoire
    if reg.get("section"):
        ch = _section_seule(ch, reg["section"])
    if reg.get("solo"):
        sel = {reg["solo"]} if isinstance(reg["solo"], str) else set(reg["solo"])
        nv = []
        for r in reg["voix"]:
            mains = (f"{r['instrument']} (main droite)", f"{r['instrument']} (main gauche)")
            on = r["instrument"] in sel or bool(set(mains) & sel)
            r2 = dict(r, volume=(r["volume"] if on else 0), doublure=(r.get("doublure") if on else None))
            if r.get("scinde") and on and r["instrument"] not in sel:
                r2["scinde"] = dict(r["scinde"], muet_d=mains[0] not in sel, muet_g=mains[1] not in sel)
            nv.append(r2)
        reg = dict(reg, voix=nv, batterie=bool(reg.get("batterie")) and "Batterie" in sel)
    croches = _mesure_en_croches(ch["mesure"])
    voix = [(v, r) for v, r in zip(ch["voix"], reg["voix"]) if v["ok"] and v["abc"]]
    arr = ap.arrangement_par_defaut(ch["style"])
    roles = {v["role"] for v, _ in voix[1:]}
    ids_tous = [s["id"] for s in ch["plan"]["sections"]]
    nuances = bool(reg.get("nuances", True))

    def abc_de(v, r):
        nb_p = {i: sum(1 for x in ch["plan"]["ordre"] if x == i) for i in ids_tous}
        muets = [i for i in ids_tous if not any(_vise(r["joue"], i, g) for g in range(1, max(1, nb_p[i]) + 1))]
        if not muets or not v.get("abc_unique"):
            return v["abc"]
        return assembler(v["abc_unique"], ch["plan"], ch["plan"]["titre"], muets, croches)[0]

    v0, r0 = voix[0]
    a0 = _avec_nuances(ap.lire_abc(abc_de(v0, r0)), v0["instrument"])
    mb = a0.get("mesure_beats") or 4.0
    mod_demi = max(0, min(3, int(reg.get("modulation") or 0))) if MODULATION_ACTIVE else 0
    mod_fort = bool(reg.get("dernier_refrain_fort"))
    avert_mod = []
    paliers, zones = ([], [])
    if not reg.get("section"):
        paliers, zones = paliers_de_montee(ch_complet["plan"], mb, reg.get("montees") if reg.get("montees_actives", True) else None, mod_demi, mod_fort)
    plus_tempo = paliers_tempo(ch_complet["plan"], mb, reg.get("montees")) if (not reg.get("section") and reg.get("montees_actives", True)) else []
    if plus_tempo:
        avert_mod.append("Accélération : " + ", ".join(f"mesure {int(round(b_ / mb)) + 1} : +{p_} BPM (tempo {int(ch['tempo'] + p_)})" for b_, p_ in plus_tempo) + ".")
    mod_demi = max([t for _, t in paliers], default=0)          # relevé final (pour l'accord de fin)
    for deb_, t_ in paliers:
        avert_mod.append(f"Montée : à partir de la mesure {int(round(deb_ / mb)) + 1}, tout est relevé de {t_} demi-ton(s).")
    if zones:
        avert_mod.append("Passage(s) joué(s) plus fort : mesure(s) " + ", ".join(str(int(round(a_ / mb)) + 1) for a_, _ in zones) + ".")

    def lire_mod(a_):
        return moduler_analyse(a_, paliers, zones)
    a0 = lire_mod(a0)
    plages = _plages_beats(ch["plan"], mb)
    # silences et fondus : numéros de mesure de la chanson entière (en écoute d'une section seule, ramenés au début de cette section)
    pl_complet = _plages_beats(ch_complet["plan"], mb)
    decal = pl_complet[reg["section"]][0][0] if reg.get("section") and reg["section"] in pl_complet else 0.0

    def _fen(r, tempo_):
        return _fenetres_fondu(r.get("fondus"), mb, tempo_, decal)

    def _filtrer(a, r, garde_duree=False):
        if r.get("respirations") and a["events"] and not r.get("doublure_de"):
            a = dict(a, events=appliquer_respirations(a["events"], mb, ch["plan"], decal, fort=(r.get("instrument") == "Voix (chant)")))
        z = _zones_silence(r.get("silences"), mb, ch["tempo"], decal)
        jo = r.get("joue")
        if jo is not None:          # passages (couplet 2, refrain 1…) où l'instrument ne joue pas
            for sid_p, zs_p in plages.items():
                z = z + [zz for g_, zz in enumerate(zs_p, 1) if not _vise(jo, sid_p, g_)]
        cp = [b_ if s_ == "out" else a_ for a_, b_, s_ in _fen(r, ch["tempo"])]
        if not z and not cp:
            return a
        ev = _sans_silence(a["events"], z, cp)
        if not ev and garde_duree:
            ev = [(0.0, 0.01, 60, 0.001)]      # note inaudible : garde la durée et l'accompagnement automatique
        return dict(a, events=ev)

    def _scinder(a, r):
        """[(analyse, réglage)] : si r a un remplacement (« remplace »), les notes des sections concernées passent à l'autre instrument ; accords et basse automatiques inchangés."""
        sc = r.get("scinde")
        if sc:
            point = int(sc.get("point", 60))
            haut = [e for e in a["events"] if e[2] >= point]
            bas = [e for e in a["events"] if e[2] < point]
            if bas and haut:
                r_d = dict(r, scinde=None, remplace=None, volume=(0 if sc.get("muet_d") else r["volume"]))
                autre = sc.get("instrument") or r["instrument"]
                r_g = dict(r, scinde=None, remplace=None, instrument=autre, timbre=(sc.get("timbre") if sc.get("instrument") else r.get("timbre")),
                           volume=(0 if sc.get("muet_g") else int(round(r["volume"] * max(0, min(150, int(sc.get("volume", 100)))) / 100.0))))
                return [(dict(a, events=haut), r_d), (dict(a, events=bas, accords=[]), r_g)], True
            return [(a, dict(r, scinde=None))], None
        rem = r.get("remplace") or {}
        zones = []
        for tok in (rem.get("sections") or []):
            sid_t, _, rg_t = str(tok).partition("#")
            lst_t = plages.get(sid_t, [])
            if rg_t:
                zones += [lst_t[int(rg_t) - 1]] if rg_t.isdigit() and 0 < int(rg_t) <= len(lst_t) else []
            else:
                zones += lst_t
        if not zones or not rem.get("instrument"):
            return [(a, r)], None
        dedans = lambda e: any(z0 - 1e-9 <= e[0] < z1 - 1e-9 for z0, z1 in zones)
        garde = [e for e in a["events"] if not dedans(e)]
        if len(garde) == len(a["events"]):
            return [(a, r)], None
        if not garde:
            garde = [(0.0, 0.01, 60, 0.001)]      # note inaudible : garde la durée et l'accompagnement automatique
        a_main = dict(a, events=garde)
        a_rep = dict(a, events=[e for e in a["events"] if dedans(e)], accords=[])
        return [(a_main, r), (a_rep, dict(r, instrument=rem["instrument"], timbre=rem.get("timbre"), remplace=None))], True
    parts0, _ = _scinder(a0, r0)
    a0, r0, extra0 = _filtrer(parts0[0][0], parts0[0][1], True), parts0[0][1], parts0[1:]
    i0, t0 = interne(r0["instrument"], r0.get("timbre"))
    y, midi, avert, tempo = ap.rendre(
        a0, i0, tempo=ch["tempo"], accords=bool(reg["accords_auto"] and not roles & {"harmonie", "nappe", "accords"}),
        batterie=False, basse=bool(reg["basse_auto"] and "basse" not in roles), kit=kit_son(reg["kit"]), style_acc=arr["style_accompagnement"],
        instr_acc=arr["instrument_accords"], timbre=t0, reverb=True, source_accords="partition")
    avert = list(avert) + avert_mod
    ig0 = _intervalles_gain(ch, mb, r0["reduit"], nuances, r0.get("reduit_pct", 50), r0.get("augmente", ()), r0.get("augmente_pct", 30))
    pistes = [{"sig": (np.zeros(1, dtype=np.float32) if mode_sf else (y.astype(np.float64) * _courbe(len(y), ig0, tempo)).astype(np.float32)), "vol": r0["volume"] / 100.0, "pan": 0.0, "layers": [],
               "compression": int(r0.get("compression") or 0), "eq": eq_propre(r0.get("eq"))}]
    for c in midi:
        c = dict(c, events=[(d, du, h, min(1.0, v * _facteur(ig0, d))) for (d, du, h, v) in c["events"]])
        if c["canal"] == 0:
            c["programme"] = programme_regl(r0)
            c["nom_export"] = r0["instrument"]
            if r0["instrument"] == "Voix (chant)" and r0.get("expression"):
                c["expr_voix"] = True
        c["vol"], c["pan"] = r0["volume"] / 100.0 if c["canal"] == 0 else 0.7, 0.0
        if c["canal"] == 0 and r0.get("mix"):
            c["mix"] = r0["mix"]
        if c["canal"] == 0 and r0.get("compression"):
            c["compression"] = int(r0["compression"])
        if c["canal"] == 0 and eq_propre(r0.get("eq")):
            c["eq"] = eq_propre(r0["eq"])
        if c["canal"] == 0:
            fb0 = _fen(r0, tempo)
            if fb0:
                c["fondu"] = fb0
        pistes[0]["layers"].append(c)
    canaux = [3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    autres = [(a_, r_) for a_, r_ in extra0]
    basse_att = []
    for v, r in voix[1:]:
        a_v = _filtrer(lire_mod(_avec_nuances(ap.lire_abc(abc_de(v, r)), v["instrument"])), r)
        if v["role"] == "basse":
            a_v, n_oct = _basse_au_grave(a_v)
            if r["volume"] > 0:
                basse_att += [e[0] for e in a_v["events"]]
            if n_oct:
                avert.append(f"La basse ({v['instrument']}) était écrite trop haut : descendue de {n_oct} octave(s) au rendu pour qu'elle joue dans le grave.")
        autres += _scinder(a_v, r)[0]
    # doublures : mêmes notes que l'instrument doublé, autre son (ex. piano + lead scie), éventuellement une octave plus haut ou plus bas
    for v, r in voix:
        d = doublure_propre(r.get("doublure"))
        if not d or d["volume"] <= 0:
            continue
        a_d = _filtrer(lire_mod(_avec_nuances(ap.lire_abc(abc_de(v, r)), v["instrument"])), r)
        if v["role"] == "basse":
            a_d = _basse_au_grave(a_d)[0]
        ev_d = [(e[0], e[1], max(0, min(127, e[2] + d["octave"])), e[3]) for e in a_d["events"]]
        if d.get("passages"):       # n'ajouter l'instrument que dans les passages choisis (temps de la chanson jouée, déjà décalés)
            ok_z = [z_ for sid_p, zs_p in plages.items() for g_, z_ in enumerate(zs_p, 1) if _vise(d["passages"], sid_p, g_)]
            ev_d = [e for e in ev_d if any(a_ - 1e-6 <= e[0] < b_ - 1e-6 for a_, b_ in ok_z)]
        if ev_d:
            autres.append((dict(a_d, events=ev_d, accords=[]),
                           {"instrument": d["instrument"], "timbre": d["timbre"], "volume": d["volume"] * volume_instr(d["instrument"], d["timbre"]), "joue": r["joue"],
                            "reduit": r["reduit"], "reduit_pct": r.get("reduit_pct", 50), "mix": mix_defaut(v["role"], d["instrument"], d["timbre"]),
                            "doublure_de": v["instrument"], "silences": r.get("silences"), "fondus": r.get("fondus")}))
    par_m = {s_["id"]: s_["mesures"] for s_ in ch["plan"]["sections"]}
    fin_beats = sum(par_m[i] for i in ch["plan"]["ordre"]) * mb
    vraie_fin = bool(reg.get("vraie_fin", True)) and not reg.get("section") and abs(mb - 4) < 1e-6 and fin_beats >= 3 * mb and not reg.get("solo")
    notes_fin = _notes_accord_final(ch.get("tonalite")) if vraie_fin else []
    if notes_fin and mod_demi:
        notes_fin = [h_ + mod_demi if h_ + mod_demi <= 96 else h_ + mod_demi - 12 for h_ in notes_fin]      # la chanson finit dans la nouvelle tonalité
    if notes_fin and len(autres) < len(canaux):
        base_f = next((r_ for v_, r_ in voix[1:] if v_["role"] in ("nappe", "harmonie")), r0)
        autres.append((dict(a0, events=[(fin_beats - mb, mb + 1.0, h_, 0.8) for h_ in notes_fin], accords=[]),
                       {"instrument": base_f["instrument"], "timbre": base_f.get("timbre"), "volume": 80, "joue": list(ids_tous), "reduit": [], "reduit_pct": 50,
                        "mix": base_f.get("mix"), "final": True}))
    else:
        notes_fin = []
    for k, (a, r) in enumerate(autres):
        a = _filtrer(a, r)
        if not a["events"]:
            continue
        groupe_k = k // len(canaux)      # un fichier MIDI n'a que 16 canaux : au-delà, un second rendu (groupe 1, 2…) est mélangé au premier
        ii, tt = interne(r["instrument"], r.get("timbre"))
        yv, mv, av, _ = ap.rendre(a, ii, tempo=tempo, accords=False, basse=False, batterie=False, reverb=True, timbre=tt, octave=0)
        avert += av
        ig = _intervalles_gain(ch, mb, r["reduit"], nuances, r.get("reduit_pct", 50), r.get("augmente", ()), r.get("augmente_pct", 30))
        # instruments GM_PLUS : la synthèse interne utilise un remplaçant dont la tessiture REPLIE les notes ; le MIDI (SoundFont) garde les hauteurs écrites
        src_ev = a["events"] if r["instrument"] in GM_PLUS else mv[0]["events"]
        c = dict(mv[0], canal=canaux[k % len(canaux)], groupe=groupe_k, programme=programme_regl(r),
                 events=[(d, du, h, min(1.0, vv * _facteur(ig, d))) for (d, du, h, vv) in src_ev])
        c["vol"], c["pan"] = r["volume"] / 100.0, PANS[(k + 1) % len(PANS)]
        fbk = _fen(r, tempo)
        if fbk:
            c["fondu"] = fbk
        if r.get("mix"):
            c["mix"] = r["mix"]
        c["nom_export"] = r["instrument"] + (" (doublure)" if r.get("doublure_de") else "")
        if SON_808 and r["instrument"] == "Basse synthé" and r.get("timbre") in TIMBRES_808 and not r.get("doublure_de"):
            c["son808"] = True
            c["forme808"] = TIMBRES_808[r["timbre"]]
            m_sp = str(reg.get("sub_propre_808", "auto"))                    # « auto » : drill gabarit seulement, un mode par chanson (toujours le même pour une chanson donnée)
            if m_sp == "auto":
                m_sp = ("oui" if int(hashlib.md5(("sub" + str(ch.get("uid", ""))).encode()).hexdigest(), 16) % 2 else "non") if ch.get("kick_mode") else "non"
            c["sub_propre"] = (m_sp == "oui")
        if r.get("expression") and r["instrument"] == "Voix (chant)" and not r.get("doublure_de"):
            c["expr_voix"] = True
        if r.get("final"):
            c["final"] = True
        if r.get("compression"):
            c["compression"] = int(r["compression"])
        if eq_propre(r.get("eq")):
            c["eq"] = eq_propre(r["eq"])
        pistes.append({"sig": (np.zeros(1, dtype=np.float32) if mode_sf else (yv.astype(np.float64) * _courbe(len(yv), ig, tempo)).astype(np.float32)), "vol": r["volume"] / 100.0, "pan": c["pan"], "layers": [c],
                       "compression": int(r.get("compression") or 0), "eq": eq_propre(r.get("eq")), "fondu": fbk})
    if reg["batterie"]:
        evs, fin = construire_batterie(ch, reg["kit"], mb, bool(reg.get("percussions")), bool(reg.get("tambourin")),
                                       bool(reg.get("roulement")), bool(reg.get("break_pont")), variations=bool(reg.get("variations", True)),
                                       basse=(basse_att if reg.get("kick_basse", True) and basse_att else None), fin=vraie_fin, miley=bool(reg.get("batterie_miley", True)))
        att808 = [d for p_ in pistes for c_ in p_["layers"] if c_.get("son808") and c_.get("forme808") != "courte" for (d, _du, _h, _v) in c_.get("events", [])] if SON_808 else []
        if att808 and reg.get("kick_808", "auto") != "aucun":
            mode_k = reg.get("kick_808", "auto")
            if mode_k == "auto" and ch.get("kick_mode"):
                mode_k = ch["kick_mode"]           # drill fabriqué par gabarit : kick clairsemé qui accentue la basse (1re note de la mesure et temps 1 / 3)
            elif mode_k not in MOTIFS_KICK_808:      # « auto » : un motif par chanson (toujours le même pour une chanson donnée)
                mode_k = _AUTO_KICK_808[int(hashlib.md5(str(ch.get("uid", "")).encode()).hexdigest(), 16) % len(_AUTO_KICK_808)]
            ks = _kick_sec_808(att808, mb, mode_k)
            c8_ = [c_ for p_ in pistes for c_ in p_["layers"] if c_.get("son808")]
            for c_ in c8_:
                c_["events"] = list(c_["events"])
            ks = _demarrage_808(c8_, ks, mb, str(reg.get("attente_808", "auto")), str(reg.get("salve_808", "auto")), ch.get("uid", ""), mode_k)
            evs = [e_ for e_ in evs if not (e_[1] in ("kick", "kick_sec") and any(abs(e_[0] - d) < 0.12 for d, _s, _v in ks))] + ks      # le kick sec remplace la grosse caisse qui tombe au même instant
            evs.sort(key=lambda e_: e_[0])
        kt_ = [d for d, s_, _v in evs if s_ == "kick_sec"]
        if kt_:        # le kick sec doit sortir en clair : on dégage l'instant où il claque
            def pres(d, marge=0.07):
                return any(abs(d - t_) <= marge for t_ in kt_)
            evs = [(d, s_, (v_ * 0.55 if (s_ in ("crash", "snare", "clap") and pres(d)) else v_)) for d, s_, v_ in evs
                   if not (s_ in ("hat", "hat_open", "rim", "shaker", "tambourin", "cowbell", "conga_high", "conga_low", "ride", "ride_bell", "splash", "china") and pres(d))]
            for p_ in pistes:        # les notes des autres instruments qui tombent pile sur un kick sec jouent plus doucement (elles masquaient son attaque)
                for c_ in p_["layers"]:
                    if c_.get("canal") != 9 and not c_.get("son808") and c_.get("events"):
                        c_["events"] = [((e_[0], e_[1], e_[2], e_[3] * 0.6) + tuple(e_[4:])) if pres(e_[0], 0.06) else e_ for e_ in c_["events"]]
        mix = dict({"kick_sec": 1.4}, **(reg.get("mix_batterie") or {}))     # le kick sec doit se faire entendre devant la 808
        groupe = {"kick": "kick", "kick_sec": "kick_sec", "snare": "snare", "rim": "snare", "clap": "snare", "hat": "hat", "hat_open": "hat"}
        evs = [(d, s_, min(1.0, v_ * float(mix.get(groupe.get(s_), 1.0)))) for d, s_, v_ in evs]
        fb_drill = BATTERIE_DRILL if ch.get("kick_mode") else 1.0                 # volume batterie renforcé ; le kick sec garde son niveau propre (pas de double application en rendu interne)
        kfac = VOL_KICK_SEC / (fb_drill if not mode_sf else 1.0)
        evs = [(d, s_, v_ * kfac) if s_ == "kick_sec" else (d, s_, v_) for d, s_, v_ in evs]       # kick sec : volume général (0,7 = 30 % de moins)
        evs = [(d, s_, min(1.0, v_ * _facteur(ig0, d) if nuances else v_)) for d, s_, v_ in evs]
        zb = _zones_silence(reg.get("silences_batterie"), mb, tempo, decal)
        if zb:
            evs = [e_ for e_ in evs if not any(a_ - 1e-9 <= e_[0] < b_ - 1e-9 for a_, b_ in zb)]
        fbb = _fenetres_fondu(reg.get("fondus_batterie"), mb, tempo, decal)
        if fbb:
            evs = [(d, s_, v_ * _gain_fondu(fbb, d)) for d, s_, v_ in evs]
        c = {"events": [(d, 0.2 if s_ == "kick_sec" else 0.25, NOTES_PERC.get(s_, 42), v_) for d, s_, v_ in evs], "canal": 9, "programme": 0,
             "vol": reg.get("vol_batterie", 80) / 100.0 * fb_drill, "pan": 0.0}
        p_bat = {"sig": (np.zeros(1, dtype=np.float32) if mode_sf else audio_batterie(evs, tempo, len(y), reg["kit"])), "vol": reg.get("vol_batterie", 80) / 100.0 * fb_drill, "pan": 0.0, "layers": [c]}
        if reg.get("batterie_puissante"):
            # batterie « autoritaire » : compression (frappes plus denses et plus fortes en moyenne) + égaliseur (grosse caisse plus ronde, caisse claire et charleston plus présents)
            c["compression"], c["eq"], c["puissante"] = BAT_COMPRESSION, eq_propre(BAT_EQ), True
            p_bat["compression"], p_bat["eq"] = BAT_COMPRESSION, eq_propre(BAT_EQ)
        pistes.append(p_bat)
    couches = [c for p in pistes for c in p["layers"]]
    if notes_fin:       # fin nette : les autres instruments s'arrêtent après le 1er temps de la dernière mesure, l'accord final sonne seul
        lim = fin_beats - mb + 1.0 + 1e-9
        couches = [c if (c.get("canal") == 9 or c.get("final")) else
                   dict(c, events=[(d, min(du, fin_beats - d + 0.5), h, v) for (d, du, h, v) in c["events"] if d <= lim]) for c in couches]
    couches = _groove(couches, float(reg.get("swing", 0)), float(reg.get("humanise", 0)))
    ralenti = (fin_beats - 2 * mb, fin_beats, 0.8) if vraie_fin and fin_beats >= 4 * mb else None
    _TL.export = {"couches": [dict(c, events=list(c["events"])) for c in couches if c.get("canal") != 9 or c.get("events")],
                  "tempo": tempo, "ralenti": ralenti, "plus": plus_tempo, "mb": mb, "plan": ch["plan"], "titre": ch["plan"].get("titre", "")}
    midi_octets = ecrire_midi_pro([c for c in couches if not c.get("groupe")], tempo, ralenti=ralenti, plus=plus_tempo)
    c808 = [c for c in couches if c.get("son808") and not c.get("groupe") and c.get("events")] if (soundfont and SON_808) else []
    kicks808 = [(d, abs(_du - 0.2) < 1e-6) for c in couches if c.get("canal") == 9 for (d, _du, h, _v) in c.get("events", []) if h in (35, 36)] if c808 else []
    ks_orig = [(d, abs(_du - 0.2) < 1e-6) for c in couches if c.get("canal") == 9 for (d, _du, h, _v) in c.get("events", []) if h in (35, 36)]
    kicks_sec_audio = []
    if soundfont:      # le kick sec sort de la SoundFont : on le retire de la batterie envoyée à fluidsynth, il est refait ici et posé par-dessus (le fichier MIDI téléchargé le garde)
        kicks_sec_audio = [(d, v) for c in couches if c.get("canal") == 9 for (d, _du, h, v) in c.get("events", []) if h in (35, 36) and abs(_du - 0.2) < 1e-6]
        if kicks_sec_audio:
            couches = [dict(c, events=[e for e in c["events"] if not (e[2] in (35, 36) and abs(e[1] - 0.2) < 1e-6)]) if c.get("canal") == 9 else c for c in couches]
    if c808:       # la basse 808 est fabriquée ici et mélangée au rendu SoundFont ; elle n'est donc pas envoyée à fluidsynth
        couches = [c for c in couches if not any(c is x for x in c808)]
        midi_sf = ecrire_midi_pro([c for c in couches if not c.get("groupe")], tempo, ralenti=ralenti, plus=plus_tempo)
    else:
        midi_sf = midi_octets
    if any(c.get("groupe") for c in couches):
        avert.append("Beaucoup de pistes : le son les joue toutes (rendu en plusieurs passes), mais un fichier MIDI n'a que 16 canaux : le fichier MIDI téléchargé "
                     f"ne contient pas les {sum(1 for c in couches if c.get('groupe'))} dernière(s) piste(s).")
    k_glob = int(reg.get("compression_globale") or 0)
    if soundfont:
        comp = [c for c in couches if (c.get("compression", 0) > 0 or c.get("eq")) and (c.get("canal") != 9 or c.get("puissante"))]
        comp.sort(key=lambda c: 0 if c.get("puissante") else 1)       # la batterie « puissante » passe en premier (au plus 3 instruments traités)
        if len(comp) > 3:
            avert.append(f"Compression / égaliseur : {len(comp)} instruments demandés, seuls les 3 premiers sont traités (chaque instrument demande un rendu séparé).")
            comp = comp[:3]
        if comp or k_glob > 0:
            rc = _rendu_sf_compresse(couches, comp, tempo, ralenti, k_glob, plus_tempo)
            if rc is not None:
                if c808:
                    rc = (_ajouter_808(rc[0], c808, tempo, ralenti, plus_tempo, kicks808), rc[1])
                if kicks_sec_audio:
                    rc = (_ajouter_kicks_sec(rc[0], kicks_sec_audio, tempo, ralenti, plus_tempo, float(reg.get("vol_kick_sec", 1.0))), rc[1])
                return {"wav": rc[0], "midi": midi_octets, "avert": avert, "tempo": tempo,
                        "source": f"SoundFont (vrais sons, stéréo 44,1 kHz) avec compression / égaliseur ({rc[1]} instrument(s)" + (f", ensemble {k_glob}" if k_glob else "") + ")"}
        import gc
        y = yv = None
        gc.collect()      # libère la mémoire de la synthèse interne avant le rendu SoundFont (serveur gratuit : mémoire limitée)
        if any(c.get("groupe") for c in couches):
            rg = _rendu_sf_compresse(couches, [], tempo, ralenti, 0, plus_tempo)
            wav_sf = rg[0] if rg is not None else None
        else:
            wav_sf = rendu_soundfont_stereo(midi_sf)
        if wav_sf is not None and c808:
            wav_sf = _ajouter_808(wav_sf, c808, tempo, ralenti, plus_tempo, kicks808)
        if wav_sf is not None and kicks_sec_audio:
            wav_sf = _ajouter_kicks_sec(wav_sf, kicks_sec_audio, tempo, ralenti, plus_tempo, float(reg.get("vol_kick_sec", 1.0)))
        if wav_sf is not None:
            return {"wav": wav_sf, "midi": midi_octets, "avert": avert, "tempo": tempo, "source": "SoundFont (vrais sons, stéréo 44,1 kHz)"}
        avert.append("La SoundFont n'a pas répondu (fluidsynth absent ?) : synthèse interne utilisée.")
        if plus_tempo:
            avert.append("L'accélération n'est pas appliquée avec la synthèse interne (tempo fixe).")
        if mode_sf:       # le son interne n'a pas été gardé : on le refait entièrement, sans SoundFont
            r_int = rendre_chanson(ch_complet, reglages, soundfont=False)
            r_int["avert"] = avert + r_int["avert"]
            return r_int
    if r0.get("fondus"):
        avert.append(f"Fondus de {r0['instrument']} (instrument de base) : non appliqués en synthèse interne (ils agiraient aussi sur l'accompagnement automatique) ; ils fonctionnent avec les sons réalistes.")
    if plus_tempo and not soundfont:
        avert.append("L'accélération n'est pas appliquée avec la synthèse interne (tempo fixe) ; elle est dans le fichier MIDI et avec les sons réalistes.")
    if SON_808 and not mode_sf:       # synthèse interne : la basse 808 est la même (numpy, glissés, kick sec et sidechain) qu'avec les sons réalistes
        c8 = [c_ for p_ in pistes for c_ in p_["layers"] if c_.get("son808") and not c_.get("groupe") and c_.get("events")]
        if c8:
            ks8 = [(d_, abs(_du - 0.2) < 1e-6) for c_ in couches if c_.get("canal") == 9 for (d_, _du, h_, _v) in c_.get("events", []) if h_ in (35, 36)] or ks_orig
            n8 = max(len(p_["sig"]) for p_ in pistes)
            st8 = _stem_808(c8, _carte_secondes(tempo, ralenti, None), ap.SR, n8, ks8)
            for p_ in pistes:
                if any(c_.get("son808") for c_ in p_["layers"]):
                    p_["sig"] = (st8 / np.float32(max(p_["vol"], 0.05))).astype(np.float32) if p_ is next(q_ for q_ in pistes if any(c_.get("son808") for c_ in q_["layers"])) else np.zeros(1, dtype=np.float32)
                    p_.pop("compression", None)
                    p_.pop("eq", None)
    n = max(len(p["sig"]) for p in pistes)
    G, D = np.zeros(n), np.zeros(n)
    for p in pistes:
        gl, gd = _pan_gains(p["pan"])
        sig = p["sig"] * p["vol"]
        if p.get("fondu"):
            sig = sig * _env_fondu(p["fondu"], len(sig), tempo)
        if p.get("eq"):
            sig = egaliser(sig, ap.SR, p["eq"])
        if p.get("compression"):
            sig = compresser(sig, ap.SR, p["compression"])
        G[:len(sig)] += sig * gl
        D[:len(sig)] += sig * gd
    if k_glob:
        GD = compresser(np.stack([G, D], axis=1), ap.SR, k_glob)
        G, D = GD[:, 0], GD[:, 1]
    pic = max(np.max(np.abs(G)), np.max(np.abs(D))) + 1e-9
    return {"wav": wav_stereo(G / pic * 0.9, D / pic * 0.9), "midi": midi_octets, "avert": avert, "tempo": tempo,
            "source": "synthèse interne (stéréo)"}


def partition_complete_abc(ch):
    """Partition ABC à plusieurs voix (une portée par instrument) à lire dans un logiciel ou une appli de partitions."""
    voix = [v for v in ch["voix"] if v["ok"] and v["abc"]]
    entete = [l for l in voix[0]["abc"].split("\n") if re.match(r"^[XTMLQK]:", l) and not l.startswith("K:")]
    cle = next((l for l in voix[0]["abc"].split("\n") if l.startswith("K:")), "K:C")
    sortie = list(entete) + ["%%score " + " ".join(f"({i + 1})" for i in range(len(voix)))]
    for i, v in enumerate(voix):
        sortie.append(f'V:{i + 1} name="{v["instrument"]}" nm="{v["instrument"][:4]}"')
    sortie.append(cle)
    for i, v in enumerate(voix):
        corps = [l for l in v["abc"].split("\n") if l.strip() and not re.match(r"^[A-Za-z]:", l)]
        sortie.append(f"V:{i + 1}")
        sortie += corps
    return "\n".join(sortie) + "\n"


# ------------------------------------------------------------------ retoucher une section, comparer A et B

def _abc_depuis(entete, mesures):
    lignes = [" | ".join(mesures[i:i + 4]) for i in range(0, len(mesures), 4)]
    corps = "\n".join(l + (" |]" if k == len(lignes) - 1 else " |") for k, l in enumerate(lignes))
    return "\n".join(entete) + "\n" + corps + "\n"


def proposer_version_b(client, modele, ch, sid, idx, remarque=""):
    """Réécrit UNIQUEMENT la section sid de la voix idx selon la remarque. Retourne le nouveau abc_unique de la voix (A reste intact).
    Lève ValueError si la proposition n'est pas valable."""
    plan = ch["plan"]
    sec = next(x for x in plan["sections"] if x["id"] == sid)
    a, b = next((aa, bb) for ss, aa, bb in decalages(plan) if ss["id"] == sid)
    v = ch["voix"][idx]
    entete, mesures = decouper_mesures(v["abc_unique"])
    n = b - a
    actuel = " | ".join(mesures[a:b]) + " |]"
    lead_txt = ""
    if idx != 0:
        _, ml = decouper_mesures(ch["voix"][0]["abc_unique"])
        lead_txt = f"Mélodie principale sur la même section : {' | '.join(ml[a:b])}\n"
    consigne = (
        f"Chanson de style {ch['style']}, mesure {ch['mesure']}, tonalité {ch.get('tonalite', '')}, tempo {int(ch['tempo'])}. "
        f"Section « {sec['nom']} » ({n} mesures), énergie : {sec.get('energie') or 'libre'}"
        + (f", accords : {' '.join(sec['accords'])}" if sec.get("accords") else "") + ".\n"
        f"Instrument : {v['instrument']} (rôle : {v['role']}).\n{lead_txt}"
        f"Version actuelle de cette section (A) :\n{actuel}\n\n"
        f"Remarque de l'utilisateur : {remarque.strip() or 'propose une variante nettement différente, aussi bonne, avec un autre profil rythmique et mélodique'}.\n"
        f"Écris une AUTRE version (B) de ces {n} mesures seulement, qui tient compte de la remarque. Mêmes chiffrage, tonalité et accords, exactement {n} mesures, "
        "mêmes règles de notation ; ne recopie pas A.")
    r = ap._boucle_verifiee(client, modele, _systeme_voix(v["instrument"], v["role"], bool(ch.get("triolets"))), consigne, n, ch["mesure"], ch["tempo"],
                            ch.get("tonalite", "C"), 3)
    _, nouv = decouper_mesures(r["abc"])
    if len(nouv) != n:
        raise ValueError(f"{len(nouv)} mesures reçues au lieu de {n}")
    tout = mesures[:a] + nouv + mesures[b:]
    abc_b = _abc_depuis(entete, tout)
    _, _, problemes = ap._diagnostic_composition(abc_b, len(mesures))
    if problemes:
        raise ValueError("version B refusée : " + " ".join(problemes))
    assembler(abc_b, plan, plan["titre"])
    return abc_b


def avec_version(ch, idx, abc_unique):
    """Copie de la chanson dans laquelle la voix idx est remplacée par abc_unique."""
    import copy
    c2 = copy.deepcopy(ch)
    c2["voix"][idx]["abc_unique"] = abc_unique
    c2["voix"][idx]["abc"], _ = assembler(abc_unique, c2["plan"], c2["plan"]["titre"])
    return c2


def signature(ch):
    """Empreinte du contenu musical de la chanson : change dès qu'une partie d'un instrument est modifiée."""
    return hashlib.md5(json.dumps([ch["plan"], [(v["instrument"], v.get("abc")) for v in ch["voix"]]], ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def noter_section(ch, sid, instrument, remarque):
    nom = next(x["nom"] for x in ch["plan"]["sections"] if x["id"] == sid)
    ch.setdefault("annotations", []).append({"section": sid, "nom": nom, "instrument": instrument, "remarque": remarque.strip()})


def _ui_silences_fondus(st, uid, cle, total, tempo, mb, init_sil=None, init_fond=None):
    """Fondus (3 au plus) et silences (5 au plus) d'un instrument ou de la batterie. Retourne (silences, fondus)."""
    init_sil, init_fond = silences_propres(init_sil), fondus_propres(init_fond)
    if not st.checkbox("✂️ Silences et fondus" + (" (proposés par Miley)" if init_sil or init_fond else ""), bool(init_sil or init_fond), key=f"ch_sfx{uid}_{cle}",
                       help="Fondus d'entrée / de sortie placés sur une mesure précise, et silences de quelques secondes, au moment de « Jouer la chanson »."):
        return [], []
    dur_m = mb * 60.0 / max(1.0, float(tempo))
    st.caption(f"Une mesure dure environ {dur_m:.1f} s à ce tempo.")
    nf = int(ap._nb(st, f"Nombre de fondus (max {MAX_FONDUS})", 0, MAX_FONDUS, len(init_fond), 1, key=f"ch_nf{uid}_{cle}",
                    help="Entrée : le son monte à partir du début de la mesure choisie. Sortie : le son baisse et atteint le silence à la fin de la mesure choisie. "
                         "Hors de ces mesures, le volume n'est pas modifié."))
    fondus = []
    for j in range(nf):
        f1, f2, f3 = st.columns(3)
        with f1:
            fi = init_fond[j] if j < len(init_fond) else None
            sens = st.selectbox(f"Fondu {j + 1}", ["Entrée (fade in)", "Sortie (fade out)"], index=1 if fi and fi["type"] == "out" else 0, key=f"ch_ft{uid}_{cle}_{j}")
        with f2:
            m = int(ap._nb(st, "Mesure", 1, max(1, total), min(max(1, total), fi["mesure"]) if fi else 1, 1, key=f"ch_fm{uid}_{cle}_{j}"))
        with f3:
            du = float(ap._nb(st, "Durée (s)", 0.5, 60.0, fi["duree"] if fi else 2.0, 0.5, key=f"ch_fd{uid}_{cle}_{j}",
                              help="Entrée : durée de la montée à partir du début de la mesure. Sortie : durée de la descente, qui se termine à la fin de la mesure."))
        fondus.append({"type": "out" if sens.startswith("Sortie") else "in", "mesure": m, "duree": du})
    ns = int(ap._nb(st, f"Nombre de silences (max {MAX_SILENCES})", 0, MAX_SILENCES, len(init_sil), 1, key=f"ch_ns{uid}_{cle}",
                    help="Chaque silence coupe l'instrument entre deux instants, comptés en secondes depuis le début de la mesure choisie (ex. de 1,0 s à 1,5 s)."))
    sil = []
    for j in range(ns):
        s1, s2, s3 = st.columns(3)
        zi = init_sil[j] if j < len(init_sil) else None
        with s1:
            m = int(ap._nb(st, f"Silence {j + 1} : mesure", 1, max(1, total), min(max(1, total), zi[0]) if zi else 1, 1, key=f"ch_sm{uid}_{cle}_{j}"))
        with s2:
            t0 = float(ap._nb(st, "de (s)", 0.0, 60.0, zi[1] if zi else 1.0, 0.1, key=f"ch_sa{uid}_{cle}_{j}", help="Secondes écoulées depuis le début de la mesure."))
        with s3:
            t1 = float(ap._nb(st, "à (s)", 0.0, 60.0, zi[2] if zi else 1.5, 0.1, key=f"ch_sb{uid}_{cle}_{j}",
                              help="Peut dépasser la durée de la mesure : le silence continue alors sur la suivante."))
        sil.append((m, t0, t1))
    return sil, fondus


def interface_voix_logiciel(st, client, modele, ch, res, nom="Miley"):
    """Sortir la voix pour un logiciel de chant (OpenUtau…) : paroles originales, MIDI de la voix seule, instrumental sans la voix."""
    ex = res["export"]
    lignes = lignes_exportables(ex)
    if not lignes:
        return
    with st.expander("🎤 Faire chanter la voix dans un logiciel de chant (paroles, MIDI de la voix, instrumental)", expanded=False):
        st.caption("L'application ne fabrique pas de voix humaine. Ici, la mélodie du chant sort seule (MIDI), avec des paroles originales si vous le souhaitez, "
                   "ainsi que l'instrumental sans la voix : vous les ouvrez ensuite dans un logiciel de voix chantée (ex. OpenUtau, gratuit) ou vous les donnez à un chanteur.")
        idx = st.selectbox("Ligne à sortir (la voix)", [i for i, _ in lignes], format_func=lambda i: dict(lignes)[i], key="ch_xp_ligne")
        nb_phr = len(phrases_de(ex["couches"][idx]["events"]))
        nb_not = len(ex["couches"][idx]["events"])
        st.caption(f"{nb_not} notes en {nb_phr} phrases.")
        c1, c2 = st.columns(2)
        with c1:
            langue = st.selectbox("Langue des paroles", ["Français", "English", "Español", "Português"], key="ch_xp_langue")
        with c2:
            theme = st.text_input("Thème des paroles (facultatif)", key="ch_xp_theme", placeholder="ex : un départ, la nostalgie du pays")
        cle_p = "ch_paroles"
        pa = st.session_state.get(cle_p)
        if pa and (pa.get("sig") != res.get("sig") or pa.get("idx") != idx):
            pa = None
        if st.button(f"✍️ Écrire les paroles ({nom} ; 1 appel à Claude)", key="ch_xp_ecrire"):
            try:
                with st.spinner(f"{nom} écrit les paroles…"):
                    sy, tx = ecrire_paroles(client, modele, ex, idx, langue, theme, ch.get("ambiance") or "")
                pa = {"sig": res.get("sig"), "idx": idx, "syll": sy, "texte": tx}
                st.session_state[cle_p] = pa
            except Exception as e:
                if type(e).__name__ in ("RerunException", "StopException"):
                    raise
                st.error(f"Paroles impossibles : {e}")
        if pa:
            st.text_area("Paroles (une syllabe par note ; vous pouvez les copier et les corriger)", pa["texte"], height=220, key="ch_xp_txt")
            st.download_button("Télécharger les paroles (.txt)", pa["texte"], file_name=res["nom"] + "-paroles.txt", mime="text/plain", key="ch_xp_dl_txt")
        st.download_button("Télécharger le MIDI de la voix seule" + (" (avec les paroles)" if pa else ""), midi_voix_seule(ex, idx, pa["syll"] if pa else None),
                           file_name=res["nom"] + "-voix.mid", mime="audio/midi", key="ch_xp_dl_voix",
                           help="Une piste : la mélodie de la voix. Avec les paroles, chaque note porte sa syllabe (message « lyric » du fichier MIDI).")
        mid_i = midi_sans_voix(ex, idx)
        st.download_button("Télécharger le MIDI de l'instrumental (sans la voix)", mid_i, file_name=res["nom"] + "-instrumental.mid", mime="audio/midi", key="ch_xp_dl_inst")
        if st.button("🎧 Préparer l'instrumental sans la voix en MP3 (sons réalistes)", key="ch_xp_mp3"):
            try:
                with st.spinner("Synthèse de l'instrumental…"):
                    wav_i = rendu_soundfont_stereo(mid_i)
                    st.session_state["ch_xp_inst"] = {"sig": res.get("sig"), "mp3": (ap.vers_mp3(wav_i) if wav_i else None), "wav": wav_i}
            except Exception as e:
                if type(e).__name__ in ("RerunException", "StopException"):
                    raise
                st.error(f"Synthèse impossible : {e}")
        xi = st.session_state.get("ch_xp_inst")
        if xi and xi.get("sig") == res.get("sig"):
            if xi.get("mp3") or xi.get("wav"):
                st.audio(xi["mp3"] or xi["wav"], format="audio/mp3" if xi.get("mp3") else "audio/wav")
                st.download_button("Télécharger l'instrumental (" + ("MP3" if xi.get("mp3") else "WAV") + ")", xi["mp3"] or xi["wav"],
                                   file_name=res["nom"] + "-instrumental" + (".mp3" if xi.get("mp3") else ".wav"), mime="audio/mpeg" if xi.get("mp3") else "audio/wav", key="ch_xp_dl_inst_mp3")
            else:
                st.warning("Les sons réalistes ne sont pas disponibles ici : utilisez le MIDI de l'instrumental.")
        st.caption("Dans OpenUtau : importez le MIDI de la voix (Fichier → Importer un MIDI), choisissez une voix, et vérifiez que les paroles sont bien placées sur les notes. "
                   "Selon la version, l'encodage des paroles ou le placement des syllabes peuvent demander un réglage ; le fichier .txt sert alors de repère.")


def interface_section(st, client, modele, ch, uid, regl, sf, nom="Miley"):
    """Bloc « Retoucher une section » : annoter, faire proposer une version B, écouter A et B, garder l'une."""
    noms = {s_["id"]: s_["nom"] for s_ in ch["plan"]["sections"]}
    instr = [v["instrument"] for v in ch["voix"] if v["ok"]]
    st.markdown(f"**✍️ Retoucher une section ({nom} ne change que celle-là)**")
    c1, c2 = st.columns(2)
    with c1:
        sid = st.selectbox("Section", list(noms), format_func=lambda i: f"{i} — {noms[i]}", key=f"ch_as{uid}")
    with c2:
        inst = st.selectbox("Instrument", instr, key=f"ch_ai{uid}")
    rem = st.text_area("Votre remarque (facultatif)", key=f"ch_ar{uid}", height=70,
                       placeholder="ex : le crochet est trop répétitif ; plus aérien ; moins de notes")
    b1, b2 = st.columns(2)
    cle_ab = f"ch_ab_{uid}"
    with b1:
        proposer = st.button("🔀 Proposer une version B", key=f"ch_ab_go{uid}", help="A = l'actuelle. B = une autre version de cette section seulement.")
    with b2:
        noter = st.button("📝 Noter seulement", key=f"ch_ab_note{uid}", help=f"Garde la remarque ; {nom} la verra dans la discussion.")
    idx = next(k for k, v in enumerate(ch["voix"]) if v["ok"] and v["instrument"] == inst)
    if noter and rem.strip():
        noter_section(ch, sid, inst, rem)
        st.success("Remarque notée.")
    if proposer:
        try:
            with st.spinner(f"{nom} écrit la version B…"):
                abc_b = proposer_version_b(client, modele, ch, sid, idx, rem)
            if rem.strip():
                noter_section(ch, sid, inst, rem)
            st.session_state[cle_ab] = {"sid": sid, "idx": idx, "abc_b": abc_b}
            st.session_state.pop(cle_ab + "_audio", None)
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"Version B impossible : {e}")
    ab = st.session_state.get(cle_ab)
    if ab:
        st.caption(f"Comparaison : « {noms.get(ab['sid'], ab['sid'])} » — {ch['voix'][ab['idx']]['instrument']}")
        if st.button("▶️ Écouter A puis B", key=f"ch_ab_play{uid}"):
            try:
                with st.spinner("Synthèse de A et de B…"):
                    reg_ab = dict(regl, section=ab["sid"], solo=None)
                    ra = rendre_chanson(ch, reg_ab, soundfont=sf)
                    rb = rendre_chanson(avec_version(ch, ab["idx"], ab["abc_b"]), reg_ab, soundfont=sf)
                    st.session_state[cle_ab + "_audio"] = {"A": ap.vers_mp3(ra["wav"]) or ra["wav"], "B": ap.vers_mp3(rb["wav"]) or rb["wav"],
                                                           "mp3": bool(ap.vers_mp3(ra["wav"]))}
            except Exception as e:
                if type(e).__name__ in ("RerunException", "StopException"):
                    raise
                st.error(f"Synthèse impossible : {e}")
        au = st.session_state.get(cle_ab + "_audio")
        if au:
            fmt = "audio/mp3" if au["mp3"] else "audio/wav"
            st.markdown("**Version A (actuelle)**")
            st.audio(au["A"], format=fmt)
            st.markdown("**Version B (proposée)**")
            st.audio(au["B"], format=fmt)
        k1, k2 = st.columns(2)
        with k1:
            if st.button("✅ Garder B", key=f"ch_ab_b{uid}"):
                v = ch["voix"][ab["idx"]]
                v["abc_unique"] = ab["abc_b"]
                v["abc"], _ = assembler(ab["abc_b"], ch["plan"], ch["plan"]["titre"])
                st.session_state.pop(cle_ab, None)
                st.session_state.pop(cle_ab + "_audio", None)
                st.session_state.pop("chanson_audio", None)
                st.session_state["ch_modif_msg"] = "Version B gardée. Relancez l'écoute de la chanson."
                st.rerun()
        with k2:
            if st.button("↩️ Garder A", key=f"ch_ab_a{uid}"):
                st.session_state.pop(cle_ab, None)
                st.session_state.pop(cle_ab + "_audio", None)
                st.rerun()
    if ch.get("annotations"):
        st.caption("Remarques notées : " + " ; ".join(f"{a['nom']} ({a['instrument']}) : {a['remarque']}" for a in ch["annotations"][-6:]))


# ------------------------------------------------------------------ avis après écoute : note de la chanson + note et commentaire par section

NIVEAUX = ["Mauvaise", "Pas mal", "Bonne", "Très bien", "J'adore"]
POIDS = {"Mauvaise": -2, "Pas mal": 0, "Bonne": 1, "Très bien": 2, "J'adore": 3}


def classer_avis(avis_sections, style=""):
    """(aime, evite) : phrases tirées des commentaires par section. Bonne/Très bien/J'adore -> aime ; Mauvaise/Pas mal -> à améliorer (evite)."""
    aime, evite = [], []
    for a in avis_sections or []:
        com = (a.get("commentaire") or "").strip()
        if not com or a.get("note") not in POIDS:
            continue
        phrase = f"{a['nom']} ({style}) : {com}" if style else f"{a['nom']} : {com}"
        (aime if POIDS[a["note"]] >= 1 else evite).append(phrase)
    return aime, evite


def enregistrer_avis(cfg, ch, niveau, commentaire, avis_sections, garder):
    """Applique l'avis : sources d'inspiration (votes), fiche de composition (si gardée), préférences durables (commentaires de sections).
    Retourne la liste des actions faites, en phrases."""
    faits = []
    ch["avis"] = {"note": niveau, "commentaire": commentaire.strip()}
    ch["avis_sections"] = avis_sections
    note = POIDS[niveau]
    if ch.get("inspi_ids") and (note != 0 or commentaire.strip()):
        ap.bib_voter(*cfg, set(ch["inspi_ids"]), max(-2, min(2, note)), commentaire.strip()[:120] or None)
        faits.append("les sources d'inspiration utilisées sont " + ("favorisées" if note > 0 else "moins favorisées" if note < 0 else "notées"))
    aime, evite = classer_avis(avis_sections, ch.get("style", ""))
    if aime or evite:
        bib, _ = ap.bib_charger(*cfg)
        pref = next((x for x in bib if x.get("id") == "prefs"), {})
        ap.bib_enregistrer_preferences(*cfg, {"aime": ap.fusionner_listes(pref.get("aime"), aime), "evite": ap.fusionner_listes(pref.get("evite"), evite)})
        faits.append("vos commentaires de sections rejoignent vos préférences (ce que vous aimez / voulez éviter)")
    if garder:
        ap.bib_ajouter(*cfg, [fiche_composition(ch, note)])
        faits.append("la structure et les rôles de la chanson sont rangés dans la bibliothèque, sans la mélodie")
    try:
        st_bib = ap.bib_charger(*cfg)[0]
    except Exception:
        st_bib = None
    return faits, st_bib


def interface_avis(st, ch, cfg, uid):
    st.markdown("**⭐ Votre avis aide Miley à s'améliorer**")
    if ch.get("avis") and st.session_state.get("chanson_vote"):
        st.caption(f"Avis enregistré : {ch['avis']['note']}. Merci ! (Il reste visible pour Miley dans la discussion de la chanson.)")
        if st.button("Donner un nouvel avis", key=f"ch_av_re{uid}"):
            st.session_state["chanson_vote"] = False
            st.rerun()
        return
    if st.session_state.get("chanson_vote") and not ch.get("avis"):
        st.caption("Avis déjà enregistré pour cette chanson. Merci !")
        return
    if not cfg:
        st.caption("La bibliothèque n'est pas configurée : l'apprentissage durable est indisponible.")
        return
    niveau = st.selectbox("Note de la chanson", ["—"] + NIVEAUX, key=f"ch_av_n{uid}")
    com = st.text_input("Commentaire général (facultatif)", key=f"ch_av_c{uid}", max_chars=160, placeholder="ex : belle énergie, la fin traîne un peu")
    st.caption("Par section : une note et un court commentaire (facultatifs).")
    avis_s = []
    for s_ in ch["plan"]["sections"]:
        c1, c2 = st.columns([1, 2])
        with c1:
            n_s = st.selectbox(f"{s_['nom']} ({s_['id']})", ["—"] + NIVEAUX, key=f"ch_av_sn{uid}_{s_['id']}")
        with c2:
            t_s = st.text_input("Commentaire", key=f"ch_av_st{uid}_{s_['id']}", max_chars=120, label_visibility="collapsed",
                                placeholder="ex : crochet trop répétitif")
        if n_s != "—" or t_s.strip():
            avis_s.append({"section": s_["id"], "nom": s_["nom"], "note": n_s if n_s != "—" else niveau, "commentaire": t_s.strip()})
    garder = False
    if niveau != "—" and POIDS[niveau] >= 1:
        garder = st.checkbox("Garder la structure de cette chanson en exemple dans la bibliothèque (sans la mélodie)", POIDS[niveau] >= 2, key=f"ch_av_g{uid}")
    if st.button("Enregistrer mon avis", key=f"ch_av_ok{uid}", disabled=(niveau == "—")):
        try:
            faits, bib = enregistrer_avis(cfg, ch, niveau, com, avis_s, garder)
            if bib is not None:
                st.session_state["bib"] = bib
            st.session_state["chanson_vote"] = True
            st.success("Merci ! Avis enregistré" + (" : " + " ; ".join(faits) + "." if faits else "."))
        except ap.BibliothequeErreur as e:
            st.error(str(e))
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"Avis non enregistré : {e}")


# ------------------------------------------------------------------ travail en cours (survit à une déconnexion)

CHEMIN_TRAVAIL = "bibliotheque/travail_en_cours.json"     # ancien emplacement (une seule chanson), encore lu au besoin
CHEMIN_REP = "bibliotheque/chansons/"
CHEMIN_INDEX = CHEMIN_REP + "index.json"


def _lire_json(cfg, chemin):
    r = ap._gh(cfg[0], cfg[1], "GET", chemin)
    if not r or not r.get("content"):
        return None, None
    return json.loads(__import__("base64").b64decode(r["content"]).decode("utf-8")), r.get("sha")


def _ecrire_json(cfg, chemin, obj, message):
    texte = json.dumps(obj, ensure_ascii=False, default=str)
    r = ap._gh(cfg[0], cfg[1], "GET", chemin)
    corps = {"message": message, "content": __import__("base64").b64encode(texte.encode("utf-8")).decode("ascii")}
    if r and r.get("sha"):
        corps["sha"] = r["sha"]
    ap._gh(cfg[0], cfg[1], "PUT", chemin, corps)
    return hashlib.md5(texte.encode("utf-8")).hexdigest()


def sauver_chanson(cfg, ch, dial):
    """Enregistre la chanson (et sa discussion) dans le répertoire de Miley : un fichier par chanson + un index. Retourne l'empreinte écrite."""
    if not ch.get("uid"):
        ch["uid"] = hashlib.md5(json.dumps(ch.get("plan"), default=str).encode("utf-8")).hexdigest()[:10]
    uid = str(ch["uid"])
    h = _ecrire_json(cfg, CHEMIN_REP + uid + ".json", {"chanson": {k_: v_ for k_, v_ in ch.items() if k_ != "_avant"}, "dial": dial}, "Chanson de Miley")
    idx, _ = _lire_json(cfg, CHEMIN_INDEX)
    idx = [x for x in (idx or []) if x.get("uid") != uid]
    idx.append({"uid": uid, "titre": ch["plan"]["titre"], "style": ch.get("style", ""), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "nb_voix": len([v for v in ch["voix"] if v.get("ok")]), "total": ch.get("total", 0), "tempo": int(ch.get("tempo", 0) or 0),
                "avis": (ch.get("avis") or {}).get("note", "")})
    _ecrire_json(cfg, CHEMIN_INDEX, idx, "Index du répertoire")
    MEMOIRE["version"] = MEMOIRE.get("version", 0) + 1      # la mémoire de Miley sera relue (elle contient la chanson qui vient d'être enregistrée)
    return h


def liste_repertoire(cfg):
    """Chansons du répertoire, la plus récente d'abord."""
    idx, _ = _lire_json(cfg, CHEMIN_INDEX)
    return sorted(idx or [], key=lambda x: x.get("date", ""), reverse=True)


def ouvrir_chanson(cfg, uid):
    """(chanson, discussion) d'une chanson du répertoire, ou (None, [])."""
    d, _ = _lire_json(cfg, CHEMIN_REP + str(uid) + ".json")
    if not d:
        return None, []
    c = d.get("chanson")
    if not isinstance(c, dict) or not c.get("plan") or not c.get("voix"):
        return None, []
    return c, d.get("dial") or []


def supprimer_chanson(cfg, uid):
    r = ap._gh(cfg[0], cfg[1], "GET", CHEMIN_REP + str(uid) + ".json")
    if r and r.get("sha"):
        ap._gh(cfg[0], cfg[1], "DELETE", CHEMIN_REP + str(uid) + ".json", {"message": "Chanson supprimée du répertoire", "sha": r["sha"]})
    idx, _ = _lire_json(cfg, CHEMIN_INDEX)
    _ecrire_json(cfg, CHEMIN_INDEX, [x for x in (idx or []) if x.get("uid") != str(uid)], "Index du répertoire")


def renommer_chanson(ch, titre):
    """Change le titre (et les partitions assemblées, qui le portent)."""
    titre = re.sub(r"[\r\n]+", " ", titre).strip()[:60]
    if not titre:
        raise ValueError("Le titre est vide.")
    ch["plan"]["titre"] = titre
    for v in ch["voix"]:
        if v.get("ok") and v.get("abc_unique"):
            v["abc"], _ = assembler(v["abc_unique"], ch["plan"], titre)


def sauver_travail(cfg, ch, dial):
    return sauver_chanson(cfg, ch, dial)


def charger_travail(cfg):
    """(chanson, discussion) de la chanson la plus récente du répertoire (ou de l'ancien emplacement), sinon (None, [])."""
    liste = liste_repertoire(cfg)
    if liste:
        c, d = ouvrir_chanson(cfg, liste[0]["uid"])
        if c:
            return c, d
    r, _ = _lire_json(cfg, CHEMIN_TRAVAIL)
    if isinstance(r, dict) and r.get("chanson", {}).get("plan") and r["chanson"].get("voix"):
        return r["chanson"], r.get("dial") or []
    return None, []


def effacer_travail(cfg):
    r = ap._gh(cfg[0], cfg[1], "GET", CHEMIN_TRAVAIL)
    if r and r.get("sha"):
        ap._gh(cfg[0], cfg[1], "DELETE", CHEMIN_TRAVAIL, {"message": "Travail en cours effacé", "sha": r["sha"]})


def interface_repertoire(st, client, cfg, ch):
    """Répertoire des chansons de Miley : rouvrir, renommer, supprimer."""
    if not cfg:
        return
    cle = "rep_index"
    if st.session_state.get(cle) is None:
        try:
            st.session_state[cle] = liste_repertoire(cfg)
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.caption(f"Répertoire indisponible : {e}")
            return
    liste = st.session_state[cle]
    with st.expander(f"📚 Répertoire de Miley ({len(liste)} chanson{'s' if len(liste) > 1 else ''})"):
        if not liste:
            st.caption("Les chansons composées sont rangées ici automatiquement, avec leur discussion, pour y revenir plus tard.")
        else:
            uids = [x["uid"] for x in liste]
            fmt = {x["uid"]: f"{x['titre']} — {x.get('style', '')} · {x.get('nb_voix', '?')} instr. · {x.get('total', '?')} mesures · {x.get('date', '')[:16]}"
                   + (f" · {x['avis']}" if x.get("avis") else "") for x in liste}
            choix = st.selectbox("Chanson", uids, format_func=lambda u: fmt[u], key="rep_choix")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("📂 Rouvrir pour y travailler", key="rep_ouvrir"):
                    try:
                        c, d = ouvrir_chanson(cfg, choix)
                        if not c:
                            st.error("Cette chanson est introuvable ou illisible.")
                        else:
                            st.session_state["chanson"] = c
                            st.session_state["ch_dial_" + str(c.get("uid", "x"))] = d
                            st.session_state["chanson_vote"] = bool(c.get("avis"))
                            st.session_state.pop("chanson_audio", None)
                            st.session_state["ch_sauve_h"] = None
                            st.session_state["ch_modif_msg"] = f"« {c['plan']['titre']} » rouverte. Relancez l'écoute."
                            st.rerun()
                    except Exception as e:
                        if type(e).__name__ in ("RerunException", "StopException"):
                            raise
                        st.error(f"Ouverture impossible : {e}")
            with b2:
                sur = st.checkbox("Confirmer la suppression", key="rep_sur")
                if st.button("🗑️ Supprimer cette chanson", key="rep_suppr", disabled=not sur):
                    try:
                        supprimer_chanson(cfg, choix)
                        st.session_state.pop(cle, None)
                        st.rerun()
                    except Exception as e:
                        if type(e).__name__ in ("RerunException", "StopException"):
                            raise
                        st.error(f"Suppression impossible : {e}")
        if ch:
            n1, n2 = st.columns([3, 1])
            with n1:
                nouveau = st.text_input("Renommer la chanson en cours", value=ch["plan"]["titre"], key="rep_titre_" + str(ch.get("uid", "x")), max_chars=60)
            with n2:
                if st.button("Renommer", key="rep_ren"):
                    try:
                        renommer_chanson(ch, nouveau)
                        st.session_state.pop("chanson_audio", None)
                        st.rerun()
                    except Exception as e:
                        if type(e).__name__ in ("RerunException", "StopException"):
                            raise
                        st.error(str(e))


# ------------------------------------------------------------------ discussion sur la chanson complète

# ------------------------------------------------------------------ mémoire de ses propres compositions (sans appel à Claude : lecture locale des partitions déjà écrites)

MEMOIRE = {"texte": ""}      # résumé des dernières chansons de Miley, donné à la planification et à la discussion


def signature_chanson(ch, mb=None):
    """Résumé court et gratuit d'une chanson composée : titre, style, palette d'instruments, et pour chaque instrument son RYTHME le plus fréquent
    (positions d'attaque dans la mesure, sans hauteurs) avec la part des mesures qui l'utilisent. Aucune mélodie n'est conservée."""
    try:
        mesure = str(ch.get("mesure") or "4/4")
        mb = mb or (int(mesure.split("/")[0]) * 4.0 / int(mesure.split("/")[1]))
    except Exception:
        mb = 4.0
    lignes = [f"« {ch['plan'].get('titre', '?')} » ({ch.get('style', '')}, tempo {int(ch.get('tempo', 0) or 0)}, {ch.get('tonalite', '')})"]
    pal = []
    for v in ch.get("voix") or []:
        if not v.get("ok") or not v.get("abc"):
            continue
        pal.append(f"{v['instrument']} ({v['role']})")
        if v["role"] == "basse":
            continue
        try:
            ev = ap.lire_abc(v["abc"])["events"]
        except Exception:
            continue
        par_m = {}
        for (d, du, h, vel) in ev:
            par_m.setdefault(int(d // mb), []).append(round((d % mb) * 2) / 2.0)
        if len(par_m) < 4:
            continue
        motifs = {}
        for k_, att in par_m.items():
            cle = ",".join(f"{x:g}" for x in sorted(set(att)))
            motifs[cle] = motifs.get(cle, 0) + 1
        cle, n = max(motifs.items(), key=lambda kv: kv[1])
        lignes.append(f"    {v['instrument']} : rythme dominant = attaques aux temps {cle} dans {round(100 * n / len(par_m))} % de ses mesures ({len(motifs)} rythmes différents en tout)")
    lignes.insert(1, "    palette : " + ", ".join(pal))
    return "\n".join(lignes)


def charger_memoire(cfg, n=5):
    """Lit les n dernières chansons du répertoire et retourne leur résumé (texte). Gratuit : simples lectures GitHub, aucun appel à Claude."""
    liste = liste_repertoire(cfg)[:n]
    blocs = []
    for x in liste:
        try:
            c, _ = ouvrir_chanson(cfg, x["uid"])
            if c:
                blocs.append(signature_chanson(c))
        except Exception:
            continue
    if not blocs:
        return ""
    return ("TES DERNIÈRES CHANSONS (tu les as composées ; voici ta mémoire, du plus récent au plus ancien) :\n" + "\n".join(blocs) +
            "\nSi on te reproche de te répéter (mêmes instruments, même motif), tu PEUX t'appuyer sur ce résumé : cite les chansons, compare les palettes et les rythmes, "
            "et propose des changements concrets. Dans une nouvelle chanson, ne reprends pas la même palette ni le même rythme d'ostinato.")


def contexte_chanson(ch, compact=False):
    """Texte donné à Miley pour parler de la chanson ENTIÈRE : structure, rôles, présence de chaque instrument et partition de chacun."""
    plan = ch["plan"]
    nb_u = sum(x["mesures"] for x in plan["sections"])
    lignes = ([MEMOIRE["texte"][:3500]] if MEMOIRE.get("texte") and not compact else []) + [f"CHANSON EN COURS : « {plan['titre']} » — style {ch.get('style', '')}, mesure {ch.get('mesure', '')}, tempo {int(ch.get('tempo', 100))}, "
              f"tonalité {ch.get('tonalite', '')}, {ch.get('total', '?')} mesures au total.",
              "Structure : " + texte_plan(plan, ch.get("mesure", "4/4"))[:1800],
              f"Matière musicale distincte : {nb_u} mesures (une mesure par ligne de section, dans l'ordre des sections ci-dessus)."]
    if ch.get("contraste"):
        lignes.append("Contraste entre sections : " + str(ch["contraste"])[:300])
    if ch.get("avis"):
        lignes.append(f"Avis de l'utilisateur sur la chanson : {ch['avis']['note']}" + (f" — {ch['avis']['commentaire']}" if ch["avis"].get("commentaire") else "") + ". "
                      + " ; ".join(f"{a['nom']} : {a['note']}" + (f" ({a['commentaire']})" if a.get("commentaire") else "") for a in ch.get("avis_sections") or []))
    if ch.get("annotations"):
        lignes.append("Remarques d'écoute de l'utilisateur sur des sections précises : " +
                      " ; ".join(f"{a['nom']} / {a['instrument']} : {a['remarque']}" for a in ch["annotations"][-10:]))
    for v in ch["voix"]:
        if not v.get("ok"):
            lignes.append(f"[{v['instrument']}] voix non réussie : {v.get('probleme', '')}")
            continue
        lignes.append(f"--- Instrument : {v['instrument']} ({v['role']})" + (f" — {v['description']}" if v.get("description") else ""))
        mx_ = mix_propre(v.get("mix"), v["role"], v["instrument"], v.get("timbre"))
        db_ = doublure_propre(v.get("doublure"))
        lignes.append(f"    mixage : réverbération {mx_['reverb']}, chorus {mx_['chorus']}, brillance {mx_['brillance']} (0 à 100)"
                      + (f" ; doublé par {db_['instrument']} ({db_['timbre']}, volume {db_['volume']} %, octave {db_['octave']:+d})" if db_ else " ; pas de doublure"))
        if v.get("reduit"):
            lignes.append(f"    volume réduit dans les sections : {', '.join(v['reduit'])}")
        lignes.append("```abc\n" + (v.get("abc_unique") or v["abc"]).strip()[:(1500 if compact else 3500)] + "\n```")
    try:
        crit_ = critique_chanson(ch)
        if crit_:
            lignes.append("AUTO-CRITIQUE CHIFFRÉE de l'arrangement (mesures automatiques, fiables) :\n" + texte_critique(crit_))
    except Exception:
        pass
    lignes.append("RÈGLE POUR MODIFIER UN INSTRUMENT : réponds avec, pour chaque instrument modifié, un bloc ```abc dont la PREMIÈRE ligne est "
                  "« % VOIX: <nom exact de l'instrument> » puis la matière COMPLÈTE de cet instrument (entête X/T/M/L/Q/K comme ci-dessus, "
                  f"exactement {nb_u} mesures aujourd'hui, chaque mesure de la bonne durée, séparées par |, fin |]). Ne modifie que les instruments concernés.")
    lignes.append("RÈGLE POUR LE MIXAGE ET LES DOUBLURES (c'est POSSIBLE, l'application s'en charge) : ajoute un bloc ```mix contenant un objet JSON "
                  "{\"nom exact de l'instrument\": {\"reverb\": 0-100, \"chorus\": 0-100, \"brillance\": 0-100, \"doublure\": {\"instrument\": \"...\", \"timbre\": \"...\", "
                  "\"volume\": 0-150, \"octave\": -12, 0 ou 12}}} (n'indique que ce qui change ; \"doublure\": null la supprime). La doublure rejoue exactement les notes de l'instrument "
                  "avec un autre son. Réverbération, chorus et brillance ne s'entendent qu'avec la SoundFont (pas en synthèse interne). "
                  "ÉGALISEUR (possible, par instrument) : ajoute dans le même objet \"egaliseur\": {\"coupe_graves\": Hz (20-500, 0 = aucune), \"coupe_aigus\": Hz (2000-20000, 0 = aucune), "
                  "\"grave\": dB, \"medium\": dB, \"aigu\": dB (de -9 à +9 ; grave < 250 Hz, médium ~1 kHz, aigu > 4 kHz)} ; \"egaliseur\": null le remet à neutre. Sert à séparer deux instruments "
                  "dans le même registre (ex. couper les graves d'un piano sous 120 Hz pour laisser la place à la basse, creuser le médium d'une guitare derrière la voix). "
                  "MONTÉE EN PUISSANCE PAR PALIERS (possible, selon le style : pas systématique) : avec le nom \"Chanson\" : {\"montees\": [{\"mesure\": m, \"demi_tons\": 0 à 3 (TOTAL cumulé à partir de cette mesure, jamais décroissant), \"plus_fort\": true}]} (4 paliers au plus ; mesure = début d'une section, numérotée de 1 sur la chanson entière, reprises comprises) ; AUCUN changement de tonalité (demi_tons toujours 0) ; ex. dernier refrain plus_fort ; option \"tempo_plus\" (0 à 8 BPM en plus au total, cumulatif, entendue avec les sons réalistes et dans le MIDI, pas en synthèse interne ; 3 à 6 BPM suffisent, pas pour les styles à tempo de machine) ; [] pour la retirer. On peut aussi ajouter un instrument sur un couplet avec la présence par section. "
                  "DERNIER REFRAIN PLUS EXPLOSIF (possible) : avec le nom \"Chanson\" : {\"dernier_refrain_fort\": true}. Pas de modulation : la tonalité ne change jamais. "
                  ""
                  "KITS DE SON (possible, par instrument) : \"kit\": \"Son · Traitement\" (nom exact ; \"\" pour retirer). Un kit règle le son de base, la réverbération, le chorus, la brillance, l'égaliseur et la compression de l'instrument. Kits disponibles : " + texte_kits() + ". "
                  "RESPIRATIONS (possible, par instrument, déjà actives sur « Voix (chant) ») : \"respirations\": true ou false. Pour toute ligne qui chante la mélodie (même jouée par un synthé ou une flûte) : la fin de chaque phrase de 2 mesures est raccourcie d'une croche et un blanc d'un temps (1,5 avant un refrain) est laissé avant chaque section. "
                  "COMPRESSEUR (possible, par instrument, pas pour la batterie) : \"compression\": nombre de 0 à 100 (0 = retirer ; 20-40 = léger, pour souder une basse ; au-delà, le son s'écrase). Avec la SoundFont, 3 instruments compressés ou égalisés au plus. "
                  "SILENCES ET FONDUS (possible) : dans le même objet, \"silences\": [[mesure, de_secondes, à_secondes]] (secondes depuis le début de la mesure, 5 au plus ; ex. [12, 2.0, 3.5]) "
                  "et \"fondus\": [{\"type\": \"in\"|\"out\", \"mesure\": m, \"duree\": secondes}] (3 au plus ; in = commence au début de la mesure, out = finit à la fin de la mesure) ; "
                  "la batterie se désigne par le nom \"Batterie\". Liste vide ou null = supprimer. Mesures numérotées de 1 à la fin de la chanson entière. Propose-les avec parcimonie, "
                  "là où ça a un sens musical (break avant un refrain, fondu final), en disant où et pourquoi. "
                  "Une compression existe aussi (réglage de l'utilisateur, 0 à 100, pour souder basse et batterie) mais tu ne la règles pas : suggère-la à l'utilisateur. "
                  "Le volume règle l'équilibre. Dis à l'utilisateur de cliquer sur « Appliquer les changements proposés ».")
    lignes.append("RÈGLE POUR CHANGER LA DURÉE (le nombre de mesures d'une ou plusieurs sections) : c'est POSSIBLE, l'application s'en charge. Ajoute un bloc ```plan contenant "
                  "un objet JSON {\"id de section\": nouveau nombre de mesures} (chaque section : de 2 à 16 mesures ; ex. {\"B\": 12} passe la section B à 12 mesures). "
                  "Les instruments que tu ne ré-écris pas sont adaptés automatiquement (section rallongée en répétant ses mesures, ou raccourcie), donc la chanson "
                  "reste toujours cohérente ; ceux que tu ré-écris avec des blocs % VOIX doivent alors compter le NOUVEAU total de mesures "
                  f"(limite : {MAX_UNIQUES} mesures de matière distincte, {MAX_MESURES} mesures au total). Ne dis jamais que ce changement est impossible ; "
                  "propose-le, et dis à l'utilisateur de cliquer sur « Appliquer les changements proposés ».")
    return "\n".join(lignes)


def revisions_dans(texte):
    """{nom d'instrument: abc} des blocs ```abc dont la première ligne est « % VOIX: nom »."""
    out = {}
    for bloc in re.findall(r"```abc\s*\n(.*?)```", texte or "", re.S):
        m = re.match(r"\s*%\s*VOIX\s*:\s*(.+)", bloc.split("\n")[0].strip(), re.I)
        if m:
            reste = "\n".join(bloc.split("\n")[1:]).strip() + "\n"
            out[m.group(1).strip()] = reste
    return out


def plan_dans(texte):
    """{id de section : nouveau nombre de mesures} d'un bloc ```plan {...}``` ; dictionnaire vide s'il n'y en a pas."""
    for bloc in re.findall(r"```plan\s*\n(.*?)```", texte or "", re.S):
        try:
            d = json.loads(bloc)
        except Exception:
            continue
        if isinstance(d, dict):
            if isinstance(d.get("sections"), dict):
                d = d["sections"]
            out = {}
            for k, v in d.items():
                try:
                    out[str(k)] = int(v)
                except Exception:
                    pass
            return out
    return {}


def _redimensionner(abc, plan_ancien, nouv):
    """Adapte la matière d'une voix à de nouvelles longueurs de sections ({id: mesures}) : rallonge en répétant les mesures de la section, ou raccourcit."""
    entete, mesures = decouper_mesures(abc)
    tout = []
    for s_, a, b in decalages(plan_ancien):
        seg = mesures[a:b] or ["z8"]
        n = nouv.get(s_["id"], s_["mesures"])
        tout += seg[:n] + [seg[i % len(seg)] for i in range(len(seg), n)]
    return _abc_depuis(entete, tout)


def data_depuis_chanson(ch):
    """La chanson sous la forme d'un MIDI analysable (mêmes données que lire_midi_multi) : voix écrites + batterie automatique."""
    voix = [v for v in ch["voix"] if v.get("ok") and v.get("abc")]
    pistes, mb = [], 4.0
    for k, v in enumerate(voix):
        a = ap.lire_abc(v["abc"])
        if k == 0:
            mb = a.get("mesure_beats") or 4.0
        notes = [(e[0], e[1], e[2], int(round(max(0.0, min(1.0, e[3])) * 127))) for e in a["events"]]
        if notes:
            pistes.append({"nom": v["instrument"], "programme": programme_de(v["instrument"], v.get("timbre")), "batterie": False, "notes": notes})
    try:
        arr = ap.arrangement_par_defaut(ch["style"])
        att = []
        for v in voix:
            if v["role"] == "basse":
                att += [e[0] for e in _basse_au_grave(ap.lire_abc(v["abc"]))[0]["events"]]
        evs, _ = construire_batterie(ch, kit_defaut(ch, arr), mb, variations=True, basse=att or None, fin=True)
        dn = [(d, 0.25, NOTES_PERC.get(sd, 42), int(round(min(1.0, vv) * 127))) for d, sd, vv in evs]
        if dn:
            pistes.append({"nom": "Batterie", "programme": 0, "batterie": True, "notes": dn})
    except Exception:
        pass
    try:
        num, den = [int(x) for x in str(ch.get("mesure", "4/4")).split("/")]
    except Exception:
        num, den = 4, 4
    return {"pistes": pistes, "tempo": float(ch.get("tempo", 100)), "mesure": (num, den), "mb": mb}


def critique_chanson(ch):
    """Auto-critique de l'arrangement, par MESURES sur la chanson écrite (pas par avis) : [{gravite: 'important'|'mineur', texte}], les plus graves d'abord.
    Registres qui se marchent dessus, refrain pas plus plein que le couplet, mélodie sous l'accompagnement, doublures involontaires à l'unisson, etc."""
    plan = ch["plan"]
    voix = [v for v in ch["voix"] if v.get("ok") and v.get("abc")]
    if len(voix) < 2:
        return []
    out = []
    mb = 4.0
    evs = {}
    for k, v in enumerate(voix):
        a = ap.lire_abc(v["abc"])
        if k == 0:
            mb = a.get("mesure_beats") or 4.0
        evs[v["instrument"]] = a["events"]
    role = {v["instrument"]: v["role"] for v in voix}
    plages = _plages_beats(plan, mb)
    sec = {s["id"]: s for s in plan["sections"]}
    dens, med = {}, {}
    for sid, pl in plages.items():
        z0, z1 = pl[0]
        for ins, ev in evs.items():
            h = sorted(e[2] for e in ev if z0 - 1e-9 <= e[0] < z1 - 1e-9)
            dens[(sid, ins)] = len(h) / max(1, sec[sid]["mesures"])
            med[(sid, ins)] = h[len(h) // 2] if h else None
    actif = lambda sid, ins: dens[(sid, ins)] >= 1.0
    eff = {sid: sum(1 for ins in evs if actif(sid, ins)) for sid in sec}
    tot = {sid: sum(dens[(sid, ins)] for ins in evs) for sid in sec}
    nom = lambda sid: sec[sid]["nom"]
    # 1. registres qui se marchent dessus
    instr = list(evs)
    for x in range(len(instr)):
        for y in range(x + 1, len(instr)):
            a_, b_ = instr[x], instr[y]
            if "basse" in (role[a_], role[b_]) or "nappe" in (role[a_], role[b_]):
                continue
            communs = [sid for sid in sec if actif(sid, a_) and actif(sid, b_) and med[(sid, a_)] is not None and med[(sid, b_)] is not None]
            proches = [sid for sid in communs if abs(med[(sid, a_)] - med[(sid, b_)]) <= 4]
            if len(communs) >= 2 and len(proches) >= max(2, len(communs) / 2):
                out.append({"gravite": "important", "voix": [a_, b_],
                            "texte": f"{a_} et {b_} jouent dans le même registre (à moins de 4 demi-tons) dans : {', '.join(nom(i) for i in proches)}. "
                                     "Monter ou descendre l'un d'une octave, ou lui donner un autre rôle."})
    # 2. le refrain doit monter
    forts = [i for i in sec if (sec[i].get("energie") == "forte" or "refrain" in nom(i).lower())]
    calmes = [i for i in sec if i not in forts and any(m in nom(i).lower() for m in ("couplet", "verse"))]
    if forts and calmes:
        d_f, d_c = sum(tot[i] for i in forts) / len(forts), sum(tot[i] for i in calmes) / len(calmes)
        e_f, e_c = sum(eff[i] for i in forts) / len(forts), sum(eff[i] for i in calmes) / len(calmes)
        if d_f < 1.1 * d_c and e_f <= e_c:
            out.append({"gravite": "important", "voix": [],
                        "texte": f"Le refrain n'est pas plus plein que le couplet ({d_f:.1f} contre {d_c:.1f} notes par mesure, {e_f:.1f} contre {e_c:.1f} instruments) : "
                                 "ajouter un instrument, une doublure ou des notes plus nombreuses au refrain."})
    # 2 bis. la mélodie du refrain doit contraster avec celle du couplet
    mel0 = next((v["instrument"] for v in voix if v["role"] == "mélodie"), None)
    if mel0 and forts and calmes and all(med.get((i, mel0)) is not None for i in forts + calmes):
        m_f = sum(med[(i, mel0)] for i in forts) / len(forts)
        m_c = sum(med[(i, mel0)] for i in calmes) / len(calmes)
        dn_f = sum(dens[(i, mel0)] for i in forts) / len(forts)
        dn_c = sum(dens[(i, mel0)] for i in calmes) / len(calmes)
        if m_f - m_c < 2.0 and (dn_c <= 0 or dn_f / dn_c < 1.2):
            out.append({"gravite": "important", "voix": [mel0],
                        "texte": f"La mélodie ({mel0}) ne change presque pas entre couplet et refrain (hauteur médiane {m_f - m_c:+.0f} demi-tons, "
                                 f"{dn_f:.1f} contre {dn_c:.1f} notes par mesure) : monter le refrain d'au moins 4 demi-tons et l'écrire plus dense, avec un hook."})
    # 3. mélodie sous l'accompagnement
    mel = next((v["instrument"] for v in voix if v["role"] == "mélodie"), None)
    if mel:
        bas = []
        for sid in forts or list(sec):
            if med.get((sid, mel)) is None:
                continue
            for ins in evs:
                if ins != mel and role[ins] in ("harmonie", "contre-chant", "ostinato") and actif(sid, ins) and med[(sid, ins)] is not None and med[(sid, ins)] - med[(sid, mel)] >= 3:
                    bas.append(f"{ins} dans {nom(sid)}")
        if bas:
            out.append({"gravite": "important", "voix": [mel],
                        "texte": f"La mélodie principale ({mel}) est plus grave que l'accompagnement : " + ", ".join(dict.fromkeys(bas)) + ". Elle risque d'être masquée."})
    # 3 bis. basse écrite trop haut
    for v in voix:
        if v["role"] == "basse":
            h = sorted(e[2] for e in evs[v["instrument"]])
            if h and h[len(h) // 2] > 55:
                out.append({"gravite": "important", "voix": [v["instrument"]],
                            "texte": f"La basse ({v['instrument']}) est écrite trop haut (note MIDI médiane {h[len(h) // 2]}, au-dessus de G3) : ce n'est plus une basse. "
                                     "Le rendu la descend automatiquement, mais mieux vaut la réécrire entre C2 et C3."})
    # 3 ter. qualité mélodique et rythmique par voix (sur la première occurrence de chaque section)
    def mesures_de(ins, sid):
        z0, z1 = plages[sid][0]
        par_m = {}
        for e_ in evs[ins]:
            if z0 - 1e-9 <= e_[0] < z1 - 1e-9:
                par_m.setdefault(int((e_[0] - z0) // mb), []).append(e_)
        return [sorted(par_m.get(i, []), key=lambda x: x[0]) for i in range(sec[sid]["mesures"])], z0
    lead_ins = voix[0]["instrument"]
    for ins in evs:
        patrons, nb_mes, attaques_communes, attaques = [], 0, 0, 0
        for sid in sec:
            ms, z0 = mesures_de(ins, sid)
            ms_l, _ = mesures_de(lead_ins, sid)
            for i, m_ in enumerate(ms):
                nb_mes += 1
                patrons.append(tuple(round(e_[0] - z0 - i * mb, 2) for e_ in m_))
                if ins != lead_ins and i < len(ms_l):
                    ons_l = {round(e_[0], 1) for e_ in ms_l[i]}
                    for e_ in m_:
                        attaques += 1
                        attaques_communes += round(e_[0], 1) in ons_l
        actifs_p = [p_ for p_ in patrons if p_]
        if len(actifs_p) < 8:
            continue
        distincts = len(set(actifs_p))
        if role[ins] == "contre-chant" and ins != lead_ins and attaques >= 12 and attaques_communes / attaques > 0.7:
            out.append({"gravite": "important", "voix": [ins],
                        "texte": f"{ins} (contre-chant) attaque en même temps que la mélodie {round(100 * attaques_communes / attaques)} % du temps : il ne dialogue pas. "
                                 "Le faire jouer dans les silences de la mélodie, avec moins de notes."})
        if role[ins] in ("contre-chant", "ostinato") and ins != lead_ins and sum(dens[(s_, ins)] for s_ in sec) / len(sec) > 1.3 * max(1.0, sum(dens[(s_, lead_ins)] for s_ in sec) / len(sec)) and \
                sum(dens[(s_, ins)] for s_ in sec) / len(sec) > 5:
            out.append({"gravite": "important", "voix": [ins],
                        "texte": f"{ins} ({role[ins]}) joue beaucoup plus de notes que la mélodie ({sum(dens[(s_, ins)] for s_ in sec) / len(sec):.1f} par mesure) : "
                                 "il brouille l'écoute. Le simplifier : phrases courtes, notes longues, silences."})
        if role[ins] == "mélodie" and distincts / len(actifs_p) > 0.9 and len(actifs_p) >= 12:
            out.append({"gravite": "important", "voix": [ins],
                        "texte": f"La mélodie ({ins}) n'a presque aucun rythme qui revient ({distincts} rythmes différents sur {len(actifs_p)} mesures) : on ne retient rien. "
                                 "Construire un motif rythmique de 2 mesures qui revient avec de petites variations, surtout au refrain."})
        if role[ins] in ("harmonie", "contre-chant", "ostinato") and len(actifs_p) >= 16 and distincts <= 2:
            out.append({"gravite": "mineur", "voix": [ins],
                        "texte": f"{ins} répète le même rythme dans toute la chanson ({distincts} motif(s) pour {len(actifs_p)} mesures) : monotone. "
                                 "Varier la fin des phrases et donner plus de mouvement au refrain."})
    # 4. effectif constant / intro trop pleine
    ens = {frozenset(i for i in evs if actif(sid, i)) for sid in sec}
    if len(sec) >= 3 and len(evs) >= 3 and len(ens) == 1:
        out.append({"gravite": "mineur", "voix": [], "texte": "Le même effectif joue dans toutes les sections : aucune entrée ni sortie d'instrument pour faire respirer la chanson."})
    intro = next((i for i in sec if "intro" in nom(i).lower()), None)
    if intro and forts and eff[intro] >= max(eff[i] for i in forts) and eff[intro] >= 3:
        out.append({"gravite": "mineur", "voix": [], "texte": "L'intro est aussi fournie que le refrain : on perd l'effet de montée."})
    # 5. voix presque muette
    for ins in evs:
        if role[ins] != "nappe" and sum(dens[(sid, ins)] for sid in sec) / len(sec) < 0.4:
            out.append({"gravite": "mineur", "voix": [ins], "texte": f"{ins} joue très peu (moins d'une note toutes les deux mesures en moyenne) : utile ou à retirer ?"})
    # 6. analyse de l'ensemble : doublures à l'unisson non voulues, basse
    try:
        import instrumental as _ins
        a = _ins.analyser(data_depuis_chanson(ch))
        for d in a.get("doublures") or []:
            ni, nj = a["pistes"][d["i"]]["nom"], a["pistes"][d["j"]]["nom"]
            if "unisson" in d["nature"] and ni in role and nj in role and "basse" not in (role[ni], role[nj]) and not ch_doublure_declaree(ch, ni, nj):
                out.append({"gravite": "important", "voix": [ni, nj],
                            "texte": f"{ni} et {nj} jouent les mêmes attaques à l'unisson ou à l'octave sans que ce soit une doublure voulue : écrire une vraie ligne distincte à l'un des deux."})
        for x in a["pistes"]:
            if x["role"] == "basse" and x.get("racine_suivie") is not None and x["racine_suivie"] < 0.4:
                out.append({"gravite": "mineur", "voix": [x["nom"]],
                            "texte": f"{x['nom']} ne joue la fondamentale de l'accord que {round(x['racine_suivie'] * 100)} % du temps : la basse ancre mal l'harmonie."})
    except ValueError:
        pass
    except ImportError:
        pass
    out.sort(key=lambda d: 0 if d["gravite"] == "important" else 1)
    return out[:8]


def ch_doublure_declaree(ch, a, b):
    for v in ch["voix"]:
        d = v.get("doublure")
        if d and ((v["instrument"] == a and d.get("instrument") == b) or (v["instrument"] == b and d.get("instrument") == a)):
            return True
    return False


def texte_critique(crit):
    return "\n".join(f"- [{c['gravite']}] {c['texte']}" for c in crit)


def corriger_par_critique(client, modele, ch, nom="Miley"):
    """Miley relit sa propre chanson d'après l'auto-critique chiffrée et propose des corrections, appliquées aussitôt.
    Retourne (réponse, modifications, échecs) ou None s'il n'y a rien d'important."""
    crit = [c for c in critique_chanson(ch) if c["gravite"] == "important"]
    if not crit:
        return None
    msg = ("AUTO-CRITIQUE CHIFFRÉE de ton arrangement (mesures faites par l'application sur la chanson écrite, fiables) :\n" + texte_critique(crit) +
           "\nCorrige ces problèmes avec le MOINS de changements possible : un bloc ```mix (doublure, brillance), ou au plus deux instruments réécrits "
           "avec un bloc % VOIX (par exemple remonter une partie d'une octave ou changer son rythme). N'abîme pas ce qui fonctionne. Explique en trois phrases ce que tu changes.")
    txt = discuter_chanson(client, modele, [], ch, msg, nom=nom)
    ok, ko = appliquer_revisions(ch, txt)
    return txt, ok, ko


def profil_compo(ch, note):
    """Mesures de la chanson pour apprendre les goûts : nombre d'instruments, tempo, doublures, défauts d'arrangement détectés, instruments utilisés."""
    try:
        nb_imp = sum(1 for c in critique_chanson(ch) if c["gravite"] == "important")
    except Exception:
        nb_imp = 0
    return {"nb_voix": sum(1 for v in ch["voix"] if v.get("ok")), "tempo": int(ch.get("tempo", 100)), "style": ch.get("style", ""),
            "instruments": [v["instrument"] for v in ch["voix"] if v.get("ok")], "doublures": sum(1 for v in ch["voix"] if v.get("doublure")),
            "critiques_importantes": nb_imp, "sections_fortes": sum(1 for s in ch["plan"]["sections"] if s.get("energie") == "forte"), "note": int(note)}


def profil_gouts(bib):
    """Ce que les NOTES de l'utilisateur apprennent, en chiffres : compare ses chansons les mieux notées aux autres. Vide tant qu'il y a trop peu de données."""
    comps = [f for f in bib or [] if isinstance(f.get("profil_compo"), dict)]
    if len(comps) < 4:
        return []
    aimes = [f["profil_compo"] for f in comps if int(f.get("votes", 0)) >= 2]
    autres = [f["profil_compo"] for f in comps if int(f.get("votes", 0)) < 2]
    if not aimes or not autres:
        return []
    moy = lambda L, k: sum(float(x.get(k, 0)) for x in L) / len(L)
    lig = []
    for cle, lib, seuil, fmt in (("nb_voix", "instruments", 0.8, "{:.1f}"), ("doublures", "doublures", 0.6, "{:.1f}"), ("tempo", "tempo (BPM)", 8, "{:.0f}"),
                                 ("critiques_importantes", "défauts d'arrangement détectés", 0.6, "{:.1f}"), ("sections_fortes", "sections fortes", 0.6, "{:.1f}")):
        a, b = moy(aimes, cle), moy(autres, cle)
        if abs(a - b) >= seuil:
            lig.append(f"vos chansons les mieux notées ({len(aimes)}) ont en moyenne " + fmt.format(a) + f" {lib}, contre " + fmt.format(b) + " pour les autres")
    cp_a, cp_b = Counter(i for x in aimes for i in set(x.get("instruments") or [])), Counter(i for x in autres for i in set(x.get("instruments") or []))
    pour = [i for i, n in cp_a.items() if n / len(aimes) >= 0.6 and cp_b.get(i, 0) / len(autres) <= 0.3]
    contre = [i for i, n in cp_b.items() if n / len(autres) >= 0.6 and cp_a.get(i, 0) / len(aimes) <= 0.2]
    if pour:
        lig.append("instruments présents dans vos chansons préférées : " + ", ".join(pour[:5]))
    if contre:
        lig.append("instruments plus fréquents dans celles que vous aimez moins : " + ", ".join(contre[:5]))
    return lig


def texte_gouts(bib):
    lig = profil_gouts(bib)
    if not lig:
        return ""
    return "GOÛTS MESURÉS SUR VOS NOTES (statistiques sur vos chansons notées ; tiens-en compte sans en faire une règle absolue) :\n" + "\n".join("* " + x for x in lig)


def _basse_au_grave(a):
    """Garde-fou de registre : une partie de BASSE écrite trop haut (note médiane au-dessus de C3 + un peu) est descendue d'octaves entières (3 au plus,
    sans passer sous C1) pour qu'elle joue vraiment dans le grave. Retourne (analyse, nombre d'octaves descendues)."""
    h = sorted(e[2] for e in a["events"])
    if not h:
        return a, 0
    med, n = h[len(h) // 2], 0
    while med - 12 * n > 52 and n < 3 and h[0] - 12 * (n + 1) >= 24:
        n += 1
    if not n:
        return a, 0
    return dict(a, events=[(d, du, max(0, hh - 12 * n), v) for (d, du, hh, v) in a["events"]]), n


def mix_dans(texte):
    """{nom d'instrument: {reverb, chorus, brillance, doublure}} d'un bloc ```mix {...}``` ; dictionnaire vide s'il n'y en a pas."""
    for bloc in re.findall(r"```mix\s*\n(.*?)```", texte or "", re.S):
        try:
            d = json.loads(bloc)
        except Exception:
            continue
        if isinstance(d, dict):
            return {str(k): v for k, v in d.items() if isinstance(v, dict)}
    return {}


def appliquer_mix(ch, texte):
    """Applique un bloc ```mix aux instruments de la chanson. Retourne (modifications, échecs)."""
    ok, ko = [], []
    tot_m = mesures_totales(ch["plan"])
    for nom, m in mix_dans(texte).items():
        if nom.strip().lower() in ("chanson", "morceau", "song", "toute la chanson"):
            morc = []
            if "modulation" in m:
                try:
                    n_m = max(0, min(3, int(float(m["modulation"] or 0)))) if MODULATION_ACTIVE else 0
                    if n_m:
                        ch["plan"]["modulation"] = n_m
                    else:
                        ch["plan"].pop("modulation", None)
                    morc.append(f"modulation +{n_m}" if n_m else "modulation retirée")
                except (TypeError, ValueError):
                    ko.append("Chanson : modulation refusée (nombre de 0 à 3 demi-tons attendu).")
            if "dernier_refrain_fort" in m:
                if m["dernier_refrain_fort"]:
                    ch["plan"]["dernier_refrain_fort"] = True
                    morc.append("dernier refrain plus fort")
                else:
                    ch["plan"].pop("dernier_refrain_fort", None)
                    morc.append("dernier refrain à force normale")
            if "montees" in m:
                mo = montees_propres(m["montees"], tot_m)
                if mo:
                    ch["plan"]["montees"] = mo
                    morc.append("montée : " + " ; ".join(f"mesure {e['mesure']} +{e['demi_tons']}" + (" plus fort" if e["plus_fort"] else "") + (f" +{e['tempo_plus']} BPM" if e.get("tempo_plus") else "") for e in mo))
                elif not m["montees"]:
                    ch["plan"].pop("montees", None)
                    morc.append("montée retirée")
                else:
                    ko.append(f"Chanson : montée refusée (mesures de 2 à {tot_m}, relevé de 0 à 3 demi-tons, jamais décroissant).")
            if morc:
                ok.append("Chanson : " + ", ".join(morc))
            continue
        if nom.strip().lower() in ("batterie", "drums", "percussions"):
            morc = []
            for cle_m, cle_p, fn in (("silences", "silences_batterie", silences_propres), ("fondus", "fondus_batterie", fondus_propres)):
                if cle_m in m:
                    val = fn(m[cle_m], tot_m)
                    if val:
                        ch["plan"][cle_p] = val
                        morc.append(f"{cle_m} ({len(val)})")
                    elif not m[cle_m]:
                        ch["plan"].pop(cle_p, None)
                        morc.append(f"{cle_m} supprimés")
                    else:
                        ko.append(f"Batterie : {cle_m} refusés (valeurs invalides ou hors chanson : {tot_m} mesures).")
            if morc:
                ok.append("Batterie : " + ", ".join(morc))
            continue
        v = next((x for x in ch["voix"] if x["instrument"].lower() == nom.lower()), None)
        if v is None:
            ko.append(f"Mixage : instrument « {nom} » introuvable.")
            continue
        morceaux = []
        for cle_m, fn in (("silences", silences_propres), ("fondus", fondus_propres)):
            if cle_m in m:
                val = fn(m[cle_m], tot_m)
                if val:
                    v[cle_m] = val
                    morceaux.append(f"{cle_m} ({len(val)})")
                elif not m[cle_m]:
                    v.pop(cle_m, None)
                    morceaux.append(f"{cle_m} supprimés")
                else:
                    ko.append(f"{v['instrument']} : {cle_m} refusés (valeurs invalides ou hors chanson : {tot_m} mesures).")
        if any(k in m for k in ("reverb", "chorus", "brillance")):
            v["mix"] = mix_propre(dict(mix_propre(v.get("mix"), v["role"], v["instrument"], v.get("timbre")), **{k: m[k] for k in ("reverb", "chorus", "brillance") if k in m}),
                                  v["role"], v["instrument"], v.get("timbre"))
            morceaux.append("mixage")
        if "kit" in m:
            if m["kit"] in (None, "", "aucun", "(aucun)"):
                appliquer_kit(v, None)
                morceaux.append("kit retiré")
            elif appliquer_kit(v, str(m["kit"]).strip()):
                morceaux.append(f"kit « {v['kit']} »")
            else:
                ko.append(f"{v['instrument']} : kit « {m['kit']} » inconnu pour cet instrument.")
        if "respirations" in m:
            v["respirations"] = bool(m["respirations"]) if not isinstance(m["respirations"], str) else m["respirations"].strip().lower() in ("true", "oui", "vrai", "1")
            morceaux.append("respirations " + ("activées" if v["respirations"] else "retirées"))
        if "compression" in m:
            try:
                k_c = max(0, min(100, int(float(m["compression"] or 0))))
            except (TypeError, ValueError):
                k_c = None
            if k_c is None:
                ko.append(f"{v['instrument']} : compression refusée (nombre de 0 à 100 attendu).")
            elif k_c == 0:
                v.pop("compression", None)
                morceaux.append("compression retirée")
            else:
                v["compression"] = k_c
                morceaux.append(f"compression {k_c}")
        if "egaliseur" in m:
            e_ = eq_propre(m["egaliseur"]) if m["egaliseur"] else None
            if e_:
                v["eq"] = e_
                morceaux.append("égaliseur")
            elif m["egaliseur"] is None or m["egaliseur"] == {}:
                v.pop("eq", None)
                morceaux.append("égaliseur remis à neutre")
            else:
                ko.append(f"{v['instrument']} : égaliseur refusé (valeurs invalides).")
        if "doublure" in m:
            if m["doublure"] is None:
                v.pop("doublure", None)
                morceaux.append("doublure supprimée")
            else:
                d = doublure_propre(m["doublure"])
                if d:
                    v["doublure"] = d
                    morceaux.append(f"doublure {d['instrument']}")
                else:
                    ko.append(f"{v['instrument']} : doublure refusée (instrument inconnu).")
        if morceaux:
            ok.append(f"{v['instrument']} : " + ", ".join(morceaux))
    if ok:
        ch["mixv"] = ch.get("mixv", 0) + 1     # fait recharger les curseurs de réglages
    return ok, ko


def appliquer_revisions(ch, texte):
    """Applique les propositions de Miley (voir _appliquer_revisions_brut) et GARDE la version d'avant (une seule : la dernière), pour pouvoir revenir en arrière."""
    import copy
    snap = {"voix": copy.deepcopy(ch["voix"]), "plan": copy.deepcopy(ch["plan"]), "total": ch.get("total")}
    ok, ko = _appliquer_revisions_brut(ch, texte)
    if ok:
        ch["_avant"] = snap
    return ok, ko


def restaurer_avant(ch):
    """Revient à la chanson d'avant la dernière modification appliquée (instruments, durées, mixage). Retourne True si c'était possible."""
    snap = ch.pop("_avant", None)
    if not snap:
        return False
    ch["voix"][:] = snap["voix"]
    ch["plan"].clear()
    ch["plan"].update(snap["plan"])
    if snap.get("total") is not None:
        ch["total"] = snap["total"]
    ch["mixv"] = ch.get("mixv", 0) + 1
    return True


def _appliquer_revisions_brut(ch, texte):
    """Applique les propositions de Miley : changement de durée de sections (bloc ```plan) et/ou nouvelles parties d'instruments (blocs % VOIX).
    Les instruments non réécrits sont adaptés automatiquement à la nouvelle durée. Une proposition invalide est refusée sans abîmer la chanson.
    Retourne (liste des modifications faites, liste des messages d'échec)."""
    import copy
    rev = revisions_dans(texte)
    chg = plan_dans(texte)
    plan = ch["plan"]
    ok, ko = appliquer_mix(ch, texte)
    par = {x["id"]: x for x in plan["sections"]}
    chg = {k: v for k, v in chg.items() if k in par and v != par[k]["mesures"]}
    if any(not 2 <= v <= 16 for v in chg.values()):
        ko.append("Une section doit compter de 2 à 16 mesures : changement de durée refusé.")
        chg = {}
    plan2 = copy.deepcopy(plan)
    for x in plan2["sections"]:
        x["mesures"] = chg.get(x["id"], x["mesures"])
    nb_u2 = sum(x["mesures"] for x in plan2["sections"])
    if chg and (nb_u2 > MAX_UNIQUES or mesures_totales(plan2) > MAX_MESURES):
        ko.append(f"Durée refusée : {nb_u2} mesures de matière distincte (max {MAX_UNIQUES}) et {mesures_totales(plan2)} mesures au total (max {MAX_MESURES}).")
        chg, plan2, nb_u2 = {}, plan, sum(x["mesures"] for x in plan["sections"])
    nouveaux = {}
    for nom, abc in rev.items():
        v = next((x for x in ch["voix"] if x["instrument"].lower() == nom.lower()), None)
        if v is None:
            ko.append(f"Instrument « {nom} » introuvable dans la chanson.")
            continue
        try:
            _, _, problemes = ap._diagnostic_composition(abc, nb_u2)
            if problemes:
                raise ValueError(" ".join(problemes))
            assembler(abc, plan2, plan2["titre"])
            nouveaux[id(v)] = (v, abc)
        except Exception as e:
            ko.append(f"{v['instrument']} : proposition refusée — {e}")
    if not rev and not chg:
        if not ko and not ok:
            ko.append("Aucune proposition (bloc « % VOIX: … » ou ```plan) dans la dernière réponse.")
        return ok, ko
    # voix intactes ou refusées : adaptées à la nouvelle durée
    prepare = []
    for v in ch["voix"]:
        if id(v) in nouveaux:
            prepare.append((v, nouveaux[id(v)][1], True))
        elif chg and v.get("ok") and v.get("abc_unique"):
            try:
                prepare.append((v, _redimensionner(v["abc_unique"], plan, chg), False))
            except Exception as e:
                ko.append(f"{v['instrument']} : adaptation à la nouvelle durée impossible ({e}) ; changement de durée annulé.")
                return [], ko
    try:
        finals = [(v, abc, assembler(abc, plan2, plan2["titre"])[0], neuf) for v, abc, neuf in prepare]
    except Exception as e:
        return [], ko + [f"Assemblage impossible ({e}) ; rien n'a été modifié."]
    if chg:
        for k, n in chg.items():
            ok.append(f"section {par[k]['nom']} : {par[k]['mesures']} → {n} mesures")
        for x in plan["sections"]:
            x["mesures"] = plan2["sections"][[y["id"] for y in plan2["sections"]].index(x["id"])]["mesures"]
        ch["total"] = mesures_totales(plan)
    for v, abc, abc_v, neuf in finals:
        v["abc_unique"], v["abc"], v["ok"], v["probleme"] = abc, abc_v, True, ""
        if neuf:
            ok.append(v["instrument"])
    return ok, ko



def _historique_propre(historique, n=14):
    """Derniers messages non vides, en alternant bien utilisateur / assistant (l'API refuse les messages vides)."""
    out = []
    for m in historique[-n:]:
        txt = str(m.get("content") or "").strip()
        if not txt or m.get("role") not in ("user", "assistant"):
            continue
        if out and out[-1]["role"] == m["role"]:
            out[-1]["content"] += "\n\n" + txt
        else:
            out.append({"role": m["role"], "content": txt})
    while out and out[0]["role"] != "user":
        out.pop(0)
    if out and out[-1]["role"] == "user":
        out.pop()
    return out


def discuter_chanson(client, modele, historique, ch, message, nom="Miley", public=False):
    """Réponse de Miley sur la chanson entière. Si la réponse est vide, un second essai avec un contexte réduit ; sinon une erreur claire (jamais de bulle vide)."""
    suffixe = ("\nTu vois TOUS les instruments de la chanson : parle de leur équilibre, de leurs rôles, de ce qui se superpose ou se marche dessus. "
               "Pour MODIFIER un ou plusieurs instruments, n'utilise QUE les blocs « % VOIX: nom » décrits dans le contexte (jamais une partition ABC complète unique). "
               "Réponds toujours par du texte, même brièvement.")
    if public:
        suffixe += ("\nTu parles à un utilisateur de l'application publique (souvent un jeune artiste ou producteur) : réponds en français simple et court, sans jargon inutile. "
                    "Ne parle jamais de bibliothèque, de fiches, de coûts, de crédits, de modèles d'IA, de versions du code ni de ce que tu ne peux pas voir. "
                    "La musique est générée par IA : ne prétends jamais le contraire. Si tu proposes une modification, explique-la en une phrase puis donne le bloc demandé.")
    base = ap.PROMPT_DIALOGUE.replace("Tu es Mira, compositrice, arrangeuse et professeure de musique", ap.ROLES_AGENTS.get(nom, ap.ROLES_AGENTS["Mira"]))
    dernier = None
    for essai, (n_hist, max_tok, compact) in enumerate([(14, 10000, False), (4, 16000, True)]):
        msgs = _historique_propre(historique, n_hist) + [{"role": "user", "content": message}]
        systeme = base.replace("{contexte}", contexte_chanson(ch, compact)) + suffixe
        syst_c, msgs_c = ap.avec_cache(systeme, msgs)
        rep = ap.creer_message(client, model=modele, max_tokens=max_tok, system=syst_c, messages=msgs_c)
        txt = ap._texte(rep).strip()
        if txt:
            return txt
        dernier = rep
    types = [getattr(b, "type", "?") for b in getattr(dernier, "content", [])]
    raise RuntimeError(f"réponse vide (fin : {getattr(dernier, 'stop_reason', '?')}, blocs : {', '.join(types) or 'aucun'}). Réessayez ou reformulez.")


# ------------------------------------------------------------------ apprentissage

def fiche_composition(ch, note=1, raison=None):
    """Fiche ABSTRAITE de la chanson (structure, rôles, accords, mélodie décrite en mots) pour la bibliothèque : Miley s'en inspirera.
    La mélodie n'est jamais stockée : seule une empreinte non réversible sert à éviter l'auto-copie."""
    plan = ch["plan"]
    ordre_noms = {s["id"]: s["nom"] for s in plan["sections"]}
    lead = ch["voix"][0]
    metr = {}
    try:
        metr = ap.metriques_partition(ap.lire_abc(lead["abc"]))
    except Exception:
        pass
    prog = [f"{s['nom']} : {' '.join(s['accords'])}" for s in plan["sections"] if s["accords"]]
    techniques = [f"{v['instrument']} ({v['role']})" + (f" : {v['description']}" if v.get("description") else "") for v in ch["voix"] if v["ok"]]
    f = {
        "titre": plan["titre"], "resume": plan["explication"], "style_genre": ch["style"],
        "tonalite_mode": ch.get("tonalite", ""), "chiffrage_tempo": f"{ch['mesure']}, tempo {int(ch['tempo'])}",
        "forme": " – ".join(ordre_noms[i] for i in plan["ordre"]) + f" ({ch['total']} mesures)",
        "progression_accords": prog,
        "rythme": f"formes rythmiques de la mélodie : {metr.get('forme_rythmique', '')}" if metr else "",
        "melodie": (f"ambitus {metr['ambitus']} demi-tons, {round(metr['pas_conjoints'] * 100)} % de mouvements conjoints" if metr else ""),
        "techniques": techniques,
        "a_reutiliser": [f"{s['nom']} ({s['energie'] or 'énergie libre'}) : instruments " + (", ".join(s["actives"]) or "tous") for s in plan["sections"]],
        "a_eviter": [raison] if raison and note < 0 else [],
        "abc_transcrit": lead["abc_unique"] or lead["abc"],
        "source_hash": ap.hash_source(lead["abc_unique"] or lead["abc"]), "source_nom": ap.ORIGINE_MILEY, "origine": ap.ORIGINE_MILEY,
        "votes": int(note),
    }
    for a in ch.get("avis_sections") or []:
        if a.get("note") not in POIDS:
            continue
        phrase = f"{a['nom']} : {a['note'].lower()}" + (f" — {a['commentaire']}" if a.get("commentaire") else "")
        (f["a_reutiliser"] if POIDS[a["note"]] >= 2 else f["a_eviter"] if POIDS[a["note"]] <= 0 and a.get("commentaire") else []).append(phrase)
    try:
        f["profil_compo"] = profil_compo(ch, note)
    except Exception:
        pass
    ac = ch.get("accords") or {}
    if ac.get("nb_accords", 0) >= 4:
        f["coherence_accords"] = {"accords": ac["nb_accords"], "corrects": ac.get("corrects", 0)}
    return f


DUREE_MAX_MIN = 4.05       # même plafond que la composition : au-delà, le rendu dépasse la mémoire du serveur
_CHAMPS_VOIX_PAR_MESURE = ("silences", "fondus")
_CHAMPS_PLAN_PAR_MESURE = ("silences_batterie", "fondus_batterie", "montees")


def verifier_forme(ch, ordre):
    """Retourne (ordre propre, message d'erreur ou ''). L'ordre ne contient que des sections existantes, au moins 2 passages, sans dépasser les plafonds de la chanson."""
    ids = {s["id"] for s in ch["plan"]["sections"]}
    ordre = [str(x) for x in (ordre or [])]
    if len(ordre) < 2:
        return ordre, "Il faut au moins 2 passages."
    if any(x not in ids for x in ordre):
        return ordre, "Une section de la liste n'existe pas."
    par = {s["id"]: s["mesures"] for s in ch["plan"]["sections"]}
    tot = sum(par[x] for x in ordre)
    if tot > MAX_MESURES:
        return ordre, f"{tot} mesures : le maximum est {MAX_MESURES}."
    if minutes_de(tot, ch["tempo"], ch["mesure"]) > DUREE_MAX_MIN:
        return ordre, f"{tot} mesures ≈ {minutes_de(tot, ch['tempo'], ch['mesure']):.1f} min : le maximum est 4 minutes (au-delà, le serveur manque de mémoire pour fabriquer le son)."
    return ordre, ""


def reorganiser_forme(ch, ordre):
    """Change l'ordre (et le nombre) des passages d'une chanson DÉJÀ composée : la matière écrite (chaque section) ne change pas, chaque instrument est ré-assemblé dans le
    nouvel ordre. Les silences, fondus et montées numérotés par mesure sont remis à zéro (leurs mesures n'ont plus de sens). Lève ValueError sans rien modifier en cas de problème.
    Retourne la liste des réglages remis à zéro."""
    ordre, err = verifier_forme(ch, ordre)
    if err:
        raise ValueError(err)
    import copy
    plan = copy.deepcopy(ch["plan"])
    plan["ordre"] = ordre
    croches = _mesure_en_croches(ch["mesure"])
    nouvelles = []
    for v in ch["voix"]:
        if not v.get("ok"):
            nouvelles.append(None)
            continue
        if not v.get("abc_unique"):
            raise ValueError(f"{v['instrument']} : cette chanson est trop ancienne pour être réorganisée (recomposez-la).")
        nouvelles.append(assembler(v["abc_unique"], plan, plan.get("titre"), [], croches)[0])
    raz = []
    for c_ in _CHAMPS_PLAN_PAR_MESURE:
        if plan.get(c_):
            raz.append(c_)
        plan.pop(c_, None)
    for v, abc_n in zip(ch["voix"], nouvelles):
        if abc_n is not None:
            v["abc"] = abc_n
        for c_ in _CHAMPS_VOIX_PAR_MESURE:
            if v.get(c_):
                raz.append(f"{c_} ({v['instrument']})")
            v.pop(c_, None)
    sv = ch.get("reglages_sauves")
    if isinstance(sv, dict):
        for c_ in ("silences_batterie", "fondus_batterie", "montees"):
            sv.pop(c_, None)
        for rv in sv.get("voix") or []:
            if isinstance(rv, dict):
                for c_ in _CHAMPS_VOIX_PAR_MESURE + ("joue",):
                    rv.pop(c_, None)
    ini = ch.get("_init_reg")
    if isinstance(ini, dict):                 # la photographie « version initiale » ne doit pas rapporter des réglages par mesure devenus faux
        for c_ in _CHAMPS_PLAN_PAR_MESURE:
            (ini.get("plan") or {}).pop(c_, None)
        for rv in ini.get("voix") or []:
            for c_ in _CHAMPS_VOIX_PAR_MESURE:
                rv.pop(c_, None)
    ch.setdefault("ordre_origine", list(ch["plan"]["ordre"]))
    ch["plan"] = plan
    ch["total"] = mesures_totales(plan)
    ch["rvers"] = int(ch.get("rvers", 0)) + 1
    return raz



def ajouter_voix(client, modele, ch, instrument, role, description=""):
    """Compose une nouvelle voix pour une chanson déjà faite et l'ajoute (lève ValueError en cas d'échec : la chanson n'est alors pas modifiée)."""
    import copy
    global TYPE_VOIX
    TYPE_VOIX = ch.get("type_voix") if ch.get("type_voix") in TYPES_VOIX else TYPE_VOIX
    if len(ch["voix"]) >= MAX_VOIX:
        raise ValueError(f"{MAX_VOIX} instruments au maximum.")
    plan = copy.deepcopy(ch["plan"])
    v = {"instrument": instrument, "timbre": timbre_ok(instrument, None), "role": role, "description": description.strip()[:200], "reduit": []}
    plan["voix"].append(v)
    for sec in plan["sections"]:
        sec["actives"].append(instrument)
    normaliser_presence(plan)
    nb_u = sum(x["mesures"] for x in plan["sections"])
    lead = ch["voix"][0]
    r = composer_voix(client, modele, lead["abc_unique"] or lead["abc"], plan, v, ch["style"], ch["mesure"], ch["tempo"], ch.get("tonalite", "C"),
                      nb_u, inspiration=ch.get("inspi_texte", ""), richesse=ch.get("richesse", "Moyenne"), triolets=bool(ch.get("triolets")))
    if not r["ok"]:
        raise ValueError("la voix n'a pas pu être vérifiée : " + " ".join(r["problemes"]))
    abc_v, _ = assembler(r["abc"], plan, plan["titre"])
    ch["plan"] = plan
    ch["voix"].append(dict(v, abc=abc_v, abc_unique=r["abc"], ok=True, probleme=""))


# ------------------------------------------------------------------ interface

def fiche_description(ch):
    """Petite fiche lisible de la chanson composée : forme, accords, instruments, thème, inspirations. Calculée à partir de la chanson, sans appel à Claude."""
    plan = ch["plan"]
    noms = {s["id"]: s["nom"] for s in plan["sections"]}
    L = ["**🗒️ Fiche de la chanson**", ""]
    L.append(f"- **Style et tonalité :** {ch.get('style', '')} · {ch.get('tonalite') or 'tonalité libre'} · {ch['mesure']} · {int(ch['tempo'])} BPM"
             + f" · {ch['total']} mesures (≈ {minutes_de(ch['total'], ch['tempo'], ch['mesure']):.1f} min)")
    L.append("- **Forme :** " + " → ".join(noms.get(i, str(i)) for i in plan["ordre"]))
    acc = [f"{s['nom']} : {' '.join(s['accords'])}" for s in plan["sections"] if s.get("accords")]
    if acc:
        L.append("- **Accords :** " + " ; ".join(acc))
    if plan.get("progression_tiree"):
        _m_acc = int(plan.get("accords_mode") or 0)
        L.append(f"- **Progression visée pour le refrain (tirée au sort) :** {plan['progression_tiree']}" if not _m_acc else
                 f"- **Accords demandés ({MODES_ACCORDS[_m_acc].split(' (')[0].split(' sur ')[0].lower()}) :** {plan['progression_tiree']}")
    ok_ = [v for v in ch["voix"] if v.get("ok")]
    inst = [f"{v['instrument']} ({v['role']})" + (f" — {v['description']}" if v.get("description") else "") for v in ok_]
    if inst:
        L.append("- **Instruments :** " + " ; ".join(inst))
    bm = plan.get("batterie_motifs") or {}
    if bm:
        noms_s = {s["id"]: s["nom"] for s in plan.get("sections") or []}
        L.append("- **Batterie composée par Miley :** " + " ; ".join(
            f"{noms_s.get(sid, sid)} ({', '.join(m['motif'])}" + (", variante" if m.get("variante") else "") + (", remplissage de fin" if m.get("fin") else "") + ")"
            for sid, m in bm.items()))
    ko = [f"{v['instrument']} ({v['role']})" for v in ch["voix"] if not v.get("ok")]
    if ko:
        L.append("- **Non ajoutés :** " + " ; ".join(ko))
    thm = []
    if ch.get("hook_tire"):
        thm.append("point de départ du hook tiré au sort : " + ch["hook_tire"])
    try:
        m = ap.metriques_partition(ap.lire_abc(ch["voix"][0]["abc"]))
        thm.append(f"mélodie principale : ambitus {m['ambitus']} demi-tons, {round(m['pas_conjoints'] * 100)} % de mouvements conjoints")
    except Exception:
        pass
    ct = ch.get("contraste") or {}
    if ct:
        thm.append(f"le refrain est {ct['ecart_hauteur']:+.1f} demi-tons plus haut que le couplet et {ct['rapport_densite']:.1f}× plus dense")
    if thm:
        L.append("- **Thème et mélodie :** " + " ; ".join(thm))
    ens = [f"{noms.get(s['id'], s['nom'])} ({s.get('energie') or 'énergie libre'}) : " + (", ".join(s["actives"]) or "tous") for s in plan["sections"]]
    if ens:
        L.append("- **Qui joue où :** " + " ; ".join(ens))
    if ch.get("inspi_titres"):
        L.append("- **Inspirée de :** " + " ; ".join(f"« {t} »" for t in ch["inspi_titres"]))
    if plan.get("explication"):
        L.append("")
        L.append("*Résumé de Miley :* " + plan["explication"])
    return "\n".join(L)


# ------------------------------------------------------------------ version publique : solfège, retours, discussion

RETOURS_LOCAL = "retours_public.jsonl"
CHEMIN_RETOURS = "retours/retours.jsonl"
MESSAGES_PAR_CHANSON = 10


def _est_percussion(v):
    nom = str(v.get("instrument", "")).lower()
    return any(m in nom for m in ("batterie", "percussion", "drum", "caisse claire"))


def partitions_solfege(ch):
    """Texte des partitions en solfège, une par instrument mélodique ou harmonique (la batterie n'a pas de notes : voir le MIDI)."""
    plan = ch["plan"]
    L = [f"{plan['titre']} — partitions en solfège", "Musique générée par IA", "",
         f"Mesure {ch.get('mesure', '')} · tempo {int(ch.get('tempo', 100))} · tonalité {ch.get('tonalite', '')} · {ch.get('total', '?')} mesures", "",
         "COMMENT LIRE : do ré mi fa sol la si ; # = dièse ; b = bémol. Sans chiffre, la note est dans l'octave du do central ; "
         "un chiffre indique une autre octave (do3 = une octave plus bas, do5 = une octave plus haut). "
         "« :2 » = la note dure 2 temps (sans « : », elle dure 1 temps ; la noire vaut 1 temps). "
         "[do mi sol] = notes jouées ensemble. Chaque ligne = 4 mesures, séparées par « | ». « r » = silence (« r:2 » = silence de 2 temps).", ""]
    sans_notes = []
    for v in ch["voix"]:
        if not v.get("ok") or not v.get("abc"):
            continue
        if _est_percussion(v):
            sans_notes.append(v["instrument"])
            continue
        try:
            a = ap.lire_abc(v["abc"])
            txt = ap.partition_en_lettres(a, "solfège", accords=True) if a.get("events") else ""
            txt = re.sub(r"\[([^\s\]]+)\]", r"\1", txt)         # une seule note : pas de crochets
        except Exception:
            txt = ""
        L.append("=" * 40)
        L.append(f"{v['instrument']} — {v.get('role', '')}")
        L.append("=" * 40)
        L.append(txt or "(partition non disponible pour cet instrument)")
        L.append("")
    if sans_notes:
        L.append("Percussions (" + ", ".join(sans_notes) + ") : pas de hauteur de note ; leur rythme est dans le fichier MIDI.")
    return "\n".join(L) + "\n"


def _cfg_retours(st):
    """(jeton, dépôt) des Secrets RETOURS_TOKEN / RETOURS_REPO, à défaut CODES_TOKEN / CODES_REPO : dépôt PRIVÉ où les avis sont gardés (jamais celui de la bibliothèque)."""
    for a, b in (("RETOURS_TOKEN", "RETOURS_REPO"), ("CODES_TOKEN", "CODES_REPO")):
        tok, depot = _sec(st, a), _sec(st, b)
        if tok and "/" in depot:
            return (tok, depot)
    return None


def enregistrer_retour(retour, cfg=None):
    """Ajoute une ligne JSON au fichier des retours. Retourne « depot » (gardé dans le dépôt privé), « local » (fichier du serveur, perdu au redémarrage) ou « aucun »."""
    import base64
    ligne = json.dumps(retour, ensure_ascii=False)
    local = False
    try:
        with open(RETOURS_LOCAL, "a", encoding="utf-8") as f:
            f.write(ligne + "\n")
        local = True
    except Exception:
        pass
    if cfg:
        tok, depot = cfg
        for _ in range(3):
            try:
                r = ap._gh(tok, depot, "GET", CHEMIN_RETOURS)
                ancien = base64.b64decode(r["content"]).decode("utf-8") if r and r.get("content") else ""
                corps = {"message": "retour", "content": base64.b64encode((ancien + ligne + "\n").encode("utf-8")).decode("ascii")}
                if r and r.get("sha"):
                    corps["sha"] = r["sha"]
                ap._gh(tok, depot, "PUT", CHEMIN_RETOURS, corps)
                return "depot"
            except Exception:
                time.sleep(1)
    return "local" if local else "aucun"


def _sans_blocs(texte):
    """Texte de Miley sans les blocs techniques (```abc, ```mix, ```plan) que l'application applique elle-même."""
    return re.sub(r"```.*?```", "", texte or "", flags=re.S).strip()


def _interface_retour_pub(st, ch, uid):
    st.markdown("**⭐ Votre avis sur cette musique**")
    if ch.get("avis_pub"):
        st.caption(f"Merci ! Votre note : {ch['avis_pub']['note']}/5.")
        return
    note = st.radio("Note", [1, 2, 3, 4, 5], index=None, horizontal=True, key=f"pub_note_{uid}", format_func=lambda n: "⭐" * n)
    com = st.text_area("Commentaire (facultatif)", key=f"pub_com_{uid}", max_chars=400, height=80,
                       placeholder="ex : j'aime le rythme, la fin est trop longue, je voudrais plus de guitare…")
    st.caption("Votre avis est gardé sans votre nom, pour améliorer le service.")
    if st.button("Envoyer mon avis", key=f"pub_avis_ok_{uid}", disabled=note is None):
        plan = ch["plan"]
        retour = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "titre": plan["titre"], "style": ch.get("style", ""), "tempo": int(ch.get("tempo", 0)),
                  "mesure": ch.get("mesure", ""), "instruments": [v["instrument"] for v in ch["voix"] if v.get("ok")],
                  "note": int(note), "commentaire": (com or "").strip()[:400], "messages": len(st.session_state.get(f"pub_dial_{uid}", [])) // 2}
        lieu = enregistrer_retour(retour, _cfg_retours(st))
        ch["avis_pub"] = {"note": int(note), "commentaire": retour["commentaire"]}
        ch["avis"] = {"note": f"{int(note)}/5", "commentaire": retour["commentaire"]}       # Miley le voit dans la discussion
        st.session_state["pub_retour_lieu"] = lieu
        st.rerun()


def _reglages_pub(st, ch, uid):
    """Petits réglages d'écoute après la composition : volume et sourdine par instrument, batterie, swing. Retourne les réglages pour le rendu."""
    base = reglages_defaut(ch)
    with st.expander("🎚️ Réglages de l'écoute (volume, instruments, batterie)"):
        st.caption("Changez ce que vous voulez, puis cliquez sur « Écouter » pour entendre le résultat. Ces réglages valent aussi pour les fichiers téléchargés.")
        for i, r in enumerate(base["voix"]):
            c1, c2 = st.columns([3, 1])
            with c1:
                vol = int(ap._nb(st, f"{r['instrument']} : volume (%)", 0, 150, max(0, min(150, int(r["volume"]))), 5, key=f"pub_vol_{uid}_{i}"))
            with c2:
                muet = st.checkbox("Muet", False, key=f"pub_muet_{uid}_{i}")
            r["volume"] = 0 if muet else vol
        base["batterie"] = st.checkbox("Batterie", True, key=f"pub_bat_{uid}")
        if base["batterie"]:
            base["vol_batterie"] = int(ap._nb(st, "Batterie : volume (%)", 0, 150, 100, 5, key=f"pub_vbat_{uid}"))
        base["swing"] = ap._nb(st, "Swing (0 = droit, 100 = ternaire)", 0, 100, 0, 5, key=f"pub_swing_{uid}") / 100.0
    return base


def _interface_discussion_pub(st, client, modele, ch, uid, nom, quota_messages):
    st.markdown(f"**💬 Discuter de cette musique avec {nom}**")
    st.caption(f"Posez vos questions ou demandez un changement (« plus de rythme au refrain », « la basse est trop forte »…). "
               f"{nom} voit tous les instruments. Si elle propose une modification, vous pourrez l'appliquer d'un clic.")
    cle = f"pub_dial_{uid}"
    dial = st.session_state.setdefault(cle, [])
    dial[:] = [m for m in dial if str(m.get("content") or "").strip()]
    for m in dial:
        with st.chat_message("user" if m["role"] == "user" else "assistant"):
            st.markdown(m["content"] if m["role"] == "user" else (_sans_blocs(m["content"]) or "(modification proposée ci-dessous)"))
    envoyes = len(dial) // 2
    reste = max(0, int(quota_messages) - envoyes)
    with st.form(f"pub_dial_form_{uid}", clear_on_submit=True):
        msg = st.text_area("Votre message", key=f"pub_dial_in_{uid}", height=80, disabled=reste <= 0,
                           placeholder="ex : que joue la guitare au pont ? rends la basse plus discrète au couplet")
        envoyer = st.form_submit_button("Envoyer", disabled=reste <= 0)
    st.caption(f"Messages restants pour cette musique : {reste}" if reste > 0 else "Vous avez utilisé tous les messages de cette musique.")
    if envoyer and msg.strip() and reste > 0:
        try:
            with st.spinner(f"{nom} réfléchit…"):
                rep = discuter_chanson(client, modele, dial, ch, msg.strip()[:800], nom=nom, public=True)
            dial += [{"role": "user", "content": msg.strip()[:800]}, {"role": "assistant", "content": rep}]
            st.rerun()
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"{nom} n'a pas pu répondre. Réessayez dans un instant.")
    if dial and dial[-1]["role"] == "assistant" and (revisions_dans(dial[-1]["content"]) or plan_dans(dial[-1]["content"]) or mix_dans(dial[-1]["content"])):
        if st.button("✅ Appliquer les changements proposés", key=f"pub_appl_{uid}", help="Modifie la musique ; ensuite, relancez l'écoute."):
            ok_r, ko_r = appliquer_revisions(ch, dial[-1]["content"])
            if ok_r:
                st.session_state.pop("chanson_pub_audio", None)
                st.session_state["pub_modif_msg"] = "Changements appliqués à : " + ", ".join(ok_r) + ". Cliquez sur « Écouter » pour entendre la nouvelle version."
            for e_r in ko_r:
                st.warning(e_r)
            if ok_r:
                st.rerun()
    if ch.get("_avant"):
        if st.button("↩️ Revenir à la version d'avant", key=f"pub_annuler_{uid}"):
            if restaurer_avant(ch):
                st.session_state.pop("chanson_pub_audio", None)
                st.session_state["pub_modif_msg"] = "Version d'avant restaurée. Cliquez sur « Écouter »."
                st.rerun()


def _nom_fichier_pub(ch):
    return (re.sub(r"[^\w\- ]", "", ch["plan"]["titre"]).strip() or "chanson") + "-IA"


def dossier_zip(liste):
    """ZIP du dossier de l'utilisateur : par composition, partition ABC, solfège et (si la musique a été écoutée) MP3/WAV et MIDI."""
    import io
    import zipfile
    buf = io.BytesIO()
    vus = set()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for ch in liste:
            base = _nom_fichier_pub(ch)
            k = 2
            while base in vus:
                base = f"{_nom_fichier_pub(ch)}-{k}"
                k += 1
            vus.add(base)
            if not ch.get("echantillon"):
                z.writestr(f"{base}/{base}.abc", partition_complete_abc(ch).replace("\nK:", "\nN:Musique générée par IA\nK:", 1))
                z.writestr(f"{base}/{base}-solfege.txt", partitions_solfege(ch))
            aud = ch.get("_aud")
            if aud and aud.get("sig") == signature(ch):
                if aud.get("mp3"):
                    z.writestr(f"{base}/{base}.mp3", aud["mp3"])
                elif aud.get("wav"):
                    z.writestr(f"{base}/{base}.wav", aud["wav"])
                if aud.get("midi") and not ch.get("echantillon"):
                    z.writestr(f"{base}/{base}.mid", aud["midi"])
    return buf.getvalue()


def dossier_json(liste):
    """Sauvegarde du dossier (texte JSON) : permet de retrouver ses compositions plus tard en les rechargeant."""
    out = [{k: v for k, v in ch.items() if not str(k).startswith("_")} for ch in liste]
    return json.dumps({"format": "dossier-ia", "version": 1, "compositions": out}, ensure_ascii=False)


def dossier_depuis_json(octets):
    """Compositions valides lues dans une sauvegarde ; lève ValueError si le fichier n'est pas une sauvegarde de dossier."""
    if len(octets) > 8_000_000:
        raise ValueError("fichier trop gros")
    d = json.loads(octets.decode("utf-8"))
    if not isinstance(d, dict) or d.get("format") != "dossier-ia" or not isinstance(d.get("compositions"), list):
        raise ValueError("ce n'est pas une sauvegarde de dossier")
    res = []
    for c in d["compositions"][:20]:
        try:
            ok = (isinstance(c, dict) and isinstance(c.get("plan"), dict) and isinstance(c["plan"].get("sections"), list) and isinstance(c["plan"].get("ordre"), list)
                  and isinstance(c.get("voix"), list) and c["voix"] and all(isinstance(v, dict) and "instrument" in v for v in c["voix"])
                  and c.get("total") and c.get("mesure") in ap.METRES and float(c.get("tempo", 0)) > 0)
            if ok:
                c = {k: v for k, v in c.items() if not str(k).startswith("_")}
                c["uid_pub"] = str(int(time.time() * 1000)) + str(len(res))
                for v in c["voix"]:
                    v.setdefault("ok", False)
                    v.setdefault("abc", "")
                signature(c)
                partitions_solfege(c)
                res.append(c)
        except Exception:
            continue
    if not res:
        raise ValueError("aucune composition lisible dans ce fichier")
    return res


def _interface_dossier_pub(st, nom):
    """📁 Mes compositions : toutes les musiques de la session, à rouvrir, à télécharger d'un coup, à sauvegarder pour plus tard."""
    liste = st.session_state.setdefault("pub_dossier", [])
    with st.expander(f"📁 Mes compositions ({len(liste)})", expanded=False):
        if not liste:
            st.caption("Vos musiques apparaîtront ici. Vous pourrez les rouvrir, les télécharger toutes d'un coup, ou les sauvegarder pour les retrouver plus tard.")
        actuelle = st.session_state.get("chanson_pub")
        for i, c_ in enumerate(liste):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**{i + 1}. {c_['plan']['titre']}** · {c_.get('style', '')} · {int(c_.get('tempo', 0))} BPM" + (" · *ouverte*" if c_ is actuelle else ""))
            with col2:
                if c_ is not actuelle and st.button("Ouvrir", key=f"pub_ouvrir_{i}"):
                    st.session_state["chanson_pub"] = c_
                    st.session_state.pop("chanson_pub_audio", None)
                    aud = c_.get("_aud")
                    if aud and aud.get("sig") == signature(c_):
                        st.session_state["chanson_pub_audio"] = {"wav": aud.get("wav"), "mp3": aud.get("mp3"), "midi": aud.get("midi"), "sig": aud["sig"], "nom": _nom_fichier_pub(c_)}
                    st.session_state.pop("pub_modif_msg", None)
                    st.rerun()
        if liste:
            z1, z2 = st.columns(2)
            with z1:
                st.download_button("Tout télécharger (ZIP)", dossier_zip(liste), file_name="mes-compositions-IA.zip", mime="application/zip", key="pub_dl_zip",
                                   help="Partitions (ABC et solfège) de toutes vos musiques ; le son et le MIDI y sont pour celles que vous avez écoutées.")
            with z2:
                st.download_button("Sauvegarder mon dossier", dossier_json(liste), file_name="mon-dossier-IA.json", mime="application/json", key="pub_dl_dossier",
                                   help="À garder sur votre téléphone : vous pourrez le recharger plus tard ici pour retrouver vos musiques.")
        st.caption("⚠️ Sans compte, le dossier est gardé tant que cette page reste ouverte. Pour le retrouver plus tard, utilisez « Sauvegarder mon dossier », puis rechargez le fichier ci-dessous.")
        fichier = st.file_uploader("Recharger un dossier sauvegardé", type=["json"], key="pub_up_dossier")
        cle_f = (getattr(fichier, "file_id", None) or getattr(fichier, "name", ""), getattr(fichier, "size", 0)) if fichier is not None else None
        if fichier is not None and st.session_state.get("pub_up_fait") != cle_f:
            try:
                nouvelles = dossier_depuis_json(fichier.getvalue())
                connues = {signature(c_) for c_ in liste}
                ajout = [c_ for c_ in nouvelles if signature(c_) not in connues]
                liste.extend(ajout)
                st.session_state["pub_up_fait"] = cle_f
                if ajout:
                    st.success(f"{len(ajout)} composition(s) retrouvée(s).")
                    st.rerun()
                else:
                    st.info("Ces compositions sont déjà dans votre dossier.")
            except ValueError as e:
                st.error(f"Fichier non reconnu : {e}.")
            except Exception as e:
                if type(e).__name__ in ("RerunException", "StopException"):
                    raise
                st.error("Ce fichier n'a pas pu être lu.")


# ------------------------------------------------------------------ accès par codes (vente manuelle par Wave / Orange Money)

OFFRES = {
    "PREM": {"nom": "Première musique 🎤", "credits": 1, "jours": 90, "prix": 900, "une_fois": True},
    "UNI": {"nom": "Instrumental à l'unité", "credits": 1, "jours": 90, "prix": 1200},
    "JOUR": {"nom": "Pass jour", "credits": 3, "jours": 1, "prix": 2800},
    "P10": {"nom": "Pack 10", "credits": 10, "jours": 10, "prix": 9000},
    "MENS": {"nom": "Abonnement mensuel", "credits": 9, "jours": 30, "prix": 8000},
    "PRO": {"nom": "Abonnement mensuel Pro", "credits": 20, "jours": 30, "prix": 17000},
}
PREFIXE_CODE = "STU"
_ALPHA_CODE = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
REGISTRE_LOCAL = "registre_codes.json"
CHEMIN_REGISTRE = "codes/registre.json"


def _sec(st, cle, defaut=""):
    """Valeur d'un Secret Streamlit (texte), ou défaut s'il n'existe pas."""
    try:
        v = str(st.secrets[cle]).strip()
    except Exception:
        return defaut
    return v or defaut


def _signature_code(secret, type_, ident):
    import hashlib
    import hmac
    h = hmac.new(secret.encode("utf-8"), f"{type_}{ident}".encode("utf-8"), hashlib.sha256).digest()
    return "".join(_ALPHA_CODE[b % 32] for b in h[:6])


def generer_codes(type_, n, secret):
    """n codes signés du type donné (ex. STU-P10-K7M2QX-4HNR2T). Sans le secret, personne ne peut en fabriquer un valide."""
    import random
    if type_ not in OFFRES or not secret:
        raise ValueError("type de code ou secret manquant")
    rnd = random.SystemRandom()
    out = []
    for _ in range(max(1, min(50, int(n)))):
        ident = "".join(rnd.choice(_ALPHA_CODE) for _ in range(6))
        out.append(f"{PREFIXE_CODE}-{type_}-{ident}-{_signature_code(secret, type_, ident)}")
    return out


def lire_code(texte, secret):
    """(type, identifiant) si le code est valide (forme et signature), sinon None. Tolère les minuscules, espaces et tirets."""
    import hmac
    brut = re.sub(r"[^A-Za-z0-9]", "", str(texte or "")).upper()
    m = re.fullmatch(PREFIXE_CODE + r"(PREM|UNI|JOUR|P10|MENS|PRO)([A-Z2-9]{6})([A-Z2-9]{6})", brut)
    if not m or not secret:
        return None
    type_, ident, sig = m.groups()
    return (type_, ident) if hmac.compare_digest(sig, _signature_code(secret, type_, ident)) else None


def normaliser_tel(tel):
    """Chiffres seulement ; sans « 00 » ni indicatif 221 du Sénégal. Retourne '' si le numéro est trop court ou trop long."""
    t = re.sub(r"\D", "", str(tel or ""))
    if t.startswith("00"):
        t = t[2:]
    if t.startswith("221") and len(t) > 9:
        t = t[3:]
    return t if 8 <= len(t) <= 14 else ""


def _hash_tel(secret, tel):
    import hashlib
    return hashlib.sha256(f"{secret}|{tel}".encode("utf-8")).hexdigest()[:16]


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _depuis_iso(s):
    import datetime
    return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")


def _maintenant():
    import datetime
    return datetime.datetime.utcnow().replace(microsecond=0)


def _registre_vide():
    return {"codes": {}, "revoques": [], "ech_tels": []}


def registre_modifier(fn, cfg=None):
    """Lit le registre des codes, applique fn(registre) (qui le modifie sur place et retourne un résultat), puis l'écrit si quelque chose a changé.
    cfg = (jeton, dépôt) : registre gardé dans un dépôt GitHub privé (durable). Sans cfg : fichier local (perdu au redémarrage du serveur)."""
    import base64
    if cfg:
        tok, depot = cfg
        derniere = None
        for _ in range(4):
            try:
                r = ap._gh(tok, depot, "GET", CHEMIN_REGISTRE)
                reg = json.loads(base64.b64decode(r["content"]).decode("utf-8")) if r and r.get("content") else _registre_vide()
                for k, v in _registre_vide().items():
                    reg.setdefault(k, v)
                avant = json.dumps(reg, sort_keys=True)
                res = fn(reg)
                if json.dumps(reg, sort_keys=True) != avant:
                    corps = {"message": "registre", "content": base64.b64encode(json.dumps(reg, ensure_ascii=False, indent=1).encode("utf-8")).decode("ascii")}
                    if r and r.get("sha"):
                        corps["sha"] = r["sha"]
                    ap._gh(tok, depot, "PUT", CHEMIN_REGISTRE, corps)
                return res
            except ap.BibliothequeErreur as e:
                derniere = e
                time.sleep(0.7)
        raise derniere or ap.BibliothequeErreur("registre inaccessible")
    reg = _registre_vide()
    if os.path.exists(REGISTRE_LOCAL):
        try:
            reg.update(json.load(open(REGISTRE_LOCAL, encoding="utf-8")))
        except Exception:
            pass
    avant = json.dumps(reg, sort_keys=True)
    res = fn(reg)
    if json.dumps(reg, sort_keys=True) != avant:
        with open(REGISTRE_LOCAL, "w", encoding="utf-8") as f:
            json.dump(reg, f, ensure_ascii=False)
    return res


CHEMIN_COMPOS = "compos"            # dans le dépôt privé des codes : compos/<empreinte du numéro>/<code>-<n>.json.gz
COMPOS_LOCAL = "compos_clients"     # sans dépôt : dossier local (perdu au redémarrage du serveur)


def enregistrer_composition(cle, ch, cfg=None):
    """Garde la composition d'un client (fichier compressé, sans numéro de téléphone : seulement son empreinte) et l'inscrit dans le registre.
    Retourne le nom du fichier."""
    import base64
    import gzip
    info = registre_modifier(lambda r: ((r["codes"].get(cle) or {}).get("tel"), len((r["codes"].get(cle) or {}).get("compos", [])) + 1), cfg)
    tel_h, n = info
    if not tel_h:
        raise ValueError("code inconnu")
    nom = f"{cle}-{n:03d}.json.gz"
    chemin = f"{CHEMIN_COMPOS}/{tel_h}/{nom}"
    brut = gzip.compress(dossier_json([ch]).encode("utf-8"))
    if cfg:
        ap._gh(cfg[0], cfg[1], "PUT", chemin, {"message": "composition", "content": base64.b64encode(brut).decode("ascii")})
    else:
        os.makedirs(os.path.join(COMPOS_LOCAL, tel_h), exist_ok=True)
        with open(os.path.join(COMPOS_LOCAL, tel_h, nom), "wb") as f:
            f.write(brut)
    meta = {"f": nom, "d": _iso(_maintenant()), "s": str(ch.get("style", ""))[:30], "t": str((ch.get("plan") or {}).get("titre", ""))[:40]}

    def op(r):
        e = r["codes"].get(cle)
        if e is not None:
            e.setdefault("compos", []).append(meta)
            e["compos"] = e["compos"][-60:]
        return True
    registre_modifier(op, cfg)
    return nom


def lire_composition(tel_h, nom, cfg=None):
    """Relit une composition gardée ; retourne la composition (dict) ou lève une erreur."""
    import base64
    import gzip
    if not re.fullmatch(r"[0-9a-f]{16}", tel_h or "") or not re.fullmatch(r"[A-Z]+-[A-Z0-9]+-\d{3}\.json\.gz", nom or ""):
        raise ValueError("référence invalide")
    if cfg:
        r = ap._gh(cfg[0], cfg[1], "GET", f"{CHEMIN_COMPOS}/{tel_h}/{nom}")
        if not r or not r.get("content"):
            raise ValueError("composition introuvable")
        brut = base64.b64decode(r["content"])
    else:
        with open(os.path.join(COMPOS_LOCAL, tel_h, nom), "rb") as f:
            brut = f.read()
    liste = dossier_depuis_json(gzip.decompress(brut))
    if not liste:
        raise ValueError("composition illisible")
    return liste[0]


def _op_activer(reg, type_, ident, tel_h, maintenant, job_actif=False):
    cle = f"{type_}-{ident}"
    if cle in reg["revoques"]:
        return ("revoque", None)
    e = reg["codes"].get(cle)
    if e is None:
        if OFFRES[type_].get("une_fois") and tel_h in reg["ech_tels"]:
            return ("ech_deja", None)
        off = OFFRES[type_]
        e = {"type": type_, "tel": tel_h, "restant": off["credits"], "active": _iso(maintenant),
             "expire": _iso(maintenant + __import__("datetime").timedelta(days=off["jours"]))}
        reg["codes"][cle] = e
        if OFFRES[type_].get("une_fois"):
            reg["ech_tels"].append(tel_h)
        return ("ok", dict(e, cle=cle))
    if e["tel"] != tel_h:
        return ("autre_tel", None)
    rembourse = False
    if e.get("en_cours") and job_actif:
        pass                                    # la composition tourne vraiment en arrière-plan : rien à rendre
    elif e.get("en_cours"):
        # une composition avait commencé et n'a jamais été terminée (page rafraîchie ou fermée) : la musique est rendue, 3 fois au plus par code
        e.pop("en_cours", None)
        if e.get("rembourses", 0) < 3:
            e["restant"] = min(OFFRES[type_]["credits"], e["restant"] + 1)
            e["rembourses"] = e.get("rembourses", 0) + 1
            rembourse = True
    if _depuis_iso(e["expire"]) <= maintenant:
        return ("expire", dict(e, cle=cle))
    if e["restant"] <= 0 and not job_actif:       # (une musique en cours ou prête à retirer garde l'accès ouvert)
        return ("epuise", dict(e, cle=cle))
    return ("ok", dict(e, cle=cle, rembourse=rembourse))


MESSAGES_CODE = {
    "invalide": "Ce code n'est pas valide. Vérifiez-le (lettres et chiffres, avec ou sans tirets).",
    "tel": "Entrez le numéro de téléphone avec lequel vous avez payé (au moins 8 chiffres).",
    "revoque": "Ce code n'est plus valable. Contactez le vendeur.",
    "ech_deja": "L'offre « Première musique » a déjà été utilisée avec ce numéro : elle n'est disponible qu'une seule fois par numéro. Contactez le vendeur pour une autre musique.",
    "autre_tel": "Ce code est lié à un autre numéro de téléphone. Entrez le numéro utilisé à la première activation.",
    "expire": "Ce code a expiré.",
    "epuise": "Toutes les musiques de ce code ont été utilisées.",
}


def activer_code(texte_code, tel, secret, cfg=None, job_actif=False):
    """Vérifie et active un code. Retourne (statut, entrée) ; statut « ok » ou une clé de MESSAGES_CODE."""
    lu = lire_code(texte_code, secret)
    if not lu:
        return ("invalide", None)
    t = normaliser_tel(tel)
    if not t:
        return ("tel", None)
    th, maintenant = _hash_tel(secret, t), _maintenant()
    return registre_modifier(lambda reg: _op_activer(reg, lu[0], lu[1], th, maintenant, job_actif), cfg)


def consommer_credit(cle, tel_h, cfg=None):
    """Retire une musique du code. Retourne (True, restant) ou (False, message)."""
    maintenant = _maintenant()

    def op(reg):
        e = reg["codes"].get(cle)
        if cle in reg["revoques"] or not e or e["tel"] != tel_h:
            return (False, MESSAGES_CODE["revoque"])
        if _depuis_iso(e["expire"]) <= maintenant:
            return (False, MESSAGES_CODE["expire"])
        if e["restant"] <= 0:
            return (False, MESSAGES_CODE["epuise"])
        e["restant"] -= 1
        e["en_cours"] = _iso(maintenant)       # composition commencée : si la page est rafraîchie avant la fin, la musique sera rendue
        return (True, e["restant"])
    return registre_modifier(op, cfg)


def valider_credit(cle, cfg=None):
    """La composition a abouti : la musique est bien consommée (plus rien à rendre)."""
    def op(reg):
        e = reg["codes"].get(cle)
        if e:
            e.pop("en_cours", None)
        return True
    return registre_modifier(op, cfg)


def rendre_credit(cle, cfg=None):
    """Rend la musique si la composition a échoué (jamais au-delà du nombre acheté)."""
    def op(reg):
        e = reg["codes"].get(cle)
        if e:
            e["restant"] = min(OFFRES[e["type"]]["credits"], e["restant"] + 1)
            e.pop("en_cours", None)
        return True
    return registre_modifier(op, cfg)


def revoquer_code(texte_code, secret, cfg=None):
    lu = lire_code(texte_code, secret)
    if not lu:
        return False

    def op(reg):
        cle = f"{lu[0]}-{lu[1]}"
        if cle not in reg["revoques"]:
            reg["revoques"].append(cle)
        return True
    return registre_modifier(op, cfg)


def _date_fr(iso):
    try:
        d = _depuis_iso(iso)
        return d.strftime("%d/%m/%Y à %H h %M") + " (heure UTC)"
    except Exception:
        return iso


def _cfg_registre(st):
    """(jeton, dépôt) du registre des codes : Secrets CODES_TOKEN / CODES_REPO, à défaut RETOURS_TOKEN / RETOURS_REPO (dépôt PRIVÉ, différent de la bibliothèque)."""
    for a, b in (("CODES_TOKEN", "CODES_REPO"), ("RETOURS_TOKEN", "RETOURS_REPO")):
        tok, depot = _sec(st, a), _sec(st, b)
        if tok and "/" in depot:
            return (tok, depot)
    return None


_CSS_PUB = """<style>
.pb-hero{background:linear-gradient(135deg,#5b21b6 0%,#7c3aed 50%,#a855f7 100%);border-radius:18px;padding:22px 16px 18px;text-align:center;color:#fff;margin:4px 0 12px;box-shadow:0 6px 24px rgba(124,58,237,.45)}
.pb-hero h1{font-size:1.7rem;line-height:1.2;margin:0 0 6px;color:#fff;padding:0}
.pb-hero .pb-sous{font-size:1rem;opacity:.95;margin:0 0 10px}
.pb-rot{position:relative;height:3.1rem;margin:6px 0 8px}
.pb-rot span{position:absolute;left:0;right:0;top:0;opacity:0;font-size:1.15rem;font-weight:700;animation:pbfade 12s infinite}
.pb-rot span:nth-child(2){animation-delay:3s}.pb-rot span:nth-child(3){animation-delay:6s}.pb-rot span:nth-child(4){animation-delay:9s}
@keyframes pbfade{0%{opacity:0;transform:translateY(10px)}5%{opacity:1;transform:none}22%{opacity:1;transform:none}27%{opacity:0;transform:translateY(-8px)}100%{opacity:0}}
.pb-prix{display:inline-block;background:#fff;color:#5b21b6;font-weight:800;border-radius:999px;padding:7px 16px;font-size:1rem;animation:pbpulse 1.6s ease-in-out infinite}
@keyframes pbpulse{0%,100%{transform:scale(1)}50%{transform:scale(1.06)}}
.pb-marq{overflow:hidden;white-space:nowrap;border-radius:12px;background:#17121f;border:1px solid #4c2f7a;margin:0 0 14px;padding:9px 0}
.pb-marq .pb-piste{display:inline-block;padding-left:100%;animation:pbdefile 28s linear infinite}
.pb-marq:hover .pb-piste{animation-play-state:paused}
.pb-marq .pb-piste span{display:inline-block;margin:0 22px;color:#d8b4fe;font-weight:700}
@keyframes pbdefile{0%{transform:translateX(0)}100%{transform:translateX(-100%)}}
.pb-cartes{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:6px 0 12px}
.pb-carte{border-radius:14px;padding:12px 10px;text-align:center;color:#fff;background:linear-gradient(160deg,#211a30,#2e2145);border:1px solid #5b3d94;text-decoration:none}
.pb-carte b{display:block;font-size:.95rem}
.pb-carte .pb-p{font-size:1.35rem;font-weight:800;color:#d8b4fe;margin:4px 0}
a.pb-carte{display:block;color:#fff !important;text-decoration:none !important}
.pb-carte .pb-cmd{display:block;margin-top:8px;background:#25d366;color:#073b1c;font-weight:800;border-radius:999px;padding:5px 8px;font-size:.85rem}
.pb-carte small{opacity:.85}
.pb-carte.pb-vedette{background:linear-gradient(160deg,#6d28d9,#a855f7);border:2px solid #fff;transform:scale(1.03)}
.pb-carte.pb-vedette .pb-p{color:#fff}
.pb-pas{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin:8px 0 4px}
.pb-pas div{background:#211a30;border-radius:999px;padding:6px 12px;font-size:.9rem;color:#fff}
@media (prefers-reduced-motion:reduce){.pb-rot span,.pb-prix,.pb-marq .pb-piste{animation:none}.pb-rot span:first-child{opacity:1}.pb-marq .pb-piste{padding-left:0}}
</style>"""


def _accueil_anime(st, nom):
    """Bandeau d'accueil animé (messages qui alternent, offres qui défilent) : pur HTML/CSS, sans script."""
    p1 = OFFRES["PREM"]["prix"]
    def _fmt(x):
        return f"{x:,}".replace(",", " ")
    defile = [f"🔥 {_fmt(p1)} FCFA seulement : ta 1ère musique complète !"]
    for t_, o_ in OFFRES.items():
        if t_ == "PREM":
            continue
        n_ = o_["credits"]
        defile.append(f"🎶 {o_['nom']} : {n_} musique{'s' if n_ > 1 else ''} pour {_fmt(o_['prix'])} FCFA")
    defile.append("🎤 À toi le micro !")
    defile.append("⭐ Deviens la Future Star")
    piste = "".join(f"<span>{d}</span>" for d in defile)
    html = (_CSS_PUB
            + '<div class="pb-hero"><h1>🎤 Bienvenue chers artistes !</h1>'
            + '<div class="pb-sous">Vous avez du talent 🤔 Vous savez chanter 🎶</div>'
            + '<div class="pb-rot"><span>À toi le micro 🎤</span>'
            + f'<span>Avec {nom}, développez votre plein potentiel</span>'
            + '<span>Devenez la Future Star ⭐</span>'
            + '<span>Choisissez une offre et commencez votre aventure 🚀</span></div>'
            + f'<div class="pb-prix">Avec seulement {_fmt(p1)} FCFA, télécharge ton premier instrument et amuse-toi dessus 😉</div></div>'
            + f'<div class="pb-marq"><div class="pb-piste">{piste}</div></div>')
    st.markdown(html, unsafe_allow_html=True)


def _numero_whatsapp(st):
    """Numéro WhatsApp de vente (Secret WHATSAPP_VENTE, chiffres seulement, indicatif compris) ; vide si non configuré."""
    n = "".join(c for c in _sec(st, "WHATSAPP_VENTE") if c.isdigit())
    return n if len(n) >= 9 else ""


def lien_commande(numero, nom_app, offre):
    """Lien wa.me avec le message de commande déjà écrit."""
    from urllib.parse import quote
    msg = (f"Bonjour, je veux l'offre « {offre['nom']} » ({offre['prix']:,} FCFA) sur {nom_app}. ".replace(",", " ")
           + "Le numéro de téléphone avec lequel j'activerai mon code : ")
    return f"https://wa.me/{numero}?text={quote(msg)}"


def _offres_cartes(st, nom="Studio IA"):
    """Les offres sous forme de cartes colorées ; la première musique est mise en avant."""
    def _fmt(x):
        return f"{x:,}".replace(",", " ")
    cartes = []
    wa = _numero_whatsapp(st)
    for t_, o_ in OFFRES.items():
        n_ = o_["credits"]
        if t_ == "PREM":
            sous = "1 musique complète · offre de lancement, une fois par numéro"
        else:
            sous = f"{n_} musique{'s' if n_ > 1 else ''}" + (f" · soit {_fmt(round(o_['prix'] / n_, -1))} FCFA la musique" if n_ > 1 else "")
        vedette = " pb-vedette" if t_ == "PREM" else ""
        if wa:
            cartes.append(f'<a class="pb-carte{vedette}" href="{lien_commande(wa, nom, o_)}" target="_blank" rel="noopener"><b>{o_["nom"]}</b><div class="pb-p">{_fmt(o_["prix"])} FCFA</div><small>{sous}</small><span class="pb-cmd">💬 Commander sur WhatsApp</span></a>')
        else:
            cartes.append(f'<div class="pb-carte{vedette}"><b>{o_["nom"]}</b><div class="pb-p">{_fmt(o_["prix"])} FCFA</div><small>{sous}</small></div>')
    st.markdown("**Choisissez votre offre** 👇", unsafe_allow_html=False)
    st.markdown('<div class="pb-cartes">' + "".join(cartes) + "</div>"
                + '<div class="pb-pas"><div>1️⃣ Choisis ton offre</div><div>2️⃣ Paie par Wave / Orange Money</div><div>3️⃣ Reçois ton code</div><div>4️⃣ Compose !</div></div>',
                unsafe_allow_html=True)


def _interface_acces_pub(st, nom):
    """Écran d'accès par code. Retourne l'accès actif {cle, tel, type, restant, expire} ou None (rien d'autre n'est alors affiché)."""
    secret = _sec(st, "CODES_SECRET")
    cfg = _cfg_registre(st)
    acces = st.session_state.get("pub_acces")
    if acces:
        off = OFFRES[acces["type"]]
        c1, c2 = st.columns([3, 1])
        with c1:
            st.markdown(f"**Accès : {off['nom']}** · {acces['restant']} musique(s) restante(s) · valable jusqu'au {_date_fr(acces['expire'])}")
        with c2:
            if st.button("Changer de code", key="pub_acces_off"):
                st.session_state.pop("pub_acces", None)
                st.rerun()
        return acces
    _accueil_anime(st, nom)
    st.markdown("**🔑 J'ai déjà mon code**")
    with st.form("pub_form_code"):
        code = st.text_input("Votre code d'accès", key="pub_code_in", placeholder="STU-XXXX-XXXXXX-XXXXXX")
        tel = st.text_input("Votre numéro de téléphone (celui du paiement)", key="pub_tel_in", placeholder="ex : 77 123 45 67")
        ok = st.form_submit_button("Activer")
    if ok:
        if not secret:
            st.error("L'accès par code n'est pas encore configuré.")
        else:
            try:
                lu_ = lire_code(code, secret)
                j_ = _TRAVAUX.get(f"{lu_[0]}-{lu_[1]}") if lu_ else None
                statut, e = activer_code(code, tel, secret, cfg, job_actif=bool(j_))
            except Exception:
                statut, e = "erreur", None
            if statut == "ok":
                st.session_state["pub_acces"] = {"cle": e["cle"], "tel": _hash_tel(secret, normaliser_tel(tel)), "type": e["type"], "restant": e["restant"], "expire": e["expire"]}
                if e.get("rembourse"):
                    st.session_state["pub_msg_rembourse"] = True
                st.rerun()
            elif statut == "erreur":
                st.error("Le service est momentanément indisponible. Réessayez dans un instant.")
            else:
                st.error(MESSAGES_CODE.get(statut, "Code refusé."))
                if statut in ("epuise", "expire") and e and e.get("compos"):
                    st.session_state["pub_reprise"] = {"tel": e["tel"], "compos": list(e["compos"])}
                else:
                    st.session_state.pop("pub_reprise", None)
    _musiques_gardees(st, cfg)
    st.caption(f"ℹ️ En activant votre code, vous acceptez que vos compositions soient conservées par {nom} (assistance et amélioration du service).")
    _offres_cartes(st, nom)
    st.caption("🤖 Toutes les musiques sont générées par IA.")
    contact = _sec(st, "CONTACT_VENTE")
    if contact:
        st.info(f"**Pour acheter :** {contact}")
    return None


def _musiques_gardees(st, cfg):
    """Client dont le code est épuisé ou expiré : retrouver, écouter et télécharger les musiques déjà composées avec ce code."""
    rep = st.session_state.get("pub_reprise")
    if not rep or not rep.get("compos"):
        return
    st.markdown("**🎵 Vos musiques déjà composées avec ce code**")
    liste = sorted(rep["compos"], key=lambda m: m.get("d", ""), reverse=True)
    i = st.selectbox("Choisir une musique", list(range(len(liste))), key="pub_rep_i",
                     format_func=lambda k: f"{liste[k].get('d', '')[:10]} · {liste[k].get('t') or 'sans titre'} · {liste[k].get('s', '')}")
    m = liste[i]
    try:
        ch = lire_composition(rep["tel"], m["f"], cfg)
    except Exception:
        st.error("Cette musique n'a pas pu être retrouvée. Contactez le vendeur.")
        return
    if st.button("▶️ Écouter", key="pub_rep_play"):
        try:
            with st.spinner("Préparation du son…"):
                rr = rendre_chanson(ch, reglages_defaut(ch), soundfont=bool(ap.soundfont_disponible()))
                mp3 = ap.vers_mp3(rr["wav"])
            st.session_state["pub_rep_audio"] = (m["f"], mp3 or rr["wav"], bool(mp3))
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error("Le son n'a pas pu être préparé. Réessayez dans un instant.")
    au = st.session_state.get("pub_rep_audio")
    if au and au[0] == m["f"]:
        st.audio(au[1], format="audio/mp3" if au[2] else "audio/wav")
        st.download_button("⬇️ Télécharger", au[1], file_name=(re.sub(r"[^A-Za-z0-9]+", "-", str(m.get("t") or "musique")).strip("-") or "musique") + (".mp3" if au[2] else ".wav"),
                           mime="audio/mp3" if au[2] else "audio/wav", key="pub_rep_dl")


def _interface_admin_codes(st):
    """Espace propriétaire : fabriquer des codes à envoyer aux clients, ou en révoquer un."""
    secret = _sec(st, "CODES_SECRET")
    cfg = _cfg_registre(st)
    st.markdown("**Codes d'accès**")
    if not secret:
        st.warning("Ajoutez le Secret CODES_SECRET (une longue phrase secrète) pour fabriquer des codes.")
        return
    if not cfg:
        st.warning("Sans dépôt de registre (CODES_TOKEN et CODES_REPO), les codes déjà utilisés sont oubliés quand l'application redémarre : un code pourrait resservir.")
    type_ = st.selectbox("Offre vendue", list(OFFRES), format_func=lambda k: f"{OFFRES[k]['nom']} ({OFFRES[k]['prix']} FCFA)", key="pub_adm_type")
    n = int(ap._nb(st, "Nombre de codes", 1, 20, 1, 1, key="pub_adm_n"))
    prix = OFFRES[type_]["prix"]
    jr = OFFRES[type_]["jours"]
    st.caption(f"Prix à encaisser par code : {prix:,} FCFA".replace(",", " ") + f" · validité à annoncer au client : {'24 heures' if jr == 1 else str(jr) + ' jours'} après activation")
    if st.button("Fabriquer", key="pub_adm_gen"):
        st.session_state["pub_adm_codes"] = (type_, generer_codes(type_, n, secret))
    if st.session_state.get("pub_adm_codes"):
        t_, liste = st.session_state["pub_adm_codes"]
        o_ = OFFRES[t_]
        duree = "24 heures" if o_["jours"] == 1 else f"{o_['jours']} jours"
        for c_ in liste:
            st.code(c_)
        st.caption(f"Message à envoyer : « Votre code {o_['nom']} : (le code). Ouvrez l'application, entrez le code et votre numéro de téléphone. Valable {duree} après activation. »")
    rev = st.text_input("Révoquer un code (code perdu, remboursement…)", key="pub_adm_rev")
    if rev and st.button("Révoquer", key="pub_adm_rev_ok"):
        try:
            st.success("Code révoqué." if revoquer_code(rev, secret, cfg) else "Code invalide.")
        except Exception:
            st.error("Le registre est inaccessible, réessayez.")


def _afficher_avis(st, cle_dl):
    st.markdown("**Avis des utilisateurs**")
    texte = ""
    cfg = _cfg_retours(st)
    if cfg:
        try:
            import base64
            r = ap._gh(cfg[0], cfg[1], "GET", CHEMIN_RETOURS)
            texte = base64.b64decode(r["content"]).decode("utf-8") if r and r.get("content") else ""
        except Exception:
            texte = ""
    if not texte and os.path.exists(RETOURS_LOCAL):
        texte = open(RETOURS_LOCAL, encoding="utf-8").read()
    lignes = [l for l in texte.splitlines() if l.strip()]
    st.caption(f"{len(lignes)} avis.")
    for l in lignes[-30:][::-1]:
        try:
            d = json.loads(l)
            st.markdown(f"**{'⭐' * int(d.get('note', 0))}** · {d.get('style', '')} · « {d.get('titre', '')} » · {d.get('date', '')}  \n{d.get('commentaire', '') or '(pas de commentaire)'}")
        except Exception:
            pass
    if texte:
        st.download_button("Télécharger tous les avis", texte, file_name="retours.jsonl", mime="text/plain", key=cle_dl)


def resume_ventes(reg, maintenant, cout_musique=600):
    """État des ventes d'après le registre : totaux et liste des codes activés. Recette et marge sont des ESTIMATIONS (prix du catalogue, coût moyen d'une musique)."""
    ech = set(reg.get("ech_tels", []))
    revoques = set(reg.get("revoques", []))
    deja, lignes, par_offre = set(), [], {}
    recette = consommees = non_utilisees = 0
    for cle, e in sorted(reg.get("codes", {}).items(), key=lambda kv: kv[1].get("active", "")):
        t = e.get("type")
        if t not in OFFRES:
            continue
        off = OFFRES[t]
        prix = off["prix"]
        conso = off["credits"] - e["restant"]
        if cle in revoques:
            statut = "révoqué"
        else:
            if _depuis_iso(e["expire"]) <= maintenant:
                statut = "expiré"
            elif e["restant"] <= 0:
                statut = "épuisé"
            else:
                statut = "actif"
            recette += prix
            par_offre[t] = par_offre.get(t, 0) + 1
        consommees += conso
        if statut in ("expiré", "révoqué"):
            non_utilisees += e["restant"]
        lignes.append({"cle": cle, "offre": off["nom"], "statut": statut, "restant": e["restant"], "credits": off["credits"], "active": e["active"], "expire": e["expire"]})
    return {"codes": len(lignes), "par_offre": par_offre, "recette": recette, "consommees": consommees, "cout": consommees * cout_musique,
            "marge": recette - consommees * cout_musique, "non_utilisees": non_utilisees, "lignes": lignes}


def _afficher_ventes(st):
    cfg = _cfg_registre(st)
    st.markdown("**État des ventes**")
    if not cfg:
        st.warning("Sans dépôt de registre (CODES_TOKEN et CODES_REPO), seul l'état du serveur en cours est visible.")
    try:
        import copy
        reg = registre_modifier(lambda r: copy.deepcopy(r), cfg)
    except Exception:
        st.error("Le registre est inaccessible pour le moment, réessayez.")
        return
    try:
        cout = max(0, int(_sec(st, "COUT_MUSIQUE", "600")))
    except ValueError:
        cout = 600
    r = resume_ventes(reg, _maintenant(), cout)
    st.write(f"{r['codes']} code(s) activé(s) · {r['consommees']} musique(s) composée(s)")
    st.write(f"Recette estimée : {r['recette']:,} FCFA · coût estimé ({cout} FCFA par musique) : {r['cout']:,} FCFA · **marge estimée : {r['marge']:,} FCFA**".replace(",", " "))
    st.caption("Estimations d'après les prix du catalogue, hors frais de paiement et hors codes remboursés.")
    if r["par_offre"]:
        st.write(" · ".join(f"{OFFRES[t]['nom']} : {n}" for t, n in r["par_offre"].items()))
    for l_ in r["lignes"][-40:][::-1]:
        st.markdown(f"`{l_['cle']}` · {l_['offre']} · **{l_['statut']}** · {l_['restant']}/{l_['credits']} restante(s) · expire {_date_fr(l_['expire'])}")


def _afficher_compos_clients(st):
    """Espace vendeur : les compositions gardées, par client (retrouvé par son numéro ; le numéro lui-même n'est jamais enregistré)."""
    cfg = _cfg_registre(st)
    secret = _sec(st, "CODES_SECRET")
    st.markdown("### 📚 Compositions des clients")
    try:
        reg = registre_modifier(lambda r: copy.deepcopy(r), cfg)
    except Exception:
        st.error("Le registre est inaccessible pour le moment.")
        return
    clients = {}
    for cle, e in reg["codes"].items():
        c = clients.setdefault(e["tel"], {"codes": 0, "compos": [], "der": ""})
        c["codes"] += 1
        c["der"] = max(c["der"], e.get("active", ""))
        for m in e.get("compos", []):
            c["compos"].append(dict(m, cle=cle, tel=e["tel"]))
    if not clients:
        st.caption("Aucun client pour l'instant.")
        return
    ordre = sorted(clients.items(), key=lambda kv: (-len(kv[1]["compos"]), kv[1]["der"]), reverse=False)
    st.caption(f"{len(clients)} client(s) ; {sum(len(c['compos']) for c in clients.values())} composition(s) gardée(s). Un client est repéré par une référence anonyme.")
    etiquettes = {f"Client {th[:4].upper()} · {len(c['compos'])} composition(s) · {c['codes']} code(s)": th for th, c in ordre[:60]}
    tel_saisi = st.text_input("Chercher un client par son numéro de téléphone", key="vend_cli_tel", placeholder="ex : 77 123 45 67")
    th_choisi = None
    if tel_saisi.strip():
        t_ = normaliser_tel(tel_saisi)
        th_choisi = _hash_tel(secret, t_) if t_ else None
        if th_choisi not in clients:
            st.warning("Aucun client avec ce numéro.")
            th_choisi = None
    else:
        choix = st.selectbox("Ou choisir un client dans la liste", ["—"] + list(etiquettes), key="vend_cli_ref")
        th_choisi = etiquettes.get(choix)
    if not th_choisi:
        return
    c = clients[th_choisi]
    if not c["compos"]:
        st.info("Ce client n'a pas encore de composition gardée.")
        return
    liste = sorted(c["compos"], key=lambda m: m["d"], reverse=True)
    i = st.selectbox("Composition", list(range(len(liste))), key="vend_cli_compo",
                     format_func=lambda k: f"{liste[k]['d'][:10]} · {liste[k]['t'] or 'sans titre'} · {liste[k]['s']}")
    m = liste[i]
    try:
        ch = lire_composition(m["tel"], m["f"], cfg)
    except Exception:
        st.error("Cette composition n'a pas pu être relue.")
        return
    plan = ch["plan"]
    noms = {s_["id"]: s_["nom"] for s_ in plan["sections"]}
    st.markdown(f"**🎵 {plan.get('titre', '')}** · {ch.get('style', '')} · {ch['mesure']} · {int(ch['tempo'])} BPM · {ch.get('tonalite', '')}")
    st.markdown("Structure : " + " → ".join(noms.get(x, x) for x in plan["ordre"]) + f" · {ch['total']} mesures")
    st.markdown("Instruments : " + " ; ".join(v["instrument"] for v in ch["voix"] if v.get("ok")))
    if st.button("▶️ Écouter cette composition", key="vend_cli_play"):
        try:
            with st.spinner("Préparation du son…"):
                rr = rendre_chanson(ch, reglages_defaut(ch), soundfont=bool(ap.soundfont_disponible()))
                mp3 = ap.vers_mp3(rr["wav"])
            st.audio(mp3 or rr["wav"], format="audio/mp3" if mp3 else "audio/wav")
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error("Le son n'a pas pu être préparé.")
    st.download_button("Télécharger la composition (JSON)", dossier_json([ch]), file_name="composition-client.json", mime="application/json", key="vend_cli_dl")


def interface_vendeur(st):
    """Espace vendeur (application privée) : fabriquer et révoquer des codes, suivre les ventes, lire les avis."""
    st.markdown("## 💼 Espace vendeur")
    st.caption("Réservé au propriétaire. Les codes fabriqués ici fonctionnent dans l'application publique si les deux ont le même Secret CODES_SECRET.")
    _interface_admin_codes(st)
    st.divider()
    _afficher_ventes(st)
    st.divider()
    _afficher_avis(st, "vend_dl_avis")
    st.divider()
    _afficher_compos_clients(st)
    st.divider()
    _afficher_diagnostic_son(st)


def diagnostic_son():
    """État du moteur de son de CE serveur : fluidsynth, ffmpeg, banques de sons, et un petit rendu d'essai. Retourne une liste de lignes lisibles."""
    import shutil
    lignes = []
    exe = shutil.which("fluidsynth")
    lignes.append("fluidsynth : " + (exe if exe else "ABSENT (la synthèse interne, plus pauvre, serait utilisée)"))
    lignes.append("ffmpeg (MP3) : " + (shutil.which("ffmpeg") or "ABSENT (WAV seulement)"))
    banques = ap.soundfonts_installees()
    lignes.append("Banques de sons installées : " + (", ".join(ap.etiquette_soundfont(b) for b in banques) if banques else "AUCUNE"))
    sf = ap.chemin_soundfont()
    lignes.append("Banque utilisée : " + (ap.etiquette_soundfont(sf) if sf else "aucune"))
    lignes.append("Rendu avec vrais sons d'instruments : " + ("OUI" if ap.soundfont_disponible() else "NON, synthèse interne"))
    try:
        mid = ap.ecrire_midi([{"events": [(0, 1, 60, 90), (1, 1, 64, 90), (2, 1, 67, 90)], "canal": 0, "programme": 0}], 120)
        wav = rendu_soundfont_stereo(mid, delai=60)
        lignes.append("Essai de rendu (3 notes de piano) : " + ("réussi" if wav else "ÉCHEC, la synthèse interne serait utilisée"))
    except Exception as e:
        lignes.append(f"Essai de rendu : erreur ({type(e).__name__})")
    return lignes


def _afficher_diagnostic_son(st):
    with st.expander("🔎 Diagnostic du son de ce serveur"):
        for l in diagnostic_son():
            st.write(l)


def interface_admin_retours(st):
    """Lecture des avis par le propriétaire : visible seulement si le Secret ADMIN_CODE existe et que le bon code est saisi."""
    try:
        code = str(st.secrets["ADMIN_CODE"]).strip()
    except Exception:
        return
    if not code:
        return
    with st.expander("🔒 Espace propriétaire"):
        saisi = st.text_input("Code", type="password", key="pub_admin_code")
        if saisi and saisi == code:
            _interface_admin_codes(st)
            st.divider()
            _afficher_avis(st, "pub_admin_dl")
            _afficher_diagnostic_son(st)
        elif saisi:
            st.error("Code incorrect.")


_TRAVAUX = {}                     # compositions publiques en cours ou terminées, gardées en mémoire du serveur (clé : code d'accès, ou session sans code)
_TRAVAUX_VERROU = __import__("threading").Lock()
_TRAVAUX_SYNCHRONE = False        # tests : exécute la composition tout de suite, sans fil séparé


def _travail_composition(job, client, modele, c, cfg_reg, cle_acces, credit_pris):
    """Compose la musique (choix du cadre, du tempo, plan, voix…). Tourne dans un fil séparé : elle continue même si le client quitte la page.
    N'utilise aucun appel Streamlit ; ne touche que `job`."""
    try:
        amb_complete = c["ambiance"] + ((" | Consignes de l'utilisateur : " + c["souhaits"].strip()) if c["souhaits"].strip() else "")
        mesure_auto = c["mesure_choisie"] == MESURE_AUTO
        mesure = "4/4" if mesure_auto else c["mesure_choisie"]
        nb_voix = 4 if c["voix_auto"] else c["nb_voix_choisi"]
        a_choisir = [k_ for k_, on_ in (("mesure", mesure_auto), ("minutes", c["duree_auto"]), ("instruments", c["voix_auto"])) if on_]
        echant, style_final = c["echant"], c["style_final"]
        job["msg"] = ""
        cadre = {} if echant else choisir_cadre(client, modele, style_final, amb_complete, a_choisir, c["souhaits"].strip())
        mesure = cadre.get("mesure", mesure)
        minutes = cadre.get("minutes", c["minutes"])
        nb_voix = min(LIMITE_VOIX, cadre.get("instruments", nb_voix))
        bpb = _mesure_en_croches(mesure) / 2.0
        tempo = c["tempo"]
        if echant:
            tempo = tempo_par_defaut(style_final)
        elif c["tempo_auto"]:
            tempo = choisir_tempo(client, modele, style_final, amb_complete, mesure, "")
        cible = 10 if echant else int(max(16, min(MAX_MESURES, round(minutes * tempo / bpb))))
        ch = composer_chanson(client, modele,
                              {"style": style_final, "tempo": tempo, "mesure": mesure, "tonalite": c["tonalite"], "ambiance": amb_complete, "richesse": c["richesse"], "cible": cible,
                               "nb_voix": nb_voix, "triolets": bool(c["triolets"]), "blueprint": None, "liberte_ref": 0, "accords_mode": int(c["acc_mode"]), "accords_perso": c["acc_perso"],
                               "voix_chant": c["mode_voix"], "type_voix": c["type_voix"], "blueprint_titre": "", "notes_texte": ap.texte_matiere_notes([], ap.N_COPIE_DEFAUT),
                               "refs_copie": None, "n_copie": ap.N_COPIE_DEFAUT, "notes_titres": [], "echantillon": echant},
                              inspiration="", empreintes=None, suivi=lambda t: job.__setitem__("msg", str(t)[:120]))
        ch["echantillon"] = echant
        if cle_acces:
            try:
                valider_credit(cle_acces, cfg_reg)
            except Exception:
                pass
        job["ch"], job["etat"] = ch, "fini"
        if cle_acces:
            try:
                enregistrer_composition(cle_acces, ch, cfg_reg)       # copie gardée pour l'assistance (Espace vendeur) ; un échec ne gêne pas le client
            except Exception:
                pass
    except Exception as e:
        rendu = False
        if credit_pris and cle_acces:
            try:
                rendre_credit(cle_acces, cfg_reg)
                rendu = True
            except Exception:
                pass
        job["rendu"], job["etat"] = rendu, "erreur"


def _lancer_composition(cle, client, modele, c, cfg_reg, credit_pris):
    """Démarre la composition en arrière-plan (ou tout de suite en test). Retourne le job."""
    with _TRAVAUX_VERROU:
        for k_ in [k_ for k_, j_ in _TRAVAUX.items() if time.time() - j_["debut"] > 7200]:      # ménage : plus de 2 heures
            _TRAVAUX.pop(k_, None)
        job = {"etat": "en_cours", "debut": time.time(), "msg": ""}
        _TRAVAUX[cle] = job
    args = (job, client, modele, c, cfg_reg, cle if credit_pris else None, credit_pris)
    if _TRAVAUX_SYNCHRONE:
        _travail_composition(*args)
    else:
        t = __import__("threading").Thread(target=_travail_composition, args=args, daemon=True)
        t.start()
    return job


class _CreditRefuse(Exception):
    pass


def interface_publique(st, client, modele, nom="Miley", quota=3, quota_messages=MESSAGES_PAR_CHANSON):
    """Version publique de la composition : réglages simples, aucune bibliothèque ni fiche, aucun coût ni détail technique affichés.
    Miley compose avec les règles écrites du genre seulement ; la musique est étiquetée « générée par IA »."""
    globals()["MODE_PUBLIC"] = True
    acces_code = _sec(st, "MODE_ACCES_CODE").lower() in ("1", "true", "oui", "yes")
    acces, cfg_reg = None, _cfg_registre(st)
    if acces_code:
        acces = _interface_acces_pub(st, nom)
        if acces is None:
            _interface_dossier_pub(st, nom)
            interface_admin_retours(st)
            return
    echant = False      # le mode « séquence de 10 mesures » n'est plus proposé à la vente
    if acces:
        st.markdown("### 🎤 À toi le micro !")
        if st.session_state.pop("pub_msg_rembourse", False):
            st.info("Votre dernière composition n'avait pas pu se terminer (page rafraîchie ou fermée) : votre musique vous a été rendue. Vous pouvez recommencer.")
    st.caption(f"Choisissez un style et une ambiance : {nom} compose un instrumental avec sa partition. 🤖 Musique générée par IA. Sons de maquette, pas des enregistrements.")
    c1, c2 = st.columns(2)
    with c1:
        style = st.selectbox("Style", ap.STYLES_COMPO, key="pub_style")
    with c2:
        tonalite = st.selectbox("Tonalité", ap.TONALITES, key="pub_ton", format_func=ap.libelle_tonalite)
    style_final = style
    if style.startswith("Autre"):
        style_final = st.text_input("Précisez le style", key="pub_style_libre") or "Pop"
    elif style.startswith("Hybride"):
        choix_h = st.multiselect("Styles à mélanger (2 ou 3)", ap.STYLES_SANS_SPECIAL, default=["Afro-pop", "Hip-hop / Rap / Drill"], max_selections=3, key="pub_style_hybride")
        if len(choix_h) >= 2:
            style_final = "Hybride : " + " + ".join(choix_h)
        else:
            st.warning("Choisissez 2 ou 3 styles pour un hybride.")
            style_final = choix_h[0] if choix_h else "Pop"
    ambiance = st.text_input("Ambiance, thème (facultatif)", key="pub_ambiance", placeholder="ex : nostalgique, dansante, lumineuse")
    mode_voix, type_voix, tempo_auto, tempo, duree_auto, minutes = "auto", "Miley choisit", True, 100, True, 3.0
    if echant:
        st.info("🎶 Séquence : 10 mesures, la fin d'un couplet puis le refrain, pour tester le rendu. Le tempo et les instruments sont choisis par " + nom + ".")
    else:
        c3, c4 = st.columns(2)
        with c3:
            tempo_auto = st.checkbox("Tempo automatique", True, key="pub_tempo_auto")
            tempo = int(ap._nb(st, "Tempo (battements par minute)", 50, 200, 100, 1, key="pub_tempo")) if not tempo_auto else 100
        with c4:
            duree_auto = st.checkbox("Durée automatique", True, key="pub_duree_auto")
            minutes = float(ap._nb(st, "Durée visée (minutes)", 1.0, 4.0, 3.0, 0.5, key="pub_minutes")) if not duree_auto else 3.0
    mesure_choisie, voix_auto, nb_voix_choisi, souhaits, richesse, triolets, acc_mode, acc_perso = MESURE_AUTO, True, 4, "", "Moyenne", True, 0, ""
    if not echant:
        with st.expander("⚙️ Réglages avancés (facultatif)"):
            mesure_choisie = st.selectbox("Mesure (rythme de base)", [MESURE_AUTO] + list(ap.METRES), key="pub_mesure",
                                          help="4/4 : le plus courant. 3/4 : valse. 6/8 : balancement ternaire.")
            voix_auto = st.checkbox(f"Nombre d'instruments automatique ({nom} choisit)", True, key="pub_voix_auto")
            nb_voix_choisi = int(ap._nb(st, "Nombre d'instruments avec leur propre mélodie", 2, 8, 4, 1, key="pub_nb_voix")) if not voix_auto else 4
            souhaits = st.text_input("Instruments ou consignes souhaités (facultatif)", key="pub_souhaits", max_chars=200,
                                     placeholder="ex : avec de la kora et du piano, sans guitare, une intro calme")
            richesse = st.selectbox("Richesse de la mélodie", ["Simple", "Moyenne", "Riche"], index=1, key="pub_richesse")
            triolets = st.checkbox("Groove ternaire (triolets)", True, key="pub_triolets")
            acc_mode = st.selectbox("Accords de la chanson", range(len(MODES_ACCORDS)), format_func=lambda k: MODES_ACCORDS[k], key="pub_acc_mode")
            acc_perso = ""
            if acc_mode == 4:
                acc_perso = st.text_input("Vos accords, dans l'ordre (2 à 8)", key="pub_acc_perso", placeholder="ex : C G Am F   ou   I V vi IV")
                if acc_perso.strip() and not accords_propres(acc_perso):
                    st.warning("Accords non reconnus : écrivez-les séparés par des espaces (C G Am F, ou I V vi IV). Miley décidera des accords.")
                    acc_perso = ""
    faites = int(st.session_state.get("pub_nb", 0))
    reste = int(acces["restant"]) if acces else max(0, int(quota) - faites)
    if reste > 0:
        st.caption("⏳ La composition prend quelques minutes. Ne rafraîchissez pas et ne fermez pas la page pendant ce temps.")
    cle_job = acces["cle"] if acces else "s-" + st.session_state.setdefault("pub_sid", str(int(time.time() * 1000)) + str(os.getpid()))
    job = _TRAVAUX.get(cle_job)
    en_cours = bool(job and job["etat"] == "en_cours")
    if st.button("🎧 Écouter ma séquence" if echant else "🎶 Composer", key="pub_go", disabled=reste <= 0 or en_cours):
        globals()["REGLES_SEULES"] = True
        globals()["REGLES_V2"] = str(_sec(st, "REGLES_V2")).strip().lower() in ("1", "true", "oui")
        globals()["POUR_VOIX"] = str(_sec(st, "POUR_VOIX") or "1").strip().lower() in ("1", "true", "oui")
        credit_pris = False
        try:
            if acces:
                try:
                    ok_c, info_c = consommer_credit(acces["cle"], acces["tel"], cfg_reg)
                except Exception:
                    ok_c, info_c = False, "Le service est momentanément indisponible. Réessayez dans un instant."
                if not ok_c:
                    raise _CreditRefuse(info_c)
                acces["restant"], credit_pris = info_c, True
            ctx = {"style_final": style_final, "tonalite": tonalite, "ambiance": ambiance, "souhaits": souhaits, "mesure_choisie": mesure_choisie, "duree_auto": duree_auto,
                   "voix_auto": voix_auto, "nb_voix_choisi": nb_voix_choisi, "minutes": minutes, "tempo_auto": tempo_auto, "tempo": tempo, "richesse": richesse,
                   "triolets": triolets, "acc_mode": acc_mode, "acc_perso": acc_perso, "mode_voix": mode_voix, "type_voix": type_voix, "echant": echant}
            job = _lancer_composition(cle_job, client, modele, ctx, cfg_reg if acces else None, credit_pris)
            en_cours = job["etat"] == "en_cours"
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            if isinstance(e, _CreditRefuse):
                st.error(str(e))
            else:
                if credit_pris:
                    try:
                        rendre_credit(acces["cle"], cfg_reg)
                        acces["restant"] += 1
                        reste = int(acces["restant"])
                    except Exception:
                        pass
                st.error("La composition n'a pas abouti" + (" ; votre musique vous a été rendue." if credit_pris else ".") + " Réessayez dans un instant ou changez un peu l'ambiance.")
    if job and job["etat"] == "en_cours":
        st.info(f"🎶 {nom} compose votre musique… {job.get('msg', '')}")
        st.caption("Vous pouvez quitter cette page : la composition continue. Revenez avec votre code et votre numéro pour la retrouver (compter quelques minutes).")
        time.sleep(3)
        st.rerun()
    elif job and job["etat"] == "fini":
        ch = job["ch"]
        _TRAVAUX.pop(cle_job, None)
        st.session_state["chanson_pub"] = ch
        ch.setdefault("uid_pub", str(int(time.time() * 1000)))
        st.session_state.setdefault("pub_dossier", []).append(ch)
        st.session_state.pop("chanson_pub_audio", None)
        st.session_state.pop("pub_modif_msg", None)
        st.session_state["pub_nb"] = faites + 1
        reste = int(acces["restant"]) if acces else max(0, int(quota) - faites - 1)
    elif job and job["etat"] == "erreur":
        _TRAVAUX.pop(cle_job, None)
        if acces and job.get("rendu"):
            acces["restant"] = min(OFFRES[acces["type"]]["credits"], acces["restant"] + 1)
            reste = int(acces["restant"])
        st.error("La composition n'a pas abouti" + (" ; votre musique vous a été rendue." if job.get("rendu") else ".") + " Réessayez dans un instant ou changez un peu l'ambiance.")
    if acces:
        if reste <= 0:
            st.caption("Toutes les musiques de ce code sont utilisées. Pour continuer, changez de code.")
    else:
        st.caption(f"Compositions restantes pour cette session : {reste}" if reste > 0 else "Vous avez utilisé toutes vos compositions de cette session.")
    ch = st.session_state.get("chanson_pub")
    if not ch:
        _interface_dossier_pub(st, nom)
        interface_admin_retours(st)
        return
    plan = ch["plan"]
    uid = ch.setdefault("uid_pub", str(int(time.time() * 1000)))
    st.markdown(f"### 🎵 {plan['titre']}")
    st.caption("🤖 Musique générée par IA")
    if st.session_state.get("pub_modif_msg"):
        st.success(st.session_state["pub_modif_msg"])
    noms_sec = {s["id"]: s["nom"] for s in plan["sections"]}
    st.markdown("**Structure :** " + " → ".join(noms_sec[i] for i in plan["ordre"])
                + f" · {ch['total']} mesures (≈ {minutes_de(ch['total'], ch['tempo'], ch['mesure']):.1f} min) · {ch['mesure']} · {int(ch['tempo'])} BPM · {ch.get('tonalite', '')}")
    if plan.get("explication"):
        st.write(plan["explication"])
    st.markdown("**Instruments :** " + " ; ".join(f"{v['instrument']}" for v in ch["voix"] if v["ok"]))
    regl_pub = _reglages_pub(st, ch, ch.setdefault("uid_pub", str(int(time.time() * 1000))))
    if st.button("▶️ Écouter", key="pub_play"):
        try:
            with st.spinner("Préparation du son, cela peut prendre un moment…"):
                rr = rendre_chanson(ch, regl_pub, soundfont=bool(ap.soundfont_disponible()))
                mp3 = ap.vers_mp3(rr["wav"])
            st.session_state["chanson_pub_audio"] = {"wav": rr["wav"], "mp3": mp3, "midi": rr["midi"], "sig": signature(ch),
                                                     "nom": (re.sub(r"[^\w\- ]", "", plan["titre"]).strip() or "chanson") + "-IA"}
            ch["_aud"] = {"mp3": mp3, "wav": None if mp3 else rr["wav"], "midi": rr["midi"], "sig": signature(ch)}
            st.session_state.pop("pub_modif_msg", None)
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error("Le son n'a pas pu être préparé. Réessayez.")
    res = st.session_state.get("chanson_pub_audio")
    if res and res.get("sig") == signature(ch):
        st.audio(res["mp3"] or res["wav"], format="audio/mp3" if res["mp3"] else "audio/wav")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.download_button("MP3" if res["mp3"] else "WAV", res["mp3"] or res["wav"], file_name=res["nom"] + (".mp3" if res["mp3"] else ".wav"),
                               mime="audio/mpeg" if res["mp3"] else "audio/wav", key="pub_dl")
        if not ch.get("echantillon"):
            with d2:
                st.download_button("MIDI", res["midi"], file_name=res["nom"] + ".mid", mime="audio/midi", key="pub_dl_mid")
            with d3:
                st.download_button("Partition (ABC)", partition_complete_abc(ch).replace("\nK:", "\nN:Musique générée par IA\nK:", 1),
                                   file_name=res["nom"] + ".abc", mime="text/plain", key="pub_dl_abc")
            with d4:
                st.download_button("Solfège", partitions_solfege(ch), file_name=res["nom"] + "-solfege.txt", mime="text/plain", key="pub_dl_solfege",
                                   help="Les partitions de chaque instrument en do ré mi, dans un fichier texte.")
    else:
        st.caption("Cliquez sur « Écouter » pour préparer les fichiers à télécharger" + (" (son)." if ch.get("echantillon") else " (son, MIDI, partitions)."))
    if ch.get("echantillon"):
        st.info(f"Cet extrait de 10 mesures vous plaît ? Prenez l'instrumental complet : les {DEDUCTION_ECHANTILLON} FCFA de la séquence sont déduits de votre premier achat.")
    st.divider()
    _interface_retour_pub(st, ch, uid)
    if st.session_state.pop("pub_retour_lieu", None) == "aucun":
        st.warning("Votre avis n'a pas pu être enregistré.")
    if not ch.get("echantillon"):
        st.divider()
        _interface_discussion_pub(st, client, modele, ch, uid, nom, quota_messages)
    st.divider()
    _interface_dossier_pub(st, nom)
    interface_admin_retours(st)


def interface(st, client, modele, nom="Miley", mesures_dispo=None):
    """Contenu de l'onglet « Production » de Miley."""
    st.caption(f"{nom} compose une chanson avec une structure (intro, couplets, refrains, pont…) et plusieurs instruments qui ont chacun leur "
               "mélodie ; certains se superposent, d'autres se taisent selon les sections. Chaque instrument est écrit par un appel à Claude "
               "(coût : environ 1 appel de plan + 1 pour la mélodie + 1 par instrument, plus d'éventuelles corrections).")
    c1, c2 = st.columns(2)
    with c1:
        style = st.selectbox("Style", ap.STYLES_COMPO, key="ch_style")
        mesure = st.selectbox("Mesure", [MESURE_AUTO] + list(ap.METRES), key="ch_mesure")
        mesure_auto = mesure == MESURE_AUTO
        if mesure_auto:
            mesure = "4/4"          # valeur provisoire pour l'affichage ; Miley choisit au moment de composer
    with c2:
        tonalite = st.selectbox("Tonalité", ap.TONALITES, key="ch_ton", format_func=ap.libelle_tonalite)
        tempo_auto = st.checkbox("Tempo automatique (Miley le choisit)", True, key="ch_tempo_auto",
                                 help="Miley choisit selon le style, l'ambiance et vos consignes ; le tempo choisi est affiché après la composition.")
        tempo = int(ap._nb(st, "Tempo (battements par minute)", 50, 200, 100, 1, key="ch_tempo"))
        if tempo_auto:
            st.caption("Le tempo ci-dessus est ignoré : Miley choisira.")
    style_libre = ""
    if style.startswith("Autre"):
        style_libre = st.text_input("Précisez le style", key="ch_style_libre")
    elif style.startswith("Hybride"):
        choix_h = st.multiselect("Styles à mélanger (2 ou 3)", ap.STYLES_SANS_SPECIAL, default=["Afro-pop", "Hip-hop / Rap / Drill"], max_selections=3, key="ch_style_hybride",
                                 help="Miley garde le groove du premier style cité et emprunte aux autres leurs instruments, leurs accords et leurs rythmes.")
        if len(choix_h) >= 2:
            style_libre = "Hybride : " + " + ".join(choix_h)
        elif len(choix_h) == 1:
            st.warning("Choisissez au moins 2 styles pour un hybride : Miley utilisera seulement ce style.")
            style_libre = choix_h[0]
        else:
            st.warning("Choisissez 2 ou 3 styles : en attendant, Miley compose en Pop.")
            style_libre = "Pop"
    ambiance = st.text_input("Ambiance, thème (facultatif)", key="ch_ambiance", placeholder="ex : nostalgique, dansante, lumineuse")
    mode_voix = st.selectbox("Mélodie principale", ["auto", "voix", "instrument"], key="ch_voix_mode",
                             format_func=lambda m: {"auto": "Miley choisit (voix chantée ou instrument)", "voix": "Voix chantée (sons « aah / ooh », sans paroles)",
                                                    "instrument": "Instrument (riff ou hook instrumental)"}[m],
                             help="Voix chantée : la mélodie principale est écrite pour une vraie voix humaine (tessiture, souffle, une syllabe par note, sauts limités). "
                                  "« Miley choisit » : elle décide entre la voix et un instrument selon le style. Les paroles ne sont pas écrites ici : exportez la voix vers un logiciel de chant (bloc plus bas).")
    type_voix = "Miley choisit"
    if mode_voix != "instrument":
        type_voix = st.selectbox("Type de voix", list(TYPES_VOIX), key="ch_type_voix",
                                 help="Femme soprano / mezzo (C4 à A5), femme alto (G3 à D5), homme ténor (C3 à A4), homme baryton (A2 à F4). « Miley choisit » : elle prend un type adapté à la chanson.")
    acc_mode = st.selectbox("Accords de la chanson", range(len(MODES_ACCORDS)), format_func=lambda k: MODES_ACCORDS[k], key="ch_acc_mode",
                            help="Pour une chanson bâtie sur 3 ou 4 accords qui se répètent (comme beaucoup de tubes pop), ou sur une famille d'accords. Sans effet si vous copiez "
                                 "fidèlement l'orchestration d'une fiche (liberté « Fidèle »).")
    acc_perso = ""
    if acc_mode == 4:
        acc_perso = st.text_input("Vos accords, dans l'ordre (2 à 8)", key="ch_acc_perso", placeholder="ex : C G Am F   ou   I V vi IV")
        if acc_perso.strip() and not accords_propres(acc_perso):
            st.warning("Accords non reconnus : écrivez-les séparés par des espaces (C G Am F, ou chiffres romains I V vi IV). Miley décidera des accords.")
    c3, c4 = st.columns(2)
    with c3:
        duree_auto = st.checkbox("Durée automatique (Miley choisit, moins de 4 min)", True, key="ch_duree_auto")
        minutes = float(ap._nb(st, "Durée visée (minutes)", 1.0, 4.0, 3.0, 0.5, key="ch_minutes",
                               help="Miley répète couplets et refrains pour atteindre à peu près cette durée."))
        if duree_auto:
            st.caption("La durée ci-dessus est ignorée : Miley choisira (moins de 4 minutes).")
        bpb = _mesure_en_croches(mesure) / 2.0
        cible = int(max(16, min(MAX_MESURES, round(minutes * tempo / bpb))))
        if not duree_auto:
            st.caption(f"≈ {cible} mesures" + (" (selon le tempo que Miley choisira)" if tempo_auto else ""))
    with c4:
        voix_auto = st.checkbox(f"Nombre d'instruments automatique (Miley choisit, {LIMITE_VOIX} au maximum)", True, key="ch_voix_auto")
        nb_voix = int(ap._nb(st, f"Nombre maximum d'instruments avec leur propre mélodie (Miley choisit lesquels et combien, {LIMITE_VOIX} au plus)", 2, LIMITE_VOIX, 4, 1, key="ch_voix"))
        if voix_auto:
            st.caption("Le nombre ci-dessus est ignoré : Miley choisira (jusqu'à " + str(LIMITE_VOIX) + ").")
        elif nb_voix > 8:
            st.caption("Beaucoup d'instruments : chaque instrument demande un appel à Claude, donc la composition est plus longue et consomme plus de crédits. "
                       "Gardez l'application ouverte et l'écran allumé pendant le calcul.")
        triolets = st.checkbox("Autoriser les triolets (groove ternaire)", True, key="ch_triolets",
                               help="Miley peut écrire des triolets (3 notes en un temps). La lecture, le contrôle des durées et le son les gèrent.")
    richesse = st.selectbox("Richesse de la mélodie", ["Simple", "Moyenne", "Riche"], index=1, key="ch_richesse")
    opus = st.checkbox("Composition plus poussée (Opus, bien plus coûteux)", key="ch_opus")
    cfg = ap.config_bibliotheque(st)
    if cfg:
        if st.session_state.get("ch_memoire_cle") != ("ok", MEMOIRE.get("version", 0)):
            try:
                MEMOIRE["texte"] = charger_memoire(cfg)
                st.session_state["ch_memoire_cle"] = ("ok", MEMOIRE.get("version", 0))
                st.session_state["ch_memoire_txt"] = MEMOIRE["texte"]
            except Exception as e:
                if type(e).__name__ in ("RerunException", "StopException"):
                    raise
                MEMOIRE["texte"] = ""
        else:
            MEMOIRE["texte"] = st.session_state.get("ch_memoire_txt", "")
    use_bib = st.checkbox("S'inspirer de la bibliothèque musicale (fiches, avis, compositions aimées)", value=False, key="ch_bib", disabled=not cfg)
    globals()["REGLES_V2"] = st.checkbox("Règles renforcées (test) : accroche, plan d'énergie, rôles précis (afrobeat, mbalax, drill)", value=False, key="ch_v2",
                                         help="Ajoute des consignes plus précises pour afrobeat/pop, mbalax moderne et drill. À comparer avec la même composition, case décochée.")
    use_gab = st.checkbox("Composition par gabarit (sans Miley, gratuite) : tous les styles", False, key="ch_gabarit",
                          help="Aucun appel à l'IA : la chanson est fabriquée à partir de modèles du genre. Moins variée que celle de Miley. Tonalité, motif et rythmes tirés au hasard.")
    globals()["POUR_VOIX"] = st.checkbox("Socle pour voix humaine : l'instrument d'accroche reste court et laisse la place au chant (recommandé)", value=True, key="ch_pour_voix",
                                         help="Décoché : Miley compose comme avant, avec une vraie mélodie principale. Les options de mélodie et de voix restent disponibles.")
    plan_ref = None
    if cfg and use_bib:
        if st.session_state.get("bib") is None:
            try:
                st.session_state["bib"] = ap.bib_charger(*cfg)[0]
            except ap.BibliothequeErreur:
                pass
        bib_ui = st.session_state.get("bib") or []
        gouts = profil_gouts(bib_ui)
        if gouts:
            st.caption("🎯 Ce que " + nom + " a appris de vos notes : " + " ; ".join(gouts) + ".")
        refs = [f for f in bib_ui if isinstance(f.get("plan_orchestre"), dict) and f["plan_orchestre"].get("voix") and f["plan_orchestre"].get("sections")]
        if refs:
            etiq = ["— aucune : " + nom + " décide de l'orchestration —"] + [
                f"{f.get('titre', '?')} — {len(f['plan_orchestre']['voix'])} instruments, {len(f['plan_orchestre']['sections'])} sections" for f in refs]
            k_ref = st.selectbox("Orchestration de référence (plan d'une fiche analysée dans l'onglet Instrumental)", range(len(etiq)),
                                 format_func=lambda k: etiq[k], key="ch_ref",
                                 help="La chanson reprend la structure, les entrées et sorties d'instruments et les doublures de ce morceau ; la mélodie reste originale.")
            if k_ref:
                plan_ref = refs[k_ref - 1]
                lib_ref = st.selectbox("Liberté de " + nom + " par rapport à cette fiche", range(len(LIBERTES_REF)), index=1, format_func=lambda k: LIBERTES_REF[k], key="ch_ref_lib",
                                       help="Fidèle : même sections, même ordre, mêmes entrées d'instruments (donc toujours la même forme). Inspirée : " + nom + " garde l'esprit "
                                            "(énergies, rôles, entrées) mais invente une autre forme. Libre : seule la palette d'instruments sert d'idée.")
                st.session_state["ch_ref_lib_val"] = int(lib_ref)
        nb_inspi = int(ap._nb(st, "Nombre de fiches tirées au hasard (même genre) pour s'inspirer", 1, 4, 2, 1, key="ch_ninspi",
                              help="Miley tire ce nombre de fiches parmi les meilleures du même style (plus de chances pour les fiches bien notées ou riches, peu pour celles de la "
                                   "composition précédente). Moins de fiches = moins de texte envoyé = moins de crédits, et une direction plus nette."))
        if st.button("🎲 Tirer les fiches maintenant (ou en tirer d'autres)", key="ch_tirer"):
            try:
                tir = ap.choisir_inspiration(bib_ui, style_libre or style, mesure, ambiance, k=nb_inspi, client=client, tirage=True,
                                             exclure=st.session_state.get("ch_tirage_prec") or ())
                st.session_state["ch_tirage"] = [f.get("id") for f in tir]
            except Exception as e_t:
                if type(e_t).__name__ in ("RerunException", "StopException"):
                    raise
                st.warning(f"Tirage impossible : {e_t}")
        if st.session_state.get("ch_tirage"):
            tit_t = [f.get("titre", "?") for f in bib_ui if f.get("id") in st.session_state["ch_tirage"]]
            st.caption("🎲 Fiches tirées pour la prochaine composition : " + " ; ".join(f"« {t} »" for t in tit_t))
    lire_notes = st.checkbox("📖 Miley peut lire les notes des partitions transcrites des fiches choisies (4 au plus, extraits) et s'en inspirer", False, key="ch_lirenotes",
                             help="Elle reprend les idées (accords, rythmes, contours, petits motifs) mais ne recopie jamais une phrase. Un contrôle automatique vérifie qu'aucune suite de notes "
                                  "n'est identique (mêmes intervalles et même rythme) à une partition étudiée. Un peu plus de texte envoyé à Miley : un peu plus de crédits.")
    relire_brut = st.checkbox("Relire aussi les notes brutes des fiches qui ont une note d'apprentissage (plus de texte envoyé, donc plus de crédits)", False, key="ch_relire_brut",
                              help="Par défaut, quand une fiche a une « note d'apprentissage » (ce que Miley a retenu en lisant les notes), c'est cette note qui est utilisée. "
                                   "Le contrôle anti-copie compare toujours avec les vraies notes.") if lire_notes else False
    n_copie = int(ap._nb(st, "Sévérité anti-copie : longueur de la suite de notes identiques refusée", 6, 12, ap.N_COPIE_DEFAUT, 1, key="ch_ncopie",
                         help="8 = une suite d'environ deux mesures de mélodie reconnaissable est refusée. Plus bas = plus strict, plus haut = plus libre.")) if lire_notes else ap.N_COPIE_DEFAUT
    autocorr = st.checkbox("Miley se relit et corrige elle-même d'après l'auto-critique chiffrée (un passage de plus, un peu plus coûteux)", False, key="ch_autocorr")

    if st.button(f"🎶 Composer la chanson", key="ch_go"):
        inspi, ids_inspi, emps, titres, nb_fiches, raison_bib = "", [], None, [], 0, ""
        extraits_n, refs_notes, titres_notes = [], [], []
        if not cfg:
            raison_bib = "bibliothèque non configurée"
        elif not use_bib:
            raison_bib = "option décochée"
        try:
            if use_bib and cfg:
                if st.session_state.get("bib") is None:
                    st.session_state["bib"] = ap.bib_charger(*cfg)[0]
                bib = st.session_state["bib"]
                nb_fiches = len([f for f in bib if f.get("type") != "preferences"])
                pre = [f for f in bib if f.get("id") in (st.session_state.get("ch_tirage") or [])]
                choisies = pre or ap.choisir_inspiration(bib, style_libre or style, mesure, ambiance, k=nb_inspi, client=client, tirage=True,
                                                         exclure=st.session_state.get("ch_tirage_prec") or ())
                st.session_state["ch_tirage_prec"] = (list(st.session_state.get("ch_tirage_prec") or []) + [f.get("id") for f in choisies])[-8:]
                st.session_state.pop("ch_tirage", None)
                inspi, ids_inspi = ap.texte_inspiration(choisies), [f.get("id") for f in choisies]
                titres = [f.get("titre", "?") for f in choisies]
                if not choisies:
                    raison_bib = f"aucune fiche adaptée parmi {nb_fiches}"
                pref = (texte_gouts(bib) + "\n" + ap.texte_preferences(bib)).strip()
                if pref:
                    inspi = pref + "\n" + inspi if inspi else pref       # les consignes de l'utilisateur passent en premier
                emps = [f["empreinte"] for f in bib if f.get("empreinte")] or None
                if lire_notes and choisies:
                    try:
                        dispo_p = ap.part_lister(*cfg)
                        for f_ in [x for x in choisies if x.get("source_hash") in dispo_p][:ap.MAX_PARTITIONS_LUES]:
                            d_ = ap.part_lire(*cfg, f_["source_hash"])
                            if d_:
                                ext_, refs_ = ap.matiere_sources(d_)
                                a_note = isinstance(f_.get("note_apprentissage"), dict) and bool(f_["note_apprentissage"].get("texte"))
                                if ext_:
                                    if a_note and not relire_brut:
                                        refs_notes += refs_          # la note d'apprentissage remplace le texte brut ; le contrôle anti-copie garde les vraies notes
                                        titres_notes.append(f_.get("titre", "?") + " (note d'apprentissage)")
                                    else:
                                        extraits_n.append(ext_)
                                        refs_notes += refs_
                                        titres_notes.append(f_.get("titre", "?"))
                    except ap.BibliothequeErreur as e_n:
                        st.warning(f"Partitions transcrites non lues : {e_n}")
        except ap.BibliothequeErreur as e:
            raison_bib = f"erreur de lecture ({e})"
            st.warning(f"Bibliothèque non utilisée : {e}")
        statut = st.empty()
        a_choisir = [k_ for k_, on_ in (("mesure", mesure_auto), ("minutes", duree_auto), ("instruments", voix_auto)) if on_] if not use_gab else []
        if a_choisir:
            cadre = choisir_cadre(client, modele, style_libre or style, ambiance, a_choisir, inspi)
            mesure = cadre.get("mesure", mesure)
            minutes = cadre.get("minutes", minutes)
            nb_voix = min(LIMITE_VOIX, cadre.get("instruments", nb_voix))
            bpb = _mesure_en_croches(mesure) / 2.0
            statut.info(f"Choisi par Miley : mesure {mesure}, durée {minutes:.1f} min, {nb_voix} instruments au maximum.")
        if use_gab:
            mesure = "4/4"
            bpb = 4.0
            if tempo_auto:
                tempo = tempo_par_defaut(style_libre or style)
        elif tempo_auto:
            tempo = choisir_tempo(client, modele, style_libre or style, ambiance, mesure, inspi)
            statut.info(f"Tempo choisi par Miley : {tempo} battements par minute.")
        cible = int(max(16, min(MAX_MESURES, round(minutes * tempo / bpb))))
        cpt_avant, rep_avant, jr_avant = ap.compteur_instantane(), (ap.REPARATIONS[0], ap.REPRISES[0], ap.REVISIONS[0]), len(ap._JOURNAL)
        globals()["REGLES_SEULES"] = bool(MODE_PUBLIC or not ids_inspi)     # sans fiche : règles écrites du genre (famille pop comprise)
        try:
            ch = composer_chanson(client, "claude-opus-5-5" if opus else modele,
                                  {"style": style_libre or style, "tempo": tempo, "mesure": mesure, "tonalite": tonalite, "ambiance": ambiance,
                                   "richesse": richesse, "cible": cible, "nb_voix": nb_voix, "triolets": triolets,
                                   "blueprint": plan_ref["plan_orchestre"] if plan_ref else None, "liberte_ref": int(st.session_state.get("ch_ref_lib_val", 1)) if plan_ref else 0, "accords_mode": int(acc_mode), "accords_perso": acc_perso, "voix_chant": mode_voix, "type_voix": type_voix, "blueprint_titre": plan_ref.get("titre", "") if plan_ref else "",
                                   "notes_texte": ap.texte_matiere_notes(extraits_n, n_copie), "refs_copie": refs_notes or None, "n_copie": n_copie, "notes_titres": titres_notes,
                                   "gabarit": bool(use_gab), "pour_voix": POUR_VOIX},
                                  inspiration=inspi, empreintes=emps, suivi=lambda t: statut.info(t))
            statut.empty()
            ch["inspi_ids"], ch["inspi_titres"], ch["nb_fiches"], ch["raison_bib"] = ids_inspi, titres, nb_fiches, raison_bib
            if autocorr and not use_gab:
                try:
                    statut.info(f"{nom} se relit d'après l'auto-critique…")
                    res_a = corriger_par_critique(client, "claude-opus-5-5" if opus else modele, ch, nom)
                    if res_a:
                        ch["autocorrection"] = {"reponse": res_a[0][:1500], "faits": res_a[1], "echecs": res_a[2]}
                except Exception as e_a:
                    if type(e_a).__name__ in ("RerunException", "StopException"):
                        raise
                    ch["avertissements"] = list(ch.get("avertissements") or []) + [f"Auto-correction impossible : {e_a}"]
            ch["cout"] = ap.compteur_difference(cpt_avant)
            ch["reparations"] = ap.REPARATIONS[0] - rep_avant[0]
            ch["journal"] = [dict(e) for e in ap._JOURNAL[jr_avant:]][-60:]
            ch["reprises"] = ap.REPRISES[0] - rep_avant[1]
            ch["revisions"] = ap.REVISIONS[0] - rep_avant[2]
            st.session_state["chanson"] = ch
            st.session_state.pop("chanson_audio", None)
            st.session_state["chanson_vote"] = False
        except Exception as e:
            if type(e).__name__ == "RerunException":
                raise
            statut.empty()
            st.error(f"Composition impossible : {e}")

    if not st.session_state.get("chanson") and cfg and not st.session_state.get("ch_restaure_essai"):
        st.session_state["ch_restaure_essai"] = True
        try:
            c_r, d_r = charger_travail(cfg)
            if c_r:
                st.session_state["chanson"] = c_r
                st.session_state["ch_dial_" + str(c_r.get("uid", "x"))] = d_r
                st.session_state["chanson_vote"] = True
                st.session_state["ch_modif_msg"] = "Votre dernière chanson a été retrouvée (travail en cours enregistré automatiquement)."
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
    ch = st.session_state.get("chanson")
    if not ch:
        interface_repertoire(st, client, cfg, None)
        return
    if cfg:
        try:
            _d = st.session_state.get("ch_dial_" + str(ch.get("uid", "x")), [])
            _h = hashlib.md5(json.dumps({"c": ch, "d": _d}, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
            if st.session_state.get("ch_sauve_h") != _h:
                sauver_travail(cfg, ch, _d)
                st.session_state["ch_sauve_h"] = _h
                st.session_state.pop("rep_index", None)
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.caption(f"Sauvegarde automatique impossible : {e}")
    interface_repertoire(st, client, cfg, ch)
    plan = ch["plan"]
    st.subheader(f"🎵 {plan['titre']}")
    st.markdown(f"**Structure :** " + " → ".join({s['id']: s['nom'] for s in plan['sections']}[i] for i in plan["ordre"])
                + f" · {ch['total']} mesures (≈ {minutes_de(ch['total'], ch['tempo'], ch['mesure']):.1f} min) · {ch['mesure']} · {int(ch['tempo'])} BPM · {ch.get('tonalite', '')}")
    ct = ch.get("contraste") or {}
    if ct:
        st.caption(f"Contraste couplet / refrain : le refrain est {ct['ecart_hauteur']:+.1f} demi-tons plus haut en moyenne et {ct['rapport_densite']:.1f}× plus dense"
                   + ("" if ct.get("suffisant") else " (contraste faible : demandez une nouvelle composition si les parties se ressemblent)") + ".")
    try:
        st.markdown(fiche_description(ch))
    except Exception as e_fd:
        if type(e_fd).__name__ in ("RerunException", "StopException"):
            raise
        if plan.get("explication"):
            st.write(plan["explication"])
    if ch.get("notes_lues"):
        st.caption("📖 Miley a lu les notes (extraits) de : " + " ; ".join(f"« {t} »" for t in ch["notes_lues"])
                   + (f". Contrôle anti-copie : aucune suite de notes identique n'a été gardée." if not ch.get("copie_directe") else f". ⚠️ Une suite de {ch['copie_directe']} notes ressemble à une partition étudiée (voir les avertissements)."))
    if ch.get("inspi_titres"):
        st.markdown(f"**📚 Inspirée de {len(ch['inspi_titres'])} fiche(s) de la bibliothèque ({ch.get('nb_fiches', '?')} disponibles) :** "
                    + " ; ".join(f"« {t} »" for t in ch["inspi_titres"]))
    else:
        st.markdown(f"**📚 Aucune fiche utilisée** ({ch.get('raison_bib') or 'raison inconnue'}).")
    st.markdown("**Instruments :** " + " ; ".join(f"{v['instrument']} ({v['role']})" + ("" if v["ok"] else " ⚠️ non ajouté") for v in ch["voix"]))
    for a in ch.get("avertissements", []):
        st.warning(a)
    if ch.get("cout"):
        st.caption(ap.texte_cout(ch["cout"]) + f" Rappels de Claude : {ch.get('reprises', 0)} reprise(s) pour corriger le format ou les durées, "
                   f"{ch.get('revisions', 0)} relecture(s) critique(s) (accords, mélodie)."
                   + (f" {ch['reparations']} partition(s) réparée(s) par le programme sans rappeler Claude." if ch.get("reparations") else ""))
    if ch.get("journal") and st.checkbox("🔬 Détail des appels à Claude (où partent les jetons)", False, key="ch_detail_appels"):
        for l_ in ap.texte_journal(ch["journal"]):
            st.caption(l_)
        st.caption("Réglage de la réflexion avant réponse — " + ap.etat_reflexion())
    if ch.get("plan_reference"):
        _lib_c = int(ch.get("liberte_ref") or 0)
        st.caption(f"Orchestration calquée sur la fiche « {ch['plan_reference']} » (structure, entrées et sorties d'instruments, doublures)." if not _lib_c else
                   f"Composée en s'inspirant de la fiche « {ch['plan_reference']} » ({'forme nouvelle, même esprit' if _lib_c == 1 else 'palette d’instruments seulement'}).")
    if ch.get("autocorrection"):
        ac_ = ch["autocorrection"]
        st.caption(f"Auto-correction de {nom} : " + (", ".join(ac_.get("faits") or []) or "aucun changement appliqué") + ("" if not ac_.get("echecs") else " (refusé : " + " ; ".join(ac_["echecs"]) + ")"))
    try:
        cle_c = "crit_" + signature(ch)
        if cle_c not in st.session_state:
            st.session_state[cle_c] = critique_chanson(ch)
        crit_ui = st.session_state[cle_c]
    except Exception as e_c:
        if type(e_c).__name__ in ("RerunException", "StopException"):
            raise
        crit_ui = []
    st.markdown(f"**🔎 Auto-critique de {nom}** (mesurée sur la chanson écrite)")
    if crit_ui:
        for c_ in crit_ui:
            (st.warning if c_["gravite"] == "important" else st.info)(c_["texte"])
        if any(c_["gravite"] == "important" for c_ in crit_ui) and st.button(f"🔧 {nom} corrige d'après son auto-critique", key="ch_autocrit_" + str(ch.get("uid", "x"))):
            try:
                with st.spinner(f"{nom} se relit…"):
                    res_c = corriger_par_critique(client, modele, ch, nom)
                if res_c:
                    d_c = st.session_state.setdefault("ch_dial_" + str(ch.get("uid", "x")), [])
                    d_c += [{"role": "user", "content": "Corrige d'après ton auto-critique chiffrée."}, {"role": "assistant", "content": res_c[0]}]
                    if res_c[1]:
                        st.session_state.pop("chanson_audio", None)
                        st.session_state["chanson_vote"] = False
                        st.session_state["ch_modif_msg"] = "Changements appliqués à : " + ", ".join(res_c[1]) + ". Relancez l'écoute."
                    for e_r in res_c[2]:
                        st.warning(e_r)
                    st.rerun()
            except Exception as e_c2:
                if type(e_c2).__name__ in ("RerunException", "StopException"):
                    raise
                st.error(f"{nom} n'a pas pu se corriger : {e_c2}")
    else:
        st.caption("Aucun défaut d'arrangement détecté par les mesures (registres, montée du refrain, mélodie en dessus, doublures).")
    ac = ch.get("accords") or {}
    if ac.get("nb_accords"):
        st.caption(f"Contrôle des accords : {ac.get('corrects', 0)} sur {ac['nb_accords']} collent avec les notes de la chanson.")
    if ch.get("reecrit_copie"):
        st.caption("Garde anti-copie : la mélodie ressemblait trop à une pièce étudiée, elle a été réécrite.")
    for c in ch.get("critique") or []:
        st.caption("Autocritique : " + c)

    ids = [s["id"] for s in plan["sections"]]
    occ_ui = occurrences(plan)
    ids_o = [o["cle"] for o in occ_ui]
    noms_o = {o["cle"]: f"{o['nom']} (mesures {o['debut_m']}–{o['fin_m']})" for o in occ_ui}
    noms = {s["id"]: f"{s['nom']} ({s['id']})" for s in plan["sections"]}
    uid = ch.get("uid", "x")

    with st.expander("➕ Ajouter un instrument à la chanson"):
        st.caption("Miley écrit une nouvelle ligne pour cet instrument, accordée à la mélodie et à la structure (un appel à Claude). "
                   "Les instruments « couleur » (violon, cuivres, cordes…) sont placés surtout dans les refrains.")
        n_voix = len(ch["voix"])
        if n_voix >= MAX_VOIX:
            st.info(f"Maximum atteint : {MAX_VOIX} instruments.")
        else:
            e1, e2 = st.columns(2)
            with e1:
                nouvel = st.selectbox("Instrument", INSTR_VOIX, key=f"ch_add_i{uid}")
            with e2:
                role_n = st.selectbox("Rôle", [r for r in ROLES if r != "mélodie"], index=1, key=f"ch_add_r{uid}")
            idee = st.text_input("Idée (facultatif)", key=f"ch_add_d{uid}", placeholder="ex : petites réponses entre les phrases")
            if st.button("Composer et ajouter cette voix", key=f"ch_add_go{uid}"):
                try:
                    with st.spinner(f"Miley écrit la voix de {nouvel}…"):
                        ajouter_voix(client, modele, ch, nouvel, role_n, idee)
                    st.session_state.pop("chanson_audio", None)
                    st.rerun()
                except Exception as e:
                    if type(e).__name__ in ("RerunException", "StopException"):
                        raise
                    st.error(f"Ajout impossible : {e}")

    with st.expander("🧩 Réorganiser la forme de la chanson", expanded=False):
        st.caption("Changez l'ordre des passages, répétez un refrain, retirez un couplet… Les sections déjà écrites ne changent pas : chaque instrument est simplement remis dans le nouvel ordre "
                   "(aucun appel à Claude, donc aucun crédit). Les silences, fondus et montées réglés par numéro de mesure sont remis à zéro.")
        cle_f = f"ch_forme_{uid}"
        if cle_f not in st.session_state or not isinstance(st.session_state[cle_f], list):
            st.session_state[cle_f] = list(plan["ordre"])
        liste_f = st.session_state[cle_f]
        ids_f = [s_["id"] for s_ in plan["sections"]]
        nom_f = {s_["id"]: f"{s_['nom']} ({s_['mesures']} mes.)" for s_ in plan["sections"]}
        vf = int(st.session_state.get(cle_f + "_v", 0))
        nouvelle = []
        for n_, sid_f in enumerate(liste_f):
            nouvelle.append(st.selectbox(f"Passage {n_ + 1}", ids_f, index=ids_f.index(sid_f) if sid_f in ids_f else 0, format_func=lambda i: nom_f[i], key=f"{cle_f}_{vf}_{n_}"))
        st.session_state[cle_f] = nouvelle
        par_f = {s_["id"]: s_["mesures"] for s_ in plan["sections"]}
        tot_f = sum(par_f[i] for i in nouvelle)
        st.caption(f"Total : {tot_f} mesures (≈ {minutes_de(tot_f, ch['tempo'], ch['mesure']):.1f} min). Maximum : {MAX_MESURES} mesures et 4 minutes.")
        f1, f2, f3 = st.columns(3)
        with f1:
            if st.button("➕ Passage", key=f"{cle_f}_add"):
                st.session_state[cle_f] = nouvelle + [nouvelle[-1]]
                st.session_state[cle_f + "_v"] = vf + 1
                st.rerun()
        with f2:
            if st.button("➖ Dernier passage", key=f"{cle_f}_del", disabled=len(nouvelle) <= 2):
                st.session_state[cle_f] = nouvelle[:-1]
                st.session_state[cle_f + "_v"] = vf + 1
                st.rerun()
        with f3:
            if st.button("↩️ Forme d'origine", key=f"{cle_f}_orig", disabled=not ch.get("ordre_origine")):
                st.session_state[cle_f] = list(ch.get("ordre_origine") or plan["ordre"])
                st.session_state[cle_f + "_v"] = vf + 1
                st.session_state[cle_f + "_rev"] = True
                st.rerun()
        _o, err_f = verifier_forme(ch, nouvelle)
        if err_f:
            st.warning(err_f)
        if st.button("✅ Appliquer cette forme", key=f"{cle_f}_go", disabled=bool(err_f) or nouvelle == list(plan["ordre"])):
            try:
                raz_f = reorganiser_forme(ch, nouvelle)
                if raz_f:
                    st.session_state["ch_forme_info"] = "Remis à zéro (les mesures ont changé) : " + ", ".join(raz_f[:8])
                st.session_state.pop("chanson_audio", None)
                st.session_state.pop(cle_f, None)
                st.session_state[cle_f + "_v"] = vf + 1
                st.rerun()
            except ValueError as e_f:
                st.error(f"Réorganisation impossible : {e_f}")
        if st.session_state.get("ch_forme_info"):
            st.info(st.session_state["ch_forme_info"])

    instantane_initial(ch)
    base = reglages_depart(ch)
    uid_r = f"{uid}r{ch.get('rvers', 0)}"
    st.markdown("### 🎚️ Réglages des instruments")
    st.caption("Touchez un instrument pour déplier ses réglages (volume, remplacement, présence par section, kit, silences, fondus…).")
    with st.container():
        st.caption("Modifiez puis cliquez sur « Jouer la chanson » : la mélodie reste la même, seuls l'instrument, le volume et la présence changent. "
                   "Un instrument ne peut être coupé que là où il joue ; pour l'ajouter ailleurs, utilisez « Ajouter un instrument ».")
        regl = {"voix": []}
        par_m_ui = {s_["id"]: s_["mesures"] for s_ in plan["sections"]}
        repere, pos_m = [], 1
        for sid_ in plan["ordre"]:
            repere.append(f"{noms.get(sid_, sid_)} : mesures {pos_m} à {pos_m + par_m_ui[sid_] - 1}")
            pos_m += par_m_ui[sid_]
        total_m = pos_m - 1
        mb_ui = _mesure_en_croches(ch["mesure"]) / 2.0
        st.caption("Repères pour les silences et les fondus — " + " · ".join(repere))
        for k, (v, r) in enumerate(zip(ch["voix"], base["voix"])):
            if not v["ok"]:
                regl["voix"].append(r)
                continue
            with st.expander(f"🎛️ {'Base : ' if not k else ''}{v['instrument']} — {v['role']}", expanded=False):
                a1, a2, a3 = st.columns(3)
                with a1:
                    liste = INSTR_VOIX if k else [x for x in LEADS if x in INSTR_VOIX]
                    instr = st.selectbox("Instrument", liste, index=liste.index(r["instrument"]) if r["instrument"] in liste else 0, key=f"ch_i{uid_r}_{k}")
                with a2:
                    tims = timbres_de(instr)
                    tim = st.selectbox("Timbre", tims, index=tims.index(r["timbre"]) if r["timbre"] in tims else 0, key=f"ch_t{uid_r}_{k}_{instr}")
                with a3:
                    vol = int(ap._nb(st, "Volume (%)", 0, 150, r["volume"], 5, key=f"ch_v{uid_r}_{k}"))
                joue = ids_o if not k else st.multiselect("Joue dans", ids_o, default=(_developper(r["joue"], plan) if r.get("joue") else ids_o), format_func=lambda i: noms_o[i], key=f"ch_j{uid_r}_{k}",
                                                          help="Choisissez les passages précis : couplet 1, couplet 2, refrain 1, refrain 2…")
                red = st.multiselect("Volume réduit dans", ids_o, default=_developper(r["reduit"], plan),
                                     format_func=lambda i: noms_o[i], key=f"ch_r{uid_r}_{k}")
                pct = 50
                if red:
                    pct = int(ap._nb(st, "Réduction dans ces sections (%)", 5, 100, 50, 5, key=f"ch_rp{uid_r}_{k}",
                                     help="5 % = à peine plus discret ; 50 % = moitié moins fort ; 100 % = silence."))
                aug = st.multiselect("Volume augmenté dans", [i for i in ids_o if i not in red], default=_developper(r.get("augmente"), plan), format_func=lambda i: noms_o[i], key=f"ch_au{uid_r}_{k}",
                                     help="Ex : le piano plus présent dans les refrains.")
                pct_a = 30
                if aug:
                    pct_a = int(ap._nb(st, "Augmentation dans ces sections (%)", 5, 100, 30, 5, key=f"ch_aup{uid_r}_{k}",
                                       help="30 % = un peu plus fort ; 100 % = deux fois plus fort."))
                entree = {"instrument": instr, "timbre": tim, "volume": vol, "joue": list(joue), "reduit": list(red), "reduit_pct": pct,
                          "augmente": list(aug), "augmente_pct": pct_a}
                mv_k = ch.get("mixv", 0)
                kits_i = kits_de(instr)
                kit_cur = r.get("kit") if (kits_i and instr == v["instrument"] and kit_de(instr, r.get("kit"))) else None
                if kits_i:
                    noms_k = ["(aucun)"] + [x_["nom"] for x_ in kits_i]
                    kc1, kc2 = st.columns([3, 1])
                    with kc1:
                        kit_ch = st.selectbox(f"Kit de son ({len(kits_i)} au choix)", noms_k, index=noms_k.index(kit_cur) if kit_cur in noms_k else 0, key=f"ch_kit{uid_r}_{k}_{mv_k}",
                                              help="Un kit = un son de base + un traitement (réverbération, brillance, égaliseur, compression). Choisissez puis cliquez sur « Appliquer » : "
                                                   "le kit règle le son, la réverbération, le chorus, la brillance, l'égaliseur et la compression de cet instrument (vous pouvez ensuite les affiner). "
                                                   "« (aucun) » + Appliquer retire le kit. Un kit avec compression ou égaliseur demande un rendu séparé (3 instruments traités au plus).")
                    with kc2:
                        st.button("Appliquer", key=f"ch_kita{uid_r}_{k}", on_click=_cb_kit, args=(ch, k, kit_ch, instr))
                    if kit_cur:
                        st.caption(f"Kit actif : {kit_cur}")
                entree["kit"] = kit_cur
                entree["respirations"] = st.checkbox("🌬️ Respirations (ligne chantée : phrases de 2 mesures, silences avant les sections)", value=bool(r.get("respirations")), key=f"ch_rsp{uid_r}_{k}",
                                                     help="Pour une voix ou un instrument qui chante la mélodie : raccourcit la fin de chaque phrase de 2 mesures d'une croche et laisse un blanc avant chaque nouvelle section "
                                                          "(un peu plus long avant un refrain). Les notes de la partition ne sont pas modifiées, seulement leur durée au moment de jouer.")
                if instr == "Voix (chant)":
                    entree["expression"] = st.checkbox("🎙️ Expression de la voix (vibrato, souffle, glissés)", value=bool(r.get("expression")), key=f"ch_expr{uid_r}_{k}",
                                                       help="Vibrato léger sur les notes tenues, volume qui monte vers la note haute de chaque phrase puis redescend, attaque de phrase légèrement glissée et fin qui retombe. "
                                                            "Les notes ne changent pas ; effet audible avec les vrais sons (SoundFont) et dans le fichier MIDI.")
                entree["compression"] = int(ap._nb(st, "Compression (0 = aucune)", 0, 100, int(r.get("compression", 0)), 5, key=f"ch_cp{uid_r}_{k}_{mv_k}",
                                                   help="Réduit l'écart entre notes fortes et faibles : son plus régulier et plus présent (utile sur un piano). "
                                                        "Appliquée après la composition, au moment de « Jouer la chanson ». 30 à 50 = doux ; au-delà, le son s'écrase. "
                                                        "Avec les sons réalistes, chaque instrument compressé demande un rendu séparé (3 au plus)."))
                mv_ = ch.get("mixv", 0)
                e0 = eq_propre(r.get("eq")) or {}
                if st.checkbox("🎚️ Égaliseur de cet instrument", value=bool(e0), key=f"ch_eqo{uid_r}_{k}_{mv_}",
                               help="Sert à séparer deux instruments qui jouent dans le même registre : couper les graves d'un piano pour laisser la place à la basse, creuser le médium d'une guitare derrière la voix… "
                                    "Appliqué au moment de « Jouer la chanson ». Avec les sons réalistes, chaque instrument traité (compression ou égaliseur) demande un rendu séparé (3 au plus)."):
                    q1, q2 = st.columns(2)
                    with q1:
                        cg_ = int(ap._nb(st, "Couper les graves sous (Hz, 0 = non)", 0, 500, int(e0.get("coupe_graves", 0)), 10, key=f"ch_eqg{uid_r}_{k}_{mv_}"))
                    with q2:
                        ca_ = int(ap._nb(st, "Couper les aigus au-dessus de (Hz, 0 = non)", 0, 20000, int(e0.get("coupe_aigus", 0)), 500, key=f"ch_eqa{uid_r}_{k}_{mv_}"))
                    q3, q4, q5 = st.columns(3)
                    with q3:
                        bg_ = float(ap._nb(st, "Graves (dB)", -9, 9, int(e0.get("grave", 0)), 1, key=f"ch_eqb{uid_r}_{k}_{mv_}"))
                    with q4:
                        bm_ = float(ap._nb(st, "Médiums (dB)", -9, 9, int(e0.get("medium", 0)), 1, key=f"ch_eqm{uid_r}_{k}_{mv_}"))
                    with q5:
                        bh_ = float(ap._nb(st, "Aigus (dB)", -9, 9, int(e0.get("aigu", 0)), 1, key=f"ch_eqh{uid_r}_{k}_{mv_}"))
                    entree["eq"] = eq_propre({"coupe_graves": cg_, "coupe_aigus": ca_, "grave": bg_, "medium": bm_, "aigu": bh_})
                m0 = r.get("mix") or mix_defaut(v["role"], v["instrument"], v.get("timbre"))
                st.caption("Mixage (SoundFont) : 0 à 100")
                x1, x2, x3 = st.columns(3)
                with x1:
                    rv = int(ap._nb(st, "Réverbération", 0, 100, m0["reverb"], 5, key=f"ch_mr{uid_r}_{k}_{mv_}"))
                with x2:
                    cr = int(ap._nb(st, "Chorus", 0, 100, m0["chorus"], 5, key=f"ch_mc{uid_r}_{k}_{mv_}"))
                with x3:
                    br = int(ap._nb(st, "Brillance (50 = neutre)", 0, 100, m0["brillance"], 5, key=f"ch_mb{uid_r}_{k}_{mv_}"))
                entree["mix"] = {"reverb": rv, "chorus": cr, "brillance": br, "attaque": m0.get("attaque", 50)}
                sil_, fd_ = _ui_silences_fondus(st, uid_r, f"{k}_{mv_}", total_m, ch["tempo"], mb_ui, r.get("silences"), r.get("fondus"))
                if sil_:
                    entree["silences"] = sil_
                if fd_:
                    entree["fondus"] = fd_
                d0 = r.get("doublure")
                liste_d = ["— aucune —"] + INSTR_VOIX
                d_i = st.selectbox("Doubler avec (mêmes notes, autre son)", liste_d, index=liste_d.index(d0["instrument"]) if d0 and d0["instrument"] in liste_d else 0,
                                   key=f"ch_di{uid_r}_{k}_{mv_}")
                if d_i != "— aucune —":
                    y1, y2, y3 = st.columns(3)
                    with y1:
                        tims_d = timbres_de(d_i)
                        d_t = st.selectbox("Timbre de la doublure", tims_d, index=tims_d.index(d0["timbre"]) if d0 and d0["instrument"] == d_i and d0["timbre"] in tims_d else 0,
                                           key=f"ch_dt{uid_r}_{k}_{d_i}_{mv_}")
                    with y2:
                        d_v = int(ap._nb(st, "Volume de la doublure (%)", 0, 150, d0["volume"] if d0 else 60, 5, key=f"ch_dv{uid_r}_{k}_{mv_}"))
                    with y3:
                        d_o = st.selectbox("Octave", list(OCTAVES_DOUBLURE), index=list(OCTAVES_DOUBLURE).index(d0["octave"]) if d0 else 1,
                                           format_func=lambda o: {-12: "plus grave", 0: "identique", 12: "plus aigu"}[o], key=f"ch_do{uid_r}_{k}_{mv_}")
                    entree["doublure"] = {"instrument": d_i, "timbre": d_t, "volume": d_v, "octave": d_o}
                    d_p = st.multiselect("Ajouter cet instrument dans les passages (vide = partout où l'instrument joue)", ids_o,
                                         default=_developper((d0 or {}).get("passages"), plan), format_func=lambda i: noms_o[i],
                                         key=f"ch_dp{uid_r}_{k}_{mv_}",
                                         help="Ex : ajouter un violon seulement au Refrain 2, en plus de l'instrument choisi.")
                    if d_p:
                        entree["doublure"]["passages"] = d_p
                rs = st.multiselect("Remplacer cet instrument dans les passages", ids_o, default=_developper((r.get("remplace") or {}).get("sections"), plan), format_func=lambda i: noms_o[i], key=f"ch_rs{uid_r}_{k}",
                                    help="Ex : le piano est remplacé par la guitare dans les couplets seulement. Mêmes notes, autre instrument ; accords et basse automatiques inchangés.")
                if rs:
                    q1, q2 = st.columns(2)
                    with q1:
                        autre_i = st.selectbox("…par", INSTR_VOIX, index=INSTR_VOIX.index("Guitare") if "Guitare" in INSTR_VOIX and instr != "Guitare" else 0,
                                               key=f"ch_ri{uid_r}_{k}")
                    with q2:
                        tims2 = timbres_de(autre_i)
                        autre_t = st.selectbox("Timbre du remplaçant", tims2, key=f"ch_rt{uid_r}_{k}_{autre_i}")
                    entree["remplace"] = {"instrument": autre_i, "timbre": autre_t, "sections": list(rs)}
                if st.checkbox("Séparer en deux parties : main droite (aigu) et main gauche (grave)", False, key=f"ch_sc{uid_r}_{k}",
                               help="Chaque partie peut avoir son volume et son instrument, et s'écouter seule dans « Écouter une partie »."):
                    try:
                        hs_ = sorted(e_[2] for e_ in ap.lire_abc(v["abc"])["events"])
                        pt0 = int(hs_[len(hs_) // 2]) if hs_ else 60
                    except Exception:
                        pt0 = 60
                    z1, z2 = st.columns(2)
                    with z1:
                        pt = int(ap._nb(st, "Note de coupure (MIDI ; 60 = do central)", 24, 96, pt0, 1, key=f"ch_scp{uid_r}_{k}",
                                        help="Les notes à partir de cette hauteur forment la main droite, les plus graves la main gauche. Par défaut : la note médiane de la partie."))
                    with z2:
                        vg = int(ap._nb(st, "Volume de la main gauche (%)", 0, 150, 100, 5, key=f"ch_scv{uid_r}_{k}"))
                    liste_g = ["— même instrument —"] + INSTR_VOIX
                    g_i = st.selectbox("Instrument de la main gauche", liste_g, key=f"ch_sci{uid_r}_{k}")
                    sc_ = {"point": pt, "volume": vg}
                    if g_i != "— même instrument —":
                        tg = timbres_de(g_i)
                        sc_.update({"instrument": g_i, "timbre": st.selectbox("Timbre de la main gauche", tg, key=f"ch_sct{uid_r}_{k}_{g_i}")})
                    entree["scinde"] = sc_
                regl["voix"].append(entree)
        with st.expander("🥁 Batterie et accompagnement", expanded=False):
            arr0 = ap.arrangement_par_defaut(ch["style"])
            b1, b2, b3 = st.columns(3)
            with b1:
                regl["batterie"] = st.checkbox("Batterie", True, key=f"ch_bat2{uid_r}")
            with b2:
                kit0 = kit_defaut(ch, arr0)
                propres = kits_du_style(ch["style"])
                kits = [kit0] + [k_ for k_ in propres if k_ != kit0] + [k_ for k_ in (tous_les_kits() or [arr0["kit"]]) if k_ != kit0 and k_ not in propres]
                regl["kit"] = st.selectbox("Style de batterie", kits, index=0, key=f"ch_kit{uid_r}",
                                           help="Les premiers choix sont les kits du style de la chanson (" + ", ".join(propres[:6]) + "…), puis tous les autres. "
                                                "Le kit proposé varie d'une chanson à l'autre selon le tempo.")
            with b3:
                regl["vol_batterie"] = int(ap._nb(st, "Volume batterie (%)", 0, 150, 100, 5, key=f"ch_vb{uid_r}"))
                regl["batterie_puissante"] = st.checkbox("Batterie puissante", bool(regl.get("batterie_puissante", False)), key=f"ch_bp{uid_r}",
                                                         help="Compression et égaliseur sur la batterie : frappes plus fortes, grosse caisse plus ronde, caisse claire et charleston plus présents.")
            m1, m2, m3 = st.columns(3)
            with m1:
                vk = int(ap._nb(st, "Grosse caisse (%)", 0, 130, 100, 5, key=f"ch_mk{uid_r}"))
            with m2:
                vs = int(ap._nb(st, "Caisse claire / clap (%)", 0, 130, 100, 5, key=f"ch_ms{uid_r}"))
            with m3:
                vh = int(ap._nb(st, "Charlestons (%)", 0, 130, 100, 5, key=f"ch_mh{uid_r}"))
            regl["mix_batterie"] = {"kick": vk / 100.0, "snare": vs / 100.0, "hat": vh / 100.0}
            t1, t2, t3 = st.columns(3)
            with t1:
                regl["tambourin"] = st.checkbox("Tambourin", False, key=f"ch_tamb{uid_r}", help="Sur les temps dans les sections moyennes, en croches dans les refrains.")
            with t2:
                regl["roulement"] = st.checkbox("Roulement de caisse claire avant le refrain", False, key=f"ch_roul{uid_r}",
                                                help="Montée en doubles-croches sur les 2 derniers temps (4/4), à la place du remplissage de toms.")
            with t3:
                regl["break_pont"] = st.checkbox("Silence de batterie au début du pont", False, key=f"ch_brk{uid_r}")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                regl["percussions"] = st.checkbox("Percussions en plus", False, key=f"ch_perc{uid_r}",
                                                  help="Shaker, congas : ajoutés dans les sections moyennes et fortes.")
            with c2:
                regl["nuances"] = st.checkbox("Nuances par section", True, key=f"ch_nuan{uid_r}",
                                              help="Plus doux dans l'intro, plein dans les refrains (selon l'énergie prévue par le plan).")
            with c3:
                regl["basse_auto"] = st.checkbox("Basse automatique", True, key=f"ch_bas2{uid_r}")
            with c4:
                regl["accords_auto"] = st.checkbox("Accords automatiques", True, key=f"ch_acc2{uid_r}")
            regl["compression_globale"] = int(ap._nb(st, "Compression d'ensemble (0 = aucune)", 0, 100, 0, 5, key=f"ch_cg{uid_r}",
                                                     help="Compresse le mélange final : plus de cohésion et de présence. 20 à 40 suffisent en général."))
            if regl["batterie"]:
                st.markdown("**Batterie : silences et fondus**")
                sil_b, fd_b = _ui_silences_fondus(st, uid_r, f"bat_{ch.get('mixv', 0)}", total_m, ch["tempo"], mb_ui,
                                                  base.get("silences_batterie"), base.get("fondus_batterie"))
                if sil_b:
                    regl["silences_batterie"] = sil_b
                if fd_b:
                    regl["fondus_batterie"] = fd_b
            w1, w2, w3 = st.columns(3)
            with w1:
                if (ch.get("plan") or {}).get("batterie_motifs"):
                    regl["batterie_miley"] = st.checkbox("Batterie composée par Miley (un rythme écrit pour chaque section)", True, key=f"ch_bmi{uid_r}",
                                                         help="Décoché : retour aux rythmes automatiques du « Style de batterie » choisi. Le style choisi donne alors les sons (et les rythmes si la case est décochée).")
                regl["variations"] = st.checkbox("Batterie qui varie selon la section", True, key=f"ch_var{uid_r}",
                                                 help="Crash et charleston ouvert au refrain, demi-temps et ride au pont, remplissages en fin de phrase.")
            with w2:
                regl["kick_basse"] = st.checkbox("Grosse caisse calée sur la basse", True, key=f"ch_kb{uid_r}",
                                                 help="La grosse caisse attaque en même temps que la basse écrite.")
                with st.expander("Kick sec et départ de la basse 808 (avancé : l'automatique suffit)"):
                    _lib_k = {"auto": "Automatique (la 808 double le kick)", "chaque": "Sur chaque note 808", "premier": "Première note de chaque mesure", "temps_forts": "Temps forts (1 et 3)",
                              "alterne": "Une note sur deux", "synco": "Contretemps + temps 1", "double": "Double kick, la basse démarre au 2e", "aucun": "Aucun"}
                    _lib_a = {"auto": "Automatique (kick et basse partent ensemble)", "0": "Avec le kick", "1": "Attend 1 temps", "2": "Attend 2 temps"}
                    _lib_s = {"auto": "Automatique", "1": "1 kick", "2": "2 kicks (la basse part sur le 2e)", "3": "3 kicks (la basse part sur le 3e)"}
                    regl["attente_808"] = st.selectbox("La basse 808 démarre…", list(_lib_a), format_func=lambda k_: _lib_a[k_], key=f"ch_a8{uid_r}",
                                                       help="Le kick claque, puis la basse part avec lui ou après 1 ou 2 temps. Sans effet sans kick sec.")
                regl["salve_808"] = st.selectbox("Kicks successifs avant la basse", list(_lib_s), format_func=lambda k_: _lib_s[k_], key=f"ch_s8{uid_r}",
                                                 help="S'il y a 2 ou 3 kicks à la suite, la basse démarre sur le dernier.")
                regl["kick_808"] = st.selectbox("Kick sec sous la basse 808 (drill)", list(_lib_k), format_func=lambda k_: _lib_k[k_], key=f"ch_k8{uid_r}",
                                                help="Claquement de grosse caisse court posé à l'attaque des notes 808. Sans effet s'il n'y a pas de basse 808.")
            with w3:
                regl["vraie_fin"] = st.checkbox("Vraie fin", True, key=f"ch_vf{uid_r}",
                                                help="Ralentissement sur les 2 dernières mesures, accord final tenu, un seul coup de batterie. Appliqué au MIDI et au rendu SoundFont.")
    m1, m2 = st.columns(2)
    with m1:
      if not MODULATION_ACTIVE:
        regl["modulation"] = 0
      else:
        regl["modulation"] = int(st.selectbox("Dernier refrain relevé (modulation)", [0, 1, 2, 3], index=min(3, int(base.get("modulation", 0))), key=f"ch_mod{uid_r}",
                                              format_func=lambda n_: "Non (même tonalité partout)" if n_ == 0 else f"+{n_} demi-ton{'s' if n_ > 1 else ''}" + (" (un ton)" if n_ == 2 else ""),
                                              help="À partir du dernier refrain, tout est relevé (instruments, accords, accord final) jusqu'à la fin : le classique « dernier refrain plus haut ». "
                                                   "S'applique à l'écoute et au MIDI. +2 (un ton) est le choix le plus courant en pop."))
    with m2:
        regl["dernier_refrain_fort"] = st.checkbox("Dernier refrain plus fort", bool(base.get("dernier_refrain_fort", False)), key=f"ch_drf{uid_r}",
                                                   help="Les notes du dernier refrain sont jouées un peu plus fort (environ +12 % de force) pour qu'il soit plus explosif que le premier.")
    regl["montees"] = list(base.get("montees") or [])
    if regl["montees"]:
        regl["montees_actives"] = st.checkbox("Montée en puissance prévue par " + nom + " : " + " ; ".join(
            f"mesure {e['mesure']}" + (f" : +{e['demi_tons']} demi-ton(s)" if e["demi_tons"] else "") + (", plus fort" if e["plus_fort"] else "") + (f", +{e['tempo_plus']} BPM" if e.get("tempo_plus") else "") for e in regl["montees"]) + " (décochez pour écouter sans)",
            True, key=f"ch_mont{uid_r}", help=f"{nom} a choisi ces paliers selon le style et l'ambiance : à partir de la mesure indiquée, tout est relevé du nombre de demi-tons (cumulatif jusqu'à la fin).")
    else:
        regl["montees_actives"] = True
    with st.expander("🔍 Écouter une partie / le groove"):
        noms_sec = {s_["id"]: s_["nom"] for s_ in plan["sections"]}
        o_sec = st.selectbox("Écouter seulement la section", ["Toute la chanson"] + list(noms_sec), format_func=lambda i: i if i == "Toute la chanson" else f"{i} — {noms_sec[i]}", key=f"ch_sec{uid_r}")
        choix_solo = []
        for r_ in regl["voix"]:
            etiq = ([f"{r_['instrument']} (main droite)", f"{r_['instrument']} (main gauche)"] if r_.get("scinde") else [r_["instrument"]])
            choix_solo += [e_ for e_ in etiq if e_ not in choix_solo]
        choix_solo.append("Batterie")
        o_solo = st.multiselect("Écouter seulement ces instruments (plusieurs possibles ; vide = tous)", choix_solo, default=[], key=f"ch_solo{uid_r}",
                                help="Choisissez par exemple le piano et la basse pour les entendre ensemble. Une partie séparée en deux mains apparaît en deux entrées.")
        regl["section"] = None if o_sec == "Toute la chanson" else o_sec
        regl["solo"] = list(o_solo) or None
        regl["swing"] = ap._nb(st, "Swing (0 = droit, 100 = ternaire)", 0, 100, 0, 5, key=f"ch_sw{uid_r}") / 100.0
        regl["humanise"] = ap._nb(st, "Humanisation (légers décalages de temps et de force)", 0, 100, 0, 5, key=f"ch_hu{uid_r}") / 100.0
        st.caption("Le swing et l'humanisation agissent sur le rendu SoundFont et le fichier MIDI, pas sur la synthèse interne.")
    sf_ok = ap.soundfont_disponible()
    sf = st.checkbox("🎹 Sons réalistes (SoundFont, stéréo)", True, key="ch_sf") if sf_ok else False
    if sf_ok:
        banques = ap.soundfonts_installees()
        if len(banques) > 1:
            noms_b = [ap.etiquette_soundfont(b) for b in banques]
            ap.SF_CHOISIE = banques[noms_b.index(st.selectbox("Banque de sons", noms_b, key="ch_banque",
                                                              help="Plusieurs SoundFonts sont installées : comparez-les à l'oreille. La première est la préférée de l'application."))]
        else:
            ap.SF_CHOISIE = None
        if banques:
            st.caption("Banque de sons utilisée : " + ap.etiquette_soundfont(ap.chemin_soundfont() or ""))
    if not sf_ok:
        st.caption("Sons réalistes indisponibles sur ce serveur : synthèse interne (stéréo). Les instruments ajoutés (orgue, clarinette…) "
                   "sonnent alors comme leur instrument voisin.")
    st.markdown("**Réglages de la chanson**")
    bq1, bq2 = st.columns(2)
    with bq1:
        if st.button("💾 Enregistrer ces réglages", key=f"ch_regl_ok{uid_r}",
                     help="Garde avec la chanson tous les réglages ci-dessus (instruments, volumes, kits, silences, fondus, batterie, montées…) : ils seront retrouvés à la réouverture."):
            ch["reglages_sauves"] = _jsonable({k_: v_ for k_, v_ in regl.items() if k_ not in ("section", "solo")})
            st.session_state["ch_regl_msg"] = "✅ Réglages enregistrés avec la chanson."
            st.rerun()
    with bq2:
        if st.button("↩️ Revenir à la version initiale", key=f"ch_regl_init{uid_r}",
                     help="Remet tous les réglages comme à la composition (les notes ne changent pas). Les kits, mix, silences et fondus ajoutés depuis sont retirés."):
            revenir_version_initiale(ch)
            st.session_state.pop("chanson_audio", None)
            st.session_state["ch_regl_msg"] = "↩️ Réglages remis à la version initiale de la composition."
            st.rerun()
    if st.session_state.get("ch_regl_msg"):
        st.success(st.session_state.pop("ch_regl_msg"))
    elif ch.get("reglages_sauves"):
        st.caption("Réglages enregistrés avec cette chanson : ils s'affichent au départ.")
    if st.button("▶️ Jouer la chanson", key="ch_play"):
        try:
            with st.spinner("Synthèse de tous les instruments, cela peut prendre un moment…"):
                rr = rendre_chanson(ch, regl, soundfont=sf)
                _trace_memoire("rendu terminé, avant MP3")
                mp3 = ap.vers_mp3(rr["wav"])
                _trace_memoire("MP3 terminé")
            st.session_state["chanson_audio"] = {"wav": rr["wav"], "mp3": mp3, "midi": rr["midi"], "av": rr["avert"], "source": rr["source"],
                                                 "nom": re.sub(r"[^\w\- ]", "", plan["titre"]).strip() or "chanson", "sig": signature(ch),
                                                 "export": rr.get("export")}
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"Synthèse impossible : {e}")
    res = st.session_state.get("chanson_audio")
    if res and res.get("sig") != signature(ch):
        st.warning("La chanson a été modifiée depuis cette écoute. Cliquez sur « ▶️ Jouer la chanson » pour entendre la version actuelle.")
        res = None
    if res:
        st.caption("Rendu : " + res.get("source", ""))
        for a in res["av"]:
            st.warning(a)
        _mb_l = _mesure_en_croches(ch["mesure"]) / 2.0
        _pt_l = paliers_tempo(plan, _mb_l, regl.get("montees")) if (not regl.get("section") and regl.get("montees_actives", True)) else []
        if regl.get("section"):
            st.audio(res["mp3"] or res["wav"], format="audio/mp3" if res["mp3"] else "audio/wav")
        else:
            lecteur_avec_mesures(st, res["mp3"] or res["wav"], "audio/mpeg" if res["mp3"] else "audio/wav", plan, ch["tempo"], _mb_l, _pt_l)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button("Télécharger en MP3" if res["mp3"] else "Télécharger en WAV", res["mp3"] or res["wav"],
                               file_name=res["nom"] + (".mp3" if res["mp3"] else ".wav"),
                               mime="audio/mpeg" if res["mp3"] else "audio/wav", key="ch_dl")
        with d2:
            st.download_button("Télécharger le MIDI (tous les instruments)", res["midi"], file_name=res["nom"] + ".mid", mime="audio/midi", key="ch_dl_mid")
        if res.get("export"):
            interface_voix_logiciel(st, client, modele, ch, res, nom)

    interface_section(st, client, modele, ch, uid, regl, sf, nom)

    with st.expander("Partitions de chaque instrument (ABC, chanson complète)"):
        for v in ch["voix"]:
            if v["ok"]:
                st.markdown(f"**{v['instrument']}** — {v['role']}")
                st.code(v["abc"], language=None)
        st.download_button("Télécharger la partition complète (tous les instruments, ABC)", partition_complete_abc(ch),
                           file_name=re.sub(r"[^\w\- ]", "", plan["titre"]).strip() + ".abc", mime="text/plain", key="ch_dl_abc")
        if st.button("Envoyer la mélodie principale dans l'éditeur (plus bas)", key="ch_vers_editeur"):
            st.session_state["abc_pending"] = ch["voix"][0]["abc"]
            st.session_state["part_notes"] = "Mélodie principale de la chanson complète chargée depuis l'onglet Chanson."
            st.rerun()

    # ----- discussion sur la chanson entière (tous les instruments)
    st.markdown(f"**💬 Discuter de cette chanson avec {nom}** (elle voit tous les instruments)")
    uid = ch.get("uid", "x")
    cle_d = "ch_dial_" + str(uid)
    dial = st.session_state.setdefault(cle_d, [])
    dial[:] = [m_d for m_d in dial if str(m_d.get("content") or "").strip()]
    for m_d in dial:
        with st.chat_message("user" if m_d["role"] == "user" else "assistant"):
            st.markdown(m_d["content"])
    with st.form("ch_dial_form_" + str(uid), clear_on_submit=True):
        msg = st.text_area("Votre message", key="ch_dial_in_" + str(uid), height=90,
                           placeholder="ex : la basse couvre le piano au refrain ; rends le violon plus discret au couplet ; que joue la guitare au pont ?")
        envoyer = st.form_submit_button("Envoyer")
    if envoyer and msg.strip():
        try:
            with st.spinner(f"{nom} réfléchit…"):
                rep_d = discuter_chanson(client, modele, dial, ch, msg.strip(), nom=nom)
            dial += [{"role": "user", "content": msg.strip()}, {"role": "assistant", "content": rep_d}]
            st.rerun()
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"{nom} n'a pas pu répondre : {e}" + ap.lieu_erreur(e))
    g1, g2 = st.columns(2)
    with g1:
        if dial and dial[-1]["role"] == "assistant" and (revisions_dans(dial[-1]["content"]) or plan_dans(dial[-1]["content"]) or mix_dans(dial[-1]["content"])):
            if st.button("✅ Appliquer les changements proposés", key="ch_dial_appl_" + str(uid),
                         help="Remplace la partie des instruments modifiés ; ensuite, relancez l'écoute."):
                ok_r, ko_r = appliquer_revisions(ch, dial[-1]["content"])
                if ok_r:
                    st.session_state.pop("chanson_audio", None)
                    st.session_state["chanson_vote"] = False
                    st.session_state["ch_modif_msg"] = "Changements appliqués à : " + ", ".join(ok_r) + ". Relancez l'écoute."
                for e_r in ko_r:
                    st.warning(e_r)
                if ok_r:
                    st.rerun()
    with g2:
        if dial and st.button("🗑️ Effacer cette discussion", key="ch_dial_eff_" + str(uid)):
            st.session_state[cle_d] = []
            st.rerun()
    if ch.get("_avant"):
        if st.button("↩️ Revenir à la version d'avant la dernière modification", key="ch_annuler_" + str(uid),
                     help="Annule la dernière série de changements appliquée (correction d'après l'auto-critique ou changements proposés) : instruments, durées et mixage."):
            if restaurer_avant(ch):
                st.session_state.pop("chanson_audio", None)
                st.session_state["chanson_vote"] = False
                st.session_state["ch_modif_msg"] = "Version d'avant restaurée. Relancez l'écoute."
                st.rerun()
    if st.session_state.get("ch_modif_msg"):
        st.success(st.session_state.pop("ch_modif_msg"))

    interface_avis(st, ch, cfg, uid)


# ------------------------------------------------------------------ fiche technique (ce que Miley peut vraiment utiliser)

def fiche_technique():
    """Texte exact des capacités techniques de l'atelier, tiré du code : instruments, kits, SoundFont, rendu. Donné à Miley pour qu'elle ne devine pas."""
    sf = ap.chemin_soundfont()
    import os
    import shutil
    lig = ["FICHE TECHNIQUE EXACTE DE TON ATELIER (fiable : générée par le code ; ne la contredis pas)"]
    lig.append("SoundFont : " + (os.path.basename(sf) + " (General MIDI, lue par FluidSynth, réverbération et chorus par défaut de FluidSynth)" if sf and shutil.which("fluidsynth")
               else "indisponible sur ce serveur pour l'instant ; synthèse interne utilisée"))
    lig.append("Rendu : SoundFont stéréo 44,1 kHz, ou synthèse interne stéréo 22 kHz (avec réverbération). Panoramique automatique par instrument "
               "(base au centre, les autres répartis gauche/droite) ; volume par instrument ; nuances par section (intro douce, refrain plein) ; "
               "présence ou volume réduit par section. NOUVEAU : swing, humanisation (SoundFont/MIDI), écoute d'une section seule ou d'un instrument seul.")
    lig.append(f"Limites : {MAX_MESURES} mesures au maximum assemblées, {MAX_UNIQUES} mesures de matière distincte, {MAX_VOIX} instruments (au-delà de 12 pistes en plus de la base, le rendu est fait en deux passes, ce qui est transparent), {ap.MAX_NOTES} notes lues par partition ; "
               "chiffrages ABC courants (4/4, 3/4, 6/8, 12/8…) ; un tempo de départ par chanson, avec en option une ACCÉLÉRATION par paliers (« tempo_plus », 0 à 8 BPM en plus, dans la montée ; sons réalistes et MIDI seulement) et le ralentissement de la fin ; MONTÉE EN PUISSANCE possible, au choix de Miley selon le style (jamais obligatoire) : jusqu'à 4 paliers à partir de la mesure de ton choix (ex. 2e couplet +1 demi-ton, dernier refrain +2 et plus fort), relevant tous les instruments sauf la batterie, les accords et l'accord final (clé \"Chanson\" : {\"montees\": [...]} dans le bloc mix, ou \"montees\" dans le plan) ; l'utilisateur peut aussi régler « dernier refrain relevé / plus fort » à l'écoute ; "
               "tu n'écris ni reprises ni voltas. Triolets : la lecture, le contrôle des durées et le son les gèrent ; tu en écris seulement si l'utilisateur a coché « Autoriser les triolets ».")
    inst = []
    for i in INSTR_VOIX:
        t = timbres_de(i)
        inst.append(f"{i} (" + ", ".join(f"{x or 'standard'}={programme_de(i, x)}" for x in t) + ")")
    lig.append(f"{len(INSTR_VOIX)} instruments (timbre = numéro de programme General MIDI, à partir de 0) : " + " ; ".join(inst))
    lig.append("PRODUCTION : sons synthé disponibles = « Synthé (lead) » (Carré=80, Scie=81), « Synthé (nappe) » (Pad chaud=89, Pad aérien=94), « Basse synthé » (38, 39, Carrée=87 ; timbres « 808 » (ronde, la plus polyvalente), « 808 électrique » (mordante), « 808 douce », « 808 sub » (très grave, trap lourd), « 808 grime » (agressive et métallique, drill UK), « 808 courte » (notes sèches et percutantes, afro-drill), « 808 glissante » (glissés longs et fréquents) = vraies basses 808 pour drill, trap, mbalax moderne ; choisis-en UN seul par chanson), "
               "« Cordes synthé » (50, 51), « Boîte à musique » (10, célesta 8, glockenspiel 9), « Cloches », « Guitare électrique » (Claire=27, Saturée=29, Distorsion=30). "
               "Par instrument : réverbération, chorus et brillance (0 à 100, SoundFont seulement) et une DOUBLURE (mêmes notes, autre son, octave -12/0/+12, volume propre). "
               "Il y a un ÉGALISEUR par instrument (coupe-graves, coupe-aigus, 3 bandes en dB : clé \"egaliseur\" dans « mix » ou dans la voix) et un COMPRESSEUR par instrument (clé \"compression\", de 0 à 100, dans « mix » ; avec la SoundFont, 3 instruments traités au plus, choisis les plus utiles ; la batterie n'a qu'une compression d'ensemble réglée par l'utilisateur, pas par toi) : "
               "sépare les registres d'abord par le choix des instruments et de leur tessiture, puis affine à l'égaliseur et à la brillance. "
               "L'utilisateur peut écouter un instrument seul ou une section, et note chaque chanson (ses avis te sont transmis comme « ce qui a plu » et « ce qui est à éviter »).")
    lig.append("SILENCES ET FONDUS : sur N'IMPORTE QUELLE mesure de la chanson, pour chaque instrument ET pour la batterie. Un arrêt net de la batterie en plein refrain est donc POSSIBLE : "
               "\"silences\": [[mesure, de_secondes, à_secondes]] (secondes depuis le début de la mesure ; ex. [20, 0, 4] = silence pendant toute la mesure 20 en 4/4 à 60 BPM) et \"fondus\" (in/out). "
               "Pour la batterie : bloc ```mix avec la clé \"Batterie\" : {\"silences\": [...], \"fondus\": [...]} dans la discussion sur la chanson, ou \"silences_batterie\" dans le plan. Mesures numérotées de 1 à la fin de la chanson entière (reprises comprises) ; 5 silences et 3 fondus au plus par instrument.")
    lig.append("Batterie : " + str(len(tous_les_kits())) + " « kits » = " + ", ".join(tous_les_kits()) + ". ATTENTION : un kit est un MOTIF RYTHMIQUE (quels coups, à quels temps), pas un jeu de "
               "sons : avec la SoundFont, tous utilisent le même kit General MIDI standard (canal 9, programme 0). Il n'y a donc pas de vrai kit 808/trap côté SoundFont ; "
               "en synthèse interne, les sons sont synthétisés pour chaque coup.")
    lig.append("Kits de batterie par style (le kit d'une chanson est tiré parmi ceux qui vont avec son tempo) : " +
               " ; ".join(f"{st_} = " + ", ".join(kits_du_style(st_)[:10]) + (f" (+ {len(kits_du_style(st_)) - 10} variantes numérotées)" if len(kits_du_style(st_)) > 10 else "")
                          for st_ in KITS_PAR_STYLE) + ".")
    lig.append("Batterie, détail : coups disponibles = grosse caisse, caisse claire, charleston fermé et ouvert, rimshot (side stick), clap, tambourin, toms, ride, crash, shaker, "
               "congas, cloche de vache. Kits pop : « Pop », « Pop dansante (four on the floor) » (grosse caisse sur tous les temps, clap sur 2 et 4, charleston ouvert sur les contretemps, "
               "tambourin), « Pop backbeat (couplets) », « Pop half-time (power ballad) » (caisse claire seulement au temps 3), « Ska / calypso » (contretemps). "
               "Batterie vivante (réglages « Batterie qui varie selon la section », « Grosse caisse calée sur la basse », « Vraie fin », actifs par défaut) : crash toutes les 4 mesures et charleston ouvert au refrain, "
               "demi-temps avec ride au pont, remplissages de fin de phrase (4 et 8 mesures), grosse caisse qui suit les attaques de la basse écrite, "
               "fin avec ralentissement sur les 2 dernières mesures, accord final tenu de la tonalité et un seul coup de batterie. "
               "Transitions automatiques : batterie plus douce dans l'intro (rimshot à la place de la caisse claire), remplissage de toms avant une section plus forte ou un refrain, crash sur le premier temps "
               "quand l'énergie monte. Options de l'utilisateur : roulement de caisse claire en doubles-croches avant le refrain, silence de batterie au début du pont, tambourin, percussions, "
               "volume séparé grosse caisse / caisse claire / charlestons. Les charlestons s'écrivent en croches ou doubles-croches (pas de triolets). Les vélocités sont réglées par motif, "
               "sans notes fantômes.")
    lig.append("Notes de percussion (General MIDI, identiques pour tous les kits) : " + ", ".join(f"{k}={v}" for k, v in NOTES_PERC.items()) + ". Pas de snap ni de charleston roulé dédiés.")
    return "\n".join(lig)


# ------------------------------------------------------------------ discussion générale avec Miley

def _parts_dispo(st, cfg):
    """Empreintes des partitions transcrites du dépôt privé (mémorisées 2 minutes pour ne pas interroger GitHub à chaque message). Vide si indisponible."""
    mem = st.session_state.get("ch_parts_dispo")      # clé propre à cet onglet : « parts_dispo » est déjà utilisée par l'Atelier avec une autre forme (ensemble de empreintes)
    t0, vus = mem if isinstance(mem, tuple) and len(mem) == 2 else (0, None)
    if vus is not None and time.time() - t0 < 120:
        return vus
    vus = set()
    if cfg:
        try:
            vus = set(ap.part_lister(*cfg))
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
    st.session_state["ch_parts_dispo"] = (time.time(), vus)
    return vus


def choix_long(st, titre, options, cle, tous=False):
    """Choix multiple pour des TEXTES LONGS : une case à cocher par texte (le texte passe à la ligne, donc se lit en entier sur téléphone) ;
    un menu déroulant coupe les phrases longues sur une seule ligne. Retourne la liste des textes cochés."""
    st.markdown(f"**{titre}**")
    return [o for i, o in enumerate(options) if st.checkbox(str(o), value=tous, key=f"{cle}_{i}_{abs(hash(str(o))) % 100000}")]


def interface_discussion(st, client, modele, nom="Miley"):
    """Onglet « Discuter avec Miley » : conversation libre sur son travail ; l'utilisateur donne des consignes, Miley dit ce dont elle a besoin ;
    ce qui est validé est enregistré dans la bibliothèque et ajouté à toutes les compositions suivantes."""
    cfg = ap.config_bibliotheque(st)
    st.caption(f"Parlez à {nom} de son travail en général : méthode, styles, structure, ce que vous aimez ou voulez éviter. {nom} peut dire ce dont elle a besoin. "
               "Vous choisissez ensuite ce qu'elle retient : ces consignes seront appliquées à ses prochaines compositions.")
    if not cfg:
        st.info("Pour que les consignes soient gardées, la bibliothèque doit être configurée (dépôt GitHub privé). La discussion reste possible, mais rien ne sera enregistré.")
    bib = None
    if cfg:
        try:
            if st.session_state.get("bib") is None:
                st.session_state["bib"] = ap.bib_charger(*cfg)[0]
            bib = st.session_state["bib"]
        except ap.BibliothequeErreur as e:
            st.error(str(e))
    prefs = ap.preferences_de(bib) or {}
    orient, besoins = list(prefs.get("orientations") or []), list(prefs.get("besoins") or [])

    if st.session_state.get("dg_message"):
        st.success(st.session_state.pop("dg_message"))
    with st.expander(f"📌 Consignes retenues ({len(orient)}) et besoins de {nom} ({len(besoins)})", expanded=bool(orient or besoins)):
        st.markdown("**Vos consignes** (appliquées à chaque composition quand elles concernent le style demandé)")
        if orient:
            retirer = choix_long(st, "Cochez les consignes à retirer", orient, "dg_retirer_o")
            if retirer and st.button("Retirer les consignes choisies", key="dg_retirer_o_go"):
                try:
                    st.session_state["bib"] = ap.bib_regler_consignes(*cfg, orientations=[x for x in orient if x not in retirer])
                    st.rerun()
                except ap.BibliothequeErreur as e:
                    st.error(str(e))
        else:
            st.caption("Aucune consigne pour l'instant.")
        n_dg = st.session_state.get("dg_n", 0)
        direct = st.text_input("Ajouter une consigne directement", key=f"dg_direct_{n_dg}", disabled=not cfg,
                               placeholder="ex : Pour le rap, garder une mélodie minimale et laisser des silences pour la voix")
        if st.button("Ajouter cette consigne", key="dg_direct_go", disabled=not cfg) and direct.strip():
            try:
                st.session_state["bib"] = ap.bib_regler_consignes(*cfg, orientations=ap.fusionner_listes(orient, [direct]))
                st.session_state["dg_n"] = n_dg + 1
                st.session_state["dg_message"] = "Consigne ajoutée : elle sera appliquée aux prochaines compositions."
                st.rerun()
            except ap.BibliothequeErreur as e:
                st.error(str(e))
        st.markdown(f"**Besoins exprimés par {nom}** (ce qu'elle voudrait pour mieux composer)")
        if besoins:
            regles = choix_long(st, "Cochez les besoins réglés ou à retirer", besoins, "dg_retirer_b")
            if regles and st.button("Retirer ces besoins", key="dg_retirer_b_go"):
                try:
                    st.session_state["bib"] = ap.bib_regler_consignes(*cfg, besoins=[x for x in besoins if x not in regles])
                    st.rerun()
                except ap.BibliothequeErreur as e:
                    st.error(str(e))
        else:
            st.caption("Aucun besoin exprimé pour l'instant : demandez-lui ce dont elle aurait besoin.")

    with st.expander("🔧 Fiche technique de Miley (ce qu'elle sait de son atelier)"):
        st.caption("Texte généré par le code et transmis à Miley dans cette discussion. Vous y trouvez la SoundFont, la liste des instruments et des kits : "
                   "vous pouvez le lire pour répondre à ses besoins techniques.")
        st.code(fiche_technique(), language=None)

    hist = st.session_state.setdefault("dg_hist", [])
    for m in hist:
        st.markdown(("**Vous :** " if m["role"] == "user" else f"**{nom} :** ") + m["content"])
    n_msg = st.session_state.get("dg_msg_n", 0)
    msg = st.text_area("Votre message", key=f"dg_msg_{n_msg}", height=160,
                       placeholder=f"ex : Demande à {nom} ce dont elle a besoin pour mieux composer du rap, ou donne-lui une consigne sur la structure des chansons.")
    b1, b2, b3 = st.columns(3)
    with b1:
        envoyer = st.button("Envoyer", key="dg_envoyer")
    with b2:
        retenir = st.button("Que retiens-tu ?", key="dg_retenir", disabled=not hist)
    with b3:
        effacer = st.button("Effacer la discussion", key="dg_effacer", disabled=not hist)
    if effacer:
        st.session_state["dg_hist"] = []
        st.session_state.pop("dg_prop", None)
        st.rerun()
    if envoyer and msg.strip():
        try:
            with st.spinner(f"{nom} réfléchit…"):
                rep = ap.discuter_generale(client, modele, hist, msg.strip(), ap.contexte_miley(bib, st.session_state.get("chanson"), _parts_dispo(st, cfg)) + "\n\n" + fiche_technique())
            hist += [{"role": "user", "content": msg.strip()}, {"role": "assistant", "content": rep}]
            st.session_state["dg_msg_n"] = n_msg + 1
            st.session_state.pop("dg_prop", None)
            st.rerun()
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"Discussion impossible : {e}" + ap.lieu_erreur(e))
    if retenir:
        try:
            with st.spinner(f"{nom} résume ce qu'elle retient…"):
                st.session_state["dg_prop"] = ap.propositions_generales(client, modele, hist)
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"Résumé impossible : {e}")
    prop = st.session_state.get("dg_prop")
    if prop is not None:
        if not prop:
            st.info("Rien de précis à retenir pour l'instant : continuez la discussion.")
        else:
            choix = {}
            for cle, titre in (("orientations", "Consignes à retenir"), ("besoins", f"Besoins de {nom}")):
                if prop.get(cle):
                    sel = choix_long(st, titre + " (décochez ce que vous ne voulez pas garder)", prop[cle], f"dg_sel_{cle}", tous=True)
                    if sel:
                        choix[cle] = sel
            if choix and st.button("✅ Enregistrer", key="dg_enregistrer", disabled=not cfg):
                try:
                    st.session_state["bib"] = ap.bib_regler_consignes(
                        *cfg, orientations=ap.fusionner_listes(orient, choix.get("orientations")) if choix.get("orientations") else None,
                        besoins=ap.fusionner_listes(besoins, choix.get("besoins"), 15) if choix.get("besoins") else None)
                    st.session_state.pop("dg_prop", None)
                    st.session_state["dg_hist"] = []
                    st.session_state["dg_message"] = f"Enregistré : {nom} appliquera ces consignes dans ses prochaines compositions."
                    st.rerun()
                except ap.BibliothequeErreur as e:
                    st.error(str(e))
