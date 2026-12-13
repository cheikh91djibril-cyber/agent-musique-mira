"""Chanson complète de Miley : plan (sections), une voix par instrument, assemblage, écoute, apprentissage.

Ce module s'appuie sur atelier_partition.py (lecture ABC, synthèse, bibliothèque). Il est chargé seulement quand on ouvre
l'onglet « Chanson complète » de Miley.

Principe : on compose UNE FOIS la matière de chaque section (intro, couplet, refrain, pont…) pour chaque instrument, puis on assemble
la chanson dans l'ordre voulu (couplet, refrain, couplet, refrain, pont, refrain…). Ça limite le nombre d'appels à Claude et garantit que
le refrain revient à l'identique.
"""
import hashlib
import json
import re
import time

import numpy as np

import atelier_partition as ap

MAX_MESURES = 150           # longueur maximale de la chanson assemblée (en mesures : environ 4 minutes à 140 BPM en 4/4)
MAX_UNIQUES = 48            # matière musicale distincte maximale (en mesures)
MAX_VOIX = 10
ROLES = ("mélodie", "contre-chant", "harmonie", "ostinato", "nappe", "basse")
# Instruments supplémentaires : joués avec leur vrai son par la SoundFont (programme General MIDI) ; sans SoundFont, la synthèse interne
# utilise l'instrument le plus proche (repli) : le rendu est alors approximatif.
GM_PLUS = {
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
BASES = ("Piano", "Guitare")   # la mélodie centrale (la « base ») est tenue par le piano et/ou la guitare
COULEUR = {"Violon", "Flûte", "Saxophone", "Trompette", "Chœur", "Cordes (nappe)", "Harpe", "Clarinette", "Hautbois", "Trombone", "Cor",
           "Cuivres (ensemble)", "Violoncelle", "Accordéon", "Synthé (lead)", "Cloches"}   # instruments rarement présents du début à la fin
VOLUME_ROLE = {"mélodie": 1.0, "contre-chant": 0.8, "harmonie": 0.7, "ostinato": 0.7, "nappe": 0.55, "basse": 0.9}
CONSIGNE_ROLE = {
    "contre-chant": "un CONTRE-CHANT : il COMPLÈTE la mélodie sans la doubler (notes plus longues quand la mélodie est active, courtes réponses quand elle tient).",
    "harmonie": "une voix d'HARMONIE : tierces ou sixtes sous ou sur la mélodie, ou notes des accords en valeurs régulières ; jamais à l'unisson.",
    "ostinato": "un OSTINATO : une petite cellule rythmique et mélodique répétée, qui suit les accords de chaque section.",
    "nappe": "une NAPPE : notes longues (une ou deux par mesure) qui tiennent les notes des accords, très peu de mouvement.",
    "basse": "une LIGNE DE BASSE : fondamentales et quintes des accords avec un rythme porteur, dans le grave (de C,, à C, environ).",
    "mélodie": "une seconde MÉLODIE qui dialogue avec la première (appel et réponse).",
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
            ("Guitare" if base == "Piano" else "Piano", None, "harmonie"),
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
        act = [i for i in s.get("actives", []) if i in tous] or list(tous)
        if voix[0]["instrument"] not in act:
            act.insert(0, voix[0]["instrument"])
        s["actives"] = act
    total = sum(s["mesures"] for s in secs) or 1
    for v in voix[1:]:
        if v["instrument"] not in COULEUR:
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
    return plan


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
            voix.append({"instrument": instr, "timbre": timbre_ok(instr, v.get("timbre")), "role": role,
                         "description": str(v.get("description") or "")[:200]})
    if voix:
        if voix[0]["role"] != "mélodie":
            voix[0]["role"] = "mélodie"
        if voix[0]["instrument"] not in BASES:      # la base de la chanson : piano et/ou guitare
            voix[0]["instrument"], voix[0]["timbre"] = "Piano", timbre_ok("Piano", None)
        for v, brut in zip(voix, [x for x in p.get("voix") if isinstance(x, dict) and x.get("instrument") in INSTR_VOIX and x.get("role") in ROLES]):
            v["reduit"] = [str(i) for i in (brut.get("reduit_dans") or []) if isinstance(i, (str, int))]
        out["voix"] = voix
    if isinstance(p.get("titre"), str) and p["titre"].strip():
        out["titre"] = re.sub(r"[\r\n]+", " ", p["titre"].strip())[:60]
    if isinstance(p.get("tonalite"), str) and p["tonalite"].strip() in ap.TONALITES:
        out["tonalite"] = p["tonalite"].strip()
    if isinstance(p.get("explication"), str) and p["explication"].strip():
        out["explication"] = p["explication"].strip()[:400]
    for v in out["voix"]:
        v["timbre"] = timbre_ok(v["instrument"], v.get("timbre"))
    ids = {s["id"] for s in out["sections"]}
    for v in out["voix"]:
        v["reduit"] = [i for i in v.get("reduit", []) if i in ids]
    return normaliser_presence(out)


TEMPOS_STYLE = [("trap", 140), ("coupé", 125), ("amapiano", 112), ("funk", 105), ("dancehall", 100), ("reggaeton", 95), ("rap", 92), ("hip", 92),
                ("r&b", 88), ("ballade", 70), ("pop", 110), ("rock", 120), ("jazz", 110), ("afro", 105), ("mbalax", 110), ("reggae", 80)]


def tempo_par_defaut(style):
    st_ = str(style).lower()
    return next((t for k, t in TEMPOS_STYLE if k in st_), 100)


def choisir_tempo(client, modele, style, ambiance, mesure, consignes=""):
    """Tempo (battements par minute) choisi par Miley selon le style, l'ambiance et les consignes de l'utilisateur ; valeur de repli si la réponse est inutilisable."""
    defaut = tempo_par_defaut(style)
    try:
        rep = client.messages.create(model=modele, max_tokens=300, messages=[{"role": "user", "content":
            f"Choisis le tempo (battements par minute, noire) le plus juste pour une chanson de style « {style} », mesure {mesure}, ambiance : {ambiance or 'libre'}."
            + (f"\nConsignes de l'utilisateur à respecter (si elles fixent un tempo, suis-les) :\n{consignes[:1500]}" if consignes else "")
            + "\nRéponds uniquement par un nombre entier entre 50 et 200."}])
        m = re.search(r"\d{2,3}", ap._texte(rep))
        return max(50, min(200, int(m.group(0)))) if m else defaut
    except Exception as e:
        if type(e).__name__ in ("RerunException", "StopException"):
            raise
        return defaut


def minutes_de(cible, tempo, mesure):
    """Durée (en minutes) d'une chanson de `cible` mesures."""
    return cible * (_mesure_en_croches(mesure) / 2.0) * 60.0 / tempo / 60.0


def planifier_chanson(client, modele, style, tempo, mesure, tonalite, ambiance, cible, nb_voix, inspiration=""):
    defaut = plan_par_defaut(style, nb_voix, cible)
    consigne = (
        f"Tu es compositeur et arrangeur. Prépare le PLAN d'une chanson complète de style « {style} », mesure {mesure}, tempo {int(tempo)}, "
        f"tonalité : {'au choix' if tonalite == 'Automatique' else tonalite}, ambiance : {ambiance or 'libre'}.\n"
        f"Durée visée : environ {minutes_de(cible, tempo, mesure):.1f} minutes, soit environ {cible} mesures au total (sections répétées comprises), jamais plus de {MAX_MESURES}. "
        "Une vraie chanson : intro, plusieurs couplets et refrains, un pont, une fin.\n"
        f"- sections : la liste des sections DISTINCTES (id court A, B, C…, nom : Intro, Couplet, Refrain, Pont, Outro…, mesures : de 2 à 16, "
        f"energie : douce, moyenne ou forte, accords : 2 à 4 symboles par section (« C », « Am », « F », « G7 »…), "
        f"actives : les instruments qui jouent dans cette section). La somme des mesures des sections distinctes ne dépasse pas {MAX_UNIQUES}.\n"
        "- ordre : la suite des id de sections qui forme la chanson (un refrain qui revient se répète en reprenant le même id).\n"
        f"- voix : de 2 à {nb_voix} instruments (c'est un MAXIMUM : TOI tu décides lesquels et combien, selon le style, la durée et l'ambiance ; "
        f"plus il y en a, plus chacun doit avoir un rôle distinct et ne jouer que par moments), chacun avec SA ligne. Instruments possibles : {', '.join(INSTR_VOIX)}. "
        f"Rôles : {', '.join(ROLES)}.\n"
        "RÈGLES D'ORCHESTRATION (importantes) :\n"
        "1. La première voix est la BASE, le cœur de la chanson : la mélodie centrale, jouée au PIANO ou à la GUITARE (rôle « mélodie »), présente dans toutes les sections. "
        "Les autres instruments gravitent autour d'elle (accompagnement, contre-chants, harmonies, basse) ; la batterie est ajoutée automatiquement.\n"
        "2. Choisis les autres instruments pour qu'ensemble ils soient agréables à l'oreille et adaptés au style (pas deux instruments qui jouent le même registre avec le même rôle).\n"
        "3. Un violon, une flûte, des cordes ou des cuivres ne jouent presque jamais toute la chanson : absents de l'intro, plutôt dans les refrains, "
        "parfois dans les couplets mais à volume réduit (indique alors les id de ces sections dans « reduit_dans »).\n"
        "4. La structure (sections, ordre, durées) est entièrement libre : adapte-la à la chanson.\n"
        "5. VARIATIONS : fais monter l'énergie (intro douce, couplet moyen, refrain fort) ; un refrain qui revient peut être une variante "
        "(nouvel id, même idée musicale) ; un pont ou un break apporte du contraste ; le dernier refrain peut être le plus plein.\n"
        + (f"\nInspiration (principes seulement, à ne pas recopier) :\n{inspiration}\n" if inspiration else "") +
        '\nRéponds uniquement par un objet JSON : {"titre": "...", "tonalite": "C", "sections": [{"id": "A", "nom": "Intro", "mesures": 4, '
        '"energie": "douce", "accords": ["C", "G"], "actives": ["Piano"]}], "ordre": ["A", "B"], '
        '"voix": [{"instrument": "Piano", "timbre": "", "role": "mélodie", "description": "…", "reduit_dans": []}], "explication": "…"}')
    try:
        rep = client.messages.create(model=modele, max_tokens=3500, messages=[{"role": "user", "content": consigne}])
        return plan_valide(ap._extraire_json(ap._texte(rep)), defaut, nb_voix, cible)
    except Exception:
        return defaut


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


def composer_voix(client, modele, lead_abc, plan, voix, style, mesure, tempo, tonalite, nb_unique, tentatives=3, inspiration="", richesse="Moyenne", triolets=False):
    """Écrit la voix d'un instrument sur toute la matière distincte. Retourne le résultat de _boucle_verifiee."""
    croches = _mesure_en_croches(mesure)
    silence = f"z{croches}"
    se_tait = []
    for s, a, b in decalages(plan):
        if s["actives"] and voix["instrument"] not in s["actives"]:
            se_tait.append(f"mesures {a + 1} à {b} ({s['nom']})")
    consigne = (
        f"Voici la mélodie principale d'une chanson de style {style} (instrument : {plan['voix'][0]['instrument']}) :\n```abc\n{lead_abc}\n```\n"
        f"Plan de la matière musicale ({nb_unique} mesures en tout, chaque section n'est écrite qu'une seule fois) :\n{texte_plan(plan, mesure)}\n\n"
        f"Écris pour {voix['instrument']} {CONSIGNE_ROLE.get(voix['role'], '')}" + (f" Idée : {voix['description']}" if voix.get("description") else "") + "\n"
        f"- Richesse : {richesse} (simple = peu de notes, valeurs longues ; riche = plus de notes, syncopes, ornements).\n"
        f"- Même tonalité et même chiffrage ({mesure}) que la mélodie, exactement {nb_unique} mesures, sans levée, mêmes sections, même découpage.\n"
        + (f"- L'instrument se TAIT pendant : {', '.join(se_tait)}. Écris dans ces mesures des mesures entières de silence ({silence}).\n" if se_tait else "")
        + "- Pas de liaison (-) entre la dernière mesure d'une section et la première de la suivante. Pas de reprises. Pas de symboles d'accords.\n"
        "- Ne recopie pas la mélodie à l'unisson ni à l'octave ; reste cohérent avec ses accords."
        + (f"\n\nIdées d'orchestration tirées de pièces étudiées (principes seulement) :\n{inspiration[:3500]}" if inspiration else ""))
    return ap._boucle_verifiee(client, modele, _systeme_voix(voix["instrument"], voix["role"], triolets), consigne, nb_unique, mesure, tempo, tonalite, tentatives)


# ------------------------------------------------------------------ assemblage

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
                "plus dense et plus rythmé (syncopes) que le couplet ; un HOOK de 2 mesures très mémorisable, répété deux fois avec une variation à la fin ; "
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
    """Le refrain doit se distinguer du couplet : plus aigu d'au moins 2,5 demi-tons ou nettement plus dense."""
    return pr["moy"] - pc["moy"] >= 2.5 or (pc["dens"] > 0 and pr["dens"] / pc["dens"] >= 1.25)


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
    res, sim_max, copie = {}, 0.0, False

    def ecrire(s, extra=""):
        nonlocal ton, sim_max, copie
        t = types[s["id"]]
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
            + f"Fin de section : {cadence}." + ctx + (("\n" + extra) if extra else ""))
        structure = f"Structure : suis le caractère imposé ci-dessus ; fin de section : {cadence} (cette consigne remplace toute cadence finale par défaut)."
        for _ in range(2):
            r = ap.composer_abc(client, modele, s["mesures"], p["tempo"], p["style"], p["mesure"], ton, ambiance, p["richesse"], True,
                                autocritique=False, inspiration=inspiration, empreintes=empreintes, systeme=_avec_triolets(SYSTEME_SECTION) if p.get("triolets") else SYSTEME_SECTION, structure=structure)
            if r["ok"]:
                break
        if not r["ok"]:
            raise ValueError(f"la section « {s['nom']} » n'a pas pu être vérifiée (mesures fausses) : " + " ".join(r["problemes"]))
        if ton == "Automatique":
            ton = ap._tonalite_de(r["abc"])
        sim_max = max(sim_max, r.get("ressemblance", 0.0))
        copie = copie or r.get("reecrit_copie", False)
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
        contraste = {"couplet": pc, "refrain": pr, "ecart_hauteur": round(pr["moy"] - pc["moy"], 1),
                     "rapport_densite": round(pr["dens"] / pc["dens"], 2) if pc["dens"] else 0.0,
                     "suffisant": contraste_suffisant(pc, pr)}
    entete = _en_tete_et_mesures(res[ordre_calc[0]["id"]]["abc"])[0]
    mesures = []
    for s in secs:
        mesures += _en_tete_et_mesures(res[s["id"]]["abc"])[1]
    lignes = [" | ".join(mesures[i:i + 4]) for i in range(0, len(mesures), 4)]
    abc = "\n".join(entete) + "\n" + "\n".join(l + (" |]" if k == len(lignes) - 1 else " |") for k, l in enumerate(lignes)) + "\n"
    return {"abc": abc, "ok": True, "problemes": [], "critique": [], "ressemblance": sim_max, "reecrit_copie": copie,
            "contraste": contraste, "profils": {i: r["profil"] for i, r in res.items()}}


# ------------------------------------------------------------------ composition complète

def composer_chanson(client, modele, p, inspiration="", empreintes=None, suivi=None):
    """p : style, tempo, mesure, tonalite, ambiance, richesse, cible, nb_voix. suivi(texte) : message d'avancement facultatif.
    Retourne un dict : plan, voix [{instrument, timbre, role, abc, ok, probleme}], avertissements, accords."""
    def dire(t):
        if suivi:
            suivi(t)

    dire("Miley prépare le plan de la chanson…")
    plan = planifier_chanson(client, modele, p["style"], p["tempo"], p["mesure"], p["tonalite"], p["ambiance"], p["cible"], p["nb_voix"], inspiration)
    nb_u, total = sum(s["mesures"] for s in plan["sections"]), mesures_totales(plan)
    avert = []
    dire(f"Miley compose la mélodie principale section par section ({nb_u} mesures distinctes, {total} au total)…")
    lead = composer_melodie_sections(client, modele, plan, p, inspiration, empreintes, suivi)
    ton_final = ap._tonalite_de(lead["abc"])
    voix_ok = []
    v0 = plan["voix"][0]
    abc0, _ = assembler(lead["abc"], plan, plan["titre"])
    voix_ok.append(dict(v0, abc=abc0, abc_unique=lead["abc"], ok=True, probleme=""))
    for v in plan["voix"][1:]:
        dire(f"Miley écrit la voix de {v['instrument']} ({v['role']})…")
        try:
            r = composer_voix(client, modele, lead["abc"], plan, v, p["style"], p["mesure"], p["tempo"], ton_final, nb_u, inspiration=inspiration, richesse=p["richesse"],
                             triolets=bool(p.get("triolets")))
            if not r["ok"]:
                raise ValueError(" ".join(r["problemes"]))
            abc_v, _ = assembler(r["abc"], plan, plan["titre"])
            voix_ok.append(dict(v, abc=abc_v, abc_unique=r["abc"], ok=True, probleme=""))
        except Exception as e:
            avert.append(f"La voix de {v['instrument']} ({v['role']}) n'a pas pu être vérifiée et n'est pas ajoutée : {e}")
            voix_ok.append(dict(v, abc="", abc_unique="", ok=False, probleme=str(e)))
    accords = {}
    try:
        autres = [ap.lire_abc(v["abc"])["events"] for v in voix_ok[1:] if v["ok"] and v["abc"]]
        pseudo = {"events": [e for ev in autres for e in ev]} if autres else None
        accords = ap.controle_accords(ap.lire_abc(abc0), pseudo)
    except Exception:
        pass
    return {"plan": plan, "voix": voix_ok, "tempo": p["tempo"], "mesure": p["mesure"], "style": p["style"], "total": total,
            "avertissements": avert, "accords": accords, "critique": lead.get("critique") or [], "ressemblance": lead.get("ressemblance", 0.0),
            "reecrit_copie": lead.get("reecrit_copie", False), "contraste": lead.get("contraste") or {}, "tonalite": ton_final, "ambiance": p["ambiance"],
            "richesse": p["richesse"], "triolets": bool(p.get("triolets")), "inspi_texte": inspiration, "uid": hashlib.md5(str(time.time()).encode()).hexdigest()[:6]}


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
}
NOTES_PERC = dict(ap.NOTES_PERCUSSION, crash=49, tambourin=54)


# kit de batterie proposé d'office selon le style (parmi tous les kits, y compris ceux propres à la chanson complète)
KIT_STYLE = {"Trap": "Trap", "Reggaeton": "Reggaeton (dembow)", "Dancehall": "Reggaeton (dembow)", "Coupé-décalé": "Coupé-décalé", "Pop": "Pop",
             "Afrobeat": "Afrobeat", "Zouk": "Zouk", "Salsa / latin": "Salsa (simplifiée)", "Rap (instrumental)": "Hip-hop"}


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


def pattern_section(kit, beats, mb):
    """[(début, sorte, vélocité)] pour une section, avec le motif du kit."""
    if kit in KITS_PLUS and abs(mb - 4) < 1e-6:
        ev = []
        for m in range(int(np.ceil(beats / mb))):
            for sorte, pos, v in KITS_PLUS[kit][1]:
                ev += [(m * mb + x, sorte, v) for x in pos]
        return sorted([e for e in ev if e[0] < beats - 1e-9], key=lambda e: e[0])
    return ap._pattern_batterie(beats, mb, kit_son(kit))


def construire_batterie(ch, kit, mb, percussions=False, tambourin=False, roulement=False, break_pont=False):
    """Piste de batterie qui suit la structure : douce dans l'intro, pleine dans les refrains, avec des roulements aux changements
    de section et une cymbale crash quand l'énergie monte. Retourne ([(temps, sorte, vélocité)], nombre de temps total)."""
    plan = ch["plan"]
    par = {s["id"]: s for s in plan["sections"]}
    ev, pos, prec = [], 0.0, None
    ordre = plan["ordre"]
    for k, sid in enumerate(ordre):
        sec = par[sid]
        beats = sec["mesures"] * mb
        e = niveau_energie(sec.get("energie") or sec.get("nom"))
        base = pattern_section(kit, beats, mb)
        suivant = par[ordre[k + 1]] if k + 1 < len(ordre) else None
        fill = bool(suivant) and (niveau_energie(suivant.get("energie") or suivant.get("nom")) > e or "refrain" in suivant["nom"].lower()
                                  or "chorus" in suivant["nom"].lower()) and beats >= 2 * mb
        out = []
        for d, sorte, v in base:
            if e == 0:
                sorte = "rim" if sorte in ("snare", "clap") else "hat" if sorte == "hat_open" else sorte
                v *= 0.65
            elif e == 1:
                v *= 0.85
            if fill and d >= beats - min(mb, 1.0) - 1e-9:
                continue
            out.append((d, sorte, min(1.0, v)))
        est_break = break_pont and any(m_ in sec["nom"].lower() for m_ in ("pont", "bridge", "break"))
        if est_break:
            out = [(d, sorte, v) for d, sorte, v in out if d >= mb - 1e-9]      # silence de batterie sur la première mesure
        if fill and roulement and abs(mb - 4) < 1e-6:
            out = [x for x in out if x[0] < beats - 2.0 - 1e-9]
            out += [(beats - 2.0 + i * 0.25, "snare", round(0.4 + 0.07 * i, 2)) for i in range(8)]       # montée de caisse claire en doubles-croches
        elif fill:
            f = beats - 1.0 if mb >= 3 else beats - 0.5
            out += [(f, "snare", 0.55), (f + 0.25, "snare", 0.65), (f + 0.5, "tom", 0.75), (f + 0.75, "tom", 0.85)] if mb >= 3 \
                else [(f, "tom", 0.75), (f + 0.25, "tom", 0.85)]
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

def reglages_defaut(ch):
    """Réglages modifiables après la composition (instrument, timbre, volume, sections où l'instrument joue / est réduit, batterie)."""
    ids = [s["id"] for s in ch["plan"]["sections"]]
    arr = ap.arrangement_par_defaut(ch["style"])
    return {"voix": [{"instrument": v["instrument"], "timbre": v.get("timbre"), "volume": int(100 * VOLUME_ROLE.get(v["role"], 0.8)),
                      "joue": [i for i in ids], "reduit": list(v.get("reduit", []))} for v in ch["voix"]],
            "batterie": True, "kit": KIT_STYLE.get(ch["style"], arr["kit"]), "vol_batterie": 80, "percussions": False, "nuances": True,
            "basse_auto": True, "accords_auto": True}


def _intervalles_gain(ch, mb, reduit, nuances=True, pct=50):
    """[(début_temps, fin_temps, facteur)] pour chaque section de la chanson (facteur = nuance de la section × réduction éventuelle)."""
    plan = ch["plan"]
    par = {s["id"]: s for s in plan["sections"]}
    out, pos = [], 0.0
    for sid in plan["ordre"]:
        sec = par[sid]
        f = (FACTEUR_ENERGIE[niveau_energie(sec.get("energie") or sec.get("nom"))] if nuances else 1.0) * ((1.0 - max(0, min(100, pct)) / 100.0) if sid in reduit else 1.0)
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


def ecrire_midi_pro(couches, tempo):
    """Comme ap.ecrire_midi, avec en plus le volume (CC7) et le panoramique (CC10) de chaque instrument."""
    import struct
    tpq = 480
    vlq = ap._vlq
    pistes = [vlq(0) + b"\xff\x51\x03" + int(60000000 / tempo).to_bytes(3, "big") + vlq(0) + b"\xff\x2f\x00"]
    for c in couches:
        canal, ev = c["canal"], []
        if canal != 9:
            ev.append((0, 0, bytes([0xC0 | canal, c["programme"] & 0x7F])))
        ev.append((0, 0, bytes([0xB0 | canal, 7, int(max(0, min(127, round(c.get("vol", 0.8) * 100))))])))
        ev.append((0, 0, bytes([0xB0 | canal, 10, int(max(0, min(127, round(64 + 63 * c.get("pan", 0.0)))))])))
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
    st = np.clip(np.stack([g, d], axis=1), -1, 1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr or ap.SR)
        w.writeframes((st * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def rendu_soundfont_stereo(midi_octets, delai=240):
    """MIDI -> WAV stéréo 44,1 kHz avec de vrais échantillons d'instruments (fluidsynth). Retourne des octets WAV ou None."""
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
            r = subprocess.run([exe, "-ni", "-g", "1.0", "-r", "44100", "-F", sortie, sf, mid], capture_output=True, timeout=delai)
            if r.returncode != 0 or not os.path.exists(sortie):
                return None
            with wave.open(sortie, "rb") as w:
                nch, larg, fr, nb = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
                brut = w.readframes(nb)
        if larg != 2 or nb < 100:
            return None
        y = np.frombuffer(brut, dtype="<i2").astype(np.float64).reshape(-1, nch) / 32768.0
        if nch == 1:
            y = np.repeat(y, 2, axis=1)
        actif = np.where(np.abs(y).max(axis=1) > 0.002)[0]
        if len(actif) == 0:
            return None
        y = y[:min(len(y), int(actif[-1]) + int(1.5 * fr))]
        y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
        return wav_stereo(y[:, 0], y[:, 1], fr)
    except Exception:
        return None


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


def rendre_chanson(ch, reglages=None, soundfont=False):
    """Fabrique l'audio de toute la chanson. Retourne un dict : wav (stéréo), midi, avert, tempo, source.
    - avec SoundFont : vrais sons d'instruments, stéréo 44,1 kHz (nécessite fluidsynth sur le serveur) ;
    - sinon : synthèse interne, stéréo 22 kHz."""
    reg = reglages or reglages_defaut(ch)
    if reg.get("section"):
        ch = _section_seule(ch, reg["section"])
    if reg.get("solo"):
        reg = dict(reg, voix=[dict(r, volume=(r["volume"] if r["instrument"] == reg["solo"] else 0)) for r in reg["voix"]],
                   batterie=bool(reg.get("batterie")) and reg["solo"] == "Batterie")
    croches = _mesure_en_croches(ch["mesure"])
    voix = [(v, r) for v, r in zip(ch["voix"], reg["voix"]) if v["ok"] and v["abc"]]
    arr = ap.arrangement_par_defaut(ch["style"])
    roles = {v["role"] for v, _ in voix[1:]}
    ids_tous = [s["id"] for s in ch["plan"]["sections"]]
    nuances = bool(reg.get("nuances", True))

    def abc_de(v, r):
        muets = [i for i in ids_tous if i not in r["joue"]]
        if not muets or not v.get("abc_unique"):
            return v["abc"]
        return assembler(v["abc_unique"], ch["plan"], ch["plan"]["titre"], muets, croches)[0]

    v0, r0 = voix[0]
    a0 = ap.lire_abc(abc_de(v0, r0))
    mb = a0.get("mesure_beats") or 4.0
    plages = _plages_beats(ch["plan"], mb)

    def _scinder(a, r):
        """[(analyse, réglage)] : si r a un remplacement (« remplace »), les notes des sections concernées passent à l'autre instrument ; accords et basse automatiques inchangés."""
        rem = r.get("remplace") or {}
        zones = [z for sid in (rem.get("sections") or []) for z in plages.get(sid, [])]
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
    a0, extra0 = parts0[0][0], parts0[1:]
    i0, t0 = interne(r0["instrument"], r0.get("timbre"))
    y, midi, avert, tempo = ap.rendre(
        a0, i0, tempo=ch["tempo"], accords=bool(reg["accords_auto"] and not roles & {"harmonie", "nappe"}),
        batterie=False, basse=bool(reg["basse_auto"] and "basse" not in roles), kit=kit_son(reg["kit"]), style_acc=arr["style_accompagnement"],
        instr_acc=arr["instrument_accords"], timbre=t0, reverb=True, source_accords="partition")
    ig0 = _intervalles_gain(ch, mb, r0["reduit"], nuances, r0.get("reduit_pct", 50))
    pistes = [{"sig": y.astype(np.float64) * _courbe(len(y), ig0, tempo), "vol": r0["volume"] / 100.0, "pan": 0.0, "layers": []}]
    for c in midi:
        c = dict(c, events=[(d, du, h, min(1.0, v * _facteur(ig0, d))) for (d, du, h, v) in c["events"]])
        if c["canal"] == 0:
            c["programme"] = programme_de(r0["instrument"], r0.get("timbre"))
        c["vol"], c["pan"] = r0["volume"] / 100.0 if c["canal"] == 0 else 0.7, 0.0
        pistes[0]["layers"].append(c)
    canaux = [3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    autres = [(a_, r_) for a_, r_ in extra0]
    for v, r in voix[1:]:
        autres += _scinder(ap.lire_abc(abc_de(v, r)), r)[0]
    for k, (a, r) in enumerate(autres):
        if not a["events"]:
            continue
        if k >= len(canaux):
            avert.append(f"Trop de pistes pour le MIDI : {r['instrument']} (remplacement) ignoré.")
            continue
        ii, tt = interne(r["instrument"], r.get("timbre"))
        yv, mv, av, _ = ap.rendre(a, ii, tempo=tempo, accords=False, basse=False, batterie=False, reverb=True, timbre=tt, octave=0)
        avert += av
        ig = _intervalles_gain(ch, mb, r["reduit"], nuances, r.get("reduit_pct", 50))
        c = dict(mv[0], canal=canaux[k % len(canaux)], programme=programme_de(r["instrument"], r.get("timbre")),
                 events=[(d, du, h, min(1.0, vv * _facteur(ig, d))) for (d, du, h, vv) in mv[0]["events"]])
        c["vol"], c["pan"] = r["volume"] / 100.0, PANS[(k + 1) % len(PANS)]
        pistes.append({"sig": yv.astype(np.float64) * _courbe(len(yv), ig, tempo), "vol": r["volume"] / 100.0, "pan": c["pan"], "layers": [c]})
    if reg["batterie"]:
        evs, fin = construire_batterie(ch, reg["kit"], mb, bool(reg.get("percussions")), bool(reg.get("tambourin")),
                                       bool(reg.get("roulement")), bool(reg.get("break_pont")))
        mix = reg.get("mix_batterie") or {}
        groupe = {"kick": "kick", "snare": "snare", "rim": "snare", "clap": "snare", "hat": "hat", "hat_open": "hat"}
        evs = [(d, s_, min(1.0, v_ * float(mix.get(groupe.get(s_), 1.0)))) for d, s_, v_ in evs]
        evs = [(d, s_, min(1.0, v_ * _facteur(ig0, d) if nuances else v_)) for d, s_, v_ in evs]
        c = {"events": [(d, 0.25, NOTES_PERC.get(s_, 42), v_) for d, s_, v_ in evs], "canal": 9, "programme": 0,
             "vol": reg.get("vol_batterie", 80) / 100.0, "pan": 0.0}
        pistes.append({"sig": audio_batterie(evs, tempo, len(y), reg["kit"]), "vol": reg.get("vol_batterie", 80) / 100.0, "pan": 0.0, "layers": [c]})
    couches = _groove([c for p in pistes for c in p["layers"]], float(reg.get("swing", 0)), float(reg.get("humanise", 0)))
    midi_octets = ecrire_midi_pro(couches, tempo)
    if soundfont:
        wav_sf = rendu_soundfont_stereo(midi_octets)
        if wav_sf is not None:
            return {"wav": wav_sf, "midi": midi_octets, "avert": avert, "tempo": tempo, "source": "SoundFont (vrais sons, stéréo 44,1 kHz)"}
        avert.append("La SoundFont n'a pas répondu (fluidsynth absent ?) : synthèse interne utilisée.")
    n = max(len(p["sig"]) for p in pistes)
    G, D = np.zeros(n), np.zeros(n)
    for p in pistes:
        gl, gd = _pan_gains(p["pan"])
        sig = p["sig"] * p["vol"]
        G[:len(sig)] += sig * gl
        D[:len(sig)] += sig * gd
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
    h = _ecrire_json(cfg, CHEMIN_REP + uid + ".json", {"chanson": ch, "dial": dial}, "Chanson de Miley")
    idx, _ = _lire_json(cfg, CHEMIN_INDEX)
    idx = [x for x in (idx or []) if x.get("uid") != uid]
    idx.append({"uid": uid, "titre": ch["plan"]["titre"], "style": ch.get("style", ""), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "nb_voix": len([v for v in ch["voix"] if v.get("ok")]), "total": ch.get("total", 0), "tempo": int(ch.get("tempo", 0) or 0),
                "avis": (ch.get("avis") or {}).get("note", "")})
    _ecrire_json(cfg, CHEMIN_INDEX, idx, "Index du répertoire")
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

def contexte_chanson(ch, compact=False):
    """Texte donné à Miley pour parler de la chanson ENTIÈRE : structure, rôles, présence de chaque instrument et partition de chacun."""
    plan = ch["plan"]
    nb_u = sum(x["mesures"] for x in plan["sections"])
    lignes = [f"CHANSON EN COURS : « {plan['titre']} » — style {ch.get('style', '')}, mesure {ch.get('mesure', '')}, tempo {int(ch.get('tempo', 100))}, "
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
        if v.get("reduit"):
            lignes.append(f"    volume réduit dans les sections : {', '.join(v['reduit'])}")
        lignes.append("```abc\n" + (v.get("abc_unique") or v["abc"]).strip()[:(1500 if compact else 3500)] + "\n```")
    lignes.append("RÈGLE POUR MODIFIER UN INSTRUMENT : réponds avec, pour chaque instrument modifié, un bloc ```abc dont la PREMIÈRE ligne est "
                  "« % VOIX: <nom exact de l'instrument> » puis la matière COMPLÈTE de cet instrument (entête X/T/M/L/Q/K comme ci-dessus, "
                  f"exactement {nb_u} mesures aujourd'hui, chaque mesure de la bonne durée, séparées par |, fin |]). Ne modifie que les instruments concernés.")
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


def appliquer_revisions(ch, texte):
    """Applique les propositions de Miley : changement de durée de sections (bloc ```plan) et/ou nouvelles parties d'instruments (blocs % VOIX).
    Les instruments non réécrits sont adaptés automatiquement à la nouvelle durée. Une proposition invalide est refusée sans abîmer la chanson.
    Retourne (liste des modifications faites, liste des messages d'échec)."""
    import copy
    rev = revisions_dans(texte)
    chg = plan_dans(texte)
    plan = ch["plan"]
    ok, ko = [], []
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
        if not ko:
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


def discuter_chanson(client, modele, historique, ch, message, nom="Miley"):
    """Réponse de Miley sur la chanson entière. Si la réponse est vide, un second essai avec un contexte réduit ; sinon une erreur claire (jamais de bulle vide)."""
    suffixe = ("\nTu vois TOUS les instruments de la chanson : parle de leur équilibre, de leurs rôles, de ce qui se superpose ou se marche dessus. "
               "Pour MODIFIER un ou plusieurs instruments, n'utilise QUE les blocs « % VOIX: nom » décrits dans le contexte (jamais une partition ABC complète unique). "
               "Réponds toujours par du texte, même brièvement.")
    base = ap.PROMPT_DIALOGUE.replace("Tu es Mira, compositrice, arrangeuse et professeure de musique", ap.ROLES_AGENTS.get(nom, ap.ROLES_AGENTS["Mira"]))
    dernier = None
    for essai, (n_hist, max_tok, compact) in enumerate([(14, 4000, False), (4, 6000, True)]):
        msgs = _historique_propre(historique, n_hist) + [{"role": "user", "content": message}]
        systeme = base.replace("{contexte}", contexte_chanson(ch, compact)) + suffixe
        rep = client.messages.create(model=modele, max_tokens=max_tok, system=systeme, messages=msgs)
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
        "source_hash": ap.hash_source(lead["abc_unique"] or lead["abc"]), "source_nom": "composition de Miley",
        "votes": int(note),
    }
    for a in ch.get("avis_sections") or []:
        if a.get("note") not in POIDS:
            continue
        phrase = f"{a['nom']} : {a['note'].lower()}" + (f" — {a['commentaire']}" if a.get("commentaire") else "")
        (f["a_reutiliser"] if POIDS[a["note"]] >= 2 else f["a_eviter"] if POIDS[a["note"]] <= 0 and a.get("commentaire") else []).append(phrase)
    ac = ch.get("accords") or {}
    if ac.get("nb_accords", 0) >= 4:
        f["coherence_accords"] = {"accords": ac["nb_accords"], "corrects": ac.get("corrects", 0)}
    return f


def ajouter_voix(client, modele, ch, instrument, role, description=""):
    """Compose une nouvelle voix pour une chanson déjà faite et l'ajoute (lève ValueError en cas d'échec : la chanson n'est alors pas modifiée)."""
    import copy
    if len(ch["voix"]) >= 10:
        raise ValueError("10 instruments au maximum.")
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

def interface(st, client, modele, nom="Miley", mesures_dispo=None):
    """Contenu de l'onglet « Chanson complète » de Miley."""
    st.caption(f"{nom} compose une chanson avec une structure (intro, couplets, refrains, pont…) et plusieurs instruments qui ont chacun leur "
               "mélodie ; certains se superposent, d'autres se taisent selon les sections. Chaque instrument est écrit par un appel à Claude "
               "(coût : environ 1 appel de plan + 1 pour la mélodie + 1 par instrument, plus d'éventuelles corrections).")
    c1, c2 = st.columns(2)
    with c1:
        style = st.selectbox("Style", ap.STYLES_COMPO, key="ch_style")
        mesure = st.selectbox("Mesure", ap.METRES, key="ch_mesure")
    with c2:
        tonalite = st.selectbox("Tonalité", ap.TONALITES, key="ch_ton")
        tempo_auto = st.checkbox("Tempo automatique (Miley le choisit)", True, key="ch_tempo_auto",
                                 help="Miley choisit selon le style, l'ambiance et vos consignes ; le tempo choisi est affiché après la composition.")
        tempo = int(ap._nb(st, "Tempo (battements par minute)", 50, 200, 100, 1, key="ch_tempo"))
        if tempo_auto:
            st.caption("Le tempo ci-dessus est ignoré : Miley choisira.")
    style_libre = ""
    if style.startswith("Autre"):
        style_libre = st.text_input("Précisez le style", key="ch_style_libre")
    ambiance = st.text_input("Ambiance, thème (facultatif)", key="ch_ambiance", placeholder="ex : nostalgique, dansante, lumineuse")
    c3, c4 = st.columns(2)
    with c3:
        minutes = float(ap._nb(st, "Durée visée (minutes)", 1.0, 4.0, 3.0, 0.5, key="ch_minutes",
                               help="Miley répète couplets et refrains pour atteindre à peu près cette durée."))
        bpb = _mesure_en_croches(mesure) / 2.0
        cible = int(max(16, min(MAX_MESURES, round(minutes * tempo / bpb))))
        st.caption(f"≈ {cible} mesures" + (" (selon le tempo que Miley choisira)" if tempo_auto else ""))
    with c4:
        nb_voix = int(ap._nb(st, "Nombre maximum d'instruments avec leur propre mélodie (Miley choisit lesquels et combien)", 2, MAX_VOIX, 4, 1, key="ch_voix"))
        triolets = st.checkbox("Autoriser les triolets (groove ternaire)", False, key="ch_triolets",
                               help="Miley peut écrire des triolets (3 notes en un temps). La lecture, le contrôle des durées et le son les gèrent.")
    richesse = st.selectbox("Richesse de la mélodie", ["Simple", "Moyenne", "Riche"], index=1, key="ch_richesse")
    opus = st.checkbox("Composition plus poussée (Opus, bien plus coûteux)", key="ch_opus")
    cfg = ap.config_bibliotheque(st)
    use_bib = st.checkbox("S'inspirer de la bibliothèque musicale (fiches, avis, compositions aimées)", value=bool(cfg), key="ch_bib", disabled=not cfg)

    if st.button(f"🎶 Composer la chanson", key="ch_go"):
        inspi, ids_inspi, emps, titres, nb_fiches, raison_bib = "", [], None, [], 0, ""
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
                choisies = ap.choisir_inspiration(bib, style_libre or style, mesure, ambiance, k=4, client=client)
                inspi, ids_inspi = ap.texte_inspiration(choisies), [f.get("id") for f in choisies]
                titres = [f.get("titre", "?") for f in choisies]
                if not choisies:
                    raison_bib = f"aucune fiche adaptée parmi {nb_fiches}"
                pref = ap.texte_preferences(bib)
                if pref:
                    inspi = pref + "\n" + inspi if inspi else pref       # les consignes de l'utilisateur passent en premier
                emps = [f["empreinte"] for f in bib if f.get("empreinte")] or None
        except ap.BibliothequeErreur as e:
            raison_bib = f"erreur de lecture ({e})"
            st.warning(f"Bibliothèque non utilisée : {e}")
        statut = st.empty()
        if tempo_auto:
            tempo = choisir_tempo(client, modele, style_libre or style, ambiance, mesure, inspi)
            cible = int(max(16, min(MAX_MESURES, round(minutes * tempo / bpb))))
            statut.info(f"Tempo choisi par Miley : {tempo} battements par minute.")
        try:
            ch = composer_chanson(client, "claude-opus-5-5" if opus else modele,
                                  {"style": style_libre or style, "tempo": tempo, "mesure": mesure, "tonalite": tonalite, "ambiance": ambiance,
                                   "richesse": richesse, "cible": cible, "nb_voix": nb_voix, "triolets": triolets},
                                  inspiration=inspi, empreintes=emps, suivi=lambda t: statut.info(t))
            statut.empty()
            ch["inspi_ids"], ch["inspi_titres"], ch["nb_fiches"], ch["raison_bib"] = ids_inspi, titres, nb_fiches, raison_bib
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
    if plan.get("explication"):
        st.write(plan["explication"])
    if ch.get("inspi_titres"):
        st.markdown(f"**📚 Inspirée de {len(ch['inspi_titres'])} fiche(s) de la bibliothèque ({ch.get('nb_fiches', '?')} disponibles) :** "
                    + " ; ".join(f"« {t} »" for t in ch["inspi_titres"]))
    else:
        st.markdown(f"**📚 Aucune fiche utilisée** ({ch.get('raison_bib') or 'raison inconnue'}).")
    st.markdown("**Instruments :** " + " ; ".join(f"{v['instrument']} ({v['role']})" + ("" if v["ok"] else " ⚠️ non ajouté") for v in ch["voix"]))
    for a in ch.get("avertissements", []):
        st.warning(a)
    ac = ch.get("accords") or {}
    if ac.get("nb_accords"):
        st.caption(f"Contrôle des accords : {ac.get('corrects', 0)} sur {ac['nb_accords']} collent avec les notes de la chanson.")
    if ch.get("reecrit_copie"):
        st.caption("Garde anti-copie : la mélodie ressemblait trop à une pièce étudiée, elle a été réécrite.")
    for c in ch.get("critique") or []:
        st.caption("Autocritique : " + c)

    ids = [s["id"] for s in plan["sections"]]
    noms = {s["id"]: f"{s['nom']} ({s['id']})" for s in plan["sections"]}
    uid = ch.get("uid", "x")

    with st.expander("➕ Ajouter un instrument à la chanson"):
        st.caption("Miley écrit une nouvelle ligne pour cet instrument, accordée à la mélodie et à la structure (un appel à Claude). "
                   "Les instruments « couleur » (violon, cuivres, cordes…) sont placés surtout dans les refrains.")
        n_voix = len(ch["voix"])
        if n_voix >= 10:
            st.info("Maximum atteint : 10 instruments.")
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

    base = reglages_defaut(ch)
    with st.expander("🎚️ Réglages des instruments (volume, remplacement, présence par section)"):
        st.caption("Modifiez puis cliquez sur « Jouer la chanson » : la mélodie reste la même, seuls l'instrument, le volume et la présence changent. "
                   "Un instrument ne peut être coupé que là où il joue ; pour l'ajouter ailleurs, utilisez « Ajouter un instrument ».")
        regl = {"voix": []}
        for k, (v, r) in enumerate(zip(ch["voix"], base["voix"])):
            if not v["ok"]:
                regl["voix"].append(r)
                continue
            st.markdown(f"**{v['instrument']} — {v['role']}**" if k else f"**Base : {v['instrument']} — {v['role']}**")
            a1, a2, a3 = st.columns(3)
            with a1:
                liste = INSTR_VOIX if k else list(BASES)
                instr = st.selectbox("Instrument", liste, index=liste.index(r["instrument"]) if r["instrument"] in liste else 0, key=f"ch_i{uid}_{k}")
            with a2:
                tims = timbres_de(instr)
                tim = st.selectbox("Timbre", tims, index=tims.index(r["timbre"]) if r["timbre"] in tims else 0, key=f"ch_t{uid}_{k}_{instr}")
            with a3:
                vol = int(ap._nb(st, "Volume (%)", 0, 150, r["volume"], 5, key=f"ch_v{uid}_{k}"))
            joue = ids if not k else st.multiselect("Joue dans", ids, default=ids, format_func=lambda i: noms[i], key=f"ch_j{uid}_{k}")
            red = st.multiselect("Volume réduit dans", ids, default=[i for i in r["reduit"] if i in ids],
                                 format_func=lambda i: noms[i], key=f"ch_r{uid}_{k}")
            pct = 50
            if red:
                pct = int(ap._nb(st, "Réduction dans ces sections (%)", 5, 100, 50, 5, key=f"ch_rp{uid}_{k}",
                                 help="5 % = à peine plus discret ; 50 % = moitié moins fort ; 100 % = silence."))
            entree = {"instrument": instr, "timbre": tim, "volume": vol, "joue": list(joue), "reduit": list(red), "reduit_pct": pct}
            rs = st.multiselect("Remplacer cet instrument dans les sections", ids, default=[], format_func=lambda i: noms[i], key=f"ch_rs{uid}_{k}",
                                help="Ex : le piano est remplacé par la guitare dans les couplets seulement. Mêmes notes, autre instrument ; accords et basse automatiques inchangés.")
            if rs:
                q1, q2 = st.columns(2)
                with q1:
                    autre_i = st.selectbox("…par", INSTR_VOIX, index=INSTR_VOIX.index("Guitare") if "Guitare" in INSTR_VOIX and instr != "Guitare" else 0,
                                           key=f"ch_ri{uid}_{k}")
                with q2:
                    tims2 = timbres_de(autre_i)
                    autre_t = st.selectbox("Timbre du remplaçant", tims2, key=f"ch_rt{uid}_{k}_{autre_i}")
                entree["remplace"] = {"instrument": autre_i, "timbre": autre_t, "sections": list(rs)}
            regl["voix"].append(entree)
        st.markdown("**Batterie et accompagnement**")
        arr0 = ap.arrangement_par_defaut(ch["style"])
        b1, b2, b3 = st.columns(3)
        with b1:
            regl["batterie"] = st.checkbox("Batterie", True, key=f"ch_bat2{uid}")
        with b2:
            kits = tous_les_kits() or [arr0["kit"]]
            kit0 = KIT_STYLE.get(ch["style"], arr0["kit"])
            regl["kit"] = st.selectbox("Style de batterie", kits, index=kits.index(kit0) if kit0 in kits else 0, key=f"ch_kit{uid}")
        with b3:
            regl["vol_batterie"] = int(ap._nb(st, "Volume batterie (%)", 0, 150, 80, 5, key=f"ch_vb{uid}"))
        m1, m2, m3 = st.columns(3)
        with m1:
            vk = int(ap._nb(st, "Grosse caisse (%)", 0, 130, 100, 5, key=f"ch_mk{uid}"))
        with m2:
            vs = int(ap._nb(st, "Caisse claire / clap (%)", 0, 130, 100, 5, key=f"ch_ms{uid}"))
        with m3:
            vh = int(ap._nb(st, "Charlestons (%)", 0, 130, 100, 5, key=f"ch_mh{uid}"))
        regl["mix_batterie"] = {"kick": vk / 100.0, "snare": vs / 100.0, "hat": vh / 100.0}
        t1, t2, t3 = st.columns(3)
        with t1:
            regl["tambourin"] = st.checkbox("Tambourin", False, key=f"ch_tamb{uid}", help="Sur les temps dans les sections moyennes, en croches dans les refrains.")
        with t2:
            regl["roulement"] = st.checkbox("Roulement de caisse claire avant le refrain", False, key=f"ch_roul{uid}",
                                            help="Montée en doubles-croches sur les 2 derniers temps (4/4), à la place du remplissage de toms.")
        with t3:
            regl["break_pont"] = st.checkbox("Silence de batterie au début du pont", False, key=f"ch_brk{uid}")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            regl["percussions"] = st.checkbox("Percussions en plus", False, key=f"ch_perc{uid}",
                                              help="Shaker, congas : ajoutés dans les sections moyennes et fortes.")
        with c2:
            regl["nuances"] = st.checkbox("Nuances par section", True, key=f"ch_nuan{uid}",
                                          help="Plus doux dans l'intro, plein dans les refrains (selon l'énergie prévue par le plan).")
        with c3:
            regl["basse_auto"] = st.checkbox("Basse automatique", True, key=f"ch_bas2{uid}")
        with c4:
            regl["accords_auto"] = st.checkbox("Accords automatiques", True, key=f"ch_acc2{uid}")
    with st.expander("🔍 Écouter une partie / le groove"):
        noms_sec = {s_["id"]: s_["nom"] for s_ in plan["sections"]}
        o_sec = st.selectbox("Écouter seulement la section", ["Toute la chanson"] + list(noms_sec), format_func=lambda i: i if i == "Toute la chanson" else f"{i} — {noms_sec[i]}", key=f"ch_sec{uid}")
        o_solo = st.selectbox("Écouter seulement l'instrument", ["Tous"] + [v["instrument"] for v in ch["voix"] if v["ok"]] + ["Batterie"], key=f"ch_solo{uid}")
        regl["section"] = None if o_sec == "Toute la chanson" else o_sec
        regl["solo"] = None if o_solo == "Tous" else o_solo
        regl["swing"] = ap._nb(st, "Swing (0 = droit, 100 = ternaire)", 0, 100, 0, 5, key=f"ch_sw{uid}") / 100.0
        regl["humanise"] = ap._nb(st, "Humanisation (légers décalages de temps et de force)", 0, 100, 0, 5, key=f"ch_hu{uid}") / 100.0
        st.caption("Le swing et l'humanisation agissent sur le rendu SoundFont et le fichier MIDI, pas sur la synthèse interne.")
    sf_ok = ap.soundfont_disponible()
    sf = st.checkbox("🎹 Sons réalistes (SoundFont, stéréo)", True, key="ch_sf") if sf_ok else False
    if not sf_ok:
        st.caption("Sons réalistes indisponibles sur ce serveur : synthèse interne (stéréo). Les instruments ajoutés (orgue, clarinette…) "
                   "sonnent alors comme leur instrument voisin.")
    if st.button("▶️ Jouer la chanson", key="ch_play"):
        try:
            with st.spinner("Synthèse de tous les instruments, cela peut prendre un moment…"):
                rr = rendre_chanson(ch, regl, soundfont=sf)
                mp3 = ap.vers_mp3(rr["wav"])
            st.session_state["chanson_audio"] = {"wav": rr["wav"], "mp3": mp3, "midi": rr["midi"], "av": rr["avert"], "source": rr["source"],
                                                 "nom": re.sub(r"[^\w\- ]", "", plan["titre"]).strip() or "chanson", "sig": signature(ch)}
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
        st.audio(res["mp3"] or res["wav"], format="audio/mp3" if res["mp3"] else "audio/wav")
        d1, d2 = st.columns(2)
        with d1:
            st.download_button("Télécharger en MP3" if res["mp3"] else "Télécharger en WAV", res["mp3"] or res["wav"],
                               file_name=res["nom"] + (".mp3" if res["mp3"] else ".wav"),
                               mime="audio/mpeg" if res["mp3"] else "audio/wav", key="ch_dl")
        with d2:
            st.download_button("Télécharger le MIDI (tous les instruments)", res["midi"], file_name=res["nom"] + ".mid", mime="audio/midi", key="ch_dl_mid")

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
            st.error(f"{nom} n'a pas pu répondre : {e}")
    g1, g2 = st.columns(2)
    with g1:
        if dial and dial[-1]["role"] == "assistant" and (revisions_dans(dial[-1]["content"]) or plan_dans(dial[-1]["content"])):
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
    lig.append(f"Limites : {MAX_MESURES} mesures au maximum assemblées, {MAX_UNIQUES} mesures de matière distincte, 10 instruments (12 pistes MIDI au plus avec les remplacements par section), {ap.MAX_NOTES} notes lues par partition ; "
               "chiffrages ABC courants (4/4, 3/4, 6/8, 12/8…) ; un seul tempo et une seule tonalité par chanson (pas de modulation ni de changement de tempo en cours de morceau) ; "
               "tu n'écris ni reprises ni voltas. Triolets : la lecture, le contrôle des durées et le son les gèrent ; tu en écris seulement si l'utilisateur a coché « Autoriser les triolets ».")
    inst = []
    for i in INSTR_VOIX:
        t = timbres_de(i)
        inst.append(f"{i} (" + ", ".join(f"{x or 'standard'}={programme_de(i, x)}" for x in t) + ")")
    lig.append(f"{len(INSTR_VOIX)} instruments (timbre = numéro de programme General MIDI, à partir de 0) : " + " ; ".join(inst))
    lig.append("Batterie : " + str(len(tous_les_kits())) + " « kits » = " + ", ".join(tous_les_kits()) + ". ATTENTION : un kit est un MOTIF RYTHMIQUE (quels coups, à quels temps), pas un jeu de "
               "sons : avec la SoundFont, tous utilisent le même kit General MIDI standard (canal 9, programme 0). Il n'y a donc pas de vrai kit 808/trap côté SoundFont ; "
               "en synthèse interne, les sons sont synthétisés pour chaque coup.")
    lig.append("Batterie, détail : coups disponibles = grosse caisse, caisse claire, charleston fermé et ouvert, rimshot (side stick), clap, tambourin, toms, ride, crash, shaker, "
               "congas, cloche de vache. Kits pop : « Pop », « Pop dansante (four on the floor) » (grosse caisse sur tous les temps, clap sur 2 et 4, charleston ouvert sur les contretemps, "
               "tambourin), « Pop backbeat (couplets) », « Pop half-time (power ballad) » (caisse claire seulement au temps 3), « Ska / calypso » (contretemps). "
               "Transitions automatiques : batterie plus douce dans l'intro (rimshot à la place de la caisse claire), remplissage de toms avant une section plus forte ou un refrain, crash sur le premier temps "
               "quand l'énergie monte. Options de l'utilisateur : roulement de caisse claire en doubles-croches avant le refrain, silence de batterie au début du pont, tambourin, percussions, "
               "volume séparé grosse caisse / caisse claire / charlestons. Les charlestons s'écrivent en croches ou doubles-croches (pas de triolets). Les vélocités sont réglées par motif, "
               "sans notes fantômes.")
    lig.append("Notes de percussion (General MIDI, identiques pour tous les kits) : " + ", ".join(f"{k}={v}" for k, v in NOTES_PERC.items()) + ". Pas de snap ni de charleston roulé dédiés.")
    return "\n".join(lig)


# ------------------------------------------------------------------ discussion générale avec Miley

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
            retirer = st.multiselect("Retirer des consignes", orient, key="dg_retirer_o")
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
            for b in besoins:
                st.markdown(f"- {b}")
            regles = st.multiselect("Marquer comme réglés ou retirer", besoins, key="dg_retirer_b")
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
                rep = ap.discuter_generale(client, modele, hist, msg.strip(), ap.contexte_miley(bib, st.session_state.get("chanson")) + "\n\n" + fiche_technique())
            hist += [{"role": "user", "content": msg.strip()}, {"role": "assistant", "content": rep}]
            st.session_state["dg_msg_n"] = n_msg + 1
            st.session_state.pop("dg_prop", None)
            st.rerun()
        except Exception as e:
            if type(e).__name__ in ("RerunException", "StopException"):
                raise
            st.error(f"Discussion impossible : {e}")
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
                    sel = st.multiselect(titre, prop[cle], default=prop[cle], key=f"dg_sel_{cle}")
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
