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

MAX_MESURES = 72            # longueur maximale de la chanson assemblée (en mesures)
MAX_UNIQUES = 40            # matière musicale distincte maximale (en mesures)
MAX_VOIX = 4
ROLES = ("mélodie", "contre-chant", "harmonie", "ostinato", "nappe", "basse")
INSTR_VOIX = [x for x in ap.INSTRUMENTS if x != "Batterie"]
BASES = ("Piano", "Guitare")   # la mélodie centrale (la « base ») est tenue par le piano et/ou la guitare
COULEUR = {"Violon", "Flûte", "Saxophone", "Trompette", "Chœur", "Cordes (nappe)", "Harpe"}   # instruments rarement présents du début à la fin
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


def plan_par_defaut(style, nb_voix, cible):
    """Structure et instruments de départ, toujours utilisables."""
    arr = ap.arrangement_par_defaut(style)
    if cible < 36:
        sections = [("A", "Intro", 4), ("B", "Couplet", 8), ("C", "Refrain", 8)]
        ordre = ["A", "B", "C", "B", "C"]
    else:
        sections = [("A", "Intro", 4), ("B", "Couplet", 8), ("C", "Refrain", 8), ("D", "Pont", 4)]
        ordre = ["A", "B", "C", "B", "C", "D", "C"]
    base = arr["instrument_melodie"] if arr["instrument_melodie"] in BASES else "Piano"
    voix = [(base, arr["timbre_melodie"], "mélodie"),
            ("Guitare" if base == "Piano" else "Piano", None, "harmonie"),
            ("Basse", "Doigts", "basse"),
            (arr["contre_chant"], None, "contre-chant")]
    return normaliser_presence({
        "titre": "Chanson de Miley", "tonalite": "Automatique",
        "sections": [{"id": i, "nom": n, "mesures": m, "energie": "", "accords": [], "actives": []} for i, n, m in sections],
        "ordre": ordre,
        "voix": [{"instrument": i, "timbre": t, "role": r, "description": ""} for i, t, r in voix[:nb_voix]],
        "explication": "Structure habituelle d'une chanson.",
    })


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


def plan_valide(p, defaut, nb_voix):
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
                         "actives": [str(x) for x in (s.get("actives") or [])][:6]})
    ordre = [str(x).strip() for x in (p.get("ordre") or []) if str(x).strip() in {s["id"] for s in secs}]
    if secs and ordre:
        secs = [s for s in secs if s["id"] in ordre]
        par_id = {s["id"]: s["mesures"] for s in secs}
        if sum(s["mesures"] for s in secs) <= MAX_UNIQUES and sum(par_id[i] for i in ordre) <= MAX_MESURES:
            out["sections"], out["ordre"] = secs, ordre
    voix = []
    for v in p.get("voix") or []:
        if not isinstance(v, dict):
            continue
        instr, role = v.get("instrument"), v.get("role")
        if instr in INSTR_VOIX and role in ROLES and len(voix) < nb_voix:
            voix.append({"instrument": instr, "timbre": ap.timbre_valide(instr, v.get("timbre")), "role": role,
                         "description": str(v.get("description") or "")[:200]})
    if voix:
        if voix[0]["role"] != "mélodie":
            voix[0]["role"] = "mélodie"
        if voix[0]["instrument"] not in BASES:      # la base de la chanson : piano et/ou guitare
            voix[0]["instrument"], voix[0]["timbre"] = "Piano", ap.timbre_valide("Piano", None)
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
        v["timbre"] = ap.timbre_valide(v["instrument"], v.get("timbre"))
    ids = {s["id"] for s in out["sections"]}
    for v in out["voix"]:
        v["reduit"] = [i for i in v.get("reduit", []) if i in ids]
    return normaliser_presence(out)


def planifier_chanson(client, modele, style, tempo, mesure, tonalite, ambiance, cible, nb_voix, inspiration=""):
    defaut = plan_par_defaut(style, nb_voix, cible)
    consigne = (
        f"Tu es compositeur et arrangeur. Prépare le PLAN d'une chanson complète de style « {style} », mesure {mesure}, tempo {int(tempo)}, "
        f"tonalité : {'au choix' if tonalite == 'Automatique' else tonalite}, ambiance : {ambiance or 'libre'}.\n"
        f"Longueur visée : environ {cible} mesures au total, jamais plus de {MAX_MESURES}.\n"
        f"- sections : la liste des sections DISTINCTES (id court A, B, C…, nom : Intro, Couplet, Refrain, Pont, Outro…, mesures : de 2 à 16, "
        f"energie : douce, moyenne ou forte, accords : 2 à 4 symboles par section (« C », « Am », « F », « G7 »…), "
        f"actives : les instruments qui jouent dans cette section). La somme des mesures des sections distinctes ne dépasse pas {MAX_UNIQUES}.\n"
        "- ordre : la suite des id de sections qui forme la chanson (un refrain qui revient se répète en reprenant le même id).\n"
        f"- voix : de 2 à {nb_voix} instruments, chacun avec SA ligne. Instruments possibles : {', '.join(INSTR_VOIX)}. "
        f"Rôles : {', '.join(ROLES)}.\n"
        "RÈGLES D'ORCHESTRATION (importantes) :\n"
        "1. La première voix est la BASE, le cœur de la chanson : la mélodie centrale, jouée au PIANO ou à la GUITARE (rôle « mélodie »), présente dans toutes les sections. "
        "Les autres instruments gravitent autour d'elle (accompagnement, contre-chants, harmonies, basse) ; la batterie est ajoutée automatiquement.\n"
        "2. Choisis les autres instruments pour qu'ensemble ils soient agréables à l'oreille et adaptés au style (pas deux instruments qui jouent le même registre avec le même rôle).\n"
        "3. Un violon, une flûte, des cordes ou des cuivres ne jouent presque jamais toute la chanson : absents de l'intro, plutôt dans les refrains, "
        "parfois dans les couplets mais à volume réduit (indique alors les id de ces sections dans « reduit_dans »).\n"
        "4. La structure (sections, ordre, durées) est entièrement libre : adapte-la à la chanson.\n"
        + (f"\nInspiration (principes seulement, à ne pas recopier) :\n{inspiration}\n" if inspiration else "") +
        '\nRéponds uniquement par un objet JSON : {"titre": "...", "tonalite": "C", "sections": [{"id": "A", "nom": "Intro", "mesures": 4, '
        '"energie": "douce", "accords": ["C", "G"], "actives": ["Piano"]}], "ordre": ["A", "B"], '
        '"voix": [{"instrument": "Piano", "timbre": "", "role": "mélodie", "description": "…", "reduit_dans": []}], "explication": "…"}')
    try:
        rep = client.messages.create(model=modele, max_tokens=1800, messages=[{"role": "user", "content": consigne}])
        return plan_valide(ap._extraire_json(ap._texte(rep)), defaut, nb_voix)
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

def _systeme_voix(instrument, role):
    grave = " Écris dans le grave (de C,, à c)." if instrument == "Basse" else ""
    return (ap.SYSTEME_ABC
            .replace("1. Une seule voix mélodique.", f"1. Une seule voix ({role}).")
            .replace("5. Tessiture chantable (environ de C4 à G5).", f"5. Tessiture adaptée à l'instrument demandé ({instrument}).{grave}"))


def composer_voix(client, modele, lead_abc, plan, voix, style, mesure, tempo, tonalite, nb_unique, tentatives=3, inspiration=""):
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
        f"- Même tonalité et même chiffrage ({mesure}) que la mélodie, exactement {nb_unique} mesures, sans levée, mêmes sections, même découpage.\n"
        + (f"- L'instrument se TAIT pendant : {', '.join(se_tait)}. Écris dans ces mesures des mesures entières de silence ({silence}).\n" if se_tait else "")
        + "- Pas de liaison (-) entre la dernière mesure d'une section et la première de la suivante. Pas de reprises. Pas de symboles d'accords.\n"
        "- Ne recopie pas la mélodie à l'unisson ni à l'octave ; reste cohérent avec ses accords."
        + (f"\n\nIdées d'orchestration tirées de pièces étudiées (principes seulement) :\n{inspiration[:1200]}" if inspiration else ""))
    return ap._boucle_verifiee(client, modele, _systeme_voix(voix["instrument"], voix["role"]), consigne, nb_unique, mesure, tempo, tonalite, tentatives)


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
    dire(f"Miley compose la mélodie principale ({nb_u} mesures distinctes, {total} au total)…")
    ton = plan["tonalite"] if p["tonalite"] == "Automatique" else p["tonalite"]
    ambiance = ((p["ambiance"] + "\n") if p["ambiance"] else "") + "Plan de la chanson (une section = un thème distinct, jamais de reprises écrites) :\n" + texte_plan(plan, p["mesure"])
    lead = ap.composer_abc(client, modele, nb_u, p["tempo"], p["style"], p["mesure"], ton, ambiance, p["richesse"], True,
                           autocritique=True, inspiration=inspiration, empreintes=empreintes)
    if not lead["ok"]:
        raise ValueError("la mélodie principale n'a pas pu être vérifiée (mesures fausses) : " + " ".join(lead["problemes"]))
    ton_final = ap._tonalite_de(lead["abc"])
    voix_ok = []
    v0 = plan["voix"][0]
    abc0, _ = assembler(lead["abc"], plan, plan["titre"])
    voix_ok.append(dict(v0, abc=abc0, abc_unique=lead["abc"], ok=True, probleme=""))
    for v in plan["voix"][1:]:
        dire(f"Miley écrit la voix de {v['instrument']} ({v['role']})…")
        try:
            r = composer_voix(client, modele, lead["abc"], plan, v, p["style"], p["mesure"], p["tempo"], ton_final, nb_u, inspiration=inspiration)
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
            "reecrit_copie": lead.get("reecrit_copie", False), "tonalite": ton_final, "ambiance": p["ambiance"]}


# ------------------------------------------------------------------ écoute

def reglages_defaut(ch):
    """Réglages modifiables après la composition (instrument, timbre, volume, sections où l'instrument joue / est réduit, batterie)."""
    ids = [s["id"] for s in ch["plan"]["sections"]]
    arr = ap.arrangement_par_defaut(ch["style"])
    return {"voix": [{"instrument": v["instrument"], "timbre": v.get("timbre"), "volume": int(100 * VOLUME_ROLE.get(v["role"], 0.8)),
                      "joue": [i for i in ids], "reduit": list(v.get("reduit", []))} for v in ch["voix"]],
            "batterie": True, "kit": arr["kit"], "basse_auto": True, "accords_auto": True}


def _courbe(n, ch, a_mesure_beats, tempo, reduit, facteur=0.5):
    """Gain (par échantillon) : 'facteur' dans les sections à volume réduit, 1 ailleurs, avec de petites transitions."""
    g = np.ones(n, dtype=np.float64)
    if not reduit:
        return g
    plan = ch["plan"]
    par = {s["id"]: s["mesures"] for s in plan["sections"]}
    sec_mesure = a_mesure_beats * 60.0 / tempo
    pos = 0
    for sid in plan["ordre"]:
        a, b = int(pos * sec_mesure * ap.SR), int((pos + par[sid]) * sec_mesure * ap.SR)
        if sid in reduit:
            g[a:min(b, n)] = facteur
        pos += par[sid]
    k = max(1, int(0.04 * ap.SR))
    return np.convolve(g, np.ones(k) / k, mode="same")


def rendre_chanson(ch, reglages=None, soundfont=False):
    """Fabrique l'audio : base (avec accompagnement automatique éventuel) + les autres voix mélangées selon les réglages.
    Retourne (signal, midi_octets, avertissements, tempo)."""
    reg = reglages or reglages_defaut(ch)
    croches = _mesure_en_croches(ch["mesure"])
    voix = [(v, r) for v, r in zip(ch["voix"], reg["voix"]) if v["ok"] and v["abc"]]
    arr = ap.arrangement_par_defaut(ch["style"])
    roles = {v["role"] for v, _ in voix[1:]}
    ids_tous = [s["id"] for s in ch["plan"]["sections"]]

    def abc_de(v, r):
        muets = [i for i in ids_tous if i not in r["joue"]]
        if not muets or not v.get("abc_unique"):
            return v["abc"]
        return assembler(v["abc_unique"], ch["plan"], ch["plan"]["titre"], muets, croches)[0]

    v0, r0 = voix[0]
    a0 = ap.lire_abc(abc_de(v0, r0))
    y, midi, avert, tempo = ap.rendre(
        a0, r0["instrument"], tempo=ch["tempo"], accords=bool(reg["accords_auto"] and not roles & {"harmonie", "nappe"}),
        batterie=bool(reg["batterie"]), basse=bool(reg["basse_auto"] and "basse" not in roles), kit=reg["kit"], style_acc=arr["style_accompagnement"],
        instr_acc=arr["instrument_accords"], timbre=ap.timbre_valide(r0["instrument"], r0.get("timbre")), reverb=True, source_accords="partition")
    mb = a0.get("mesure_beats") or 4.0
    mix = [(y.astype(np.float64) * _courbe(len(y), ch, mb, tempo, r0["reduit"]), r0["volume"] / 100.0)]
    couches = list(midi)
    canaux = [3, 4, 5, 6, 7, 8, 10, 11]
    n = len(y)
    for k, (v, r) in enumerate(voix[1:]):
        a = ap.lire_abc(abc_de(v, r))
        if not a["events"]:
            continue
        yv, mv, av, _ = ap.rendre(a, r["instrument"], tempo=tempo, accords=False, basse=False, batterie=False, reverb=True,
                                  timbre=ap.timbre_valide(r["instrument"], r.get("timbre")), octave=0)
        avert += av
        mix.append((yv.astype(np.float64) * _courbe(len(yv), ch, mb, tempo, r["reduit"]), r["volume"] / 100.0))
        c = dict(mv[0])
        c["canal"] = canaux[k % len(canaux)]
        couches.append(c)
        n = max(n, len(yv))
    out = np.zeros(max(n, len(y)), dtype=np.float64)
    for sig, vol in mix:
        out[:len(sig)] += sig * vol
    out = (out / (np.max(np.abs(out)) + 1e-9) * 0.9).astype(np.float32)
    midi_octets = ap.ecrire_midi(couches, tempo)
    if soundfont:
        y_sf = ap.rendu_soundfont(midi_octets)
        if y_sf is not None:
            return y_sf, midi_octets, avert + ["Sons réalistes (SoundFont) utilisés : les volumes de l'écoute normale ne s'y appliquent pas."], tempo
        avert.append("La SoundFont n'a pas répondu : sons synthétiques utilisés.")
    return out, midi_octets, avert, tempo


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
        sortie.append(f"[V:{i + 1}]")
        sortie += corps
    return "\n".join(sortie) + "\n"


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
    ac = ch.get("accords") or {}
    if ac.get("nb_accords", 0) >= 4:
        f["coherence_accords"] = {"accords": ac["nb_accords"], "corrects": ac.get("corrects", 0)}
    return f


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
        tempo = int(ap._nb(st, "Tempo (battements par minute)", 50, 200, 100, 1, key="ch_tempo"))
    style_libre = ""
    if style.startswith("Autre"):
        style_libre = st.text_input("Précisez le style", key="ch_style_libre")
    ambiance = st.text_input("Ambiance, thème (facultatif)", key="ch_ambiance", placeholder="ex : nostalgique, dansante, lumineuse")
    c3, c4 = st.columns(2)
    with c3:
        cible = int(ap._nb(st, "Longueur visée (mesures)", 24, MAX_MESURES, 48, 4, key="ch_cible",
                           help="48 mesures en 4/4 à 100 BPM font environ 1 minute 55."))
    with c4:
        nb_voix = int(ap._nb(st, "Nombre d'instruments avec leur propre mélodie", 2, MAX_VOIX, 3, 1, key="ch_voix"))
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
                    inspi = (inspi + "\n" if inspi else "") + pref
                emps = [f["empreinte"] for f in bib if f.get("empreinte")] or None
        except ap.BibliothequeErreur as e:
            raison_bib = f"erreur de lecture ({e})"
            st.warning(f"Bibliothèque non utilisée : {e}")
        statut = st.empty()
        try:
            ch = composer_chanson(client, "claude-opus-5-5" if opus else modele,
                                  {"style": style_libre or style, "tempo": tempo, "mesure": mesure, "tonalite": tonalite, "ambiance": ambiance,
                                   "richesse": richesse, "cible": cible, "nb_voix": nb_voix},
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

    ch = st.session_state.get("chanson")
    if not ch:
        return
    plan = ch["plan"]
    st.subheader(f"🎵 {plan['titre']}")
    st.markdown(f"**Structure :** " + " → ".join({s['id']: s['nom'] for s in plan['sections']}[i] for i in plan["ordre"])
                + f" · {ch['total']} mesures · {ch['mesure']} · {int(ch['tempo'])} BPM · {ch.get('tonalite', '')}")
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
    base = reglages_defaut(ch)
    with st.expander("🎚️ Réglages des instruments (volume, remplacement, présence par section)"):
        st.caption("Modifiez puis cliquez sur « Jouer la chanson » : la mélodie reste la même, seuls l'instrument, le volume et la présence changent.")
        regl = {"voix": []}
        for k, (v, r) in enumerate(zip(ch["voix"], base["voix"])):
            if not v["ok"]:
                regl["voix"].append(r)
                continue
            st.markdown(f"**{v['instrument']} — {v['role']}**" if k else f"**Base : {v['instrument']} — {v['role']}**")
            a1, a2, a3 = st.columns(3)
            with a1:
                liste = INSTR_VOIX if k else list(BASES)
                instr = st.selectbox("Instrument", liste, index=liste.index(r["instrument"]) if r["instrument"] in liste else 0, key=f"ch_i{k}")
            with a2:
                tims = ap.TIMBRES.get(instr) or [None]
                tim = st.selectbox("Timbre", tims, index=tims.index(r["timbre"]) if r["timbre"] in tims else 0, key=f"ch_t{k}_{instr}")
            with a3:
                vol = int(ap._nb(st, "Volume (%)", 0, 150, r["volume"], 5, key=f"ch_v{k}"))
            joue = ids if not k else st.multiselect("Joue dans", ids, default=ids, format_func=lambda i: noms[i], key=f"ch_j{k}")
            red = st.multiselect("Volume réduit de moitié dans", ids, default=[i for i in r["reduit"] if i in ids],
                                 format_func=lambda i: noms[i], key=f"ch_r{k}")
            regl["voix"].append({"instrument": instr, "timbre": tim, "volume": vol, "joue": list(joue), "reduit": list(red)})
        arr0 = ap.arrangement_par_defaut(ch["style"])
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            regl["batterie"] = st.checkbox("Batterie", True, key="ch_bat2")
        with b2:
            kits = ap.TIMBRES.get("Batterie") or [arr0["kit"]]
            regl["kit"] = st.selectbox("Style de batterie", kits, index=kits.index(arr0["kit"]) if arr0["kit"] in kits else 0, key="ch_kit")
        with b3:
            regl["basse_auto"] = st.checkbox("Basse automatique", True, key="ch_bas2")
        with b4:
            regl["accords_auto"] = st.checkbox("Accords automatiques", True, key="ch_acc2")
    sf_ok = ap.soundfont_disponible()
    sf = st.checkbox("🎹 Sons réalistes (SoundFont)", False, key="ch_sf") if sf_ok else False
    if st.button("▶️ Jouer la chanson", key="ch_play"):
        try:
            with st.spinner("Synthèse de tous les instruments, cela peut prendre un moment…"):
                y, midi, av, tp = rendre_chanson(ch, regl, soundfont=sf)
                wav = ap.vers_wav(y)
                mp3 = ap.vers_mp3(wav)
            st.session_state["chanson_audio"] = {"wav": wav, "mp3": mp3, "midi": midi, "av": av,
                                                 "nom": re.sub(r"[^\w\- ]", "", plan["titre"]).strip() or "chanson"}
        except Exception as e:
            st.error(f"Synthèse impossible : {e}")
    res = st.session_state.get("chanson_audio")
    if res:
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

    # ----- apprendre de chaque chanson
    st.markdown("**Votre avis aide Miley à s'améliorer**")
    if st.session_state.get("chanson_vote"):
        st.caption("Avis déjà enregistré pour cette chanson. Merci !")
    elif not cfg:
        st.caption("La bibliothèque n'est pas configurée : l'apprentissage durable est indisponible.")
    else:
        v1, v2 = st.columns(2)
        with v1:
            rp = st.selectbox("Ce qui vous plaît (facultatif)", ["—"] + ap.RAISONS_POSITIVES + ["Belle structure", "Instruments bien répartis"], key="ch_rp")
            plus = st.button("👍 Oui, gardez-la en exemple", key="ch_up")
        with v2:
            rm = st.selectbox("Ce qui ne va pas (facultatif)", ["—"] + ap.RAISONS_NEGATIVES + ["Instruments qui se marchent dessus", "Structure monotone"], key="ch_rm")
            moins = st.button("👎 Non", key="ch_down")
        if plus or moins:
            try:
                raison = None if (rp if plus else rm) == "—" else (rp if plus else rm)
                if ch.get("inspi_ids"):
                    st.session_state["bib"] = ap.bib_voter(*cfg, set(ch["inspi_ids"]), 1 if plus else -1, raison)
                if plus:
                    st.session_state["bib"], _ = ap.bib_ajouter(*cfg, [fiche_composition(ch, 1)])
                    st.success("Merci ! La structure et les rôles de cette chanson sont rangés dans la bibliothèque (sans la mélodie) : "
                               "Miley s'en inspirera.")
                else:
                    st.success("Merci, avis noté : les sources d'inspiration utilisées seront moins favorisées.")
                st.session_state["chanson_vote"] = True
            except ap.BibliothequeErreur as e:
                st.error(str(e))
