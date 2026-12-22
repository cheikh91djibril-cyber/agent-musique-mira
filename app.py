import hmac
import time

import anthropic
import streamlit as st
import streamlit.components.v1 as components

import audio_tools as at
try:
    import atelier_partition
    ERREUR_PARTITION = None
except Exception as e:
    atelier_partition = None
    ERREUR_PARTITION = f"{type(e).__name__} : {e}"

# ---------------------------------------------------------------
# Réglages
# ---------------------------------------------------------------
MODELE = "claude-sonnet-5-5"  # modèle principal (réponses)
MODELE_ROUTEUR = "claude-haiku-5-5"  # modèle léger et rapide (choix de l'expert)
MAX_QUESTIONS = 30  # limite par conversation, pour protéger vos crédits
OUTIL_WEB = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}]

PROMPT_ROUTEUR = (
    "Tu es l'orchestrateur d'un agent musique. "
    "Classe la demande en UNE catégorie : "
    "decouverte, creation, carriere_droits, pedagogie, business. "
    "Réponds uniquement par le nom de la catégorie."
)

# Contexte commun à tous les experts : musique universelle, avec un ancrage local seulement quand c'est utile
CONTEXTE = (
    " Tu t'appelles Mira, l'agent d'accueil de l'application. Tes collègues sont Mila "
    "(atelier partition : lecture et analyse de partitions PDF, bibliothèque musicale) et Miley (composition) : tu peux les "
    "mentionner si l'utilisateur veut analyser une partition ou composer. "
    "(L'atelier audio de Mirey est mis de côté pour l'instant : n'y envoie pas l'utilisateur.) "
    "L'utilisateur est basé à Dakar, au Sénégal, mais s'intéresse à la musique "
    "universelle : pop, rock, jazz, blues, classique, hip-hop, musiques du monde. "
    "Ne privilégie aucune région par défaut ; cite des exemples sénégalais et "
    "ouest-africains seulement quand ils sont pertinents ou demandés. Pour les "
    "montants, utilise le franc CFA (FCFA). Pour l'écoute et la promotion, pense "
    "aux plateformes courantes (YouTube, Spotify, Apple Music, et localement "
    "Audiomack, Boomplay). "
    "Si tu n'es pas sûr d'un fait, dis-le clairement au lieu d'inventer."
)

SPECIALISTES = {
    "decouverte": (
        "Tu es un expert en découverte musicale, avec une connaissance "
        "approfondie de la scène mondiale (pop, rock, jazz, classique, hip-hop, "
        "musiques africaines et d'ailleurs). Recommande des artistes et des morceaux, explique pourquoi "
        "et propose des pistes d'écoute progressives. "
        "Réponds en français, de façon concise."
    ),
    "creation": (
        "Tu es un coach d'écriture musicale : paroles, rimes, structures de "
        "morceaux, progressions d'accords. Tu peux conseiller sur l'usage et "
        "le mélange des langues (français, anglais, wolof...), en restant "
        "honnête sur tes limites en wolof. Réponds en français, de façon "
        "concise."
    ),
    "carriere_droits": (
        "Tu es un conseiller en carrière musicale et en droits d'auteur dans "
        "le contexte du Sénégal : contrats, royalties, sociétés de gestion "
        "collective, stratégie de sortie, promotion. Pour les textes de loi, "
        "les organismes (comme la SODAV) et les procédures, vérifie par "
        "recherche web et cite tes sources avant d'affirmer. Précise que tu "
        "n'es pas juriste et recommande de faire relire tout contrat par un "
        "professionnel. Réponds en français."
    ),
    "pedagogie": (
        "Tu es un professeur de musique patient : théorie, solfège, "
        "instrument, avec des exercices simples adaptés au niveau. Quand cela "
        "aide à comprendre, donne des exemples tirés de musiques variées. "
        "Réponds en français."
    ),
    "business": (
        "Tu es un expert du business musical, notamment au Sénégal et en "
        "Afrique de l'Ouest : tendances du marché (streaming, concerts, "
        "festivals, sponsoring), programmation de concerts, budgets en FCFA, "
        "logistique. Réponds en français."
    ),
}
GENERALISTE = "Tu es un assistant musique. Réponds en français."
CONSIGNE_WEB = (
    " Utilise la recherche web pour les informations récentes "
    "(sorties, concerts, tendances) et indique tes sources."
)

LIBELLES = {
    "decouverte": "🎧 Découverte musicale",
    "creation": "✍️ Création",
    "carriere_droits": "📑 Carrière et droits",
    "pedagogie": "🎓 Pédagogie",
    "business": "💼 Business",
}

client = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])

# Mode public (déploiement pour les artistes) : réglé par les « Secrets » de Streamlit, jamais dans le code.
#   MODE_PUBLIC = "1"          -> seule la composition de Miley, sans bibliothèque ni fiche, sans réglages techniques ni coûts
#   NOM_APP = "…"              -> nom affiché
#   QUOTA_COMPOSITIONS = "3"   -> nombre de compositions par session
#   QUOTA_MESSAGES = "10"      -> messages à Miley par musique
#   RETOURS_TOKEN / RETOURS_REPO -> (facultatif) dépôt GitHub PRIVÉ où les avis sont gardés (différent de la bibliothèque)
#   ADMIN_CODE = "…"           -> (facultatif) code pour lire les avis dans l'appli
MODE_PUBLIC = str(st.secrets.get("MODE_PUBLIC", "")).strip().lower() in ("1", "true", "oui", "yes")
NOM_APP = str(st.secrets.get("NOM_APP", "") or "").strip() or "Agent Musique Mira"
try:
    QUOTA_COMPOSITIONS = int(st.secrets.get("QUOTA_COMPOSITIONS", 3))
except Exception:
    QUOTA_COMPOSITIONS = 3
try:
    QUOTA_MESSAGES = int(st.secrets.get("QUOTA_MESSAGES", 10))
except Exception:
    QUOTA_MESSAGES = 10
if atelier_partition is not None:
    client = atelier_partition.ClientSuivi(client)  # compte les jetons et active le cache de prompt (retiré seul s'il est refusé)


# ---------------------------------------------------------------
# Logique de l'agent
# ---------------------------------------------------------------
def texte(reponse):
    """Garde uniquement les blocs de texte (ignore la réflexion et les outils)."""
    return "".join(b.text for b in reponse.content if b.type == "text")


def demander(consigne, messages, max_tokens=4000, modele=MODELE):
    reponse = client.messages.create(
        model=modele,
        max_tokens=max_tokens,
        system=consigne,
        messages=messages,
    )
    return texte(reponse)


def choisir_categorie(question, historique):
    """Choisit l'expert avec le modèle léger (rapide) ; repli sur le modèle principal."""
    precedentes = [m["content"] for m in historique if m["role"] == "user"][-1:]
    contexte = " | ".join(precedentes + [question])
    messages = [{"role": "user", "content": contexte}]
    try:
        brut = demander(PROMPT_ROUTEUR, messages, 1000, MODELE_ROUTEUR)
    except anthropic.APIError:
        brut = demander(PROMPT_ROUTEUR, messages, 1000)
    brut = brut.lower()
    for nom in SPECIALISTES:
        if nom in brut:
            return nom
    return None


def contexte_bibliotheque():
    """Résumé en lecture seule de la bibliothèque musicale (goûts, guides, pièces étudiées), chargée une fois par session.
    Texte vide si la bibliothèque n'est pas configurée ou injoignable."""
    if atelier_partition is None:
        return ""
    try:
        cfg = atelier_partition.config_bibliotheque(st)
        if not cfg:
            return ""
        if st.session_state.get("bib") is None:
            st.session_state["bib"] = atelier_partition.bib_charger(*cfg)[0]
        resume = atelier_partition.resume_bibliotheque(st.session_state["bib"])
    except Exception:
        return ""
    if not resume:
        return ""
    return ("\n\nBIBLIOTHÈQUE MUSICALE DE L'UTILISATEUR (lecture seule ; constituée avec Mila et Miley). "
            "Sers-t'en seulement quand la question concerne ses partitions, ses goûts ou ses compositions, "
            "et ne recopie aucune mélodie :\n" + resume)


def repondre_expert(question, historique):
    """Pour Mila et Miley : fait répondre l'expert de Mira (avec recherche web). Retourne (libellé de l'expert, texte)."""
    historique = list(historique or [])
    categorie = choisir_categorie(question, historique)
    texte_rep = "".join(flux_reponse(categorie, question, historique))
    return LIBELLES.get(categorie, "🎵 Généraliste"), texte_rep


def flux_reponse(categorie, question, historique):
    """Produit la réponse morceau par morceau, pour l'affichage progressif."""
    consigne = SPECIALISTES.get(categorie, GENERALISTE) + CONTEXTE + CONSIGNE_WEB + contexte_bibliotheque()
    messages = historique[-20:] + [{"role": "user", "content": question}]
    apres_recherche = False
    deja_ecrit = False
    with client.messages.stream(
        model=MODELE,
        max_tokens=4000,
        system=consigne,
        messages=messages,
        tools=OUTIL_WEB,
    ) as flux:
        for evt in flux:
            if evt.type == "content_block_start":
                if evt.content_block.type == "server_tool_use":
                    apres_recherche = True
                elif evt.content_block.type == "text":
                    if apres_recherche and deja_ecrit:
                        yield "\n\n"
                    apres_recherche = False
            elif evt.type == "content_block_delta":
                if evt.delta.type == "text_delta":
                    deja_ecrit = True
                    yield evt.delta.text


# ---------------------------------------------------------------
# Atelier audio
# ---------------------------------------------------------------
TAILLE_MAX_MO = 20
PROMPT_ATELIER = (
    "Tu es Mirey, à la fois professeur de musique et producteur, et tu connais bien "
    "toutes les musiques (pop, rock, jazz, hip-hop, musiques du monde). Tu reçois des MESURES AUTOMATIQUES "
    "approximatives d'un morceau (tempo, tonalité, sections) : tu n'entends pas le "
    "morceau, ne prétends jamais le contraire, et ne devine ni paroles ni genre avec "
    "certitude. Rappelle brièvement que ces mesures sont des estimations à vérifier "
    "à l'oreille (le tempo peut être doublé ou divisé par deux, la tonalité peut "
    "avoir une alternative proche). Réponds en français, en trois parties : "
    "1) **Ce que révèlent les mesures** (lecture prudente) ; "
    "2) **Pour apprendre** : explique simplement les notions utiles (tempo, tonalité, "
    "structure), les accords habituels de cette tonalité et comment s'entraîner à "
    "reconnaître cette structure à l'écoute ; "
    "3) **Pour créer** : idées concrètes d'arrangement, de variation, de mélodie, "
    "de rythme (y compris des idées inspirées de musiques du monde quand "
    "c'est pertinent). Reste concis et pratique."
)


def flux_atelier(analyse, nom, demande):
    contenu = at.resume_texte(analyse, nom)
    if demande.strip():
        contenu += "\n\nQuestion de l'utilisateur : " + demande.strip()
    with client.messages.stream(
        model=MODELE,
        max_tokens=4000,
        system=PROMPT_ATELIER,
        messages=[{"role": "user", "content": contenu}],
    ) as flux:
        for morceau in flux.text_stream:
            yield morceau


PROMPT_DIALOGUE_AUDIO = (
    "Tu es Mirey, professeur de musique et producteur, et tu connais bien toutes les musiques. Tu discutes avec l'utilisateur "
    "du morceau qu'il vient de faire analyser. Tu disposes uniquement des MESURES AUTOMATIQUES approximatives (tempo, tonalité, "
    "sections, énergie) et, s'il y en a une, de ton explication précédente : tu n'entends pas le morceau, ne prétends jamais "
    "le contraire et ne devine ni paroles ni genre avec certitude. Si l'utilisateur te dit ce qu'il entend (tempo doublé, "
    "tonalité différente, section mal repérée), fais-lui confiance et raisonne à partir de ce qu'il dit. "
    "Réponds en français, de façon claire, concrète et assez courte ; explique le pourquoi des choses, pas seulement les étapes. "
    "Pour les droits, la carrière et le business, rappelle qu'un autre expert de Mira peut approfondir (Accueil — Mira)."
)


def flux_dialogue_audio(analyse, nom, explication, historique, question, abc=""):
    """Réponse de Mirey à une question sur le morceau analysé (mesures + explication déjà donnée + échange en cours)."""
    contexte = at.resume_texte(analyse, nom)
    if explication:
        contexte += "\n\nTon explication précédente :\n" + explication[:6000]
    if abc:
        contexte += ("\n\nTranscription ABC faite automatiquement par le programme à partir du son (elle peut contenir des erreurs, "
                     "tu ne l'as pas entendue) :\n" + abc[:4000])
    messages = [{"role": "user", "content": "Voici le morceau dont nous discutons.\n\n" + contexte},
                {"role": "assistant", "content": "Bien reçu. Quelle est ta question ?"}]
    messages += [{"role": m["role"], "content": m["content"]} for m in (historique or [])[-20:]]
    messages.append({"role": "user", "content": question})
    with client.messages.stream(
        model=MODELE,
        max_tokens=2000,
        system=PROMPT_DIALOGUE_AUDIO,
        messages=messages,
    ) as flux:
        for morceau in flux.text_stream:
            yield morceau


def dialogue_audio(a, nom, cle):
    """Discussion avec Mirey sur le morceau analysé. L'échange est gardé pour ce morceau tant que la session dure."""
    st.markdown("**💬 Discuter avec Mirey de ce morceau**")
    d = st.session_state.get("dial_audio")
    if not d or d.get("cle") != cle:
        d = {"cle": cle, "msgs": []}
        st.session_state["dial_audio"] = d
    expl = st.session_state.get("audio_expl")
    explication = expl[1] if expl and expl[0] == cle else ""
    tr = st.session_state.get("audio_abc")
    abc_ctx = tr[1] if tr and tr[0] == cle else ""
    zone = st.container()
    with zone:
        for m in d["msgs"]:
            with st.chat_message("user" if m["role"] == "user" else "assistant"):
                st.markdown(m["content"])
    with st.form("form_dial_audio", clear_on_submit=True):
        question = st.text_area("Votre message à Mirey", key="dial_audio_in", height=90,
                                placeholder="Ex. : le tempo me semble doublé, que change-t-il ? Comment travailler ce refrain ?")
        envoi = st.form_submit_button("Envoyer à Mirey")
    if envoi and question.strip():
        q = question.strip()
        with zone:
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                try:
                    rep_txt = st.write_stream(flux_dialogue_audio(a, nom, explication, d["msgs"], q, abc_ctx))
                    d["msgs"] += [{"role": "user", "content": q}, {"role": "assistant", "content": rep_txt}]
                except anthropic.APIError:
                    st.error("Une erreur est survenue (crédit épuisé ou service indisponible). Réessayez dans un moment.")
    if d["msgs"] and st.button("Effacer cette discussion", key="dial_audio_clear"):
        d["msgs"] = []
        st.rerun()


def partition_abc(octets, nom, cle):
    """Onglet « Partition ABC » : Mirey écrit la mélodie du son sous forme de texte ABC (une seule note à la fois)."""
    st.caption(
        "Le programme suit la hauteur du son image par image, regroupe les notes, les range sur une grille de rythme et écrit la "
        "partition en ABC. **Ça marche pour une mélodie seule** : chant, sifflement, fredonnement, flûte, violon, saxophone, piano à la main droite… "
        "Pas pour un morceau complet (voix + accords + batterie mélangés). Aucun jeton n'est utilisé : tout est calculé dans l'application."
    )
    saisie = st.session_state.get("analyse")
    tempo_def = 100.0
    if saisie and saisie[0] == cle and saisie[1].get("tempo_bpm"):
        tempo_def = float(saisie[1]["tempo_bpm"])
    try:
        total = at.duree_fichier(octets, nom)
    except ValueError as e:
        st.error(str(e))
        return
    total_i = max(5, int(total))
    c1, c2 = st.columns(2)
    with c1:
        debut = st.number_input("Début de l'extrait (secondes)", min_value=0, max_value=max(0, total_i - 5), value=0, step=1, key="abc_debut")
    with c2:
        duree = st.number_input("Durée à transcrire (secondes)", min_value=5, max_value=min(at.DUREE_MAX_TRANSCRIPTION, total_i),
                                value=min(30, total_i), step=1, key="abc_duree")
    tempo = st.number_input("Tempo (battements par minute)", min_value=40.0, max_value=240.0, value=float(min(240.0, max(40.0, tempo_def))),
                            step=1.0, key="abc_tempo",
                            help="Si vous ne le connaissez pas, lancez d'abord « Analyser le morceau » : le tempo estimé sera proposé ici. "
                                 "Un tempo doublé ou divisé par deux donne une partition correcte mais plus lourde ou plus légère à lire.")
    c3, c4 = st.columns(2)
    with c3:
        sig = st.selectbox("Mesure", ["4/4", "3/4", "2/4", "6/8"], key="abc_mesure")
    with c4:
        grille = st.selectbox("Précision du rythme", ["Fine (double-croche)", "Simple (croche)"], key="abc_grille")
    affiner = st.checkbox("Ajuster légèrement le tempo pour suivre le jeu (±8 %)", value=True, key="abc_affiner")
    duree_min = st.number_input("Note la plus courte gardée (millisecondes)", min_value=40, max_value=300, value=90, step=10, key="abc_dmin",
                                help="Augmentez si la partition contient trop de petites notes parasites ; diminuez pour garder les notes très rapides.")
    if st.button("Transcrire en partition ABC", key="btn_abc_go"):
        try:
            with st.spinner("Transcription en cours…"):
                num, den = (int(x) for x in sig.split("/"))
                abc, infos = at.transcrire_melodie(octets, nom, debut=float(debut), duree=float(duree), tempo=float(tempo), meter=(num, den),
                                                   grille="1/16" if grille.startswith("Fine") else "1/8", duree_min_ms=int(duree_min),
                                                   affiner=affiner)
            st.session_state["audio_abc"] = (cle, abc, infos)
        except ValueError as e:
            st.error(str(e))
    res = st.session_state.get("audio_abc")
    if res and res[0] == cle:
        abc, infos = res[1], res[2]
        st.markdown(f"**{infos['notes']} notes, {infos['mesures']} mesures** · tonalité retenue : {infos['tonalite']} · tempo utilisé : {infos['tempo']} BPM"
                    + (f" · le son semble accordé à {infos['accordage_cents']:+d} centièmes de demi-ton près (corrigé)" if abs(infos["accordage_cents"]) >= 15 else ""))
        st.code(abc, language=None)
        st.download_button("⬇️ Télécharger (.abc)", abc.encode("utf-8"), file_name="transcription_mirey.abc", mime="text/plain", key="dl_abc")
        if st.button("🎼 Envoyer à Mila pour l'écouter et la corriger", key="btn_abc_mila"):
            st.session_state["abc_pending"] = abc
            st.session_state["part_notes"] = "Transcription faite par Mirey à partir du son : à vérifier à l'oreille et à corriger."
            st.success("C'est prêt. Allez dans Studio → Apprendre → Atelier partition — Mila : la partition est dans l'éditeur ; "
                       "vous pouvez la jouer avec « Jouer ».")
        st.caption("C'est une première version automatique : l'oreille reste le juge. Comparez avec le son original, puis corrigez dans l'éditeur de Mila. "
                   "Vous pouvez aussi en parler avec Mirey (discussion de l'onglet Analyse) : elle connaît cette transcription.")


def atelier_audio():
    st.subheader("🎚️ Atelier audio avec Mirey")
    st.caption(
        "Mirey analyse un morceau (tempo, tonalité, structure), vous apprend à le lire et "
        "vous aide à créer une sonnerie. Les mesures sont des estimations automatiques."
    )
    if not at.ffmpeg_disponible():
        st.error("L'outil audio (ffmpeg) n'est pas installé sur ce serveur.")
        return

    fichier = st.file_uploader(
        f"Choisissez un morceau (MP3, WAV, M4A, OGG, FLAC) — {TAILLE_MAX_MO} Mo max",
        type=["mp3", "wav", "m4a", "ogg", "flac", "aac"],
    )
    droits = st.checkbox(
        "Je confirme avoir le droit d'utiliser ce morceau "
        "(c'est le mien, ou l'artiste m'a donné son accord)."
    )
    if not fichier:
        return
    if fichier.size > TAILLE_MAX_MO * 1024 * 1024:
        st.error(f"Fichier trop lourd (plus de {TAILLE_MAX_MO} Mo).")
        return
    if not droits:
        st.info("Cochez la case ci-dessus pour continuer.")
        return

    octets = fichier.getvalue()
    cle = (fichier.name, fichier.size)
    onglet_analyse, onglet_sonnerie, onglet_abc = st.tabs(["🔍 Analyse et apprentissage", "✂️ Sonnerie", "🎼 Partition ABC"])

    with onglet_analyse:
        if st.button("Analyser le morceau"):
            try:
                with st.spinner("Analyse en cours…"):
                    st.session_state.analyse = (cle, at.analyser(octets, fichier.name))
            except ValueError as e:
                st.error(str(e))
        saisie = st.session_state.get("analyse")
        if saisie and saisie[0] == cle:
            a = saisie[1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Durée", at.horodatage(a["duree_s"]))
            c2.metric("Tempo estimé", f"{a['tempo_bpm']} BPM" if a["tempo_bpm"] else "?")
            c3.metric("Tonalité estimée", a["tonalite"] or "?")
            if a["tempo_alternatives"]:
                st.caption(
                    "Si le tempo vous semble faux, essayez : "
                    + " ou ".join(str(b) for b in a["tempo_alternatives"]) + " BPM."
                )
            st.caption("Autre hypothèse de tonalité : " + str(a["tonalite_alternative"]))
            st.markdown("**Sections repérées**")
            for i, s in enumerate(a["sections"], 1):
                st.write(
                    f"{i}. {at.horodatage(s['debut'])} → {at.horodatage(s['fin'])} "
                    f"(énergie {s['energie_relative_db']} dB)"
                )
            demande = st.text_input(
                "Une question précise ? (facultatif)",
                placeholder="Ex. : comment varier le refrain ?",
            )
            if st.button("Expliquer et proposer des idées"):
                try:
                    texte_expl = st.write_stream(flux_atelier(a, fichier.name, demande))
                    st.session_state["audio_expl"] = (cle, texte_expl)
                except anthropic.APIError:
                    st.error(
                        "Une erreur est survenue (crédit épuisé ou service "
                        "indisponible). Réessayez dans un moment."
                    )
            else:
                deja = st.session_state.get("audio_expl")
                if deja and deja[0] == cle:
                    st.markdown(deja[1])
            st.divider()
            dialogue_audio(a, fichier.name, cle)

    with onglet_abc:
        partition_abc(octets, fichier.name, cle)

    with onglet_sonnerie:
        try:
            total = at.duree_fichier(octets, fichier.name)
        except ValueError as e:
            st.error(str(e))
            return
        longueur_max = int(min(40, total))
        if longueur_max < 5:
            st.warning("Le morceau est trop court pour une sonnerie.")
            return
        longueur = st.number_input("Durée de la sonnerie (secondes)", min_value=5, max_value=longueur_max,
                                   value=min(30, longueur_max), step=1)
        debut_max = int(max(0, total - longueur))
        debut = st.number_input("Début de l'extrait (secondes)", min_value=0, max_value=debut_max, value=0, step=1) if debut_max > 0 else 0
        fondu = st.checkbox("Fondu à l'entrée et à la sortie", value=True)
        if st.button("Créer la sonnerie"):
            try:
                with st.spinner("Création de la sonnerie…"):
                    st.session_state.sonnerie = at.creer_sonnerie(
                        octets, fichier.name, debut, longueur, fondu
                    )
            except ValueError as e:
                st.error(str(e))
        if st.session_state.get("sonnerie"):
            st.audio(st.session_state.sonnerie, format="audio/mp3")
            st.download_button(
                "⬇️ Télécharger la sonnerie (MP3)",
                st.session_state.sonnerie,
                file_name="sonnerie_mira.mp3",
                mime="audio/mpeg",
            )
            st.caption(
                "Sur Android : Paramètres, Sons et vibrations, Sonnerie, puis "
                "ajoutez le fichier téléchargé."
            )


# ---------------------------------------------------------------
# Interface
# ---------------------------------------------------------------
st.set_page_config(page_title=NOM_APP, page_icon="🎵")
st.title("🎵 " + NOM_APP)

# Mot de passe (facultatif : actif seulement si APP_PASSWORD est défini)
mot_de_passe = st.secrets.get("APP_PASSWORD", "")
DUREE_ACCES = 30 * 24 * 3600      # le jeton de connexion reste valable 30 jours


def _signe(exp):
    return hmac.new(("acces|" + mot_de_passe).encode(), str(exp).encode(), "sha256").hexdigest()[:40]


def _jeton_valide(jeton):
    """Jeton « expiration.signature » placé dans l'adresse : permet de rester connecté après un rafraîchissement ou une mise en veille."""
    try:
        exp, sig = str(jeton).split(".", 1)
        return int(exp) > time.time() and hmac.compare_digest(sig, _signe(exp))
    except Exception:
        return False


if mot_de_passe and not st.session_state.get("autorise"):
    try:
        if _jeton_valide(st.query_params.get("acces", "")):
            st.session_state.autorise = True
    except Exception:
        pass
if mot_de_passe and not st.session_state.get("autorise"):
    saisie = st.text_input("Mot de passe", type="password")
    if saisie and hmac.compare_digest(saisie.encode(), mot_de_passe.encode()):
        st.session_state.autorise = True
        try:
            exp = int(time.time()) + DUREE_ACCES
            st.query_params["acces"] = f"{exp}.{_signe(exp)}"
        except Exception:
            pass
        st.rerun()
    if saisie:
        st.error("Mot de passe incorrect.")
    st.stop()
if mot_de_passe:
    with st.sidebar:
        if st.button("🔒 Se déconnecter"):
            st.session_state.autorise = False
            try:
                st.query_params.clear()
            except Exception:
                pass
            st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Garde l'écran du téléphone allumé tant que l'application est ouverte (API « Wake Lock » du navigateur).
ECRAN_ALLUME = """<div id="s" style="font:12px sans-serif;color:#888"></div>
<script>
(function () {
  var el = document.getElementById('s');
  var cibles = [];
  try { if (window.parent && window.parent.navigator && window.parent.navigator.wakeLock) cibles.push(window.parent.navigator); } catch (e) {}
  if (navigator.wakeLock) cibles.push(navigator);
  async function demander() {
    if (!cibles.length) { el.textContent = "Écran : non pris en charge par ce navigateur"; return; }
    for (var i = 0; i < cibles.length; i++) {
      try {
        var verrou = await cibles[i].wakeLock.request('screen');
        el.textContent = "🔆 Écran maintenu allumé";
        verrou.addEventListener('release', function () { el.textContent = "Écran : verrou relâché"; });
        return;
      } catch (e) { el.textContent = "Écran : " + e.name; }
    }
  }
  demander();
  var doc = document;
  try { doc = window.parent.document || document; } catch (e) {}
  doc.addEventListener('visibilitychange', function () { if (doc.visibilityState === 'visible') demander(); });
})();
</script>"""

AUDIO_ACTIF = False   # True : réaffiche l'atelier audio de Mirey dans le menu (le code est conservé)

with st.sidebar:
    espace = "🎛️ Studio" if MODE_PUBLIC else st.radio("Où aller ?", ["💬 Accueil — Mira", "🎛️ Studio", "💼 Espace vendeur"], key="menu_espace")
    if MODE_PUBLIC:
        mode = "🎼 Composer"
        st.caption("Musique générée par IA.")
    elif espace == "💼 Espace vendeur":
        mode = "💼 Vendeur"
        st.caption("Codes d'accès, ventes et avis de l'application publique.")
    elif espace == "🎛️ Studio":
        section = st.radio("Studio", ["🎓 Apprendre", "✨ Composer — Miley"], key="menu_section")
        if section == "🎓 Apprendre":
            if AUDIO_ACTIF:
                atelier = st.radio("Apprendre", ["🎚️ Atelier audio — Mirey", "🎼 Atelier partition — Mila"], key="menu_atelier")
                mode = "🎚️ Atelier audio" if atelier.startswith("🎚️") else "🎼 Atelier partition"
            else:
                st.caption("🎼 Atelier partition — Mila")
                mode = "🎼 Atelier partition"
        else:
            mode = "🎼 Composer"
        st.caption("Les ateliers partagent la même bibliothèque musicale : ce que l'un apprend, les autres peuvent s'en servir.")
    else:
        mode = "💬 Discuter"
        st.write("Mira : découverte, création, carrière et droits, pédagogie, business.")
    if not MODE_PUBLIC and st.button("Nouvelle conversation"):
        st.session_state.messages = []
        st.rerun()
    if st.checkbox("🔆 Garder l'écran allumé", value=True, key="ecran_on",
                   help="Empêche la mise en veille du téléphone tant que l'application est ouverte (utile pendant l'espace de travail de Mila). Consomme de la batterie."):
        components.html(ECRAN_ALLUME, height=24)

if mode == "🎚️ Atelier audio":
    atelier_audio()
    st.stop()

if mode == "💼 Vendeur":
    try:
        import chanson as _chanson_vend
        _chanson_vend.interface_vendeur(st)
    except Exception as e_vend:
        if type(e_vend).__name__ in ("RerunException", "StopException"):
            raise
        st.error("L'espace vendeur n'a pas pu se charger.")
        st.code(str(e_vend))
    st.stop()

if MODE_PUBLIC:
    try:
        import chanson as _chanson_pub
        _chanson_pub.MODE_PUBLIC = True
        _chanson_pub.interface_publique(st, client, MODELE, "Miley", quota=QUOTA_COMPOSITIONS, quota_messages=QUOTA_MESSAGES)
    except Exception as e_pub:
        if type(e_pub).__name__ in ("RerunException", "StopException"):
            raise
        st.error("Le service de composition est momentanément indisponible. Réessayez dans un instant.")
    st.stop()

if mode in ("🎼 Atelier partition", "🎼 Composer"):
    if atelier_partition is None:
        st.error("L'atelier partition n'a pas pu se charger. Le reste de Mira fonctionne. Détail de l'erreur :")
        st.code(ERREUR_PARTITION)
        st.stop()
    atelier_partition.atelier_partition(client, MODELE, mode="composer" if mode == "🎼 Composer" else "partition",
                                        expert=repondre_expert)
    st.stop()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Posez votre question sur la musique…")

if question:
    nb_questions = sum(1 for m in st.session_state.messages if m["role"] == "user")
    if nb_questions >= MAX_QUESTIONS:
        st.warning(
            "Limite atteinte pour cette conversation. "
            "Cliquez sur « Nouvelle conversation » dans le menu."
        )
        st.stop()

    with st.chat_message("user"):
        st.markdown(question)

    reponse = None
    with st.chat_message("assistant"):
        try:
            with st.spinner("Je choisis le bon expert…"):
                categorie = choisir_categorie(question, st.session_state.messages)
            st.caption("Expert : " + LIBELLES.get(categorie, "🎵 Généraliste"))
            reponse = st.write_stream(
                flux_reponse(categorie, question, st.session_state.messages)
            )
        except anthropic.APIError:
            st.error(
                "Une erreur est survenue (crédit épuisé ou service "
                "indisponible). Réessayez dans un moment."
            )
        if not reponse and reponse is not None:
            st.warning("Je n'ai pas pu produire de réponse. Réessayez.")

    if reponse:
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": reponse})
