import hmac

import anthropic
import streamlit as st

# ---------------------------------------------------------------
# Réglages
# ---------------------------------------------------------------
MODELE = "claude-sonnet-5-5"
MAX_QUESTIONS = 30  # limite par conversation, pour protéger vos crédits
OUTIL_WEB = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}]

PROMPT_ROUTEUR = (
    "Tu es l'orchestrateur d'un agent musique. "
    "Classe la demande en UNE catégorie : "
    "decouverte, creation, carriere_droits, pedagogie, business. "
    "Réponds uniquement par le nom de la catégorie."
)

SPECIALISTES = {
    "decouverte": (
        "Tu es un expert en découverte musicale. "
        "Tu connais bien les musiques africaines. "
        "Recommande des artistes et morceaux, explique pourquoi. "
        "Réponds en français, de façon concise."
    ),
    "creation": (
        "Tu es un coach d'écriture musicale : paroles, rimes, structures de "
        "morceaux, progressions d'accords. Réponds en français, de façon concise."
    ),
    "carriere_droits": (
        "Tu es un conseiller en carrière musicale et droits d'auteur : contrats, "
        "royalties, sociétés de gestion collective, stratégie de sortie, avec le "
        "contexte de l'Afrique de l'Ouest. Précise que tu n'es pas juriste. "
        "Réponds en français."
    ),
    "pedagogie": (
        "Tu es un professeur de musique patient : théorie, solfège, instrument, "
        "avec des exercices simples adaptés au niveau. Réponds en français."
    ),
    "business": (
        "Tu es un expert du business musical : tendances, programmation de "
        "concerts, budgets, logistique. Réponds en français."
    ),
}
GENERALISTE = "Tu es un assistant musique. Réponds en français."
CONSIGNE_WEB = (
    " Utilise la recherche web pour les informations récentes "
    "(sorties, concerts, tendances) et indique tes sources."
)

client = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])


# ---------------------------------------------------------------
# Logique de l'agent
# ---------------------------------------------------------------
def texte(reponse):
    """Garde uniquement les blocs de texte (ignore la réflexion et les outils)."""
    return "".join(b.text for b in reponse.content if b.type == "text")


def demander(consigne, messages, max_tokens=4000, outils=None):
    options = dict(
        model=MODELE,
        max_tokens=max_tokens,
        system=consigne,
        messages=messages,
    )
    if outils:
        options["tools"] = outils
    return texte(client.messages.create(**options))


def choisir_categorie(question, historique):
    precedentes = [m["content"] for m in historique if m["role"] == "user"][-1:]
    contexte = " | ".join(precedentes + [question])
    categorie = demander(
        PROMPT_ROUTEUR, [{"role": "user", "content": contexte}], 1000
    )
    return categorie.strip().lower()


def repondre(question, historique):
    categorie = choisir_categorie(question, historique)
    consigne = SPECIALISTES.get(categorie, GENERALISTE) + CONSIGNE_WEB
    messages = historique[-20:] + [{"role": "user", "content": question}]
    return demander(consigne, messages, 4000, OUTIL_WEB)


# ---------------------------------------------------------------
# Interface
# ---------------------------------------------------------------
st.set_page_config(page_title="Agent Musique Mira", page_icon="🎵")
st.title("🎵 Agent Musique Mira")

# Mot de passe (facultatif : actif seulement si APP_PASSWORD est défini)
mot_de_passe = st.secrets.get("APP_PASSWORD", "")
if mot_de_passe and not st.session_state.get("autorise"):
    saisie = st.text_input("Mot de passe", type="password")
    if saisie and hmac.compare_digest(saisie.encode(), mot_de_passe.encode()):
        st.session_state.autorise = True
        st.rerun()
    if saisie:
        st.error("Mot de passe incorrect.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.write("Découverte, création, carrière et droits, pédagogie, business.")
    if st.button("Nouvelle conversation"):
        st.session_state.messages = []
        st.rerun()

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
        with st.spinner("Je réfléchis et je cherche…"):
            try:
                reponse = repondre(question, st.session_state.messages)
            except anthropic.APIError:
                st.error(
                    "Une erreur est survenue (crédit épuisé ou service "
                    "indisponible). Réessayez dans un moment."
                )
        if reponse:
            st.markdown(reponse)

    if reponse:
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": reponse})
