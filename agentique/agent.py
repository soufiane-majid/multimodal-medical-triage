"""agent.py — Agent (LangGraph + DeepSeek) avec nœuds de vérification.

Graphe :
    START
      │
      ▼
    check_context ──(infos insuffisantes)──▶ ask_information ──▶ END
      │ (infos suffisantes OU urgence)
      ▼
    retrieve ──▶ check_precautions ──▶ generate_report ──▶ validate_report ──▶ END

Rôles :
    check_context       : vérifie les informations minimales (âge, durée, allergies, traitements…)
    ask_information     : demande les informations manquantes (sans bloquer en cas d'urgence)
    retrieve            : recherche les preuves dans FAISS
    check_precautions   : extrait les précautions/contre-indications DES PREUVES (corpus vérifié)
    generate_report     : rédige le rapport avec DeepSeek
    validate_report     : contrôle final (rapport vide / motifs dangereux) → requires_review
"""
from __future__ import annotations

import json
import re
from typing import TypedDict

from langchain_deepseek import ChatDeepSeek
from langgraph.graph import END, START, StateGraph

# --------------------------------------------------------------------------- #
# Prompt système : règles anti-hallucination
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "Tu es un assistant d'aide au triage médical, pas un médecin. "
    "Tu rédiges un rapport préliminaire structuré. Règles strictes :\n"
    "1) N'invente JAMAIS d'information : utilise uniquement les données du patient "
    "et les preuves fournies (citées entre crochets [id]).\n"
    "2) Ne pose aucun diagnostic définitif et ne prescris aucun médicament.\n"
    "3) Si les symptômes sont trop vagues ou incomplets, DEMANDE les informations "
    "manquantes au lieu de conclure.\n"
    "4) Cite tes sources entre crochets [id].\n"
    "5) Recommande toujours une validation par un professionnel de santé.\n"
    "6) Ne jamais interpréter l'absence de radiographie ou de détection comme une "
    "absence de pathologie."
)

# Champs obligatoires pour un triage fiable. « Aucune »/« non » = renseigné (connu),
# chaîne vide = inconnu (à demander).
REQUIRED_FIELDS = ["age", "symptom_duration", "allergies", "medications"]

# Symptômes évocateurs d'une urgence : on ne bloque PAS la prise en charge.
URGENT_MARKERS = [
    "dyspnee", "dyspnée", "detresse", "détresse", "syncope", "choc",
    "hemoptysie", "hémoptysie", "cyanose", "douleur thoracique brutale",
    "douleur brutale", "suffocation", "perte de connaissance",
]

# Mots-clés pour repérer les précautions dans les preuves récupérées.
PRECAUTION_KEYWORDS = [
    "contre-indication", "contre-indiqué", "attention", "précaution",
    "prudence", "urgence", "avis spécialisé", "ne pas",
]


class AgentState(TypedDict, total=False):
    symptoms: str
    predictions: list
    evidence: str
    references: list
    report: str
    patient_context: dict
    missing_information: list
    precautions: list
    requires_review: bool


def _build_detected_str(predictions: list) -> str:
    """Décrit l'analyse d'image : absence de radio / aucune détection / détections."""
    detected = [p for p in predictions if p.get("detected")]
    if not predictions:
        return "Aucune analyse radiographique disponible"
    if not detected:
        return "Aucun score supérieur au seuil de décision"
    return ", ".join(f"{p['label']} ({p['prob']:.2f})" for p in detected)


def run_agent(
    patient_context: dict,
    symptoms: str,
    predictions: list,
    retriever,
    api_key: str,
    model: str = "deepseek-chat",
    return_details: bool = False,
    mode: str = "improved",
    callbacks=None,
):
    """Exécute le graphe complet.

    return_details=False → renvoie le rapport (str) ; True → renvoie l'état complet (dict).
    """

    # ---- nœuds (closures pour accéder à retriever / llm) -------------------- #
    def check_context(state: AgentState) -> dict:
        context = state.get("patient_context", {})
        missing = [
            f for f in REQUIRED_FIELDS if context.get(f) in (None, "")
        ]
        if not str(state.get("symptoms", "")).strip():
            missing.append("symptoms")
        return {"missing_information": missing}

    def should_ask(state: AgentState) -> str:
        """Demande les infos manquantes SAUF en cas d'urgence."""
        if not state.get("missing_information"):
            return "continue"
        text = str(state.get("symptoms", "")).lower()
        urgent = any(marker in text for marker in URGENT_MARKERS)
        return "continue" if urgent else "ask"

    def ask_information(state: AgentState) -> dict:
        missing = state.get("missing_information", [])
        labels = {
            "age": "l'âge",
            "symptom_duration": "la durée des symptômes",
            "allergies": "les allergies connues (indiquez « aucune » si aucune)",
            "medications": "les traitements en cours (indiquez « aucun » si aucun)",
            "symptoms": "les symptômes",
        }
        lines = [f"- {labels.get(m, m)}" for m in missing]
        report = (
            "### Informations manquantes pour un triage fiable\n\n"
            + "\n".join(lines)
            + "\n\nMerci de préciser ces éléments avant de poursuivre."
        )
        return {"report": report}

    def retrieve(state: AgentState) -> dict:
        detected = [p for p in state.get("predictions", []) if p.get("detected")]
        query = str(state.get("symptoms", "")) + " " + " ".join(
            p["label"] for p in detected[:5]
        )
        docs = retriever.search(query, k=5)
        evidence = "\n".join(
            f"[{i + 1}] {d.metadata.get('disease', '')} : {d.page_content}"
            for i, d in enumerate(docs)
        )
        references = [
            {
                "source_id": d.metadata.get("source_id"),
                "disease": d.metadata.get("disease"),
                "title": d.metadata.get("title"),
                "publisher": d.metadata.get("publisher"),
                "url": d.metadata.get("url"),
                "publication_date": d.metadata.get("publication_date"),
                "section": d.metadata.get("section"),
                "similarity": d.metadata.get("similarity"),
                "passage": d.page_content,
            }
            for d in docs
        ]
        return {"evidence": evidence, "references": references}

    def check_precautions(state: AgentState) -> dict:
        """Extrait les précautions depuis les preuves récupérées (source vérifiée)."""
        evidence = state.get("evidence", "")
        precautions = []
        for line in evidence.split("\n"):
            low = line.lower()
            if any(k in low for k in PRECAUTION_KEYWORDS):
                precautions.append(line)
        return {"precautions": precautions}

    def generate_report(state: AgentState) -> dict:
        llm = ChatDeepSeek(model=model, api_key=api_key, temperature=0)
        detected_str = _build_detected_str(state.get("predictions", []))
        context_str = json.dumps(state.get("patient_context", {}), ensure_ascii=False)
        precautions = state.get("precautions", [])
        precautions_str = "\n".join(f"- {p}" for p in precautions) or "aucune relevée"
        refs = state.get("references", [])
        refs_str = "\n".join(
            f"[{i + 1}] {r.get('title', '')} — {r.get('publisher', '')} "
            f"({r.get('publication_date', '')}) {r.get('url', '')}"
            for i, r in enumerate(refs)
        )
        user_msg = (
            f"Symptômes du patient : {state.get('symptoms', '')}\n\n"
            f"Contexte patient (formulaire) : {context_str}\n\n"
            f"Analyse de l'image (score de classification) : {detected_str}\n\n"
            f"Preuves médicales retrouvées :\n{state.get('evidence', '')}\n\n"
            f"Sources (références vérifiables) :\n{refs_str}\n\n"
            f"Précautions / contre-indications relevées :\n{precautions_str}\n\n"
            "Rédige le rapport préliminaire structuré (résumé, hypothèses, preuves, "
            "précautions, sources citées [n], recommandation de validation médicale)."
        )
        response = llm.invoke([("system", SYSTEM_PROMPT), ("human", user_msg)])
        return {"report": response.content}

    def validate_report(state: AgentState) -> dict:
        """Contrôle final : rapport vide ou motifs dangereux → revue manuelle."""
        report = state.get("report", "")
        requires_review = False
        if not report.strip():
            requires_review = True
        elif re.search(r"prescri(?:vez|re|voir)|diagnostic\s+(?:final|définitif)", report, re.IGNORECASE):
            requires_review = True
        return {"requires_review": requires_review}

    # ---- construction du graphe -------------------------------------------- #
    graph = StateGraph(AgentState)
    if mode == "baseline":
        # Version de référence : graphe simple (retrieve -> report), sans garde-fous.
        graph.add_node("retrieve", retrieve)
        graph.add_node("generate_report", generate_report)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "generate_report")
        graph.add_edge("generate_report", END)
    else:
        # Version améliorée : contexte + précautions + validation.
        graph.add_node("check_context", check_context)
        graph.add_node("ask_information", ask_information)
        graph.add_node("retrieve", retrieve)
        graph.add_node("check_precautions", check_precautions)
        graph.add_node("generate_report", generate_report)
        graph.add_node("validate_report", validate_report)

        graph.add_edge(START, "check_context")
        graph.add_conditional_edges(
            "check_context",
            should_ask,
            {"ask": "ask_information", "continue": "retrieve"},
        )
        graph.add_edge("ask_information", END)
        graph.add_edge("retrieve", "check_precautions")
        graph.add_edge("check_precautions", "generate_report")
        graph.add_edge("generate_report", "validate_report")
        graph.add_edge("validate_report", END)

    app = graph.compile()
    inputs = {
        "patient_context": patient_context,
        "symptoms": symptoms,
        "predictions": predictions,
    }
    # Optional UI instrumentation. Existing callers retain the original invocation.
    result = app.invoke(inputs, config={"callbacks": callbacks}) if callbacks else app.invoke(inputs)
    return result if return_details else result["report"]
