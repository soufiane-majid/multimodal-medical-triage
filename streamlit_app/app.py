"""Streamlit clinical workstation. Inference and agent orchestration are unchanged."""
from __future__ import annotations

import hashlib
import html
import io
import json
import os, sys
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse

import streamlit as st
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentique import agent
from deep_learning import model_utils
from rag import rag_utils
from streamlit_app.assets.presentation import score_table, TraceRecorder, report_markdown, report_pdf

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Triage thoracique", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{(BASE / 'assets/style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.markdown('<div class="clinical-notice">Outil d’aide à la décision, ne remplace pas un avis médical · Projet académique · Données de démonstration uniquement</div>', unsafe_allow_html=True)

LABELS = {
    "age": "Âge", "sex": "Sexe", "symptom_duration": "Durée des symptômes",
    "allergies": "Allergies connues", "medications": "Traitements en cours",
    "history": "Antécédents médicaux", "pregnancy_status": "Grossesse en cours",
    "chest_pain": "Douleur thoracique", "expectorations": "Expectorations",
    "temperature": "Température", "spo2": "SpO₂", "respiratory_rate": "Fréquence respiratoire",
    "heart_rate": "Fréquence cardiaque", "blood_pressure": "Tension artérielle",
    "symptoms": "Symptômes / motif",
}
def load_api_key():
    try:
        key = st.secrets.get("DEEPSEEK_API_KEY", "")
        if key and key != "sk-votre-cle-ici":
            return key
    except Exception:
        pass
    return os.getenv("DEEPSEEK_API_KEY", "")

@st.cache_resource(show_spinner=False)
def get_model():
    return model_utils.load_model()

@st.cache_resource(show_spinner=False)
def get_retriever():
    return rag_utils.build_retriever()

def label(text):
    st.markdown(f'<div class="section-label">{html.escape(text)}</div>', unsafe_allow_html=True)

def empty(title, subtitle, viewer=False):
    css = "empty-panel viewer-empty" if viewer else "empty-panel"
    st.markdown(f'<div class="{css}"><strong>{html.escape(title)}</strong>'
                f'<span>{html.escape(subtitle)}</span></div>', unsafe_allow_html=True)

def input_field(key, placeholder=""):
    return st.text_input(LABELS[key], key=f"patient_{key}", placeholder=placeholder)

def yes_no(key):
    return st.selectbox(LABELS[key], ["", "non", "oui"], key=f"patient_{key}",
                        format_func=lambda x: x.capitalize() if x else "Non renseigné")

def reference_link(ref, key):
    url = ref.get("url") or ""
    if urlparse(url).scheme in ("http", "https"):
        st.link_button("Ouvrir la source", url, key=key)
    elif url:
        st.caption(url)

def apply_clarification(fields):
    for field in fields:
        st.session_state[f"patient_{field}"] = st.session_state.get(f"clarify_{field}", "")
    st.session_state["rerun_analysis"] = True

st.session_state.setdefault("patient_context", {})
st.session_state.setdefault("analysis_result", None)

with st.sidebar:
    st.markdown("## Dossier patient")
    st.caption("Saisie clinique · sans identifiant nominatif")
    label("Identité clinique")
    a, b = st.columns(2)
    with a:
        age = input_field("age", "45")
    with b:
        sex = st.selectbox("Sexe", ["", "H", "F"], key="patient_sex",
                           format_func=lambda x: {"": "Non renseigné", "H": "Homme", "F": "Femme"}[x])
    pregnancy = yes_no("pregnancy_status")
    label("Motif et symptômes")
    symptoms = st.text_area("Symptômes / motif *", key="patient_symptoms",
                            placeholder="Décrire les symptômes", height=105)
    duration = input_field("symptom_duration", "Ex. 3 jours")
    a, b = st.columns(2)
    with a:
        chest_pain = yes_no("chest_pain")
    with b:
        expectorations = yes_no("expectorations")
    with st.expander("Constantes vitales"):
        temperature = input_field("temperature", "°C")
        spo2 = input_field("spo2", "%")
        respiratory_rate = input_field("respiratory_rate", "/min")
        heart_rate = input_field("heart_rate", "bpm")
        blood_pressure = input_field("blood_pressure", "mmHg")
    label("Antécédents et traitements")
    history = input_field("history")
    allergies = input_field("allergies", "Ex. aucune")
    medications = input_field("medications", "Ex. aucun")
    run = st.button("Lancer l’analyse", type="primary", use_container_width=True)
    st.caption("Les champs vides restent non renseignés.")

patient_context = {
    "age": age, "sex": sex, "symptom_duration": duration, "allergies": allergies,
    "medications": medications, "history": history, "pregnancy_status": pregnancy,
    "chest_pain": chest_pain, "expectorations": expectorations, "temperature": temperature,
    "spo2": spo2, "respiratory_rate": respiratory_rate, "heart_rate": heart_rate,
    "blood_pressure": blood_pressure,
}
header_area = st.empty()
status_area = st.container()
imaging, clinical, evidence_tab, report_tab, trace_tab = st.tabs(
    ["Imagerie", "Symptômes", "Preuves", "Rapport", "Trace de l’agent"]
)

with imaging:
    label("Examen radiographique")
    uploaded = st.file_uploader("Radiographie thoracique (JPG / PNG)", type=["jpg", "jpeg", "png"])
    confirm_xray = st.checkbox("Je confirme que le fichier est une radiographie thoracique")
    image_bytes = uploaded.getvalue() if uploaded is not None else None
    image = None
    if image_bytes:
        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                opened.load()
                image = opened.copy()
        except Exception:
            st.error("Le fichier sélectionné est illisible. Choisissez une autre image.")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Cliché original")
        if image is not None:
            st.image(image, use_container_width=True)
            st.caption(f"{uploaded.name} · {image.width} × {image.height} px")
        else:
            empty("Aucun cliché chargé", "L’analyse textuelle reste disponible.", viewer=True)
    with right:
        scores_area = st.container()

signature = hashlib.sha256(json.dumps({
    "context": patient_context, "symptoms": symptoms,
    "image": hashlib.sha256(image_bytes).hexdigest() if image_bytes else None,
    "confirmed": confirm_xray,
}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

rerun_analysis = st.session_state.pop("rerun_analysis", False)
if run or rerun_analysis:
    st.session_state.analysis_result = None
    with status_area:
        key = load_api_key()
        if not key:
            st.error("Clé DeepSeek absente. Configurez .streamlit/secrets.toml ou DEEPSEEK_API_KEY.")
        elif not symptoms.strip():
            st.error("Renseignez les symptômes dans le dossier patient.")
        elif uploaded is not None and (not confirm_xray or image is None):
            st.error("Vérifiez et confirmez la radiographie avant l’analyse.")
        else:
            st.session_state.patient_context = patient_context
            with st.status("Analyse en cours", expanded=True) as progress:
                stage = "Chargement du modèle"
                try:
                    st.write(stage)
                    model = get_model()
                    thresholds = model_utils.load_thresholds()
                    predictions = []
                    if image is not None:
                        stage = "Analyse de la radiographie"
                        st.write(stage)
                        predictions = model_utils.predict(model, image, thresholds)
                    stage = "Chargement des sources médicales"
                    st.write(stage)
                    retriever = get_retriever()
                    stage = "Exécution du graphe clinique"
                    st.write(stage)
                    recorder = TraceRecorder()
                    result = agent.run_agent(patient_context, symptoms, predictions,
                                             retriever, key, return_details=True, callbacks=[recorder])
                    st.session_state.analysis_result = {
                        "signature": signature, "result": result, "predictions": predictions,
                        "trace": recorder.summary(),
                        "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M"),
                    }
                    progress.update(label="Analyse terminée", state="complete", expanded=False)
                except Exception as exc:
                    progress.update(label="Analyse interrompue", state="error", expanded=True)
                    st.error(f"{stage} : {type(exc).__name__}. Vérifiez les ressources locales et la connexion API.")

saved = st.session_state.analysis_result
if saved and saved["signature"] != signature:
    with status_area:
        st.warning("Le dossier a changé depuis la dernière analyse. Relancez-la pour actualiser les résultats.")
    saved = None
state_label = "Analyse enregistrée" if saved else "En attente d’analyse"
header_area.markdown(f'<div class="workspace-head"><div><div class="title">Triage thoracique</div>'
            '<div class="subtitle">Poste de lecture radiographique et revue clinique</div></div>'
            f'<div class="state">{state_label}</div></div>', unsafe_allow_html=True)
result = saved["result"] if saved else {}
predictions = saved["predictions"] if saved else []
references = result.get("references", [])
precautions = result.get("precautions", [])
missing = result.get("missing_information", [])
clarification = bool(missing and "evidence" not in result)
report = result.get("report", "")

with scores_area:
    label("Résultats de classification")
    if predictions:
        st.caption("Barres : scores du modèle. Trait sombre : seuil de décision. Scores non calibrés ; ne constituent pas un diagnostic.")
        st.markdown(score_table(predictions), unsafe_allow_html=True)
    elif saved:
        empty("Aucune analyse radiographique", "Aucun cliché n’a été soumis au modèle.")
    else:
        empty("Aucun résultat", "Lancez l’analyse pour calculer les scores.")

with clinical:
    label("Contexte clinique")
    with st.container(border=True):
        st.markdown("#### Motif")
        st.write(symptoms or "Non renseigné")
        cols = st.columns(3)
        for i, (key, value) in enumerate(patient_context.items()):
            with cols[i % 3]:
                st.caption(LABELS[key])
                st.write(value or "Non renseigné")
    label("Informations complémentaires")
    if clarification:
        st.markdown(report)
        with st.form("clarification_form"):
            for field in missing:
                st.text_input(LABELS.get(field, field), key=f"clarify_{field}")
            st.form_submit_button("Enregistrer et relancer", type="primary",
                                  on_click=apply_clarification, args=(missing,))
    elif missing:
        st.warning("Le graphe a poursuivi malgré des informations manquantes.")
        st.write(", ".join(LABELS.get(field, field) for field in missing))
    elif saved:
        st.info("Aucune demande de complément renvoyée par l’agent.")
    else:
        empty("En attente de contrôle", "Les champs à compléter apparaîtront après l’analyse.")

with evidence_tab:
    label("Passages récupérés par FAISS")
    if references:
        st.caption(f"{len(references)} passages · ordre de récupération · similarité cosinus")
        for i, ref in enumerate(references, 1):
            with st.container(border=True):
                title, metric = st.columns([4, 1])
                with title:
                    st.markdown(f"**[{i}] {ref.get('title') or 'Source sans titre'}**")
                    st.caption(" · ".join(str(ref.get(k)) for k in ("publisher", "publication_date", "section") if ref.get(k)))
                with metric:
                    similarity = ref.get("similarity")
                    st.caption("Similarité")
                    st.write(f"{similarity:.3f}" if isinstance(similarity, (int, float)) else "Non fournie")
                st.write(ref.get("passage") or "Passage non disponible séparément.")
                reference_link(ref, f"evidence_ref_{i}")
    elif result.get("evidence"):
        st.write(result["evidence"])
    else:
        empty("Aucune preuve disponible", "Le graphe doit atteindre l’étape de recherche.")

with report_tab:
    label("Document clinique")
    if clarification:
        st.info("Le rapport est suspendu : complétez le formulaire de l’onglet Symptômes.")
        st.markdown(report)
    elif report:
        if result.get("requires_review"):
            st.warning("Revue manuelle requise : le contrôle du rapport a signalé une réserve.")
        # No structured urgency field exists; do not infer a clinical level.
        if result.get("urgency_level"):
            st.write("Niveau d’urgence indiqué :", result["urgency_level"])
        else:
            st.caption("Niveau d’urgence structuré : non fourni par l’agent. Consulter le texte du rapport.")
        with st.container(border=True):
            st.markdown('<div class="report-heading"><strong>Rapport préliminaire</strong>'
                        f'<div>Analyse du {saved["timestamp"]} · Projet académique</div></div>', unsafe_allow_html=True)
            st.markdown(report)
            if precautions:
                st.markdown("#### Précautions / contre-indications relevées dans les sources")
                for p in precautions:
                    st.write(p)
            if references:
                st.markdown("#### Références récupérées")
                for i, ref in enumerate(references, 1):
                    st.write(f"[{i}] {ref.get('title') or 'Source sans titre'} — {ref.get('publisher') or ''}")
                    reference_link(ref, f"report_ref_{i}")
        exported = report_markdown(report, references, precautions, bool(result.get("requires_review")))
        a, b = st.columns(2)
        a.download_button("Exporter Markdown", exported, "rapport_triage.md", "text/markdown", use_container_width=True)
        try:
            b.download_button("Exporter PDF", report_pdf(exported), "rapport_triage.pdf", "application/pdf", use_container_width=True)
        except Exception:
            b.caption("Export PDF indisponible sur cet environnement.")
    else:
        empty("Rapport non généré", "Le document sera affiché après l’exécution de l’agent.")

with trace_tab:
    label("Exécution observée")
    steps = saved.get("trace", []) if saved else []
    if steps:
        st.caption(f"Session du {saved['timestamp']} · {len(steps)} étapes collectées localement")
        for step in steps:
            elapsed = f"{step['duration']:.2f} s" if step["duration"] is not None else "durée non disponible"
            with st.expander(f"{step['name']} · {step['kind']} · {elapsed} · {'Erreur' if step['error'] else 'Terminé'}"):
                st.caption(f"Run ID : {step['id']}")
                if step["details"]:
                    for k, v in step["details"].items():
                        st.markdown(f"**{k.replace('_', ' ')}**")
                        st.write(v)
                else:
                    st.caption("Aucune sortie structurée supplémentaire pour cette étape.")
    else:
        empty("Aucune trace disponible", "Exécutez l’agent pour observer les étapes réellement parcourues.")
    st.caption("Observabilité détaillée des évaluations : Phoenix, si le serveur est démarré.")
    st.link_button("Ouvrir Phoenix", "http://localhost:6006")
