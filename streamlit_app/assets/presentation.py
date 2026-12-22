"""Presentation helpers: score table, trace summaries, report exports."""
from __future__ import annotations

import html
import io
import os
import re
import threading
import time
from langchain_core.callbacks import BaseCallbackHandler
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def score_table(predictions: list[dict]) -> str:
    rows = []
    for p in sorted(predictions, key=lambda item: item["prob"], reverse=True):
        score = float(p["prob"])
        threshold = float(p["threshold"])
        high = bool(p["detected"])
        label = html.escape(str(p["label"]).replace("_", " "))
        rows.append(
            f'<tr><td class="pathology">{label}</td>'
            f'<td><div class="track"><div class="fill {"high" if high else ""}" '
            f'style="width:{max(0,min(score,1))*100:.2f}%"></div>'
            f'<span class="marker" style="left:{max(0,min(threshold,1))*100:.2f}%" '
            f'title="Seuil : {threshold:.3f}"></span></div></td>'
            f'<td class="number">{score:.3f}</td><td class="number">{threshold:.3f}</td>'
            f'<td class="status {"above" if high else ""}">{"Au-dessus" if high else "Sous"}</td></tr>'
        )
    return (
        '<table class="score-table"><thead><tr><th class="pathology">Pathologie</th>'
        '<th class="track-cell">Score / seuil</th><th class="number">Score</th>'
        '<th class="number">Seuil</th><th class="status">Signal</th></tr></thead>'
        '<tbody>' + "".join(rows) + '</tbody></table>'
    )


class TraceRecorder(BaseCallbackHandler):
    """Record observable events from the actual graph, locally in this session."""
    NAMES = {"LangGraph", "check_context", "should_ask", "ask_information",
             "retrieve", "check_precautions", "generate_report", "validate_report"}

    def __init__(self):
        self.rows = {}
        self.lock = threading.Lock()

    def _start(self, name, run_id, kind):
        with self.lock:
            self.rows[str(run_id)] = {"name": name, "kind": kind, "id": str(run_id),
                "start": time.perf_counter(), "duration": None, "error": False, "details": {}}

    def _end(self, run_id, outputs=None, error=False):
        with self.lock:
            row = self.rows.get(str(run_id))
            if row is None:
                return
            row["duration"] = time.perf_counter() - row["start"]
            row["error"] = error
            if isinstance(outputs, dict):
                for key in ("missing_information", "precautions", "requires_review", "evidence", "report"):
                    if key in outputs and row["name"] != "LangGraph":
                        row["details"][key] = outputs[key]
            if row["name"] == "should_ask" and isinstance(outputs, str):
                row["details"]["decision"] = outputs

    def on_chain_start(self, serialized, inputs, *, run_id, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or ""
        if name in self.NAMES:
            self._start(name, run_id, "Graphe" if name == "LangGraph" else "Étape")

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._end(run_id, outputs)

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=True)

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._start(kwargs.get("name") or (serialized or {}).get("name") or "Modèle de langage",
                    run_id, "Appel LLM")

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self._start(kwargs.get("name") or (serialized or {}).get("name") or "Modèle de langage",
                    run_id, "Appel LLM")

    def on_llm_end(self, response, *, run_id, **kwargs):
        self._end(run_id)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=True)

    def summary(self):
        return [{k: v for k, v in row.items() if k != "start"} for row in self.rows.values()]


def report_markdown(report: str, references: list, precautions: list, requires_review: bool) -> str:
    parts = ["# Rapport préliminaire", "Outil d'aide à la décision, ne remplace pas un avis médical.",
             "**Revue manuelle requise.**" if requires_review else "", report]
    if precautions:
        parts += ["## Précautions relevées dans les sources", *("- " + str(p) for p in precautions)]
    if references:
        parts += ["## Références récupérées"]
        for i, r in enumerate(references, 1):
            parts.append(f"{i}. {r.get('title') or 'Source sans titre'} — "
                         f"{r.get('publisher') or ''} ({r.get('publication_date') or 'date non renseignée'}) "
                         f"{r.get('url') or ''}")
    return "\n\n".join(p for p in parts if p)


def _font(size: int, bold: bool = False):
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [
        windows / ("arialbd.ttf" if bold else "arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def report_pdf(markdown: str) -> bytes:
    """Paginated image-based PDF using Pillow (already installed)."""
    width, height, margin = 1240, 1754, 88
    fonts = {False: _font(25), True: _font(31, True)}
    pages = []
    page = None
    draw = None
    y = 0
    def new_page():
        nonlocal page, draw, y
        page = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(page)
        draw.text((margin, 46), "TRIAGE THORACIQUE  /  RAPPORT PRÉLIMINAIRE", font=_font(19, True), fill="#245C68")
        draw.line((margin, 78, width-margin, 78), fill="#245C68", width=2)
        draw.text((margin, height-55), f"Projet académique — page {len(pages)+1}", font=_font(18), fill="#596970")
        pages.append(page)
        y = 114
    new_page()
    for raw in markdown.splitlines():
        heading = raw.startswith("#")
        line = re.sub(r"^#+\s*", "", raw).replace("**", "").replace("__", "").replace("`", "")
        if not line.strip():
            y += 17
            continue
        font = fonts[heading]
        step = 43 if heading else 34
        # Wrap even long URLs without dropping characters.
        while line:
            if draw.textlength(line, font=font) <= width-2*margin:
                chunk, line = line, ""
            else:
                cut = 1
                while cut < len(line) and draw.textlength(line[:cut+1], font=font) <= width-2*margin:
                    cut += 1
                boundary = line.rfind(" ", 0, cut)
                if boundary > 0:
                    cut = boundary
                chunk, line = line[:cut], line[cut:].lstrip()
            if y + step > height-100:
                new_page()
            draw.text((margin, y), chunk, font=font, fill="#26333B")
            y += step
        if heading:
            y += 9
    buffer = io.BytesIO()
    pages[0].save(buffer, format="PDF", save_all=True, append_images=pages[1:], resolution=150)
    return buffer.getvalue()
