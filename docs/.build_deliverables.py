from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from io import BytesIO
from pathlib import Path

import cairosvg
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches as PptInches, Pt as PptPt


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
TEMPLATE = DOCS / "AI4Good Cameroun - Template Présentation Clair.pptx"
SAAR_LOGO = DOCS / "SAAR_Lab_Logo.png"
NAVY = "#16324F"
BLUE = "#2878B5"
TEAL = "#26A69A"
GOLD = "#E8A838"
INK = "#263238"
MUTED = "#607080"
PALE = "#F2F7FA"


def element_id() -> str:
    return uuid.uuid4().hex[:8]


def svg_box(x: int, y: int, w: int, h: int, title: str, detail: str, color: str) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="#ffffff" '
        f'stroke="{color}" stroke-width="3"/>'
        f'<text x="{x + w / 2}" y="{y + 43}" text-anchor="middle" class="title">{title}</text>'
        f'<text x="{x + w / 2}" y="{y + 79}" text-anchor="middle" class="detail">{detail}</text>'
    )


def make_svg(name: str, title: str, subtitle: str, boxes: list[tuple], arrows: list[tuple]) -> str:
    content = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="430" viewBox="0 0 1400 430">',
        "<style>",
        "text{font-family:Arial,Helvetica,sans-serif;fill:#16324F}",
        ".heading{font-size:27px;font-weight:700}.sub{font-size:16px;fill:#607080}",
        ".title{font-size:19px;font-weight:700}.detail{font-size:15px;fill:#607080}",
        ".arrow{stroke:#607080;stroke-width:3;fill:none;marker-end:url(#arrow)}",
        ".note{font-size:14px;fill:#607080}",
        "</style>",
        '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#607080"/></marker></defs>',
        f'<text x="48" y="52" class="heading">{title}</text>',
        f'<text x="48" y="82" class="sub">{subtitle}</text>',
    ]
    for x1, y1, x2, y2 in arrows:
        content.append(f'<path d="M{x1},{y1} L{x2},{y2}" class="arrow"/>')
    for box in boxes:
        content.append(svg_box(*box))
    content.append('<text x="48" y="400" class="note">Conceptual diagram; no measured values shown.</text>')
    content.append("</svg>")
    return "\n".join(content)


def ex_rect(x: int, y: int, w: int, h: int, label: str, color: str, seed: int) -> list[dict]:
    rect_id, text_id = element_id(), element_id()
    common = {
        "angle": 0,
        "strokeColor": color,
        "backgroundColor": "#ffffff",
        "fillStyle": "solid",
        "strokeWidth": 2,
        "strokeStyle": "solid",
        "roughness": 1,
        "opacity": 100,
        "groupIds": [],
        "frameId": None,
        "seed": seed,
        "version": 1,
        "versionNonce": seed * 31,
        "isDeleted": False,
        "updated": int(time.time() * 1000),
        "link": None,
        "locked": False,
    }
    rect = {
        **common,
        "id": rect_id,
        "type": "rectangle",
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "roundness": {"type": 3},
        "boundElements": [{"type": "text", "id": text_id}],
    }
    text = {
        **common,
        "id": text_id,
        "type": "text",
        "x": x + 12,
        "y": y + 15,
        "width": w - 24,
        "height": h - 30,
        "roundness": None,
        "backgroundColor": "transparent",
        "strokeWidth": 1,
        "boundElements": None,
        "fontSize": 20,
        "fontFamily": 2,
        "text": label,
        "rawText": label,
        "textAlign": "center",
        "verticalAlign": "middle",
        "containerId": rect_id,
        "originalText": label,
        "lineHeight": 1.25,
        "autoResize": False,
        "fixedWidth": True,
        "fixedHeight": True,
    }
    return [rect, text]


def ex_arrow(x: int, y: int, w: int, seed: int) -> dict:
    return {
        "id": element_id(),
        "type": "arrow",
        "x": x,
        "y": y,
        "width": w,
        "height": 0,
        "angle": 0,
        "strokeColor": MUTED,
        "backgroundColor": "transparent",
        "fillStyle": "solid",
        "strokeWidth": 2,
        "strokeStyle": "solid",
        "roughness": 1,
        "opacity": 100,
        "groupIds": [],
        "frameId": None,
        "roundness": {"type": 2},
        "seed": seed,
        "version": 1,
        "versionNonce": seed * 31,
        "isDeleted": False,
        "boundElements": None,
        "updated": int(time.time() * 1000),
        "link": None,
        "locked": False,
        "points": [[0, 0], [w, 0]],
        "lastCommittedPoint": None,
        "startBinding": None,
        "endBinding": None,
        "startArrowhead": None,
        "endArrowhead": "arrow",
        "elbowed": False,
    }


def write_excalidraw(path: Path, elements: list[dict]) -> None:
    path.write_text(
        json.dumps(
            {
                "type": "excalidraw",
                "version": 2,
                "source": "https://excalidraw.com",
                "elements": elements,
                "appState": {
                    "viewBackgroundColor": "#ffffff",
                    "gridSize": None,
                    "currentItemFontFamily": 2,
                    "currentItemStrokeColor": NAVY,
                    "currentItemBackgroundColor": "#ffffff",
                    "currentItemFillStyle": "solid",
                    "currentItemStrokeWidth": 2,
                    "currentItemStrokeStyle": "solid",
                    "currentItemRoughness": 1,
                    "currentItemOpacity": 100,
                    "zoom": {"value": 0.8},
                    "scrollX": 0,
                    "scrollY": 0,
                },
                "files": {},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def create_diagrams() -> tuple[Path, Path, Path]:
    pipeline = DOCS / "cascade_hunter_pipeline"
    boxes = [
        (55, 150, 210, 135, "Observed map", "current + dI/dV", BLUE),
        (325, 150, 210, 135, "Propose", "gate-map search\\n+ optional CNN", TEAL),
        (595, 150, 210, 135, "Fit exactly", "profile instrument\\nparameters", GOLD),
        (865, 150, 210, 135, "Calibrate", "candidate\\nprobabilities", BLUE),
        (1135, 150, 210, 135, "Decide", "maximize expected\\nnear-hit", TEAL),
    ]
    svg = make_svg(
        pipeline.name,
        "Cascade Hunter: analysis by synthesis",
        "A shortlist is only a proposal; the final ranking comes from reproducing the measured current.",
        boxes,
        [(265, 217, 325, 217), (535, 217, 595, 217), (805, 217, 865, 217), (1075, 217, 1135, 217)],
    )
    (DOCS / f"{pipeline.name}.svg").write_text(svg, encoding="utf-8")
    elements: list[dict] = []
    for index, (x, y, w, h, title, detail, color) in enumerate(boxes, 1):
        elements += ex_rect(x, y, w, h, f"{title}\n{detail.replace(chr(10), ' ')}", color, index)
    for index, x in enumerate([265, 535, 805, 1075], 30):
        elements.append(ex_arrow(x, 217, 60, index))
    write_excalidraw(DOCS / f"{pipeline.name}.excalidraw", elements)

    gate = DOCS / "gate_map_search"
    gate_boxes = [
        (65, 155, 255, 140, "Observed columns", "each gate value has\\na measured current", BLUE),
        (390, 155, 255, 140, "Cost table E[j, i]", "column j vs. theory\\nfilling i", TEAL),
        (715, 155, 255, 140, "Enumerate maps", "lookup costs for\\neach gate calibration", GOLD),
        (1040, 155, 255, 140, "Refine locally", "optimize continuous\\nparameters", BLUE),
    ]
    svg = make_svg(
        gate.name,
        "Gate calibration is a discrete search",
        "Nearest-filling assignment makes the objective a staircase, so a gradient alone can stall.",
        gate_boxes,
        [(320, 225, 390, 225), (645, 225, 715, 225), (970, 225, 1040, 225)],
    )
    (DOCS / f"{gate.name}.svg").write_text(svg, encoding="utf-8")
    elements = []
    for index, (x, y, w, h, title, detail, color) in enumerate(gate_boxes, 1):
        elements += ex_rect(x, y, w, h, f"{title}\n{detail.replace(chr(10), ' ')}", color, index + 10)
    for index, x in enumerate([320, 645, 970], 50):
        elements.append(ex_arrow(x, 225, 70, index))
    write_excalidraw(DOCS / f"{gate.name}.excalidraw", elements)
    pipeline_png = DOCS / f"{pipeline.name}.png"
    gate_png = DOCS / f"{gate.name}.png"
    fingerprint_png = DOCS / "cascade_fingerprint.png"
    cairosvg.svg2png(url=str(DOCS / f"{pipeline.name}.svg"), write_to=str(pipeline_png), output_width=1800)
    cairosvg.svg2pdf(url=str(DOCS / f"{pipeline.name}.svg"), write_to=str(DOCS / f"{pipeline.name}.pdf"))
    cairosvg.svg2png(url=str(DOCS / f"{gate.name}.svg"), write_to=str(gate_png), output_width=1800)
    fingerprint_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="600" height="600" viewBox="0 0 600 600">
<defs><clipPath id="clip"><circle cx="300" cy="300" r="278"/></clipPath></defs>
<circle cx="300" cy="300" r="288" fill="#ffffff" stroke="#2878B5" stroke-width="12"/>
<g clip-path="url(#clip)">
<rect x="22" y="22" width="556" height="556" fill="#F2F7FA"/>
<path d="M118 430V150M118 430H492" fill="none" stroke="#607080" stroke-width="5"/>
<path d="M130 375 C185 365 187 235 242 225 C287 218 293 346 342 338 C390 330 388 178 452 165"
 fill="none" stroke="#26A69A" stroke-width="12" stroke-linecap="round"/>
<path d="M130 400 C184 393 191 288 242 278 C287 271 296 372 342 365 C391 355 400 225 452 212"
 fill="none" stroke="#2878B5" stroke-width="8" stroke-linecap="round" opacity=".8"/>
<text x="295" y="495" text-anchor="middle" fill="#16324F" font-family="Arial,sans-serif"
 font-size="25" font-weight="700">CASCADE FINGERPRINT</text>
<text x="295" y="531" text-anchor="middle" fill="#607080" font-family="Arial,sans-serif"
 font-size="19">SCHEMATIC · NOT MEASURED DATA</text>
</g></svg>"""
    (DOCS / "cascade_fingerprint.svg").write_text(fingerprint_svg, encoding="utf-8")
    cairosvg.svg2png(url=str(DOCS / "cascade_fingerprint.svg"), write_to=str(fingerprint_png), output_width=1200)
    return pipeline_png, gate_png, fingerprint_png


def add_paragraph(doc: Document, text: str, style: str | None = None):
    p = doc.add_paragraph(style=style)
    p.add_run(text)
    return p


def create_logo_mark() -> bytes:
    with Image.open(SAAR_LOGO) as source:
        mark = source.convert("RGBA").crop((42, 30, 288, 250))
    pixels = mark.load()
    for y in range(mark.height):
        for x in range(mark.width):
            red, green, blue, alpha = pixels[x, y]
            if red < 35 and green < 50 and blue < 90:
                pixels[x, y] = (red, green, blue, 0)
    output = BytesIO()
    mark.save(output, format="PNG")
    return output.getvalue()


def replace_template_brand_assets(presentation: Path) -> None:
    blank = BytesIO()
    Image.new("RGBA", (2, 2), (255, 255, 255, 0)).save(blank, format="PNG")
    brand_mark = create_logo_mark()
    replacements = {
        "ppt/media/image1.png": blank.getvalue(),
        "ppt/media/image2.png": blank.getvalue(),
        "ppt/media/image3.png": blank.getvalue(),
        "ppt/media/image5.png": blank.getvalue(),
        "ppt/media/image6.png": brand_mark,
        "ppt/media/image7.png": brand_mark,
        "ppt/media/image8.png": brand_mark,
    }

    with zipfile.ZipFile(presentation, "r") as source:
        names = set(source.namelist())
        missing = replacements.keys() - names
        if missing:
            raise ValueError(f"Template branding assets changed; missing {sorted(missing)}")
        with tempfile.NamedTemporaryFile(dir=presentation.parent, suffix=".pptx", delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            with zipfile.ZipFile(temp_path, "w") as updated:
                for item in source.infolist():
                    data = replacements.get(item.filename)
                    updated.writestr(item, data if data is not None else source.read(item.filename))
            os.replace(temp_path, presentation)
        finally:
            temp_path.unlink(missing_ok=True)


def create_docx(architecture_figure: Path, pipeline_figure: Path) -> Path:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)
    section.header_distance = Inches(0.12)
    section.footer_distance = Inches(0.25)
    logo_header = section.header.paragraphs[0]
    logo_header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    logo_header.add_run().add_picture(str(SAAR_LOGO), width=Inches(0.65))

    styles = doc.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(9.2)
    styles["Normal"].font.color.rgb = RGBColor(38, 50, 56)
    styles["Normal"].paragraph_format.space_after = Pt(4)
    for name, size, color in [("Title", 24, NAVY), ("Heading 1", 15, NAVY), ("Heading 2", 11, BLUE)]:
        styles[name].font.name = "Aptos Display"
        styles[name].font.size = Pt(size)
        styles[name].font.bold = True
        styles[name].font.color.rgb = RGBColor.from_string(color.lstrip("#"))

    title = doc.add_paragraph(style="Title")
    title.paragraph_format.space_after = Pt(1)
    title.add_run("Cascade Hunter")
    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(7)
    run = subtitle.add_run("Reconstructing magic-angle graphene cascades by analysis-by-synthesis")
    run.italic = True
    run.font.size = Pt(10.5)
    run.font.color.rgb = RGBColor.from_string(MUTED.lstrip("#"))

    doc.add_heading("Project summary", level=1)
    add_paragraph(
        doc,
        "Cascade Hunter is a reproducible solution for identifying the simulated theory point behind "
        "a tunnelling-spectroscopy pseudo-experiment. Instead of asking a classifier to guess the label, "
        "it forward-models candidate cascades and asks which one best reproduces the observed current."
    )
    doc.add_heading("Method", level=1)
    add_paragraph(
        doc,
        "The solver first proposes a shortlist with a physics-informed gate-map table search; an optional "
        "CNN can add candidates but does not make the final decision. For each candidate, it fits instrument "
        "nuisance parameters and profiles a scale for every gate column. A calibrated probability over "
        "candidates is then converted into the prediction that maximizes expected near-hit score, with "
        "finite uncertainty estimates."
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(str(pipeline_figure), width=Inches(6.7))
    caption = doc.add_paragraph("Cascade Hunter workflow and submission-validation scope.", style="Caption")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_after = Pt(3)
    doc.add_heading("Why the search is structured this way", level=1)
    add_paragraph(
        doc,
        "The pseudo-experiment generator is deterministic when noise is disabled, and the current channel "
        "has no additive pseudo-noise. Column-wise multiplicative effects can therefore be profiled out. "
        "Gate calibration is different: nearest-filling assignment makes the objective a staircase with "
        "zero gradient over broad regions. The solver precomputes a column-by-filling cost table, searches "
        "candidate gate maps by lookup, then locally refines the best settings."
    )
    doc.add_page_break()
    doc.add_heading("Evidence and limitations", level=1)
    add_paragraph(
        doc,
        "The repository reports four focused checks: the noise-free-current property (G0), agreement "
        "between the forward operator and generator (G1), recovery of the true cascade (G2), and "
        "distinguishability of important neighboring candidates (G3). On the official 60-map dev split, "
        "Cascade Hunter reached 1.00 near-hit rate for easy and medium maps and 0.90 for hard maps, "
        "with exact hits of 1.00 / 1.00 / 0.60; overall near-hit rate was 0.975."
    )
    add_paragraph(
        doc,
        "The official 240-map test score is withheld by the challenge, so it cannot be stated or inferred "
        "from dev. Final submission readiness depends on publishing the test submission, preserving the "
        "reproducing commit, and completing the short video and 1–2 page summary."
    )
    doc.add_heading("Real-data interpretation", level=1)
    add_paragraph(
        doc,
        "For measured samples, the objective changes to noise-weighted χ² and instrument priors are informed "
        "by panel metadata. Fits should be interpreted alongside residual maps and the QMC reference: the "
        "fast IPT theory is known to narrow pinned windows and move resets earlier. Report the authors’ "
        "twist-angle measurement only as a post-fit check, not as an input."
    )
    doc.add_heading("Recommended next steps", level=1)
    add_paragraph(
        doc,
        "1. Submit the final test CSV and uncertainties from the verified public commit.\n"
        "2. Record the required 2-minute project video and keep the 1–2 page summary concise.\n"
        "3. Preserve the public repository, README, results, and reproduction command."
    )
    doc.add_heading("Reproduce", level=1)
    code = add_paragraph(doc, "pip install -e \".[hunt]\" && bash scripts/run_all.sh")
    for run in code.runs:
        run.font.name = "Consolas"
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor.from_string(BLUE.lstrip("#"))
    add_paragraph(doc, "Code: github.com/omniscale-ai/cascade-hunters  ·  Solution implementation: Hashirama21")

    out = DOCS / "Cascade_Hunter_Project_Write-Up.docx"
    doc.save(out)
    return out


def set_shape_text(shape, text: str) -> None:
    if not getattr(shape, "has_text_frame", False):
        return
    frame = shape.text_frame
    paragraphs = frame.paragraphs
    parts = text.split("\n")
    for i, paragraph in enumerate(paragraphs):
        value = parts[i] if i < len(parts) else ""
        if paragraph.runs:
            paragraph.runs[0].text = value
            for run in paragraph.runs[1:]:
                run.text = ""
        else:
            paragraph.text = value
    if len(parts) > len(paragraphs):
        for value in parts[len(paragraphs):]:
            p = frame.add_paragraph()
            p.text = value


def walk_shapes(shapes):
    for shape in shapes:
        yield shape
        if getattr(shape, "shape_type", None) == 6:
            yield from walk_shapes(shape.shapes)


def replace_text_in_slide(slide, replacements: dict[str, str], contains: bool = False) -> None:
    for shape in walk_shapes(slide.shapes):
        if not getattr(shape, "has_text_frame", False):
            continue
        current = shape.text
        if current in replacements:
            set_shape_text(shape, replacements[current])
        elif contains:
            for old, new in replacements.items():
                if old in current:
                    set_shape_text(shape, current.replace(old, new))
                    break


def replace_occurrences(slide, old: str, values: list[str]) -> None:
    remaining = iter(values)
    for shape in walk_shapes(slide.shapes):
        if getattr(shape, "has_text_frame", False) and shape.text == old:
            value = next(remaining, None)
            if value is not None:
                set_shape_text(shape, value)


def add_footer_text(slide, text: str, x: float = 2.02, y: float = 10.24, w: float = 9.0, h: float = 0.6):
    box = slide.shapes.add_textbox(PptInches(x), PptInches(y), PptInches(w), PptInches(h))
    tf = box.text_frame
    tf.text = text
    tf.paragraphs[0].font.size = PptPt(10)
    tf.paragraphs[0].font.color.rgb = __import__("pptx").dml.color.RGBColor(96, 112, 128)


def remove_slide_body(slide) -> None:
    for shape in list(slide.shapes):
        if 1.7 < shape.top / 914400 < 10.0:
            shape._element.getparent().remove(shape._element)


def create_deck(architecture_figure: Path, pipeline_figure: Path) -> Path:
    prs = Presentation(str(TEMPLATE))
    if len(prs.slides) != 12:
        raise ValueError(f"Expected 12 template slides, found {len(prs.slides)}")
    slides = prs.slides
    replace_text_in_slide(
        slides[0],
        {
            "AI4Good": "CASCADE",
            "Cameroun": "HUNTER",
            "Kickoff communautaire": "Analysis by synthesis",
            "[DATE]   ·   [LIEU]   ·   [FORMAT]": "MIC HACKATHON 3  ·  15–17 DECEMBER 2026",
            "Hub Leaders Cameroon : Melvin Fokam · Yvan Pimi": "Solution implementation: Hashirama21",
        },
    )
    replace_text_in_slide(
        slides[1],
        {
            "Agenda": "From spectra to parameters",
            "Le mot d'ouverture": "The cascade identification task",
            "AI for Good et la communauté YAIL": "Why forward modelling beats label guessing",
            "Nos chantiers 2026": "How the inversion pipeline works",
            "Échanges et networking": "What is validated — and what remains",
            "AI4Good Cameroun  ·  Kickoff communautaire": "CASCADE HUNTER  ·  PROJECT DELIVERABLES",
        },
    )
    replace_text_in_slide(
        slides[2],
        {
            "Titre de la section": "A spectrum is a fingerprint",
            "Une phrase courte pour introduire la partie.": "Twisted graphene shows a cascade of pinned peaks and integer-filling resets. The task is to infer which simulated theory point generated each microscope-like map.",
            "AI4Good Cameroun  ·  Kickoff communautaire": "01  ·  THE CHALLENGE",
        },
    )
    replace_text_in_slide(
        slides[3],
        {
            "Une idée par diapositive": "The core idea: reproduce, then rank",
            "AI4Good Cameroun  ·  Kickoff communautaire": "02  ·  THE INSIGHT",
        },
    )
    for shape in walk_shapes(slides[3].shapes):
        if getattr(shape, "has_text_frame", False) and shape.text.startswith("Premier point clé"):
            set_shape_text(
                shape,
                "The simulator is public and deterministic when noise is off\n"
                "Current noise is additive-noise-free in pseudo-experiments\n"
                "Profile instrument effects instead of asking a network to guess\n"
                "Use a near-hit-aware decision, not just the top label",
            )
    replace_text_in_slide(
        slides[4],
        {
            "CONTEXTE": "METHOD",
            "Un titre court sur deux lignes": "Invert the microscope model",
            "Deux ou trois phrases maximum pour expliquer l'idée. Le visuel à droite porte le message.": "A physics-informed search proposes candidate cascades. Exact fitting then adjusts nuisance parameters to reproduce the measured current. Calibrated candidate probabilities drive the final prediction.",
            "Glisser une image ici": "",
            "AI4Good Cameroun  ·  Kickoff communautaire": "03  ·  THE PIPELINE",
        },
    )
    replace_text_in_slide(
        slides[5],
        {
            "Chiffres clés": "Project scale & operator check",
            "participant·e·s attendu·e·s": "theory grid nodes",
            "intervenant·e·s": "hidden test maps",
            "ateliers pratiques": "parameters: θ, ε, w₀/w₁",
            "partenaires": "operator agreement ~10⁻¹³",
            "AI4Good Cameroun  ·  Kickoff communautaire": "04  ·  SCALE & CHECKS",
        },
    )
    replace_occurrences(slides[5], "[00]", ["86", "240", "3", "G1"])
    replace_text_in_slide(
        slides[6],
        {
            "Une citation courte et forte, qui tient sur trois lignes au maximum.": "Reproduce the cascade; don't guess.",
            "“": "",
            "[NOM]": "PROJECT PRINCIPLE",
            "[Titre / Organisation]": "Analysis by synthesis · Cascade Hunter",
            "AI4Good Cameroun  ·  Kickoff communautaire": "05  ·  THE DESIGN PRINCIPLE",
            "Photo": "",
        },
    )
    replace_text_in_slide(
        slides[7],
        {
            "Intervenant·e·s": "Four stages of the inversion",
            "AI4Good Cameroun  ·  Kickoff communautaire": "06  ·  FOUR STAGES",
        },
    )
    replace_occurrences(slides[7], "[NOM]", ["DATA", "PROPOSE", "FIT", "CALIBRATE"])
    replace_occurrences(
        slides[7],
        "[Titre / Organisation]",
        [
            "86 theory nodes; pseudo maps at three difficulty levels",
            "Gate-map table search; optional CNN only proposes",
            "Profile scales and instrument nuisance parameters",
            "Calibrate probabilities; decide for near-hit utility",
        ],
    )
    replace_text_in_slide(
        slides[8],
        {
            "Programme": "Official dev benchmark (n = 60)",
            "Accueil et café": "Easy exact / near: 1.00 / 1.00",
            "Ouverture et présentation de la communauté": "Medium exact / near: 1.00 / 1.00",
            "Panel : l'IA au service des défis locaux": "Hard exact / near: 0.60 / 0.90",
            "Ateliers en petits groupes": "Overall near-hit: 0.975",
            "Clôture et networking": "Test score remains withheld",
            "AI4Good Cameroun  ·  Kickoff communautaire": "07  ·  EVALUATION",
        },
    )
    replace_occurrences(slides[8], "[00:00]", ["EASY", "MEDIUM", "HARD", "OVERALL", "TEST"])
    replace_text_in_slide(
        slides[9],
        {
            "Partenaires": "Forward-model checks & limits",
            "AI4Good Cameroun  ·  Kickoff communautaire": "08  ·  EVIDENCE & LIMITS",
        },
    )
    replace_occurrences(
        slides[9],
        "[LOGO]",
        [
            "G0 · Current is noise-free",
            "G1 · Operator ≈ 10⁻¹³",
            "G2 · Recovery checked",
            "G3 · Neighbors distinguished",
            "60 official dev maps",
            "Official dev 0.975",
            "86 theory nodes",
            "240 test score withheld",
        ],
    )
    replace_text_in_slide(
        slides[10],
        {
            "Rejoins la communauté": "Reproduce the solution",
            "Inscris-toi en deux minutes via le formulaire.": "Install the optional hunter dependencies and run the checked pipeline.",
            "[LIEN_FORM]": "github.com/omniscale-ai/cascade-hunters",
            "QR code": "",
            "AI4Good Cameroun  ·  Kickoff communautaire": "09  ·  REPRODUCIBILITY",
        },
    )
    # Include the exact command in a prominent editable text box.
    cmd = slides[10].shapes.add_textbox(PptInches(1.12), PptInches(8.0), PptInches(10.0), PptInches(0.55))
    cmd.text_frame.text = "pip install -e \".[hunt]\" && bash scripts/run_all.sh"
    cmd.text_frame.paragraphs[0].font.size = PptPt(15)
    slides[4].shapes.add_picture(
        str(pipeline_figure),
        PptInches(10.55),
        PptInches(2.2),
        width=PptInches(8.95),
    )
    replace_text_in_slide(
        slides[11],
        {
            "Merci": "Next steps",
            "Restons en contact": "Submission-ready deliverables need final export.",
            "LinkedIn   [LIEN]": "Publish final test CSV from the public commit",
            "Instagram   [LIEN]": "Record the 2-minute project video",
            "E-mail   [LIEN]": "Finish the 1–2 page summary",
            "Hub Leaders Cameroon : Melvin Fokam · Yvan Pimi": "Code: github.com/omniscale-ai/cascade-hunters",
        },
    )

    for shape in list(slides[10].shapes):
        if shape.left / 914400 > 11.8 and 2.8 < shape.top / 914400 < 7.1:
            shape._element.getparent().remove(shape._element)
    repo_panel = slides[10].shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        PptInches(12.14),
        PptInches(2.99),
        PptInches(3.92),
        PptInches(3.92),
    )
    repo_panel.fill.solid()
    repo_panel.fill.fore_color.rgb = __import__("pptx").dml.color.RGBColor(255, 255, 255)
    repo_panel.line.color.rgb = __import__("pptx").dml.color.RGBColor(224, 230, 238)
    repo_card = slides[10].shapes.add_textbox(
        PptInches(12.4), PptInches(4.1), PptInches(3.4), PptInches(2.3)
    )
    repo_card.text_frame.text = "GITHUB\nomniscale-ai/\ncascade-hunters"
    for paragraph in repo_card.text_frame.paragraphs:
        paragraph.alignment = 1
        for run in paragraph.runs:
            run.font.size = PptPt(25 if paragraph.text == "GITHUB" else 18)
            run.font.bold = paragraph.text == "GITHUB"
            run.font.color.rgb = __import__("pptx").dml.color.RGBColor.from_string(NAVY.lstrip("#"))
    slides[0].shapes.add_picture(
        str(SAAR_LOGO),
        PptInches(13.0),
        PptInches(2.35),
        width=PptInches(5.1),
    )
    slides[11].shapes.add_picture(
        str(SAAR_LOGO),
        PptInches(16.45),
        PptInches(7.05),
        width=PptInches(3.35),
    )
    out = DOCS / "Cascade_Hunter_Project_Presentation.pptx"
    prs.save(out)
    replace_template_brand_assets(out)
    return out


def export_pdf(source: Path) -> Path:
    output_dir = source.parent
    subprocess.run(
        ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", str(output_dir), str(source)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return output_dir / f"{source.stem}.pdf"


def main() -> None:
    if not TEMPLATE.exists():
        raise FileNotFoundError(f"PowerPoint template is missing: {TEMPLATE}")
    if not SAAR_LOGO.exists():
        raise FileNotFoundError(f"SAAR Lab logo is missing: {SAAR_LOGO}")
    subprocess.run([sys.executable, str(DOCS / "make_figures.py")], check=True)
    pipeline_figure, gate_figure, fingerprint_figure = create_diagrams()
    architecture_figure = DOCS / "cascade_hunter_architecture.png"
    docx = create_docx(architecture_figure, pipeline_figure)
    pptx = create_deck(architecture_figure, pipeline_figure)
    for path in (docx, pptx):
        export_pdf(path)
    print("\n".join(str(path) for path in (docx, pptx)))


if __name__ == "__main__":
    main()
