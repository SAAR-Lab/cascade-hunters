"""Build the editable, hand-drawn-style Cascade Hunter architecture figure."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from xml.sax.saxutils import escape

import cairosvg


ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1500, 720
INK = "#242424"
MUTED = "#58636d"
PASTELS = {
    "gray": "#e9edf0",
    "blue": "#a9d8fa",
    "violet": "#d2c1ff",
    "yellow": "#ffe99a",
    "green": "#c7efcf",
}


def element_id() -> str:
    return uuid.uuid4().hex[:20]


def base(kind: str, x: float, y: float, width: float, height: float, color: str = INK) -> dict:
    seed = int(uuid.uuid4().hex[:7], 16)
    return {
        "id": element_id(),
        "type": kind,
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "angle": 0,
        "strokeColor": color,
        "backgroundColor": "transparent",
        "fillStyle": "solid",
        "strokeWidth": 2,
        "strokeStyle": "solid",
        "roughness": 2,
        "opacity": 100,
        "groupIds": [],
        "frameId": None,
        "index": f"a{seed:x}",
        "roundness": {"type": 3} if kind == "rectangle" else None,
        "seed": seed,
        "version": 1,
        "versionNonce": seed * 31,
        "isDeleted": False,
        "boundElements": None,
        "updated": 1797420000000,
        "link": None,
        "locked": False,
    }


def rectangle(elements: list[dict], x: int, y: int, w: int, h: int, fill: str, dashed: bool = False) -> None:
    shape = base("rectangle", x, y, w, h)
    shape.update(
        backgroundColor=fill,
        strokeStyle="dashed" if dashed else "solid",
        strokeWidth=2,
        roundness={"type": 3},
    )
    elements.append(shape)


def text(
    elements: list[dict],
    value: str,
    x: int,
    y: int,
    w: int,
    h: int,
    size: int,
    color: str = INK,
) -> None:
    element = base("text", x, y, w, h, color)
    element.update(
        backgroundColor="transparent",
        strokeWidth=1,
        fontSize=size,
        fontFamily=1,
        text=value,
        rawText=value,
        textAlign="center",
        verticalAlign="middle",
        containerId=None,
        originalText=value,
        autoResize=False,
        lineHeight=1.25,
    )
    elements.append(element)


def arrow(elements: list[dict], x1: int, y1: int, x2: int, y2: int) -> None:
    shape = base("arrow", x1, y1, x2 - x1, y2 - y1)
    shape.update(
        strokeWidth=2,
        roundness={"type": 2},
        points=[[0, 0], [x2 - x1, y2 - y1]],
        lastCommittedPoint=None,
        startBinding=None,
        endBinding=None,
        startArrowhead=None,
        endArrowhead="arrow",
        elbowed=False,
    )
    elements.append(shape)


def build_elements() -> list[dict]:
    elements: list[dict] = []
    text(elements, "Cascade Hunter · analysis by synthesis", 70, 38, 1360, 52, 34)
    text(
        elements,
        "The candidate is a proposal; reproducing the measured current is the evidence.",
        70,
        93,
        1360,
        36,
        19,
        MUTED,
    )

    nodes = [
        (55, 205, 235, 190, "Observed map", "current + dI/dV\nbias × gate", "gray"),
        (350, 205, 245, 190, "Propose candidates", "gate-map search\noptional CNN proposes", "blue"),
        (655, 205, 245, 190, "Profile exact fit", "forward model\ninstrument + scales", "violet"),
        (960, 205, 220, 190, "Calibrated evidence", "profiled misfit\ncandidate probabilities", "yellow"),
        (1240, 205, 215, 190, "Near-hit decision", "maximize expected\nchallenge score", "green"),
    ]
    for x, y, w, h, heading, detail, color in nodes:
        rectangle(elements, x, y, w, h, PASTELS[color])
        text(elements, heading, x + 12, y + 34, w - 24, 42, 22)
        text(elements, detail, x + 14, y + 88, w - 28, 72, 17, MUTED)

    for x1, x2 in [(290, 350), (600, 655), (905, 960), (1185, 1240)]:
        arrow(elements, x1, 300, x2, 300)

    rectangle(elements, 350, 475, 550, 132, "#ffffff", dashed=True)
    text(elements, "When fit is poor, widen the shortlist", 375, 491, 500, 35, 20)
    text(elements, "k = 10 / 20 / 40 / 86", 375, 535, 500, 40, 21, MUTED)
    arrow(elements, 775, 395, 775, 475)

    rectangle(elements, 960, 475, 495, 132, "#ffffff", dashed=True)
    text(elements, "Local pilot · 18 maps · 4 of 86 nodes", 980, 492, 455, 36, 20)
    text(elements, "Promising signal, not the official test score", 980, 539, 455, 36, 16, MUTED)
    arrow(elements, 1070, 395, 1070, 475)

    text(
        elements,
        "Official validation still required: all 86 theory nodes and the 240-map test split.",
        70,
        650,
        1360,
        30,
        16,
        MUTED,
    )
    return elements


def sketch_box(x: int, y: int, w: int, h: int, fill: str, dashed: bool = False) -> str:
    dash = ' stroke-dasharray="10 8"' if dashed else ""
    d = (
        f"M{x + 18},{y + 3} C{x + 4},{y + 4} {x + 2},{y + 17} {x + 3},{y + 29} "
        f"L{x + 4},{y + h - 24} Q{x + 5},{y + h - 4} {x + 26},{y + h - 4} "
        f"L{x + w - 24},{y + h - 3} Q{x + w - 3},{y + h - 5} {x + w - 4},{y + h - 27} "
        f"L{x + w - 3},{y + 27} Q{x + w - 5},{y + 4} {x + w - 28},{y + 4} Z"
    )
    return f'<path d="{d}" fill="{fill}" stroke="{INK}" stroke-width="2.5"{dash}/>'


def render_svg(elements: list[dict]) -> str:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        "<style>text{font-family:'Comic Sans MS','Chalkboard SE',cursive;fill:#242424}</style>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
    ]
    for element in elements:
        kind = element["type"]
        x, y, w, h = (element[k] for k in ("x", "y", "width", "height"))
        if kind == "rectangle":
            parts.append(
                sketch_box(
                    int(x),
                    int(y),
                    int(w),
                    int(h),
                    element["backgroundColor"],
                    element["strokeStyle"] == "dashed",
                )
            )
        elif kind == "arrow":
            x2, y2 = x + w, y + h
            parts.append(
                f'<path d="M{x},{y} Q{x + w * .53},{y + h * .04} {x2},{y2} '
                f'M{x2 - 12},{y2 - 11} L{x2},{y2} L{x2 - 13},{y2 + 3}" '
                f'fill="none" stroke="{INK}" stroke-width="2.5" stroke-linecap="round" '
                'stroke-linejoin="round"/>'
            )
        elif kind == "text":
            rows = element["text"].split("\n")
            line_height = element["fontSize"] * 1.3
            first_y = y + (h - line_height * (len(rows) - 1)) / 2
            parts.append(
                f'<text x="{x + w / 2}" y="{first_y}" text-anchor="middle" '
                f'dominant-baseline="middle" font-size="{element["fontSize"]}" '
                f'fill="{element["strokeColor"]}">'
            )
            for index, row in enumerate(rows):
                dy = 0 if index == 0 else line_height
                parts.append(f'<tspan x="{x + w / 2}" dy="{dy}">{escape(row)}</tspan>')
            parts.append("</text>")
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    elements = build_elements()
    scene = {
        "type": "excalidraw",
        "version": 2,
        "source": "https://excalidraw.com",
        "elements": elements,
        "appState": {
            "viewBackgroundColor": "#ffffff",
            "gridSize": None,
            "currentItemFontFamily": 1,
        },
        "files": {},
    }
    (ROOT / "cascade_hunter_architecture.excalidraw").write_text(
        json.dumps(scene, indent=2) + "\n",
        encoding="utf-8",
    )
    svg = render_svg(elements)
    (ROOT / "cascade_hunter_architecture.svg").write_text(svg, encoding="utf-8")
    cairosvg.svg2png(
        bytestring=svg.encode(),
        write_to=str(ROOT / "cascade_hunter_architecture.png"),
        output_width=2250,
        output_height=1080,
    )
    cairosvg.svg2pdf(
        bytestring=svg.encode(),
        write_to=str(ROOT / "cascade_hunter_architecture.pdf"),
    )


if __name__ == "__main__":
    main()
