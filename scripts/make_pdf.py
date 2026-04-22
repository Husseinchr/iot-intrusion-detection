"""Convert handwritten_notes.md to handwritten_notes.pdf using reportlab."""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.platypus import KeepTogether
from reportlab.lib.enums import TA_CENTER, TA_LEFT


def build_styles():
    base = getSampleStyleSheet()
    styles = {}

    styles["title"] = ParagraphStyle(
        "title",
        parent=base["Normal"],
        fontName="Courier-Bold",
        fontSize=13,
        leading=18,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1a1a2e"),
        spaceAfter=4,
    )
    styles["subtitle"] = ParagraphStyle(
        "subtitle",
        parent=base["Normal"],
        fontName="Courier",
        fontSize=9,
        leading=13,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#444466"),
        spaceAfter=10,
    )
    styles["section"] = ParagraphStyle(
        "section",
        parent=base["Normal"],
        fontName="Courier-Bold",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#1a1a2e"),
        spaceBefore=12,
        spaceAfter=4,
    )
    styles["subsection"] = ParagraphStyle(
        "subsection",
        parent=base["Normal"],
        fontName="Courier-Bold",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#2a2a5e"),
        spaceBefore=8,
        spaceAfter=3,
    )
    styles["body"] = ParagraphStyle(
        "body",
        parent=base["Normal"],
        fontName="Courier",
        fontSize=8,
        leading=12,
        textColor=colors.HexColor("#111111"),
        spaceAfter=1,
    )
    styles["code"] = ParagraphStyle(
        "code",
        parent=base["Normal"],
        fontName="Courier",
        fontSize=7.5,
        leading=11,
        textColor=colors.HexColor("#2b2b2b"),
        backColor=colors.HexColor("#f5f5f5"),
        leftIndent=8,
        spaceAfter=1,
    )
    return styles


def parse_and_build(text: str, styles: dict) -> list:
    story = []
    lines = text.splitlines()
    i = 0

    def add_hr(weight=0.5, color=colors.HexColor("#aaaacc")):
        story.append(HRFlowable(width="100%", thickness=weight, color=color, spaceAfter=4))

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            story.append(Spacer(1, 3))
            i += 1
            continue

        if set(stripped) <= set("=") and len(stripped) >= 10:
            i += 1
            continue

        if set(stripped) <= set("─") and len(stripped) >= 10:
            add_hr()
            i += 1
            continue

        if set(stripped) <= set("═") and len(stripped) >= 10:
            add_hr(weight=1.0, color=colors.HexColor("#5555aa"))
            i += 1
            continue

        if "IoT INTRUSION DETECTION SYSTEM" in stripped:
            story.append(Paragraph(stripped, styles["title"]))
            i += 1
            continue

        if "CICIoT2023 Dataset" in stripped and "USJ" in stripped:
            story.append(Paragraph(stripped, styles["subtitle"]))
            i += 1
            continue

        if stripped.startswith("SECTION ") and "─" not in stripped and "═" not in stripped:
            story.append(Spacer(1, 6))
            story.append(Paragraph(stripped, styles["section"]))
            add_hr(weight=1.0, color=colors.HexColor("#5555aa"))
            i += 1
            continue

        if stripped[:2].rstrip(".").isdigit() and stripped[2] == "." or (
            len(stripped) > 3 and stripped[:3].rstrip(".").replace(".", "").isdigit()
        ):
            story.append(Paragraph(stripped, styles["subsection"]))
            i += 1
            continue

        safe = stripped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        story.append(Paragraph(safe, styles["body"]))
        i += 1

    return story


def main():
    root = Path(__file__).resolve().parent.parent
    src = root / "handwritten_notes.md"
    dst = root / "handwritten_notes.pdf"

    text = src.read_text(encoding="utf-8")
    styles = build_styles()
    story = parse_and_build(text, styles)

    doc = SimpleDocTemplate(
        str(dst),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="IoT IDS Project Notes",
        author="USJ Machine Learning",
    )
    doc.build(story)
    print(f"PDF written: {dst}  ({dst.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
