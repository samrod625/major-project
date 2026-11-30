"""Render Audio_Model_Report.md to Audio_Model_Report.pdf (small markdown subset: #/##, tables, bullets, numbered, bold/code)."""
import re, sys
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, ListFlowable, ListItem, Image, PageBreak
from reportlab.lib.utils import ImageReader

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "Audio_Model_Report.md"; OUT = SRC.with_suffix(".pdf")
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13, spaceAfter=4)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=17, textColor=colors.HexColor("#1b2a4a"), spaceAfter=8)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, textColor=colors.HexColor("#1b2a4a"), spaceBefore=10, spaceAfter=4)
cell = ParagraphStyle("c", parent=body, fontSize=8.5, leading=11, spaceAfter=0)
cellh = ParagraphStyle("ch", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)


def inline(t):
    for a, b in (("→", " to "), ("⇒", " so "), ("≤", " up to "), ("≥", " at least ")):   # glyphs missing from the built-in PDF font
        t = t.replace(a, b)
    t = re.sub(r" {2,}", " ", t)
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
    return t.replace("&amp;lt;", "&lt;")


def table(rows):
    hdr = [Paragraph(inline(c.strip()), cellh) for c in rows[0]]
    data = [hdr] + [[Paragraph(inline(c.strip()), cell) for c in r] for r in rows[2:]]
    n = len(hdr); w = (A4[0] - 36 * mm)
    L = [max(8, sum(len(r[c]) for r in rows[2:]) / max(1, len(rows) - 2)) for c in range(n)]
    L = [min(x, 160) for x in L]; tot = sum(L); widths = [max(w * 0.12, w * x / tot) for x in L]; k = sum(widths); widths = [x * w / k for x in widths]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b2a4a")), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c0d0")),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5fa")]), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def build():
    lines = SRC.read_text(encoding="utf-8").splitlines(); out = []; i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip() == "---PAGEBREAK---": out.append(PageBreak())
        elif ln.startswith("!["):
            p = SRC.parent / re.search(r"\((.+?)\)", ln).group(1); iw, ih = ImageReader(str(p)).getSize(); w = min(A4[0] - 36 * mm, 170 * mm); h = w * ih / iw
            if h > 105 * mm: h = 105 * mm; w = h * iw / ih
            out += [Image(str(p), width=w, height=h), Spacer(1, 6)]
        elif ln.startswith("# "): out.append(Paragraph(inline(ln[2:]), h1))
        elif ln.startswith("## "): out.append(Paragraph(inline(ln[3:]), h2))
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"): rows.append(lines[i].strip().strip("|").split("|")); i += 1
            out += [table(rows), Spacer(1, 6)]; continue
        elif re.match(r"^\d+\.\s", ln) or ln.startswith("- "):
            ordered = bool(re.match(r"^\d+\.\s", ln)); items = []
            while i < len(lines) and (re.match(r"^\d+\.\s", lines[i]) or lines[i].startswith("- ")):
                items.append(ListItem(Paragraph(inline(re.sub(r"^(\d+\.|-)\s+", "", lines[i])), body), leftIndent=12)); i += 1
            out.append(ListFlowable(items, bulletType="1" if ordered else "bullet", start=1 if ordered else None, bulletFontSize=8.5, leftIndent=14)); out.append(Spacer(1, 4)); continue
        elif ln.strip(): out.append(Paragraph(inline(ln), body))
        i += 1
    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                      title="Audio Branch - Final Model Report", author="Major Project").build(out)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
