"""Server-side PDF report (ReportLab). Uses only built-in fonts, so no downloads are needed."""
import io
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INDIGO = colors.HexColor("#4f46e5")
SLATE = colors.HexColor("#334155")
LIGHT = colors.HexColor("#f1f5f9")


def _safe(text):
    """Built-in PDF fonts only support Latin-1: replace anything else and escape XML characters."""
    if text is None:
        return "-"
    text = str(text).replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'").replace("\u2018", "'")
    return escape(text.encode("latin-1", "replace").decode("latin-1"))


def build_report_pdf(ctx):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title="Placement Prediction Report", author="PlacementAI")
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], textColor=INDIGO, fontSize=18, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=SLATE, fontSize=12, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.HexColor("#64748b"))

    def table(rows, widths, header=True):
        t = Table(rows, colWidths=widths, hAlign="LEFT")
        style = [("FONTSIZE", (0, 0), (-1, -1), 9), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                 ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                 ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), INDIGO), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                      ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
        t.setStyle(TableStyle(style))
        return t

    s, pred = ctx["student"], ctx["prediction"]
    story = [Paragraph("Placement Prediction Report", h1),
             Paragraph("AI-Based Student Placement Prediction and Career Recommendation System", small),
             Spacer(1, 6)]

    story.append(Paragraph("Student Information", h2))
    info = [["Name", _safe(s["name"]), "Email", _safe(s["email"])],
            ["Department", _safe(s["department"]), "Graduation year", _safe(s["graduation_year"])],
            ["Phone", _safe(s["phone"]), "Gender", _safe(s["gender"])],
            ["Programming skills", _safe(s["programming_skills"]), "", ""]]
    t = table(info, [32 * mm, 52 * mm, 32 * mm, 52 * mm], header=False)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), LIGHT), ("BACKGROUND", (2, 0), (2, -1), LIGHT),
                           ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"), ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                           ("SPAN", (1, 3), (3, 3))]))
    story.append(t)

    story.append(Paragraph("Placement Prediction (ML estimate)", h2))
    result = [["Predicted status", "Placement probability", "Risk level", "Model", "Prediction date"],
              [pred.status, f"{pred.probability:.1f}%", pred.risk_level, _safe(pred.model_name),
               pred.created_at.strftime("%d %b %Y, %I:%M %p")]]
    story.append(table(result, [38 * mm, 36 * mm, 24 * mm, 36 * mm, 40 * mm]))

    for group, rows in ctx["input_groups"].items():
        story.append(Paragraph(f"{_safe(group)} details", h2))
        data = [["Item", "Value"]] + [[_safe(r["label"]), _safe(r["value"])] for r in rows]
        story.append(table(data, [70 * mm, 40 * mm]))

    story.append(Paragraph("Key factors behind the estimate", h2))
    fac = [["Factor", "Effect on estimate"]]
    for f in ctx["factors"].get("strengths", []):
        fac.append([_safe(f["text"]), f"+{f['impact']:.1f} pts"])
    for f in ctx["factors"].get("weaknesses", []):
        fac.append([_safe(f["text"]), f"{f['impact']:.1f} pts"])
    if len(fac) == 1:
        fac.append(["No single factor stands out strongly.", "-"])
    story.append(table(fac, [110 * mm, 40 * mm]))

    story.append(Paragraph("Skill gap analysis", h2))
    gap = [["Skill", "Current", "Target", "Gap"]]
    for sk in ctx["skill_gap"]["skills"]:
        gap.append([_safe(sk["name"]), f"{sk['current']:g}", f"{sk['target']:g}", f"{sk['gap']:g}"])
    story.append(table(gap, [70 * mm, 28 * mm, 28 * mm, 28 * mm]))
    if ctx["skill_gap"]["top_gaps"]:
        story.append(Spacer(1, 4))
        story.append(Paragraph("<b>Top areas to improve:</b> " + ", ".join(_safe(g["name"]) for g in ctx["skill_gap"]["top_gaps"]), body))

    story.append(Paragraph("Personalised recommendations", h2))
    for r in ctx["recommendations"]:
        extra = f" (model estimate: about +{r['impact']:.1f} pts)" if r.get("impact") else ""
        story.append(Paragraph(f"<b>[{_safe(r['priority'])}] {_safe(r['title'])}</b> - {_safe(r['detail'])}{extra}", body))
        story.append(Spacer(1, 2))

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "<b>Disclaimer:</b> This report is a machine-learning ESTIMATE, not a guarantee of any placement outcome. "
        "The model is trained on a SYNTHETIC demonstration dataset and is intended for educational / project demonstration only. "
        "Generated on " + ctx["generated_at"].strftime("%d %b %Y, %I:%M %p") + ".", small))
    doc.build(story)
    return buffer.getvalue()
