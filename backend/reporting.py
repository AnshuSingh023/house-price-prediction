from __future__ import annotations

from datetime import datetime
from io import BytesIO

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _format_currency(value: float) -> str:
    return f"${value:,.0f}"


def _safe_text(value) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _build_input_table(input_values: dict) -> Table:
    rows = [["Input", "Value"]]
    rows.extend([[key, str(value)] for key, value in input_values.items()])
    table = Table(rows, colWidths=[2.7 * inch, 2.6 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d342b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 10),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8f5ef")),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1b281f")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9d0c4")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8f5ef"), colors.HexColor("#f2ede5")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def _build_summary_table(
    predicted_price: float,
    property_category: str,
    confidence_range: tuple[float, float],
    generation_date: str,
) -> Table:
    rows = [
        ["Predicted Price", _format_currency(predicted_price)],
        ["Property Category", property_category],
        [
            "Confidence Range",
            f"{_format_currency(confidence_range[0])} - {_format_currency(confidence_range[1])}",
        ],
        ["Generation Date", generation_date],
    ]
    table = Table(rows, colWidths=[2.7 * inch, 2.6 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1b281f")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9d0c4")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return table


def _build_contributor_table(title: str, contributor_df: pd.DataFrame) -> list:
    elements: list = []
    styles = getSampleStyleSheet()
    section_title = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#275d4d"),
        spaceAfter=8,
    )
    elements.append(Paragraph(title, section_title))

    if contributor_df.empty:
        body = Paragraph(
            "No contributors were identified in this direction for the selected property.",
            styles["BodyText"],
        )
        elements.append(body)
        return elements

    rows = [["Feature", "Input Value", "Impact"]]
    preview_df = contributor_df.head(5).copy()
    for _, row in preview_df.iterrows():
        rows.append(
            [
                str(row["feature"]),
                str(row["value"]),
                f"{row['impact']:+.4f}",
            ]
        )

    table = Table(rows, colWidths=[2.5 * inch, 1.55 * inch, 1.25 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#275d4d")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9d0c4")),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    elements.append(table)
    return elements


def generate_valuation_report_pdf(
    *,
    input_values: dict,
    predicted_price: float,
    property_category: str,
    confidence_range: tuple[float, float],
    shap_positive: pd.DataFrame,
    shap_negative: pd.DataFrame,
    generation_date: datetime | None = None,
) -> bytes:
    generation_date = generation_date or datetime.now()
    generation_date_text = generation_date.strftime("%d %b %Y, %I:%M %p")

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=42,
        rightMargin=42,
        topMargin=40,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#1d342b"),
        spaceAfter=8,
    )
    kicker_style = ParagraphStyle(
        "KickerStyle",
        parent=styles["BodyText"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#b07a41"),
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyStyle",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#3f4f45"),
    )
    section_style = ParagraphStyle(
        "SectionStyle",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#1d342b"),
        spaceBefore=10,
        spaceAfter=8,
    )

    story: list = [
        Paragraph("EstateIQ Valuation Report", title_style),
        Paragraph("RESIDENTIAL PRICE ESTIMATE", kicker_style),
        Paragraph(
            "This report summarizes the active property inputs, estimated value, confidence band, and feature-level explanation generated from the deployed valuation model.",
            body_style,
        ),
        Spacer(1, 12),
        Paragraph("Valuation Summary", section_style),
        _build_summary_table(
            predicted_price=predicted_price,
            property_category=property_category,
            confidence_range=confidence_range,
            generation_date=generation_date_text,
        ),
        Spacer(1, 14),
        Paragraph("Submitted Property Inputs", section_style),
        _build_input_table(input_values),
        Spacer(1, 14),
        Paragraph("SHAP Explanation Summary", section_style),
        Paragraph(
            "Positive contributors indicate features that increased the estimate relative to the model baseline. Negative contributors indicate features that pulled the estimate down.",
            body_style,
        ),
        Spacer(1, 8),
    ]

    story.extend(_build_contributor_table("Top Positive Contributors", shap_positive))
    story.append(Spacer(1, 12))
    story.extend(_build_contributor_table("Top Negative Contributors", shap_negative))

    footer = Paragraph(
        f"Generated on { _safe_text(generation_date_text) } by EstateIQ",
        ParagraphStyle(
            "FooterStyle",
            parent=styles["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#69776d"),
            spaceBefore=16,
        ),
    )
    story.append(Spacer(1, 14))
    story.append(footer)

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

