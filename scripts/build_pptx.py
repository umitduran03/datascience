"""Diabetes 130-US Hospitals — English Presentation File Generator.

Builds ``reports/presentation.pptx`` from
``reports/presentation_metrics.json`` and 300-DPI charts under
``reports/figures/`` (``01``–``07`` and ``presentation/p01``–``p05``).
"""

import json
from pathlib import Path
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pptx_copy import (  # noqa: E402
    COPY,
    FOOTER_TEXT,
    OUT_FILENAME,
    PART_LABELS,
    SLIDE_LABEL,
)

ROOT = SCRIPT_DIR.parent
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
PRES_FIG_DIR = FIG_DIR / "presentation"
METRICS_PATH = REPORTS_DIR / "presentation_metrics.json"
OUT_PPTX = REPORTS_DIR / OUT_FILENAME

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
FONT_NAME = "Segoe UI"
TOTAL_SLIDES = 14

# Color Palette
NAVY = RGBColor(0x0F, 0x17, 0x2A)
DARK_SLATE = RGBColor(0x1E, 0x29, 0x3B)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ALT_ROW = RGBColor(0xF1, 0xF5, 0xF9)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
LINE_SOFT = RGBColor(0xE2, 0xE8, 0xF0)

TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_DARK = RGBColor(0x11, 0x5E, 0x59)
TEAL_BG = RGBColor(0xCC, 0xFB, 0xF1)
TEAL_TINT = RGBColor(0xF0, 0xFD, 0xFA)

BLUE = RGBColor(0x25, 0x63, 0xEB)
BLUE_DARK = RGBColor(0x1E, 0x40, 0xAF)
BLUE_BG = RGBColor(0xDB, 0xEA, 0xFE)
BLUE_TINT = RGBColor(0xEF, 0xF6, 0xFF)

CORAL = RGBColor(0xE1, 0x1D, 0x48)
CORAL_DARK = RGBColor(0x9F, 0x12, 0x39)
CORAL_BG = RGBColor(0xFF, 0xE4, 0xE6)
CORAL_TINT = RGBColor(0xFF, 0xF1, 0xF2)

PURPLE = RGBColor(0x7C, 0x3A, 0xED)
PURPLE_DARK = RGBColor(0x5B, 0x21, 0xB6)
PURPLE_BG = RGBColor(0xED, 0xE9, 0xFE)
PURPLE_TINT = RGBColor(0xF5, 0xF3, 0xFF)


def _set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: RGBColor = None,
    line_pt: float = 0.75,
    rounded: bool = False,
    radius: float = 0.04,
):
    shape_type = (
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    )
    shp = slide.shapes.add_shape(
        shape_type,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    return shp


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: float = 12,
    bold: bool = False,
    color: RGBColor = DARK_SLATE,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT_NAME
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_pill(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    fill_color: RGBColor,
    text_color: RGBColor,
    font_size: float = 9.0,
    bold: bool = True,
    line_color: RGBColor = None,
):
    shp = _add_rect(
        slide, left, top, width, height, fill_color,
        line_color=line_color, line_pt=0.75, rounded=True, radius=0.25,
    )
    tf = shp.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.0)
    tf.margin_bottom = Inches(0.0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_NAME
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = text_color
    return shp


def _add_header_footer(
    slide,
    slide_num: int,
    part_idx: int,
    kicker: str,
    title: str,
    accent: RGBColor = TEAL,
) -> None:
    _set_slide_bg(slide, BG_LIGHT)
    _add_rect(slide, 0.0, 0.0, 13.333, 0.06, NAVY)
    _add_rect(slide, 0.0, 0.06, 13.333, 0.92, WHITE)
    _add_rect(slide, 0.50, 0.975, 12.333, 0.015, LINE_SOFT)
    _add_rect(slide, 0.50, 0.975, 2.20, 0.030, accent)

    _add_textbox(
        slide, 0.50, 0.13, 9.10, 0.24, kicker.upper(),
        font_size=9.5, bold=True, color=accent,
    )
    _add_textbox(
        slide, 0.50, 0.37, 9.15, 0.52, title,
        font_size=19.5, bold=True, color=NAVY,
    )

    for idx, label in enumerate(PART_LABELS, start=1):
        px = 9.77 + (idx - 1) * 0.77
        active = idx == part_idx
        _add_pill(
            slide, px, 0.22, 0.73, 0.30, label,
            accent if active else ALT_ROW,
            WHITE if active else MUTED,
            font_size=8.5, bold=active,
        )

    _add_rect(slide, 0.50, 7.12, 12.333, 0.015, LINE_SOFT)
    _add_textbox(
        slide, 0.50, 7.16, 8.5, 0.26, FOOTER_TEXT,
        font_size=9.5, color=MUTED,
    )
    _add_textbox(
        slide, 9.6, 7.16, 3.233, 0.26,
        f"{SLIDE_LABEL} {slide_num} / {TOTAL_SLIDES}",
        font_size=9.5, bold=True, color=SLATE, align=PP_ALIGN.RIGHT,
    )


def _add_picture_fit(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
):
    """Place image centered inside target bounds preserving aspect ratio."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    ratio = w_px / h_px
    box_ratio = max_w / max_h
    if ratio >= box_ratio:
        draw_w = max_w
        draw_h = max_w / ratio
    else:
        draw_h = max_h
        draw_w = max_h * ratio
    x = left + (max_w - draw_w) / 2.0
    y = top + (max_h - draw_h) / 2.0
    slide.shapes.add_picture(
        str(img_path), Inches(x), Inches(y), Inches(draw_w), Inches(draw_h)
    )


def _add_chart_frame(
    slide,
    img_path: Path,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str = "",
    note: str = "",
):
    _add_rect(
        slide, left, top, width, height, WHITE, LINE_SOFT, 0.75, rounded=True
    )
    img_top = top + 0.08
    if label:
        _add_textbox(
            slide, left + 0.14, top + 0.08, width - 0.28, 0.26,
            label, font_size=9.5, bold=True, color=SLATE,
        )
        img_top = top + 0.34
    if note:
        _add_textbox(
            slide, left + width - 4.30, top + 0.08, 4.16, 0.24,
            note, font_size=8.5, color=MUTED, align=PP_ALIGN.RIGHT,
        )
    max_h = (top + height - 0.10) - img_top
    _add_picture_fit(
        slide, img_path, left + 0.10, img_top, width - 0.20, max_h
    )


def _add_accent_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    body: str,
    accent: RGBColor,
    tint: RGBColor = WHITE,
    title_size: float = 11.5,
    body_size: float = 10.5,
):
    _add_rect(
        slide, left, top, width, height, tint, LINE_SOFT, 0.75, rounded=True
    )
    _add_rect(slide, left + 0.01, top + 0.08, 0.06, height - 0.16, accent)
    _add_textbox(
        slide, left + 0.16, top + 0.10, width - 0.26, 0.28,
        title, font_size=title_size, bold=True, color=NAVY,
    )
    _add_textbox(
        slide, left + 0.16, top + 0.40, width - 0.26, height - 0.48,
        body, font_size=body_size, color=DARK_SLATE,
    )


def _add_kpi_callout(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    kpi: str,
    kpi_sub: str,
    title: str,
    body: str,
    accent: RGBColor,
    tint: RGBColor = WHITE,
    body_size: float = 10.2,
):
    _add_rect(
        slide, left, top, width, height, tint, LINE_SOFT, 0.75, rounded=True
    )
    _add_rect(slide, left + 0.01, top + 0.08, 0.06, height - 0.16, accent)
    _add_textbox(
        slide, left + 0.14, top + (height - 0.68) / 2.0, 1.42, 0.42,
        kpi, font_size=22, bold=True, color=accent, align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        slide, left + 0.14, top + (height - 0.68) / 2.0 + 0.42, 1.42, 0.26,
        kpi_sub, font_size=8.0, bold=True, color=MUTED, align=PP_ALIGN.CENTER,
    )
    _add_rect(slide, left + 1.62, top + 0.16, 0.015, height - 0.32, LINE_SOFT)
    _add_textbox(
        slide, left + 1.74, top + 0.12, width - 1.88, 0.28,
        title, font_size=11.5, bold=True, color=NAVY,
    )
    _add_textbox(
        slide, left + 1.74, top + 0.42, width - 1.88, height - 0.52,
        body, font_size=body_size, color=DARK_SLATE,
    )


def _style_cell(
    cell,
    text: str,
    bg: RGBColor,
    fg: RGBColor,
    font_size: float,
    bold: bool,
    align: PP_ALIGN,
) -> None:
    cell.fill.solid()
    cell.fill.fore_color.rgb = bg
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    tf = cell.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = str(text)
    r.font.name = FONT_NAME
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = fg


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] = None,
    font_size: float = 10.5,
    highlight_row: int = None,
    highlight_bg: RGBColor = TEAL_TINT,
    highlight_fg: RGBColor = TEAL_DARK,
):
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers),
        Inches(left), Inches(top), Inches(width), Inches(height),
    )
    tbl = shape.table
    if col_widths:
        for idx, cw in enumerate(col_widths):
            tbl.columns[idx].width = Inches(cw)

    for c_idx, h_text in enumerate(headers):
        align = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        _style_cell(
            tbl.cell(0, c_idx), h_text, NAVY, WHITE, font_size, True, align
        )

    for r_idx, row_vals in enumerate(rows, start=1):
        is_hl = highlight_row is not None and (r_idx - 1) == highlight_row
        bg = highlight_bg if is_hl else (WHITE if r_idx % 2 == 1 else ALT_ROW)
        fg = highlight_fg if is_hl else DARK_SLATE
        for c_idx, val in enumerate(row_vals):
            align = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            _style_cell(
                tbl.cell(r_idx, c_idx),
                val,
                bg,
                fg,
                font_size,
                is_hl or (c_idx == 0),
                align,
            )
    return shape


def _set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


# =========================================================================
# SLIDE BUILDERS
# =========================================================================
def build_slide_01_cover(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, NAVY)
    _add_rect(slide, 0.0, 0.0, 0.22, 7.5, TEAL)
    _add_rect(slide, 0.22, 0.0, 0.06, 7.5, BLUE)

    _add_rect(slide, 0.85, 0.72, 4.95, 0.38, DARK_SLATE, TEAL, 1.0, True)
    _add_textbox(
        slide, 0.95, 0.76, 4.75, 0.30, COPY["s01_badge"],
        font_size=10.0, bold=True, color=TEAL_BG,
    )
    _add_textbox(
        slide, 0.85, 1.38, 11.6, 1.55, COPY["s01_title"],
        font_size=38, bold=True, color=WHITE,
    )
    _add_textbox(
        slide, 0.85, 3.12, 11.4, 0.80, COPY["s01_subtitle"],
        font_size=15.5, color=RGBColor(0xCB, 0xD5, 0xE1),
    )

    kpi_cols = [TEAL, BLUE, CORAL, PURPLE]
    for idx, ((big, sub), col) in enumerate(zip(COPY["s01_kpis"], kpi_cols)):
        x = 0.85 + idx * 2.95
        _add_rect(slide, x, 4.28, 2.72, 1.12, DARK_SLATE, col, 1.2, True)
        _add_textbox(
            slide, x + 0.14, 4.36, 2.44, 0.52, big,
            font_size=24, bold=True, color=WHITE,
        )
        _add_textbox(
            slide, x + 0.14, 4.92, 2.44, 0.36, sub,
            font_size=10.5, color=RGBColor(0x94, 0xA3, 0xB8),
        )

    _add_rect(slide, 0.85, 5.76, 11.58, 1.16, DARK_SLATE, BORDER, 0.6, True)
    role_cols = [TEAL_BG, BLUE_BG, PURPLE_BG]
    for idx, ((name, desc), col) in enumerate(
        zip(COPY["s01_roles"], role_cols)
    ):
        rx = 1.05 + idx * 3.82
        _add_textbox(
            slide, rx, 5.88, 3.65, 0.34, name,
            font_size=12.5, bold=True, color=col,
        )
        _add_textbox(
            slide, rx, 6.24, 3.65, 0.54, desc,
            font_size=10.5, color=RGBColor(0xCB, 0xD5, 0xE1),
        )

    _set_notes(slide, COPY["s01_notes"])


def build_slide_02_dataset_overview(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 2, 1, COPY["s02_kicker"], COPY["s02_title"], TEAL
    )

    _add_rect(
        slide, 0.50, 1.12, 5.60, 1.34, WHITE, LINE_SOFT, 0.75, rounded=True
    )
    _add_textbox(
        slide, 0.64, 1.20, 5.32, 0.26, COPY["s02_funnel_title"],
        font_size=11.0, bold=True, color=NAVY,
    )
    step_styles = [
        (ALT_ROW, LINE_SOFT, NAVY, MUTED),
        (BLUE_TINT, BLUE, BLUE_DARK, SLATE),
        (TEAL_TINT, TEAL, TEAL_DARK, TEAL_DARK),
    ]
    for idx, ((top_t, sub_t), (bg, bd, fg1, fg2)) in enumerate(
        zip(COPY["s02_funnel_steps"], step_styles)
    ):
        bx = 0.64 + idx * 1.84
        _add_rect(slide, bx, 1.54, 1.62, 0.78, bg, bd, 0.9, rounded=True)
        _add_textbox(
            slide, bx + 0.04, 1.60, 1.54, 0.32, top_t,
            font_size=12.5, bold=True, color=fg1, align=PP_ALIGN.CENTER,
        )
        _add_textbox(
            slide, bx + 0.04, 1.94, 1.54, 0.30, sub_t,
            font_size=8.8, color=fg2, align=PP_ALIGN.CENTER,
        )
        if idx < 2:
            arr = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW,
                Inches(bx + 1.65), Inches(1.83), Inches(0.16), Inches(0.20),
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = TEAL
            arr.line.fill.background()

    card_styles = [(TEAL, WHITE), (BLUE, WHITE), (PURPLE, WHITE)]
    for idx, ((ct, cb), (col, bg)) in enumerate(
        zip(COPY["s02_cards"], card_styles)
    ):
        cy = 2.60 + idx * 1.48
        _add_accent_card(
            slide, 0.50, cy, 5.60, 1.36, ct, cb, col, bg,
            title_size=11.0, body_size=10.2,
        )

    _add_textbox(
        slide, 6.28, 1.12, 6.55, 0.30, COPY["s02_tbl_title"],
        font_size=11.5, bold=True, color=NAVY,
    )
    num_stats = metrics["descriptive_stats"]["numeric_stats"]
    t_rows = [
        [
            row["feature"],
            f"{int(row['min'])}",
            f"{int(row['median'])}",
            f"{row['mean']:.2f}",
            f"{int(row['max'])}",
            f"{int(row['post_clip_max'])}",
        ]
        for row in num_stats
    ]
    _add_table(
        slide, 6.28, 1.48, 6.55, 5.00,
        COPY["s02_tbl_headers"],
        t_rows,
        col_widths=[2.20, 0.65, 0.75, 0.85, 1.00, 1.10],
        font_size=10.5,
        highlight_row=5,
        highlight_bg=CORAL_TINT,
        highlight_fg=CORAL_DARK,
    )
    _add_textbox(
        slide, 6.28, 6.56, 6.55, 0.32, COPY["s02_tbl_note"],
        font_size=9.5, color=MUTED,
    )

    _set_notes(slide, COPY["s02_notes"])


def build_slide_03_imbalance_missing(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 3, 1, COPY["s03_kicker"], COPY["s03_title"], CORAL
    )
    _add_chart_frame(
        slide,
        PRES_FIG_DIR / "p01_dataset_overview_imbalance.png",
        0.50, 1.10, 12.33, 4.34,
    )
    _add_kpi_callout(
        slide, 0.50, 5.58, 6.04, 1.36,
        COPY["s03_l_kpi"], COPY["s03_l_sub"],
        COPY["s03_l_title"], COPY["s03_l_body"],
        CORAL, CORAL_TINT,
    )
    _add_kpi_callout(
        slide, 6.79, 5.58, 6.04, 1.36,
        COPY["s03_r_kpi"], COPY["s03_r_sub"],
        COPY["s03_r_title"], COPY["s03_r_body"],
        TEAL, TEAL_TINT,
    )
    _set_notes(slide, COPY["s03_notes"])


def build_slide_04_eda_scatter_risk(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 4, 1, COPY["s04_kicker"], COPY["s04_title"], BLUE
    )
    _add_chart_frame(
        slide,
        PRES_FIG_DIR / "p03_eda_scatterplot_and_risk.png",
        0.50, 1.10, 12.33, 4.34,
    )
    _add_kpi_callout(
        slide, 0.50, 5.58, 6.04, 1.36,
        COPY["s04_l_kpi"], COPY["s04_l_sub"],
        COPY["s04_l_title"], COPY["s04_l_body"],
        BLUE, BLUE_TINT,
    )
    _add_kpi_callout(
        slide, 6.79, 5.58, 6.04, 1.36,
        COPY["s04_r_kpi"], COPY["s04_r_sub"],
        COPY["s04_r_title"], COPY["s04_r_body"],
        TEAL, TEAL_TINT,
    )
    _set_notes(slide, COPY["s04_notes"])


def build_slide_05_steps_boxplot(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 5, 2, COPY["s05_kicker"], COPY["s05_title"], TEAL
    )
    _add_table(
        slide, 0.50, 1.12, 6.16, 5.82,
        COPY["s05_tbl_headers"],
        COPY["s05_tbl_rows"],
        col_widths=[1.06, 1.56, 2.04, 1.50],
        font_size=10.0,
        highlight_row=2,
        highlight_bg=TEAL_TINT,
        highlight_fg=TEAL_DARK,
    )
    _add_chart_frame(
        slide,
        PRES_FIG_DIR / "p02_before_after_boxplot_outliers.png",
        6.82, 1.12, 6.01, 3.74,
        label=COPY["s05_chart_lbl"],
    )
    _add_accent_card(
        slide, 6.82, 4.98, 6.01, 1.96,
        COPY["s05_leak_title"], COPY["s05_leak_body"],
        TEAL, TEAL_TINT, title_size=11.5, body_size=10.2,
    )
    _set_notes(slide, COPY["s05_notes"])


def build_slide_06_mvi_missingno(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 6, 2, COPY["s06_kicker"], COPY["s06_title"], BLUE
    )
    _add_chart_frame(
        slide,
        FIG_DIR / "01_missingness_heatmap_dendrogram.png",
        0.50, 1.12, 6.22, 3.34,
        label=COPY["s06_l_chart"],
    )
    _add_chart_frame(
        slide,
        PRES_FIG_DIR / "p04_mvi_comparison_bar.png",
        6.92, 1.12, 5.91, 3.34,
        label=COPY["s06_r_chart"],
    )
    _add_kpi_callout(
        slide, 0.50, 4.62, 6.22, 2.32,
        COPY["s06_l_kpi"], COPY["s06_l_sub"],
        COPY["s06_l_title"], COPY["s06_l_body"],
        BLUE, BLUE_TINT, body_size=10.0,
    )

    rx, ry, rw, rh = 6.92, 4.62, 5.91, 2.32
    _add_rect(
        slide, rx, ry, rw, rh, TEAL_TINT, LINE_SOFT, 0.75, rounded=True
    )
    _add_rect(slide, rx + 0.01, ry + 0.08, 0.06, rh - 0.16, TEAL)
    _add_textbox(
        slide, rx + 0.16, ry + 0.12, 1.38, 0.44, COPY["s06_r_kpi"],
        font_size=24, bold=True, color=TEAL, valign=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        slide, rx + 1.56, ry + 0.16, rw - 1.72, 0.36, COPY["s06_r_title"],
        font_size=11.0, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
    )

    mvi = {m["key"]: m for m in metrics["mvi_comparison"]}
    pills = [
        (f"Median: {mvi['simple']['rmse']:.4f}", ALT_ROW, SLATE, False),
        (f"KNN (k=25): {mvi['knn']['rmse']:.4f}", ALT_ROW, SLATE, False),
        (f"MICE: {mvi['mice']['rmse']:.4f} [Selected]", TEAL, WHITE, True),
    ]
    for idx, (ptxt, pbg, pfg, pbold) in enumerate(pills):
        px = rx + 0.16 + idx * 1.88
        _add_pill(
            slide, px, ry + 0.78, 1.80, 0.42, ptxt, pbg, pfg,
            font_size=9.2, bold=pbold,
        )

    _add_textbox(
        slide, rx + 0.16, ry + 1.38, rw - 0.30, 0.76, COPY["s06_r_body"],
        font_size=10.5, color=DARK_SLATE,
    )
    _set_notes(slide, COPY["s06_notes"])


def build_slide_07_synthetic(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 7, 2, COPY["s07_kicker"], COPY["s07_title"], PURPLE
    )
    _add_chart_frame(
        slide,
        FIG_DIR / "02_real_vs_synthetic_distributions.png",
        0.50, 1.12, 5.26, 3.44,
        label=COPY["s07_l_chart"],
    )
    _add_chart_frame(
        slide,
        FIG_DIR / "03_correlation_difference_matrix.png",
        5.94, 1.12, 6.89, 3.44,
        label=COPY["s07_r_chart"],
    )
    _add_accent_card(
        slide, 0.50, 4.72, 5.90, 2.22,
        COPY["s07_l_title"], COPY["s07_l_body"],
        BLUE, WHITE, title_size=11.5, body_size=10.5,
    )

    rx, ry, rw, rh = 6.58, 4.72, 6.25, 2.22
    _add_rect(
        slide, rx, ry, rw, rh, TEAL_TINT, LINE_SOFT, 0.75, rounded=True
    )
    _add_rect(slide, rx + 0.01, ry + 0.08, 0.06, rh - 0.16, TEAL)
    _add_textbox(
        slide, rx + 0.16, ry + 0.16, 1.40, 0.52, COPY["s07_r_kpi"],
        font_size=24, bold=True, color=TEAL, align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_rect(slide, rx + 1.62, ry + 0.14, 0.015, 1.24, LINE_SOFT)
    _add_textbox(
        slide, rx + 1.74, ry + 0.14, rw - 1.88, 0.30, COPY["s07_r_title"],
        font_size=11.5, bold=True, color=NAVY,
    )
    _add_textbox(
        slide, rx + 1.74, ry + 0.46, rw - 1.88, 0.96, COPY["s07_r_body"],
        font_size=10.2, color=DARK_SLATE,
    )
    _add_pill(
        slide, rx + 0.16, ry + 1.54, rw - 0.30, 0.48,
        COPY["s07_bridge"], PURPLE_TINT, PURPLE_DARK,
        font_size=8.8, bold=True, line_color=PURPLE,
    )
    _set_notes(slide, COPY["s07_notes"])


def build_slide_08_algorithms(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 8, 3, COPY["s08_kicker"], COPY["s08_title"], BLUE
    )
    styles = [(BLUE, BLUE_TINT), (TEAL, TEAL_TINT), (PURPLE, PURPLE_TINT)]
    for idx, (spec, (col, pill_bg)) in enumerate(
        zip(COPY["s08_specs"], styles)
    ):
        role_tag, name, logic, setup, pros, cons = spec
        cx = 0.50 + idx * 4.18
        _add_rect(
            slide, cx, 1.14, 3.97, 5.80, WHITE, LINE_SOFT, 0.75, rounded=True
        )
        _add_rect(slide, cx, 1.14, 3.97, 0.07, col)
        _add_pill(
            slide, cx + 0.16, 1.30, 1.75, 0.28, role_tag,
            pill_bg, col, font_size=8.5, bold=True,
        )
        _add_textbox(
            slide, cx + 0.16, 1.64, 3.65, 0.34, name,
            font_size=13.5, bold=True, color=NAVY,
        )
        _add_textbox(
            slide, cx + 0.16, 2.02, 3.65, 0.98, logic,
            font_size=10.5, color=DARK_SLATE,
        )
        _add_rect(
            slide, cx + 0.16, 3.08, 3.65, 0.62, ALT_ROW, LINE_SOFT,
            0.5, rounded=True,
        )
        _add_textbox(
            slide, cx + 0.24, 3.14, 3.49, 0.50, setup,
            font_size=9.2, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
        )
        _add_accent_card(
            slide, cx + 0.16, 3.84, 3.65, 1.42,
            COPY["s08_pros_lbl"], pros, TEAL, TEAL_TINT,
            title_size=10.5, body_size=10.0,
        )
        _add_accent_card(
            slide, cx + 0.16, 5.38, 3.65, 1.40,
            COPY["s08_cons_lbl"], cons, CORAL, CORAL_TINT,
            title_size=10.5, body_size=10.0,
        )

    _set_notes(slide, COPY["s08_notes"])


def build_slide_09_raw_vs_processed(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 9, 3, COPY["s09_kicker"], COPY["s09_title"], CORAL
    )
    _add_chart_frame(
        slide,
        PRES_FIG_DIR / "p05_raw_vs_processed_impact.png",
        0.50, 1.10, 12.33, 4.22,
        label=COPY["s09_chart_lbl"],
        note=COPY["s09_chart_note"],
    )
    _add_kpi_callout(
        slide, 0.50, 5.46, 6.04, 1.48,
        COPY["s09_l_kpi"], COPY["s09_l_sub"],
        COPY["s09_l_title"], COPY["s09_l_body"],
        BLUE, BLUE_TINT,
    )
    _add_kpi_callout(
        slide, 6.79, 5.46, 6.04, 1.48,
        COPY["s09_r_kpi"], COPY["s09_r_sub"],
        COPY["s09_r_title"], COPY["s09_r_body"],
        TEAL, TEAL_TINT,
    )
    _set_notes(slide, COPY["s09_notes"])


def build_slide_10_metrics_roc_pr(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 10, 4, COPY["s10_kicker"], COPY["s10_title"], TEAL
    )
    _add_chart_frame(
        slide,
        FIG_DIR / "05_combined_roc_and_pr_curves.png",
        0.50, 1.10, 12.33, 3.86,
        label=COPY["s10_chart_lbl"],
    )

    proc = metrics["raw_vs_processed"]["processed"]
    keys = [
        "Perceptron (Processed + Tuned eta0 + Balanced)",
        "LightGBM (Processed + Optuna + 5-Fold CV)",
        "TabNet (Processed + Nd16/Na16 Entmax)",
    ]
    rows = []
    for k, (m_name, m_note) in zip(keys, COPY["s10_models"]):
        m = proc[k]
        rows.append([
            m_name,
            f"{m['Macro_F1']:.4f}",
            f"{m['Weighted_F1']:.4f}",
            f"{m['ROC_AUC']:.4f}",
            f"{m['PR_AUC']:.4f}",
            f"{m['Recall_Pos'] * 100.0:.1f}%",
            f"{m['Specificity_Neg'] * 100.0:.1f}%",
            m_note,
        ])

    tbl_shape = _add_table(
        slide, 0.50, 5.08, 12.33, 1.86,
        COPY["s10_tbl_headers"],
        rows,
        col_widths=[2.65, 1.05, 1.18, 1.05, 1.05, 1.35, 1.35, 2.65],
        font_size=10.5,
        highlight_row=1,
        highlight_bg=TEAL_TINT,
        highlight_fg=TEAL_DARK,
    )
    recall_cell = tbl_shape.table.cell(3, 5)
    _style_cell(
        recall_cell, rows[2][5], PURPLE_TINT, PURPLE_DARK,
        10.5, True, PP_ALIGN.CENTER,
    )
    _set_notes(slide, COPY["s10_notes"])


def build_slide_11_confusion(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 11, 4, COPY["s11_kicker"], COPY["s11_title"], CORAL
    )
    _add_chart_frame(
        slide,
        FIG_DIR / "06_normalized_confusion_matrix_grid.png",
        0.50, 1.10, 12.33, 3.88,
        label=COPY["s11_chart_lbl"],
    )
    styles = [(BLUE, WHITE), (TEAL, TEAL_TINT), (PURPLE, PURPLE_TINT)]
    for idx, ((hero, sub, desc), (col, bg)) in enumerate(
        zip(COPY["s11_cards"], styles)
    ):
        cx = 0.50 + idx * 4.18
        _add_rect(
            slide, cx, 5.12, 3.97, 1.82, bg, LINE_SOFT, 0.75, rounded=True
        )
        _add_rect(slide, cx, 5.12, 3.97, 0.06, col)
        _add_textbox(
            slide, cx + 0.16, 5.24, 3.65, 0.44, hero,
            font_size=24, bold=True, color=col,
        )
        _add_textbox(
            slide, cx + 0.16, 5.70, 3.65, 0.24, sub,
            font_size=9.0, bold=True, color=NAVY,
        )
        _add_textbox(
            slide, cx + 0.16, 6.00, 3.65, 0.84, desc,
            font_size=10.2, color=DARK_SLATE,
        )
    _set_notes(slide, COPY["s11_notes"])


def build_slide_12_explainability(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 12, 4, COPY["s12_kicker"], COPY["s12_title"], PURPLE
    )
    _add_chart_frame(
        slide,
        FIG_DIR / "04_tabnet_masks_vs_gbdt_importance.png",
        0.50, 1.10, 12.33, 4.34,
        label=COPY["s12_chart_lbl"],
    )

    lx, ly, lw, lh = 0.50, 5.58, 6.04, 1.36
    _add_rect(
        slide, lx, ly, lw, lh, TEAL_TINT, LINE_SOFT, 0.75, rounded=True
    )
    _add_rect(slide, lx + 0.01, ly + 0.08, 0.06, lh - 0.16, TEAL)
    _add_textbox(
        slide, lx + 0.16, ly + 0.10, lw - 0.28, 0.28, COPY["s12_l_title"],
        font_size=11.5, bold=True, color=NAVY,
    )
    pill_widths = [1.36, 1.62, 0.98, 1.50]
    px = lx + 0.16
    for ptxt, pw in zip(COPY["s12_l_pills"], pill_widths):
        _add_pill(
            slide, px, ly + 0.44, pw, 0.34, ptxt,
            WHITE, TEAL_DARK, font_size=8.5, bold=True, line_color=TEAL,
        )
        px += pw + 0.08
    _add_textbox(
        slide, lx + 0.16, ly + 0.88, lw - 0.28, 0.38, COPY["s12_l_body"],
        font_size=10.2, color=DARK_SLATE,
    )

    _add_accent_card(
        slide, 6.79, 5.58, 6.04, 1.36,
        COPY["s12_r_title"], COPY["s12_r_body"],
        PURPLE, PURPLE_TINT, title_size=11.5, body_size=10.5,
    )
    _set_notes(slide, COPY["s12_notes"])


def build_slide_13_tabnet_training(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        slide, 13, 4, COPY["s13_kicker"], COPY["s13_title"], BLUE
    )
    _add_chart_frame(
        slide,
        FIG_DIR / "07_tabnet_training_loss_curves.png",
        0.50, 1.10, 12.33, 4.34,
        label=COPY["s13_chart_lbl"],
    )
    _add_kpi_callout(
        slide, 0.50, 5.58, 6.04, 1.36,
        COPY["s13_l_kpi"], COPY["s13_l_sub"],
        COPY["s13_l_title"], COPY["s13_l_body"],
        BLUE, BLUE_TINT,
    )
    _add_kpi_callout(
        slide, 6.79, 5.58, 6.04, 1.36,
        COPY["s13_r_kpi"], COPY["s13_r_sub"],
        COPY["s13_r_title"], COPY["s13_r_body"],
        TEAL, TEAL_TINT,
    )
    _set_notes(slide, COPY["s13_notes"])


def build_slide_14_conclusion(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_slide_bg(slide, NAVY)
    _add_rect(slide, 0.0, 0.0, 13.333, 0.10, TEAL)

    _add_textbox(
        slide, 0.60, 0.34, 12.1, 0.28, COPY["s14_kicker"],
        font_size=10.0, bold=True, color=TEAL_BG,
    )
    _add_textbox(
        slide, 0.60, 0.64, 12.1, 0.54, COPY["s14_title"],
        font_size=22.5, bold=True, color=WHITE,
    )

    stage_specs = [
        (
            0.60, PURPLE, PURPLE_BG,
            COPY["s14_s1_pill"], COPY["s14_s1_hero"], COPY["s14_s1_body"],
        ),
        (
            7.11, TEAL, TEAL_BG,
            COPY["s14_s2_pill"], COPY["s14_s2_hero"], COPY["s14_s2_body"],
        ),
    ]
    for sx, col, hero_col, pill_txt, hero_txt, body_txt in stage_specs:
        _add_rect(
            slide, sx, 1.36, 5.62, 2.56, DARK_SLATE, col, 1.2, rounded=True
        )
        _add_rect(slide, sx + 0.01, 1.46, 0.07, 2.36, col)
        _add_pill(
            slide, sx + 0.22, 1.54, 2.35, 0.30, pill_txt,
            col, WHITE, font_size=8.8, bold=True,
        )
        _add_textbox(
            slide, sx + 0.22, 1.94, 5.20, 0.44, hero_txt,
            font_size=21, bold=True, color=hero_col,
        )
        _add_textbox(
            slide, sx + 0.22, 2.46, 5.20, 1.30, body_txt,
            font_size=10.8, color=RGBColor(0xE2, 0xE8, 0xF0),
        )

    arrow = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW,
        Inches(6.36), Inches(2.38), Inches(0.61), Inches(0.52),
    )
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = TEAL
    arrow.line.fill.background()

    team_cols = [TEAL, BLUE, PURPLE]
    for idx, ((m_title, m_desc), col) in enumerate(
        zip(COPY["s14_team"], team_cols)
    ):
        tx = 0.60 + idx * 4.11
        _add_rect(
            slide, tx, 4.22, 3.91, 1.66, DARK_SLATE, col, 1.1, rounded=True
        )
        _add_textbox(
            slide, tx + 0.16, 4.38, 3.59, 0.36, m_title,
            font_size=12.0, bold=True, color=WHITE,
        )
        _add_textbox(
            slide, tx + 0.16, 4.82, 3.59, 0.90, m_desc,
            font_size=10.5, color=RGBColor(0xCB, 0xD5, 0xE1),
        )

    _add_rect(slide, 0.60, 6.16, 12.13, 0.68, TEAL, None, 0, rounded=True)
    _add_textbox(
        slide, 0.80, 6.29, 11.73, 0.42, COPY["s14_closing"],
        font_size=13.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
    )

    _set_notes(slide, COPY["s14_notes"])


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    build_slide_01_cover(prs)
    build_slide_02_dataset_overview(prs, metrics)
    build_slide_03_imbalance_missing(prs)
    build_slide_04_eda_scatter_risk(prs)
    build_slide_05_steps_boxplot(prs)
    build_slide_06_mvi_missingno(prs, metrics)
    build_slide_07_synthetic(prs)
    build_slide_08_algorithms(prs)
    build_slide_09_raw_vs_processed(prs)
    build_slide_10_metrics_roc_pr(prs, metrics)
    build_slide_11_confusion(prs)
    build_slide_12_explainability(prs)
    build_slide_13_tabnet_training(prs)
    build_slide_14_conclusion(prs)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Generated presentation file: {OUT_PPTX}")


if __name__ == "__main__":
    main()
