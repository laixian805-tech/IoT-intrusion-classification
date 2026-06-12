#!/usr/bin/env python3
"""Post-process a Pandoc-generated DOCX for more stable rendering in WPS."""

from __future__ import annotations

import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
NS = {"w": W_NS, "a": A_NS, "wp": WP_NS}
ET.register_namespace("w", W_NS)

CAPTION_RE = re.compile(r"^\s*[图表附图]\s*[A-Z]?(?:\.\d+)?\s*\d*\s*")
P_TAG = f"{{{W_NS}}}p"
TBL_TAG = f"{{{W_NS}}}tbl"


def w_tag(name: str) -> str:
    return f"{{{W_NS}}}{name}"


def get_attr(elem: ET.Element, name: str, default: str | None = None) -> str | None:
    return elem.get(w_tag(name), default)


def set_attr(elem: ET.Element, name: str, value: str) -> None:
    elem.set(w_tag(name), value)


def ensure_child(parent: ET.Element, name: str) -> ET.Element:
    child = parent.find(f"w:{name}", NS)
    if child is None:
        child = ET.SubElement(parent, w_tag(name))
    return child


def get_style_name(style: ET.Element) -> str:
    name = style.find("w:name", NS)
    return (get_attr(name, "val", "") or "").strip()


def style_lookup(styles_root: ET.Element) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for style in styles_root.findall("w:style", NS):
        style_id = get_attr(style, "styleId", "") or ""
        if style_id:
            lookup[style_id] = style_id
        name = get_style_name(style).lower()
        if name:
            lookup[name] = style_id
    return lookup


def find_style_id(styles_root: ET.Element, *candidates: str) -> str | None:
    lookup = style_lookup(styles_root)
    for candidate in candidates:
        key = candidate.strip()
        if key in lookup:
            return lookup[key]
        lower = key.lower()
        if lower in lookup:
            return lookup[lower]
    return None


def paragraph_text(para: ET.Element) -> str:
    return "".join(t.text or "" for t in para.findall(".//w:t", NS)).strip()


def paragraph_style_id(para: ET.Element) -> str | None:
    ppr = para.find("w:pPr", NS)
    if ppr is None:
        return None
    p_style = ppr.find("w:pStyle", NS)
    if p_style is None:
        return None
    return get_attr(p_style, "val")


def ensure_ppr(para: ET.Element) -> ET.Element:
    ppr = para.find("w:pPr", NS)
    if ppr is None:
        ppr = ET.Element(w_tag("pPr"))
        para.insert(0, ppr)
    return ppr


def set_paragraph_style(para: ET.Element, style_id: str | None) -> None:
    if not style_id:
        return
    ppr = ensure_ppr(para)
    p_style = ppr.find("w:pStyle", NS)
    if p_style is None:
        p_style = ET.SubElement(ppr, w_tag("pStyle"))
    set_attr(p_style, "val", style_id)


def set_paragraph_spacing(
    para: ET.Element,
    before: str = "0",
    after: str = "0",
    line: str = "240",
    line_rule: str = "auto",
) -> None:
    ppr = ensure_ppr(para)
    spacing = ensure_child(ppr, "spacing")
    set_attr(spacing, "before", before)
    set_attr(spacing, "after", after)
    set_attr(spacing, "line", line)
    set_attr(spacing, "lineRule", line_rule)


def set_paragraph_alignment(para: ET.Element, value: str) -> None:
    ppr = ensure_ppr(para)
    jc = ensure_child(ppr, "jc")
    set_attr(jc, "val", value)


def set_paragraph_indent(para: ET.Element, first_line: str = "0", first_line_chars: str = "0") -> None:
    ppr = ensure_ppr(para)
    ind = ensure_child(ppr, "ind")
    set_attr(ind, "firstLine", first_line)
    set_attr(ind, "firstLineChars", first_line_chars)


def set_paragraph_keep_next(para: ET.Element, enabled: bool = True) -> None:
    ppr = ensure_ppr(para)
    existing = ppr.find("w:keepNext", NS)
    if enabled:
        if existing is None:
            ET.SubElement(ppr, w_tag("keepNext"))
    elif existing is not None:
        ppr.remove(existing)


def set_paragraph_page_break_before(para: ET.Element, enabled: bool = True) -> None:
    ppr = ensure_ppr(para)
    existing = ppr.find("w:pageBreakBefore", NS)
    if enabled:
        if existing is None:
            ET.SubElement(ppr, w_tag("pageBreakBefore"))
    elif existing is not None:
        ppr.remove(existing)


def set_run_color(para: ET.Element, color: str = "000000") -> None:
    for run in para.findall(".//w:r", NS):
        rpr = run.find("w:rPr", NS)
        if rpr is None:
            rpr = ET.Element(w_tag("rPr"))
            run.insert(0, rpr)
        color_elem = ensure_child(rpr, "color")
        set_attr(color_elem, "val", color)
        for attr_name in ("themeColor", "themeTint", "themeShade"):
            color_elem.attrib.pop(w_tag(attr_name), None)


def strip_heading_blue(styles_root: ET.Element) -> None:
    target_names = {"heading 1", "heading 2", "heading 3", "heading 4", "title", "subtitle"}
    for style in styles_root.findall("w:style", NS):
        style_name = get_style_name(style).lower()
        if style_name not in target_names:
            continue
        rpr = style.find("w:rPr", NS)
        if rpr is None:
            rpr = ET.SubElement(style, w_tag("rPr"))
        color = ensure_child(rpr, "color")
        set_attr(color, "val", "000000")
        for attr_name in ("themeColor", "themeTint", "themeShade"):
            color.attrib.pop(w_tag(attr_name), None)


def strip_style_keep_next(styles_root: ET.Element, *style_names: str) -> None:
    targets = {name.lower() for name in style_names}
    for style in styles_root.findall("w:style", NS):
        style_name = get_style_name(style).lower()
        if style_name not in targets:
            continue
        ppr = style.find("w:pPr", NS)
        if ppr is None:
            continue
        for tag in ("keepNext", "keepLines", "pageBreakBefore"):
            elem = ppr.find(f"w:{tag}", NS)
            if elem is not None:
                ppr.remove(elem)


def compute_usable_page_width(root: ET.Element) -> int:
    sect = root.find(".//w:sectPr", NS)
    if sect is None:
        return 8500
    pg_sz = sect.find("w:pgSz", NS)
    pg_mar = sect.find("w:pgMar", NS)
    if pg_sz is None or pg_mar is None:
        return 8500
    width = int(get_attr(pg_sz, "w", "11906"))
    left = int(get_attr(pg_mar, "left", "1701"))
    right = int(get_attr(pg_mar, "right", "1701"))
    usable = width - left - right
    return max(usable, 6000)


def dxa_to_emu(width_dxa: int) -> int:
    return width_dxa * 635


def scale_drawing_extent(drawing: ET.Element, max_width_emu: int) -> None:
    inline = drawing.find("wp:inline", NS)
    anchor = drawing.find("wp:anchor", NS)
    container = inline if inline is not None else anchor
    if container is None:
        return
    extent = container.find("wp:extent", NS)
    if extent is None:
        return
    current_cx = int(extent.get("cx", "0"))
    current_cy = int(extent.get("cy", "0"))
    if current_cx <= 0 or current_cy <= 0 or current_cx <= max_width_emu:
        return
    scaled_cx = max_width_emu
    scaled_cy = max(int(round(current_cy * scaled_cx / current_cx)), 1)
    extent.set("cx", str(scaled_cx))
    extent.set("cy", str(scaled_cy))
    xfrm_ext = container.find(".//a:xfrm/a:ext", NS)
    if xfrm_ext is not None:
        xfrm_ext.set("cx", str(scaled_cx))
        xfrm_ext.set("cy", str(scaled_cy))


def is_caption_text(text: str) -> bool:
    return (
        text.startswith("图 ")
        or text.startswith("表 ")
        or text.startswith("附图 ")
        or CAPTION_RE.match(text) is not None
    )


def normalize_figure_paragraphs(root: ET.Element, styles_root: ET.Element) -> int:
    body = root.find("w:body", NS)
    if body is None:
        return 0
    usable_width_emu = dxa_to_emu(compute_usable_page_width(root) - 200)
    image_style_id = find_style_id(styles_root, "图片")
    caption_style_id = find_style_id(styles_root, "caption", "题注")
    body_style_id = find_style_id(styles_root, "论文正文", "body text")

    children = list(body)
    removed: list[ET.Element] = []
    count = 0
    for idx, elem in enumerate(children):
        if elem.tag != P_TAG:
            continue
        para = elem
        text = paragraph_text(para)
        style_id = paragraph_style_id(para)
        has_drawing = para.find(".//w:drawing", NS) is not None

        if style_id == "ImageCaption":
            removed.append(para)
            continue

        if has_drawing:
            for drawing in para.findall(".//w:drawing", NS):
                scale_drawing_extent(drawing, usable_width_emu)
            if image_style_id:
                set_paragraph_style(para, image_style_id)
            set_paragraph_spacing(para, before="0", after="0", line="240", line_rule="auto")
            set_paragraph_alignment(para, "center")
            set_paragraph_indent(para, "0", "0")
            set_paragraph_keep_next(para, True)
            next_elem = children[idx + 1] if idx + 1 < len(children) else None
            if next_elem is not None and next_elem.tag == P_TAG and paragraph_style_id(next_elem) == "ImageCaption":
                removed.append(next_elem)
            count += 1
            continue

        if text and is_caption_text(text):
            if caption_style_id:
                set_paragraph_style(para, caption_style_id)
            set_paragraph_spacing(para, before="0", after="120", line="240", line_rule="auto")
            set_paragraph_alignment(para, "center")
            set_paragraph_indent(para, "0", "0")
            set_run_color(para, "000000")
            next_elem = children[idx + 1] if idx + 1 < len(children) else None
            if next_elem is not None and next_elem.tag == TBL_TAG:
                set_paragraph_keep_next(para, True)
            else:
                set_paragraph_keep_next(para, False)
            continue

        if style_id in {"BodyText", "FirstParagraph"} and body_style_id:
            set_paragraph_style(para, body_style_id)

    for elem in removed:
        if elem in body:
            body.remove(elem)
    return count


def scale_widths(widths: list[int], target: int) -> list[int]:
    if not widths:
        return widths
    total = sum(widths)
    if total <= 0:
        base = max(target // len(widths), 1)
        scaled = [base] * len(widths)
        scaled[-1] += target - sum(scaled)
        return scaled
    scaled = [max(int(round(w * target / total)), 1) for w in widths]
    diff = target - sum(scaled)
    scaled[-1] += diff
    return scaled


def set_run_font_size(tc: ET.Element, size_half_points: str = "18") -> None:
    for run in tc.findall(".//w:r", NS):
        rpr = run.find("w:rPr", NS)
        if rpr is None:
            rpr = ET.Element(w_tag("rPr"))
            run.insert(0, rpr)
        sz = ensure_child(rpr, "sz")
        sz_cs = ensure_child(rpr, "szCs")
        set_attr(sz, "val", size_half_points)
        set_attr(sz_cs, "val", size_half_points)


def normalize_table_paragraphs(
    tc: ET.Element,
    table_style_id: str | None,
    *,
    compact: bool = False,
) -> None:
    for para in tc.findall("w:p", NS):
        if table_style_id:
            set_paragraph_style(para, table_style_id)
        set_paragraph_keep_next(para, False)
        set_paragraph_spacing(
            para,
            before="0",
            after="0",
            line="220" if compact else "240",
            line_rule="auto",
        )
        set_paragraph_indent(para, "0", "0")


def table_first_row_text(table: ET.Element) -> str:
    first_row = table.find("w:tr", NS)
    if first_row is None:
        return ""
    texts: list[str] = []
    for cell in first_row.findall("w:tc", NS):
        texts.append("".join(t.text or "" for t in cell.findall(".//w:t", NS)).strip())
    return " | ".join(filter(None, texts))


def set_border_props(border: ET.Element, value: str, size: str = "4", color: str = "auto") -> None:
    set_attr(border, "val", value)
    set_attr(border, "sz", size)
    set_attr(border, "space", "0")
    set_attr(border, "color", color)


def apply_three_line_table_borders(tbl_pr: ET.Element) -> None:
    borders = ensure_child(tbl_pr, "tblBorders")
    set_border_props(ensure_child(borders, "top"), "single", size="12")
    set_border_props(ensure_child(borders, "bottom"), "single", size="12")
    set_border_props(ensure_child(borders, "left"), "nil", size="0")
    set_border_props(ensure_child(borders, "right"), "nil", size="0")
    set_border_props(ensure_child(borders, "insideH"), "nil", size="0")
    set_border_props(ensure_child(borders, "insideV"), "nil", size="0")


def set_cell_borders(tc_pr: ET.Element, *, bottom: str | None = None, bottom_size: str = "8") -> None:
    borders = ensure_child(tc_pr, "tcBorders")
    for edge in ("top", "left", "right", "bottom"):
        border = ensure_child(borders, edge)
        if edge == "bottom" and bottom is not None:
            set_border_props(border, bottom, size=bottom_size)
        else:
            set_border_props(border, "nil", size="0")


def strip_cell_shading(tc_pr: ET.Element) -> None:
    shd = tc_pr.find("w:shd", NS)
    if shd is not None:
        tc_pr.remove(shd)


def normalize_tables(root: ET.Element, styles_root: ET.Element) -> int:
    usable_width = compute_usable_page_width(root)
    table_text_style_id = find_style_id(styles_root, "表格字体", "table text")
    count = 0
    for table in root.findall(".//w:tbl", NS):
        header_text = table_first_row_text(table)
        is_optuna_param_table = ("XGBoost 参数" in header_text) or ("LightGBM 参数" in header_text)
        tbl_pr = table.find("w:tblPr", NS)
        if tbl_pr is None:
            tbl_pr = ET.Element(w_tag("tblPr"))
            table.insert(0, tbl_pr)
        tbl_style = tbl_pr.find("w:tblStyle", NS)
        if tbl_style is not None:
            tbl_pr.remove(tbl_style)
        tbl_layout = ensure_child(tbl_pr, "tblLayout")
        set_attr(tbl_layout, "type", "fixed")
        tbl_w = ensure_child(tbl_pr, "tblW")
        set_attr(tbl_w, "type", "dxa")
        set_attr(tbl_w, "w", str(usable_width))
        jc = ensure_child(tbl_pr, "jc")
        set_attr(jc, "val", "center")
        apply_three_line_table_borders(tbl_pr)

        cell_mar = ensure_child(tbl_pr, "tblCellMar")
        margin_values = {"top": "12", "bottom": "12", "left": "48", "right": "48"} if is_optuna_param_table else {"top": "36", "bottom": "36", "left": "72", "right": "72"}
        for side, value in margin_values.items():
            margin = ensure_child(cell_mar, side)
            set_attr(margin, "type", "dxa")
            set_attr(margin, "w", value)

        tbl_look = ensure_child(tbl_pr, "tblLook")
        set_attr(tbl_look, "firstRow", "1")
        set_attr(tbl_look, "lastRow", "0")
        set_attr(tbl_look, "firstColumn", "0")
        set_attr(tbl_look, "lastColumn", "0")
        set_attr(tbl_look, "noHBand", "1")
        set_attr(tbl_look, "noVBand", "1")

        grid = table.find("w:tblGrid", NS)
        grid_cols = grid.findall("w:gridCol", NS) if grid is not None else []
        widths = [int(get_attr(col, "w", "0")) for col in grid_cols]
        row_list = table.findall("w:tr", NS)
        if not widths:
            max_cells = 0
            for row in row_list:
                cells = 0
                for tc in row.findall("w:tc", NS):
                    tc_pr = tc.find("w:tcPr", NS)
                    span = 1
                    if tc_pr is not None:
                        grid_span = tc_pr.find("w:gridSpan", NS)
                        if grid_span is not None:
                            span = int(get_attr(grid_span, "val", "1"))
                    cells += span
                max_cells = max(max_cells, cells)
            if max_cells > 0:
                widths = scale_widths([1] * max_cells, usable_width)
                if grid is None:
                    grid = ET.SubElement(table, w_tag("tblGrid"))
                for child in list(grid):
                    grid.remove(child)
                for width in widths:
                    col = ET.SubElement(grid, w_tag("gridCol"))
                    set_attr(col, "w", str(width))
        else:
            widths = scale_widths(widths, usable_width)
            for col, width in zip(grid_cols, widths):
                set_attr(col, "w", str(width))

        for row_idx, row in enumerate(row_list):
            tr_pr = row.find("w:trPr", NS)
            if tr_pr is None:
                tr_pr = ET.Element(w_tag("trPr"))
                row.insert(0, tr_pr)
            cant_split = tr_pr.find("w:cantSplit", NS)
            if is_optuna_param_table:
                if cant_split is not None:
                    tr_pr.remove(cant_split)
            elif cant_split is None:
                ET.SubElement(tr_pr, w_tag("cantSplit"))
            if row_idx == 0 and tr_pr.find("w:tblHeader", NS) is None:
                ET.SubElement(tr_pr, w_tag("tblHeader"))
            col_idx = 0
            for tc in row.findall("w:tc", NS):
                tc_pr = tc.find("w:tcPr", NS)
                if tc_pr is None:
                    tc_pr = ET.Element(w_tag("tcPr"))
                    tc.insert(0, tc_pr)
                grid_span_elem = tc_pr.find("w:gridSpan", NS)
                span = int(get_attr(grid_span_elem, "val", "1")) if grid_span_elem is not None else 1
                width = sum(widths[col_idx : col_idx + span]) if widths else usable_width
                tc_w = ensure_child(tc_pr, "tcW")
                set_attr(tc_w, "type", "dxa")
                set_attr(tc_w, "w", str(width))
                v_align = ensure_child(tc_pr, "vAlign")
                set_attr(v_align, "val", "top")
                strip_cell_shading(tc_pr)
                if row_idx == 0:
                    set_cell_borders(tc_pr, bottom="single", bottom_size="8")
                else:
                    set_cell_borders(tc_pr)
                normalize_table_paragraphs(tc, table_text_style_id, compact=is_optuna_param_table)
                set_run_font_size(tc, size_half_points="15" if is_optuna_param_table else "18")
                col_idx += span
        count += 1
    return count


def process_docx(path: Path) -> tuple[int, int]:
    with zipfile.ZipFile(path, "r") as zin:
        document = ET.fromstring(zin.read("word/document.xml"))
        styles = ET.fromstring(zin.read("word/styles.xml"))
        strip_heading_blue(styles)
        strip_style_keep_next(styles, "表格字体", "table text")
        figure_count = normalize_figure_paragraphs(document, styles)
        table_count = normalize_tables(document, styles)
        updated_document = ET.tostring(document, encoding="utf-8", xml_declaration=True)
        updated_styles = ET.tostring(styles, encoding="utf-8", xml_declaration=True)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp_path = Path(tmp.name)
        try:
            with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
                for info in zin.infolist():
                    data = zin.read(info.filename)
                    if info.filename == "word/document.xml":
                        data = updated_document
                    elif info.filename == "word/styles.xml":
                        data = updated_styles
                    zout.writestr(info, data)
            shutil.move(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    return figure_count, table_count


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: postprocess_docx_for_wps.py <docx_path>", file=sys.stderr)
        return 1
    path = Path(sys.argv[1]).expanduser().resolve()
    if not path.exists():
        print(f"DOCX not found: {path}", file=sys.stderr)
        return 1
    figure_count, table_count = process_docx(path)
    print(f"postprocessed: figures={figure_count}, tables={table_count}, file={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
