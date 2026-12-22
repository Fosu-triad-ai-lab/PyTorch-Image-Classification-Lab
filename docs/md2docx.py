"""把实验报告 Markdown 转成排版 docx（封面 + 目录 + 正文 + 页脚页码），再转 PDF。

用法：
    python docs/md2docx.py docs/实验4建模论文.md
产物：同名 .docx 和 .pdf（LibreOffice 转换）。

依赖（都要能在 PATH 里直接调用，安装与自检见 docs/复刻指南.md 第三节）：
    Python 3 + python-docx；LibreOffice（soffice）；poppler（pdfinfo、pdftotext）；中文字体。
    分页、目录页码随 LibreOffice 版本和中文字体变化，重跑结果可能与仓库现版不同。

注意：docs/ 下三份实验报告（实验1～3）的正式版 docx 在 Word 里手工补过封面信息、
摘要、关键词和表图题注，重跑本脚本会覆盖同名 docx/PDF，运行前先备份。

排版约定（与前几份实验报告一致）：
- A4，边距 上2.54/下2.54/右2.5/左3.0 cm；正文小四宋体 1.3 倍行距，首行缩进 2 字符；
- 一级标题小三黑体、二级四号黑体、三级小四黑体；表格五号、图注小五加粗居中；
- 封面无页码，目录页罗马数字，正文阿拉伯数字从 1 起；
- 目录页码用两遍法：先出 PDF 用 pdftotext 定位标题实际页，再回填重排。
- 正文里的【待填】渲染成红色，提醒提交前替换。
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_FONT_CN = "宋体"
BODY_FONT_EN = "Times New Roman"
HEAD_FONT_CN = "黑体"
CODE_FONT = "Consolas"
BODY_SIZE = Pt(12)        # 小四
TABLE_SIZE = Pt(10.5)     # 五号
CAPTION_SIZE = Pt(10.5)


# ---------- Markdown 解析 ----------

def parse_md(text):
    """把 md 解析成块列表。块类型：h1/h2/h3/p/table/img/code/list/quote。"""
    lines = text.splitlines()
    blocks = []
    i = 0
    n = len(lines)

    def flush_para(buf):
        if buf:
            blocks.append(("p", " ".join(s.strip() for s in buf)))
            buf.clear()

    para_buf = []
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_para(para_buf)
            code = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            blocks.append(("code", code))
            i += 1
            continue
        if not stripped:
            flush_para(para_buf)
            i += 1
            continue
        if stripped == "---":
            flush_para(para_buf)
            i += 1
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if m:
            flush_para(para_buf)
            level = len(m.group(1))
            blocks.append((f"h{level}", m.group(2).strip()))
            i += 1
            continue
        if stripped.startswith("|"):
            flush_para(para_buf)
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                row = lines[i].strip().strip("|")
                cells = [c.strip() for c in row.split("|")]
                rows.append(cells)
                i += 1
            if len(rows) >= 2 and all(re.fullmatch(r":?-{2,}:?", c) for c in rows[1] if c):
                rows = [rows[0]] + rows[2:]
            blocks.append(("table", rows))
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m:
            flush_para(para_buf)
            blocks.append(("img", (m.group(1), m.group(2))))
            i += 1
            continue
        m = re.match(r"^[-*]\s+(.*)$", stripped)
        if m:
            flush_para(para_buf)
            items = []
            while i < n:
                mm = re.match(r"^[-*]\s+(.*)$", lines[i].strip())
                if not mm:
                    break
                items.append(mm.group(1).strip())
                i += 1
            blocks.append(("list", items))
            continue
        if stripped.startswith(">"):
            flush_para(para_buf)
            quote = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append(("quote", " ".join(quote)))
            continue
        if stripped.startswith("**") and stripped.endswith("**") and stripped.count("**") == 2:
            # 独立加粗行（摘要、Abstract 之类）当作一级标题
            flush_para(para_buf)
            blocks.append(("h1", stripped.strip("*").strip()))
            i += 1
            continue
        para_buf.append(stripped)
        i += 1
    flush_para(para_buf)
    return blocks


def set_run_font(run, cn=BODY_FONT_CN, en=BODY_FONT_EN, size=BODY_SIZE, bold=None):
    run.font.name = en
    run.font.size = size
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    fonts.set(qn("w:ascii"), en)
    fonts.set(qn("w:hAnsi"), en)
    fonts.set(qn("w:eastAsia"), cn)
    if bold is not None:
        run.font.bold = bold


def add_inline(paragraph, text, base_size=BODY_SIZE, base_bold=False):
    """解析 **加粗** 与 `代码`，【待填】标红。"""
    tokens = re.split(r"(\*\*.+?\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            _add_text_runs(paragraph, tok[2:-2], base_size, True)
        elif tok.startswith("`") and tok.endswith("`"):
            run = paragraph.add_run(tok[1:-1])
            set_run_font(run, cn=CODE_FONT, en=CODE_FONT, size=Pt(base_size.pt - 1))
        else:
            _add_text_runs(paragraph, tok, base_size, base_bold)


def _add_text_runs(paragraph, text, size, bold):
    for piece in re.split(r"(【待填】)", text):
        if not piece:
            continue
        run = paragraph.add_run(piece)
        set_run_font(run, size=size, bold=bold)
        if piece == "【待填】":
            run.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
            run.font.bold = True


# ---------- 页面与样式 ----------

def set_page_layout(section):
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.5)


def set_pg_num_type(section, fmt=None, start=None):
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sectPr.append(pg)
    if fmt:
        pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))


def add_page_field(paragraph):
    run = paragraph.add_run()
    set_run_font(run, size=Pt(10.5))
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def style_body_paragraph(p, indent=True, center=False, size=BODY_SIZE):
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = 1.3
    pf.space_after = Pt(0)
    if indent:
        pf.first_line_indent = Pt(size.pt * 2)


def add_heading(doc, text, level):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(12 if level == 1 else 9)
    pf.space_after = Pt(6)
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = 1.3
    pf.keep_with_next = True
    size = {1: Pt(15), 2: Pt(14), 3: Pt(12)}[level]
    add_inline(p, text, base_size=size)
    for run in p.runs:
        set_run_font(run, cn=HEAD_FONT_CN, en=BODY_FONT_EN, size=size,
                     bold=True)
    return p


def add_table(doc, rows):
    cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(rows):
        for ci in range(cols):
            cell = table.cell(ri, ci)
            cell.text = ""
            p = cell.paragraphs[0]
            text = row[ci] if ci < len(row) else ""
            add_inline(p, text, base_size=TABLE_SIZE, base_bold=(ri == 0))
            for run in p.runs:
                if ri == 0:
                    run.font.bold = True
    doc.add_paragraph()


def add_image(doc, alt, path, fig_no, base_dir):
    from docx.shared import Inches  # noqa: F401  (保持 docx 内部一致)
    candidates = [base_dir / path, base_dir.parent / path]
    real = next((c for c in candidates if c.exists()), None)
    if real is None:
        p = doc.add_paragraph()
        run = p.add_run(f"[缺图: {path}]")
        run.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(real), width=Cm(15))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_inline(cap, f"图{fig_no}　{alt}", base_size=CAPTION_SIZE)
    for r in cap.runs:
        r.font.bold = True
    doc.add_paragraph()


def add_code(doc, code_lines):
    for line in code_lines:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.space_after = Pt(0)
        run = p.add_run(line if line.strip() else " ")
        set_run_font(run, cn=CODE_FONT, en=CODE_FONT, size=Pt(10.5))


def is_formula(text):
    if re.search(r"[\u4e00-\u9fff]", text):
        return False
    return bool(re.search(r"[=Σ∈σ]|argmax", text))


# ---------- 目录页码（两遍法） ----------

def heading_physical_pages(pdf_path, headings):
    """用 pdftotext 找每个标题所在的物理页（1 起）。"""
    pages_text = []
    info = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True)
    npages = 0
    for line in info.stdout.splitlines():
        if line.startswith("Pages:"):
            npages = int(line.split()[-1])
    for p in range(1, npages + 1):
        out = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), str(pdf_path), "-"],
                             capture_output=True, text=True)
        pages_text.append(re.sub(r"\s+", "", out.stdout))
    # 跳过封面和目录页：正文第一页 = 出现第一个标题且不在开头目录段的页
    result = []
    cursor = 0
    for h in headings:
        key = re.sub(r"\s+", "", h)
        found = None
        for pi in range(cursor, len(pages_text)):
            if "目录" in pages_text[pi]:
                continue  # 跳过目录页，那里列着所有标题
            if key in pages_text[pi]:
                found = pi
                break
        if found is None:
            found = cursor
        result.append(found + 1)
        cursor = found
    return result


# ---------- 主构建 ----------

def build(md_path, toc_pages=None):
    md_path = Path(md_path).resolve()
    text = md_path.read_text(encoding="utf-8")
    blocks = parse_md(text)

    title = "实验报告"
    if blocks and blocks[0][0] == "h1":
        title = blocks[0][1]
        blocks = blocks[1:]
    blocks = [b for b in blocks if not (b[0] == "quote" and "待结果回填" in b[1])]

    doc = Document()
    # 默认样式
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT_EN
    normal.font.size = BODY_SIZE
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT_CN)

    # ===== 封面 =====
    sec_cover = doc.sections[0]
    set_page_layout(sec_cover)
    for _ in range(6):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(title)
    set_run_font(run, cn=HEAD_FONT_CN, size=Pt(22), bold=True)
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("《AI 项目实训》实验报告")
    set_run_font(run, cn=HEAD_FONT_CN, size=Pt(16), bold=True)
    for _ in range(8):
        doc.add_paragraph()
    today = "2026 年 12 月"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("姓名：__________　　学号：__________")
    set_run_font(run, size=Pt(14))
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(today)
    set_run_font(run, size=Pt(14))

    # ===== 目录 =====
    sec_toc = doc.add_section(WD_SECTION.NEW_PAGE)
    set_page_layout(sec_toc)
    set_pg_num_type(sec_toc, fmt="upperRoman", start=1)
    sec_toc.footer.is_linked_to_previous = False
    add_page_field(sec_toc.footer.paragraphs[0])
    sec_toc.footer.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("目　　录")
    set_run_font(run, cn=HEAD_FONT_CN, size=Pt(16), bold=True)
    doc.add_paragraph()

    toc_entries = []
    for b in blocks:
        if b[0] in ("h1", "h2"):
            toc_entries.append((b[0], b[1]))
    for idx, (lvl, htext) in enumerate(toc_entries):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
        pf.line_spacing = 1.3
        pf.space_after = Pt(0)
        if lvl == "h2":
            pf.left_indent = Pt(21)
        # 右对齐制表位 + 点线
        tabs = pf.tab_stops
        tabs.add_tab_stop(Cm(15), alignment=2, leader=1)  # 2=RIGHT, 1=DOTS
        page = ""
        if toc_pages and idx < len(toc_pages):
            page = str(toc_pages[idx])
        run = p.add_run(f"{htext}\t{page}")
        set_run_font(run, size=BODY_SIZE)

    # ===== 正文 =====
    sec_body = doc.add_section(WD_SECTION.NEW_PAGE)
    set_page_layout(sec_body)
    set_pg_num_type(sec_body, fmt="decimal", start=1)
    sec_body.footer.is_linked_to_previous = False
    add_page_field(sec_body.footer.paragraphs[0])
    sec_body.footer.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    fig_no = 0
    for b in blocks:
        kind = b[0]
        if kind in ("h1", "h2", "h3"):
            add_heading(doc, b[1], int(kind[1]))
        elif kind == "p":
            text_p = b[1]
            if is_formula(text_p):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pf = p.paragraph_format
                pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
                pf.line_spacing = 1.3
                run = p.add_run(text_p)
                set_run_font(run, cn=BODY_FONT_CN, size=BODY_SIZE)
            else:
                p = doc.add_paragraph()
                style_body_paragraph(p)
                add_inline(p, text_p)
        elif kind == "list":
            for item in b[1]:
                p = doc.add_paragraph()
                pf = p.paragraph_format
                pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
                pf.line_spacing = 1.3
                pf.left_indent = Pt(24)
                pf.first_line_indent = Pt(-12)
                add_inline(p, "• " + item)
        elif kind == "quote":
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
            pf.line_spacing = 1.3
            pf.left_indent = Pt(24)
            add_inline(p, b[1], base_size=Pt(10.5))
            for r in p.runs:
                r.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
        elif kind == "table":
            add_table(doc, b[1])
        elif kind == "code":
            add_code(doc, b[1])
        elif kind == "img":
            fig_no += 1
            add_image(doc, b[1][0], b[1][1], fig_no, md_path.parent)
    return doc, [h for _, h in toc_entries]


def convert_pdf(docx_path):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf",
                    "--outdir", str(docx_path.parent), str(docx_path)],
                   check=True, capture_output=True)
    return docx_path.with_suffix(".pdf")


def main():
    md = Path(sys.argv[1]).resolve()
    out_docx = md.with_suffix(".docx")

    # 第一遍：无页码目录 → PDF → 定位标题页
    doc, headings = build(md, toc_pages=None)
    tmp_docx = md.with_name(md.stem + "_pass1.docx")
    doc.save(tmp_docx)
    pdf = convert_pdf(tmp_docx)
    phys = heading_physical_pages(pdf, headings)
    body_start = phys[0] if phys else 3
    toc_pages = [p - body_start + 1 for p in phys]

    # 第二遍：回填页码
    doc, _ = build(md, toc_pages=toc_pages)
    doc.save(out_docx)
    final_pdf = convert_pdf(out_docx)

    tmp_docx.unlink(missing_ok=True)
    pdf.unlink(missing_ok=True)
    print(f"完成: {out_docx}")
    print(f"完成: {final_pdf}")
    print("页码: " + ", ".join(f"{h}={p}" for h, p in zip(headings, toc_pages)))


if __name__ == "__main__":
    main()
