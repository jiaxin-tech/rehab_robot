"""Build the editable manuscript; never imports or connects to lab hardware."""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree
from PIL import Image


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO / '.cache/paper_authoring_deps'))
from latex2mathml.converter import convert


# Equivalent typesetting of numbered equations in manuscript.md.
EQUATIONS = {
    1: r'G_{\mathrm{ref}}(t;\theta)=G(u(t;\theta)),\quad 0\leq t\leq T,\quad u(0)=0,\ u(T)=1',
    2: r'd_i=\sqrt{\left(\frac{\|p_{i+1}-p_i\|}{\delta_p}\right)^2+\left(\frac{\alpha_i}{\delta_R}\right)^2},\quad u_i=\frac{\sum_{k<i}d_k}{\sum_k d_k}',
    3: r'\min_z\sum_i\|z_i-y_i\|^2+\lambda\|D_2z\|^2,\quad z_a=y_a\quad(a\in\mathcal{A})',
    4: (r'w(\tau;\theta)=\tau^2(1-\tau)^2\exp\left(\sum_j\theta_j B_j(\tau)\right),', r'u(t;\theta)=\frac{\int_0^{t/T}w(s;\theta)\,ds}{\int_0^1 w(s;\theta)\,ds}'),
    5: r'F_b=\sqrt{\frac{1}{T_b}\int_{\mathcal{I}_b}f(t)^2\,dt},\quad M_b=\sqrt{\frac{1}{T_b}\int_{\mathcal{I}_b}m(t)^2\,dt}',
    6: (r'\bar{F}=\frac{F_{\mathrm{out}}+F_{\mathrm{ret}}}{2},\quad \bar{M}=\frac{M_{\mathrm{out}}+M_{\mathrm{ret}}}{2},', r'L=\frac{1}{2}\left(\frac{\bar{F}}{F_{\mathrm{lim}}}+\frac{\bar{M}}{M_{\mathrm{lim}}}\right)'),
    7: r'P_F=\frac{\max_{\mathrm{cycle}} f(t)}{F_{\mathrm{lim}}},\quad P_M=\frac{\max_{\mathrm{cycle}} m(t)}{M_{\mathrm{lim}}}',
    8: r'k(x,x^{\prime})=\sigma_f^2\left(1+\sqrt{5}r+\frac{5r^2}{3}\right)e^{-\sqrt{5}r},\quad r=\frac{\|x-x^{\prime}\|}{\ell}',
    9: r'S(x)=\max(0,p_F+p_M-1),\quad x_{\mathrm{next}}=\mathop{\mathrm{argmax}}_{x\in\Theta_{\mathrm{eligible}}}\mathrm{EI}_L(x)S(x)',
}

INLINE_MATH = {
    'G(u)={p(u),R(u)}':r'G(u)=\{p(u),R(u)\}',
    'u∈[0,1]':r'u\in[0,1]',
    'p(u)∈R³':r'p(u)\in\mathbb{R}^3',
    'R(u)∈SO(3)':r'R(u)\in\mathrm{SO}(3)',
    'u(t;θ)':r'u(t;\theta)',
    'θ*c':r'\theta_c^{\ast}',
    'α_i=‖Log(R_iᵀR_(i+1))‖':r'\alpha_i=\|\mathrm{Log}(R_i^{\mathsf{T}}R_{i+1})\|',
    'v_i=Log(R_0ᵀR_i)':r'v_i=\mathrm{Log}(R_0^{\mathsf{T}}R_i)',
    'R(u)=R_0Exp(v(u))':r'R(u)=R_0\mathrm{Exp}(v(u))',
    'δ_p':r'\delta_p', 'δ_R':r'\delta_R', 'R_0':r'R_0', 'D_2':r'D_2',
    'B_j':r'B_j', 'τ=t/T':r'\tau=t/T',
    'ṗ=p′(u)u̇':r'\dot{p}=p^{\prime}(u)\dot{u}',
    'p̈=p″(u)u̇²+p′(u)ü':r'\ddot{p}=p^{\prime\prime}(u)\dot{u}^2+p^{\prime}(u)\ddot{u}',
    'f(t)=‖F_raw(t)−b_F‖':r'f(t)=\|F_{\mathrm{raw}}(t)-b_F\|',
    'm(t)=‖M_raw(t)−b_M‖':r'm(t)=\|M_{\mathrm{raw}}(t)-b_M\|',
    'b_F':r'b_F','b_M':r'b_M','I_b':r'\mathcal{I}_b',
    'F_lim':r'F_{\mathrm{lim}}','M_lim':r'M_{\mathrm{lim}}',
    'P_F':r'P_F','P_M':r'P_M',
    'p_F=Φ((1−μ_F)/σ_F)':r'p_F=\Phi((1-\mu_F)/\sigma_F)',
    'p_M=Φ((1−μ_M)/σ_M)':r'p_M=\Phi((1-\mu_M)/\sigma_M)',
    'Θ_eligible':r'\Theta_{\mathrm{eligible}}',
    'EI=(L_best−μ_L)Φ(z)+σ_Lφ(z)':r'\mathrm{EI}=(L_{\mathrm{best}}-\mu_L)\Phi(z)+\sigma_L\phi(z)',
    'z=(L_best−μ_L)/σ_L':r'z=(L_{\mathrm{best}}-\mu_L)/\sigma_L',
    '100%×(L_common−L_adapt)/L_common':r'100\%\times(L_{\mathrm{common}}-L_{\mathrm{adapt}})/L_{\mathrm{common}}',
}
INLINE_PATTERN=re.compile('('+'|'.join(re.escape(s) for s in sorted(INLINE_MATH,key=len,reverse=True))+')')
MATH_TRANSFORM=None


def font_style(style, east='宋体', size=11, bold=False):
    style.font.name = 'Times New Roman'
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn('w:rFonts'))
    if fonts is None:
        fonts = OxmlElement('w:rFonts')
        rpr.insert(0, fonts)
    for attr, value in [('ascii', 'Times New Roman'), ('hAnsi', 'Times New Roman'), ('eastAsia', east)]:
        fonts.set(qn('w:'+attr), value)
    for attr in ['asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme']:
        fonts.attrib.pop(qn('w:'+attr), None)


def keep_table_header(row):
    trpr = row._tr.get_or_add_trPr()
    el = OxmlElement('w:tblHeader')
    trpr.append(el)


def text_runs(paragraph, text):
    # Markdown links are plain prose in the manuscript; retain their label.
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    for index, chunk in enumerate(re.split(r'\*\*(.*?)\*\*', text)):
        for part in INLINE_PATTERN.split(chunk):
            if part in INLINE_MATH:
                mathml=convert(INLINE_MATH[part])
                paragraph._p.append(MATH_TRANSFORM(etree.fromstring(mathml.encode('utf-8'))).getroot())
            else:
                run = paragraph.add_run(part)
                if index % 2:
                    run.bold = True


def build():
    global MATH_TRANSFORM
    figdir = ROOT / 'figures'
    figdir.mkdir(exist_ok=True)
    source = REPO / 'results/manual_lab/20261129_drag_path_polished_v1'
    for name, target, top in [('shape_comparison.png', 'path_geometry.png', 66),
                              ('editing_deviation.png', 'path_deviation.png', 30)]:
        with Image.open(source / name) as im:
            im.crop((0, top, im.width, im.height)).save(figdir / target)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(2.1), Cm(2.0)
    sec.left_margin, sec.right_margin = Cm(2.25), Cm(2.25)
    sec.header_distance, sec.footer_distance = Cm(.9), Cm(.9)
    for name in ['Normal', 'Body Text']:
        font_style(doc.styles[name])
        pf = doc.styles[name].paragraph_format
        pf.line_spacing = 1.16
        pf.space_after = Pt(4)
        pf.widow_control = True
    font_style(doc.styles['Title'], east='黑体', size=18)
    doc.styles['Title'].paragraph_format.space_after = Pt(9)
    for name, size in [('Heading 1', 13), ('Heading 2', 11.5)]:
        st = doc.styles[name]
        font_style(st, east='黑体', size=size, bold=True)
        st.paragraph_format.space_before = Pt(11 if name == 'Heading 1' else 8)
        st.paragraph_format.space_after = Pt(5)
        st.paragraph_format.keep_with_next = True
    for name in ['Caption', 'Table Text']:
        if name not in doc.styles:
            doc.styles.add_style(name, 1)
        font_style(doc.styles[name], size=9.5)
        doc.styles[name].paragraph_format.line_spacing = 1.1
        doc.styles[name].paragraph_format.space_after = Pt(4)

    # Remove theme paragraph decorations, including title borders.
    for style in doc.styles:
        for border in style.element.findall('.//' + qn('w:pBdr')):
            border.getparent().remove(border)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    doc.core_properties.title = '基于示教路径与末端受力反馈的单臂下肢辅助运动个体化节奏适配'
    doc.core_properties.subject = '下肢辅助运动与条件适配论文初稿'
    doc.core_properties.author = ''
    doc.core_properties.comments = ''

    xsl = Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'Microsoft Office/root/Office16/MML2OMML.XSL'
    if not xsl.exists():
        raise FileNotFoundError('Office MathML to OMML stylesheet not found: '+str(xsl))
    transform = etree.XSLT(etree.parse(str(xsl)))
    MATH_TRANSFORM=transform
    lines = (ROOT / 'manuscript.md').read_text(encoding='utf-8').splitlines()
    i = 0
    figure_pending = False
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        if line.startswith('# '):
            p = doc.add_paragraph(line[2:].replace('的单臂','的\n单臂'), 'Title')
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line == '作者及单位待补':
            p = doc.add_paragraph(line)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(12)
        elif line.startswith('## '):
            p=doc.add_paragraph(line[3:], 'Heading 1')
            if line[3:] == '参考文献':
                p.paragraph_format.page_break_before=True
        elif line.startswith('### '):
            doc.add_paragraph(line[4:], 'Heading 2')
        elif line.startswith('$$'):
            number = int(re.search(r'\\tag\{(\d+)\}', line).group(1))
            items = EQUATIONS[number] if isinstance(EQUATIONS[number],tuple) else (EQUATIONS[number],)
            for row_num, tex in enumerate(items):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_before = Pt(5 if row_num == 0 else 0)
                p.paragraph_format.space_after = Pt(7 if row_num == len(items)-1 else 2)
                p.paragraph_format.keep_together = True
                p.paragraph_format.keep_with_next = row_num < len(items)-1
                mathml = convert(tex)
                omml = transform(etree.fromstring(mathml.encode('utf-8'))).getroot()
                p._p.append(omml)
                if row_num == len(items)-1:
                    p.add_run('   ('+str(number)+')').font.size = Pt(10)
        elif line.startswith('!['):
            match = re.match(r'!\[(.*?)\]\((.*?)\)', line)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str(ROOT / match.group(2)), width=Cm(16.2))
            caption = doc.add_paragraph(match.group(1), 'Caption')
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            caption.paragraph_format.keep_with_next = True
            figure_pending = True
        elif re.match(r'^表\d+ ',line):
            p=doc.add_paragraph(line,'Caption')
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next=True
        elif line.startswith('|'):
            rows = [line]
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append(lines[i].strip())
                i += 1
            data = [[c.strip() for c in r.strip('|').split('|')] for r in rows if not re.match(r'^\|[\s:|\-]+\|$', r)]
            table = doc.add_table(rows=0, cols=len(data[0]))
            table.autofit = False
            widths = {2:[10.4,6.1],3:[3.4,9.5,3.6],5:[4.4,2.7,3.5,3.5,2.4]}.get(len(data[0]))
            for col, width in zip(table.columns, widths):
                col.width = Cm(width)
            borders = OxmlElement('w:tblBorders')
            for edge in ['top','left','bottom','right','insideH','insideV']:
                border = OxmlElement('w:'+edge)
                for key,value in [('val','single'),('sz','4'),('color','D9D9D9')]:
                    border.set(qn('w:'+key),value)
                borders.append(border)
            table._tbl.tblPr.append(borders)
            for row_index, row_data in enumerate(data):
                row = table.add_row()
                trpr = row._tr.get_or_add_trPr()
                trpr.append(OxmlElement('w:cantSplit'))
                if row_index == 0:
                    keep_table_header(row)
                for j, text in enumerate(row_data):
                    cell = row.cells[j]
                    cell.width = Cm(widths[j])
                    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                    tcpr = cell._tc.get_or_add_tcPr()
                    margins = OxmlElement('w:tcMar')
                    for edge in ['top','bottom','left','right']:
                        margin = OxmlElement('w:'+edge)
                        margin.set(qn('w:w'),'80')
                        margin.set(qn('w:type'),'dxa')
                        margins.append(margin)
                    tcpr.append(margins)
                    if row_index == 0:
                        shade = OxmlElement('w:shd')
                        shade.set(qn('w:fill'),'E9EEF2')
                        tcpr.append(shade)
                    p = cell.paragraphs[0]
                    p.style = doc.styles['Table Text']
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.keep_with_next = row_index < len(data)-1
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 or len(data[0])==3 else WD_ALIGN_PARAGRAPH.CENTER
                    run=p.add_run(text)
                    run.bold = row_index == 0
            doc.add_paragraph().paragraph_format.space_after = Pt(1)
        else:
            p = doc.add_paragraph()
            text_runs(p, line)
            if line.startswith('[') and re.match(r'\[\d+\]',line):
                p.paragraph_format.first_line_indent = Cm(-.7)
                p.paragraph_format.left_indent = Cm(.7)
                p.paragraph_format.line_spacing = 1.1
                for r in p.runs:
                    r.font.size = Pt(9.5)
            elif line.startswith(('关键词：','Keywords:')):
                p.paragraph_format.first_line_indent = Cm(0)
            elif figure_pending:
                p.style = doc.styles['Caption']
                figure_pending = False
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.first_line_indent = Cm(.74)
    target = ROOT / '论文初稿.docx'
    doc.save(target)
    print(target)
    print('paragraphs',len(doc.paragraphs),'tables',len(doc.tables),'equations',len(EQUATIONS))


if __name__ == '__main__':
    build()
