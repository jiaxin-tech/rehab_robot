"""Build both manuscripts and the field plan from their editable sources."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / ".cache/paper_authoring_deps"))
from latex2mathml.converter import convert

FILES = {
    "zh": ("manuscript.md", "中文论文_六维路径重建与负荷评价.docx"),
    "en": ("manuscript_en.md", "English_Manuscript_Pose_Paths_and_Endpoint_Loads.docx"),
    "plan": ("experiment_plan.md", "后续实验规划_至20270115.docx"),
}
XSL = Path(os.environ.get("ProgramFiles",r"C:\Program Files")) / "Microsoft Office/root/Office16/MML2OMML.XSL"
WIDTH = 16.5


def tag(name, **attrs):
    el=OxmlElement("w:"+name)
    for key,val in attrs.items():
        el.set(qn("w:"+key),str(val))
    return el


def font(st, size, east="宋体", bold=False, color="101820", west="Times New Roman"):
    st.font.name=west
    st.font.size=Pt(size)
    st.font.bold=bold
    st.font.italic=False
    st.font.color.rgb=RGBColor.from_string(color)
    pr=st.element.get_or_add_rPr()
    names=pr.find(qn("w:rFonts"))
    names.attrib.clear()
    for k,v in (("ascii",west),("hAnsi",west),("eastAsia",east),("cs",west)):
        names.set(qn("w:"+k),v)


def field(p, code, value):
    p.add_run()._r.append(tag("fldChar",fldCharType="begin"))
    instr=tag("instrText")
    instr.set(qn("xml:space"),"preserve")
    instr.text=" "+code+" "
    p.add_run()._r.append(instr)
    p.add_run()._r.append(tag("fldChar",fldCharType="separate"))
    p.add_run(value)
    p.add_run()._r.append(tag("fldChar",fldCharType="end"))


def style_doc(doc,lang):
    sec=doc.sections[0]
    sec.page_width,sec.page_height=Cm(21),Cm(29.7)
    sec.left_margin=sec.right_margin=Cm(2.25)
    sec.top_margin,sec.bottom_margin=Cm(2.05),Cm(2.05)
    sec.header_distance,sec.footer_distance=Cm(.92),Cm(.89)
    for st in doc.styles:
        for border in st.element.xpath(".//w:pBdr"):
            border.getparent().remove(border)
    for key in ("Table Text","Reference","Equation Line","Code Block","Deck"):
        if key not in doc.styles:
            doc.styles.add_style(key,WD_STYLE_TYPE.PARAGRAPH)
    body=12 if lang=="en" else 11.5
    for key,sz,ea,b,co in [
        ("Normal",body,"宋体",False,"101820"),("Title",18,"黑体",True,"101820"),
        ("Heading 1",15,"黑体",True,"101820"),("Heading 2",12.5,"黑体",True,"101820"),
        ("Caption",10,"宋体",False,"223946"),("Table Text",10,"宋体",False,"101820"),
        ("Reference",10.5,"宋体",False,"101820"),("Equation Line",11,"宋体",False,"101820"),
        ("Header",9,"微软雅黑",False,"516474"),("Footer",9,"微软雅黑",False,"516474"),
        ("Deck",11.5,"微软雅黑",False,"314E60"),("Code Block",9.5,"宋体",False,"163A51")]:
        st=doc.styles[key]
        font(st,sz,ea,b,co,"Consolas" if key=="Code Block" else "Times New Roman")
        pf=st.paragraph_format
        pf.line_spacing=1.1 if lang=="en" else 1.14
        pf.space_after=Pt(5)
        pf.space_before=Pt(0)
        pf.widow_control=True
        if key.startswith("Heading"):
            pf.space_before=Pt(10 if key=="Heading 1" else 7)
            pf.space_after=Pt(5)
            pf.keep_with_next=True
        if key in ("Caption","Table Text","Reference","Equation Line","Code Block"):
            pf.line_spacing=1.03
            pf.keep_together=True
        if key in ("Table Text","Header","Footer"):
            pf.space_after=Pt(0)
    st=doc.styles["Reference"].paragraph_format
    st.left_indent=Cm(.77)
    st.first_line_indent=Cm(-.77)
    head=sec.header.paragraphs[0]
    head.alignment=Align.RIGHT
    head.add_run({"zh":"下肢辅助运动研究稿　2026 年 12 月",
                  "en":"Assisted leg motion     Research manuscript     December 2026",
                  "plan":"实验工作手册　2026 年 12 月至 2027 年 1 月"}[lang])
    foot=sec.footer.paragraphs[0]
    foot.alignment=Align.CENTER
    field(foot,"PAGE","1")


def equation(p,tex,transform):
    tex=tex.strip().replace(r"\tfrac",r"\frac")
    omml=transform(etree.fromstring(convert(tex).encode())).getroot()
    p._p.append(omml)


def prose(p,line,transform):
    for i,chunk in enumerate(re.split(r"\*\*(.*?)\*\*",line)):
        for k,txt in enumerate(chunk.split("$")):
            if k%2:
                equation(p,txt,transform)
            elif txt:
                r=p.add_run(txt)
                if i%2:
                    r.bold=True


def reference(doc,line):
    body,doi=line.split(" doi:")
    p=doc.add_paragraph(style="Reference")
    p.add_run(body+" ")
    url="https://doi.org/"+doi
    link=tag("hyperlink")
    link.set(qn("r:id"),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=tag("r")
    prop=tag("rPr")
    prop.append(tag("color",val="174A65"))
    r.append(prop)
    t=tag("t")
    t.text="doi:"+doi
    r.append(t)
    link.append(r)
    p._p.append(link)


def add_table(doc,rows,lang):
    data=[[x.strip() for x in line.strip("|").split("|")] for line in rows if not re.fullmatch(r"[|: \-]+",line)]
    n=len(data[0])
    assert all(len(r)==n for r in data)
    index=len(doc.tables)
    widths=([[2.5,7.2,6.8],[2.65,7.5,6.35],[3.75,6.85,5.9],[2.9,7.3,6.3],
             [3.2,10.6,2.7],[3.1,9.6,3.8],[3.6,7.3,5.6]] if lang=="plan" else
            [[3.85,7.55,5.1],[9.5,3.5,3.5],[2.52,3.06,2.73,2.48,3.1,2.61],
             [3.6,3.4,3.3,3.1,3.1],[3.,4.,4.,5.5]])[index]
    assert len(widths)==n and abs(sum(widths)-WIDTH)<1e-6
    table=doc.add_table(rows=0,cols=n)
    table.autofit=False
    for col,w in zip(table.columns,widths):
        col.width=Cm(w)
    borders=tag("tblBorders")
    for k in ("top","bottom","left","right","insideH","insideV"):
        borders.append(tag(k,val="single",sz=4,color="D9D9D9"))
    table._tbl.tblPr.append(borders)
    pad=tag("tblCellMar")
    for k in ("top","bottom","left","right"):
        pad.append(tag(k,w=72 if k in ("left","right") else 60,type="dxa"))
    table._tbl.tblPr.append(pad)
    for i,rowdata in enumerate(data):
        row=table.add_row()
        rowprop=row._tr.get_or_add_trPr()
        rowprop.append(tag("cantSplit"))
        if i==0:
            rowprop.append(tag("tblHeader"))
        for j,(c,txt,w) in enumerate(zip(row.cells,rowdata,widths)):
            c.width=Cm(w)
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if not i or i%2==0:
                c._tc.get_or_add_tcPr().append(tag("shd",fill="E0EAF0" if not i else "F4F7F9"))
            p=c.paragraphs[0]
            p.style=doc.styles["Table Text"]
            numeric=(lang!="plan" and index>0 and j>0 and not(index==2 and j==5)) or (lang=="plan" and index==4 and j==2)
            p.alignment=Align.RIGHT if numeric else Align.LEFT
            p.paragraph_format.space_after=Pt(0)
            p.paragraph_format.keep_with_next=(i==0 or (lang!="plan" and i<len(data)-1))
            run=p.add_run(txt)
            run.bold=i==0
    return table


def build(lang,out):
    src,target=FILES[lang]
    lines=(ROOT/src).read_text(encoding="utf-8").splitlines()
    doc=Document()
    style_doc(doc,lang)
    doc.core_properties.title=lines[0][2:]
    doc.core_properties.author=""
    doc.core_properties.comments=""
    doc.core_properties.language="en-US" if lang=="en" else "zh-CN"
    transform=etree.XSLT(etree.parse(str(XSL))) if lang!="plan" else None
    code=False
    i=0
    while i<len(lines):
        line=lines[i].strip()
        i+=1
        if line.startswith("```"):
            code=not code
        elif not line:
            continue
        elif code:
            p=doc.add_paragraph(line,"Code Block")
            p.paragraph_format.keep_with_next=not lines[i].startswith("```")
            p.paragraph_format.space_after=Pt(2)
            p._p.get_or_add_pPr().append(tag("shd",fill="F0F5F7"))
        elif line.startswith("# "):
            title=line[2:]
            if lang=="en":
                title=title.replace(" in Robot-Assisted","\nin Robot-Assisted")
            p=doc.add_paragraph(title,style="Title")
            p.alignment=Align.CENTER
            p.paragraph_format.keep_with_next=True
        elif i==3:
            p=doc.add_paragraph(line,"Deck")
            p.alignment=Align.CENTER
            p.paragraph_format.keep_with_next=True
        elif line.startswith("## "):
            p=doc.add_paragraph(line[3:],"Heading 1")
            if (lang=="plan" and not line.startswith("## 1 ")) or line=="## References":
                p.paragraph_format.page_break_before=True
                p.paragraph_format.space_before=Pt(0)
        elif line.startswith("### "):
            doc.add_paragraph(line[4:],"Heading 2")
        elif line.startswith("$$"):
            text,number=re.fullmatch(r"\$\$(.+?)\\tag\{(\d+)\}\$\$",line).groups()
            texrows=text.split(r"\\")
            for k,part in enumerate(texrows):
                p=doc.add_paragraph(style="Equation Line")
                p.alignment=Align.CENTER
                p.paragraph_format.keep_with_next=(k+1<len(texrows))
                equation(p,part,transform)
                if k+1==len(texrows):
                    p.add_run("    ("+number+")")
        elif line.startswith("!["):
            label,path=re.fullmatch(r"!\[(.*)\]\((.*)\)",line).groups()
            p=doc.add_paragraph()
            p.alignment=Align.CENTER
            p.paragraph_format.keep_with_next=True
            p.paragraph_format.space_after=Pt(0)
            shape=p.add_run().add_picture(str(ROOT/path),width=Cm(15.8))
            shape._inline.docPr.set("descr",label)
            p=doc.add_paragraph(label,"Caption")
            p.alignment=Align.CENTER
            p.paragraph_format.keep_with_next=False
        elif re.match(r"^(表\d+ |Table \d+\. )",line):
            p=doc.add_paragraph(line,"Caption")
            p.alignment=Align.CENTER
            p.paragraph_format.keep_with_next=True
        elif line.startswith("|"):
            rows=[line]
            while i<len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i+=1
            add_table(doc,rows,lang)
        elif re.match(r"^\[\d+\]",line):
            reference(doc,line)
        else:
            p=doc.add_paragraph()
            prose(p,line,transform)
            if lang=="zh" and not line.startswith("**"):
                p.paragraph_format.first_line_indent=Cm(.79)
            if p._p.getprevious() is not None and p._p.getprevious().tag==qn("w:tbl"):
                p.paragraph_format.space_before=Pt(6)
            p.alignment=Align.LEFT if lang=="en" else Align.JUSTIFY
    out.mkdir(parents=True,exist_ok=True)
    doc.save(out/target)
    print(target,len(doc.tables),"tables",len(doc.inline_shapes),"figures")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT)
    parser.add_argument("--language",choices=list(FILES))
    options=parser.parse_args()
    for lang in ([options.language] if options.language else FILES):
        build(lang,options.out)
