# -*- coding: utf-8 -*-
import math
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_esc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Rectangle
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT = REPO_ROOT / "figures"
FIG_DIR = OUT / "framework"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Global typography: Times New Roman for publication consistency
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42


# ---------------------------------------------------------------------------
# Lightweight native editable OOXML PPTX builder (zero external dependencies)
# ---------------------------------------------------------------------------
class NativePptxSlide:
    """Builds a 1-slide native editable .pptx (16:9 widescreen or custom inches)
    where every container, rounded rectangle, circle, line, arrow, and text label
    is an editable DrawingML shape using Times New Roman."""

    EMU = 914400

    def __init__(self, width_in: float, height_in: float, title: str = ""):
        self.w_in = width_in
        self.h_in = height_in
        self.w_emu = int(round(width_in * self.EMU))
        self.h_emu = int(round(height_in * self.EMU))
        self.title = title
        self.shapes = []
        self._id = 2

    def _next_id(self):
        i = self._id
        self._id += 1
        return i

    def _to_emu_xy(self, x, y, w=0, h=0):
        # Input coords: bottom-left origin in inches (same as matplotlib!)
        cx = int(round(x * self.EMU))
        cy = int(round((self.h_in - y - h) * self.EMU))
        cw = int(round(w * self.EMU))
        ch = int(round(h * self.EMU))
        return cx, cy, cw, ch

    @staticmethod
    def _hex(c: str) -> str:
        return c.lstrip("#").upper()

    def add_round_rect(self, x, y, w, h, fill="#FFFFFF", border="#333333", lw_pt=1.0,
                       dashed=False, text="", font_pt=10.0, bold=False, color="#111111",
                       valign="ctr", align="ctr", radius=0.08):
        sid = self._next_id()
        cx, cy, cw, ch = self._to_emu_xy(x, y, w, h)
        lw_emu = int(round(lw_pt * 12700))
        dash_xml = '<a:prstDash val="dash"/>' if dashed else '<a:prstDash val="solid"/>'
        adj = int(round(min(max(radius, 0.01), 0.35) * 100000))
        paras_xml = ""
        if text:
            lines = text.split("\n")
            for idx, ln in enumerate(lines):
                b_attr = ' b="1"' if (bold or (idx == 0 and len(lines) > 1 and bold is None)) else ""
                fs = int(round(font_pt * 100))
                paras_xml += (
                    f'<a:p><a:pPr algn="{align}"/>'
                    f'<a:r><a:rPr lang="en-US" sz="{fs}"{b_attr} dirty="0">'
                    f'<a:solidFill><a:srgbClr val="{self._hex(color)}"/></a:solidFill>'
                    f'<a:latin typeface="Times New Roman"/>'
                    f'</a:rPr><a:t>{xml_esc(ln)}</a:t></a:r></a:p>'
                )
        else:
            paras_xml = '<a:p><a:endParaRPr lang="en-US"/></a:p>'
        anchor_map = {"top": "t", "ctr": "ctr", "bottom": "b"}
        anc = anchor_map.get(valign, "ctr")
        xml = f"""
        <p:sp>
          <p:nvSpPr>
            <p:cNvPr id="{sid}" name="Box_{sid}"/>
            <p:cNvSpPr/>
            <p:nvPr/>
          </p:nvSpPr>
          <p:spPr>
            <a:xfrm><a:off x="{cx}" y="{cy}"/><a:ext cx="{cw}" cy="{ch}"/></a:xfrm>
            <a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst></a:prstGeom>
            <a:solidFill><a:srgbClr val="{self._hex(fill)}"/></a:solidFill>
            <a:ln w="{lw_emu}"><a:solidFill><a:srgbClr val="{self._hex(border)}"/></a:solidFill>{dash_xml}</a:ln>
          </p:spPr>
          <p:txBody>
            <a:bodyPr wrap="square" lIns="45720" tIns="27432" rIns="45720" bIns="27432" anchor="{anc}"/>
            <a:lstStyle/>
            {paras_xml}
          </p:txBody>
        </p:sp>"""
        self.shapes.append(xml)

    def add_cylinder(self, x, y, w, h, fill="#FFF24D", border="#1C355E", lw_pt=1.4,
                     text="", font_pt=10.5, bold=True, color="#111111"):
        sid = self._next_id()
        cx, cy, cw, ch = self._to_emu_xy(x, y, w, h)
        lw_emu = int(round(lw_pt * 12700))
        paras_xml = ""
        for ln in text.split("\n"):
            b_attr = ' b="1"' if bold else ""
            fs = int(round(font_pt * 100))
            paras_xml += (
                f'<a:p><a:pPr algn="ctr"/>'
                f'<a:r><a:rPr lang="en-US" sz="{fs}"{b_attr} dirty="0">'
                f'<a:solidFill><a:srgbClr val="{self._hex(color)}"/></a:solidFill>'
                f'<a:latin typeface="Times New Roman"/>'
                f'</a:rPr><a:t>{xml_esc(ln)}</a:t></a:r></a:p>'
            )
        xml = f"""
        <p:sp>
          <p:nvSpPr><p:cNvPr id="{sid}" name="Can_{sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
          <p:spPr>
            <a:xfrm><a:off x="{cx}" y="{cy}"/><a:ext cx="{cw}" cy="{ch}"/></a:xfrm>
            <a:prstGeom prst="can"><a:avLst/></a:prstGeom>
            <a:solidFill><a:srgbClr val="{self._hex(fill)}"/></a:solidFill>
            <a:ln w="{lw_emu}"><a:solidFill><a:srgbClr val="{self._hex(border)}"/></a:solidFill></a:ln>
          </p:spPr>
          <p:txBody>
            <a:bodyPr wrap="square" lIns="36576" tIns="73152" rIns="36576" bIns="27432" anchor="ctr"/>
            <a:lstStyle/>{paras_xml}
          </p:txBody>
        </p:sp>"""
        self.shapes.append(xml)

    def add_ellipse(self, cx_in, cy_in, rx_in, ry_in, fill="#B8D6F7", border="#4A77B5", lw_pt=0.9):
        sid = self._next_id()
        cx, cy, cw, ch = self._to_emu_xy(cx_in - rx_in, cy_in - ry_in, 2 * rx_in, 2 * ry_in)
        lw_emu = int(round(lw_pt * 12700))
        xml = f"""
        <p:sp>
          <p:nvSpPr><p:cNvPr id="{sid}" name="Oval_{sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
          <p:spPr>
            <a:xfrm><a:off x="{cx}" y="{cy}"/><a:ext cx="{cw}" cy="{ch}"/></a:xfrm>
            <a:prstGeom prst="ellipse"><a:avLst/></a:prstGeom>
            <a:solidFill><a:srgbClr val="{self._hex(fill)}"/></a:solidFill>
            <a:ln w="{lw_emu}"><a:solidFill><a:srgbClr val="{self._hex(border)}"/></a:solidFill></a:ln>
          </p:spPr>
        </p:sp>"""
        self.shapes.append(xml)

    def add_textbox(self, x, y, w, h, text, font_pt=10.0, bold=False, italic=False,
                    color="#111111", align="ctr", valign="ctr"):
        sid = self._next_id()
        cx, cy, cw, ch = self._to_emu_xy(x, y, w, h)
        b_attr = ' b="1"' if bold else ""
        i_attr = ' i="1"' if italic else ""
        fs = int(round(font_pt * 100))
        paras_xml = ""
        for ln in text.split("\n"):
            paras_xml += (
                f'<a:p><a:pPr algn="{align}"/>'
                f'<a:r><a:rPr lang="en-US" sz="{fs}"{b_attr}{i_attr} dirty="0">'
                f'<a:solidFill><a:srgbClr val="{self._hex(color)}"/></a:solidFill>'
                f'<a:latin typeface="Times New Roman"/>'
                f'</a:rPr><a:t>{xml_esc(ln)}</a:t></a:r></a:p>'
            )
        anc = {"top": "t", "ctr": "ctr", "bottom": "b"}.get(valign, "ctr")
        xml = f"""
        <p:sp>
          <p:nvSpPr><p:cNvPr id="{sid}" name="Txt_{sid}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
          <p:spPr>
            <a:xfrm><a:off x="{cx}" y="{cy}"/><a:ext cx="{cw}" cy="{ch}"/></a:xfrm>
            <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
            <a:noFill/>
          </p:spPr>
          <p:txBody>
            <a:bodyPr wrap="square" lIns="9144" tIns="9144" rIns="9144" bIns="9144" anchor="{anc}"/>
            <a:lstStyle/>{paras_xml}
          </p:txBody>
        </p:sp>"""
        self.shapes.append(xml)

    def add_arrow(self, x1, y1, x2, y2, color="#1F2937", lw_pt=1.2, dashed=False, head=True):
        sid = self._next_id()
        p1x = int(round(x1 * self.EMU))
        p1y = int(round((self.h_in - y1) * self.EMU))
        p2x = int(round(x2 * self.EMU))
        p2y = int(round((self.h_in - y2) * self.EMU))
        off_x = min(p1x, p2x)
        off_y = min(p1y, p2y)
        ext_x = max(abs(p2x - p1x), 1)
        ext_y = max(abs(p2y - p1y), 1)
        flip_h = ' flipH="1"' if p2x < p1x else ""
        flip_v = ' flipV="1"' if p2y < p1y else ""
        lw_emu = int(round(lw_pt * 12700))
        dash_xml = '<a:prstDash val="dash"/>' if dashed else '<a:prstDash val="solid"/>'
        end_xml = '<a:tailEnd type="triangle" w="med" len="med"/>' if head else ""
        xml = f"""
        <p:cxnSp>
          <p:nvCxnSpPr><p:cNvPr id="{sid}" name="Arrow_{sid}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>
          <p:spPr>
            <a:xfrm{flip_h}{flip_v}><a:off x="{off_x}" y="{off_y}"/><a:ext cx="{ext_x}" cy="{ext_y}"/></a:xfrm>
            <a:prstGeom prst="line"><a:avLst/></a:prstGeom>
            <a:ln w="{lw_emu}">
              <a:solidFill><a:srgbClr val="{self._hex(color)}"/></a:solidFill>
              {dash_xml}{end_xml}
            </a:ln>
          </p:spPr>
        </p:cxnSp>"""
        self.shapes.append(xml)

    def save(self, out_path: Path):
        content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
</Types>"""
        root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>"""
        pres_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst>
  <p:sldSz cx="{self.w_emu}" cy="{self.h_emu}" type="custom"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>"""
        pres_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
</Relationships>"""
        slide_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      {''.join(self.shapes)}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""
        slide_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
</Relationships>"""
        layout_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
  </p:spTree></p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sldLayout>"""
        layout_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>"""
        master_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
  </p:spTree></p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>"""
        master_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>"""
        theme_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="SciRepPastel">
  <a:themeElements>
    <a:clrScheme name="SciRep">
      <a:dk1><a:srgbClr val="111111"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="1F2937"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>
      <a:accent1><a:srgbClr val="2B6CB0"/></a:accent1><a:accent2><a:srgbClr val="2F855A"/></a:accent2>
      <a:accent3><a:srgbClr val="9B2C2C"/></a:accent3><a:accent4><a:srgbClr val="6B46C1"/></a:accent4>
      <a:accent5><a:srgbClr val="B7791F"/></a:accent5><a:accent6><a:srgbClr val="2C7A7B"/></a:accent6>
      <a:hlink><a:srgbClr val="0563C1"/></a:hlink><a:folHlink><a:srgbClr val="954F72"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="Times">
      <a:majorFont><a:latin typeface="Times New Roman"/><a:ea typeface="SimSun"/><a:cs typeface="Times New Roman"/></a:majorFont>
      <a:minorFont><a:latin typeface="Times New Roman"/><a:ea typeface="SimSun"/><a:cs typeface="Times New Roman"/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="Basic">
      <a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
      <a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
      <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
      <a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
</a:theme>"""
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", content_types)
            z.writestr("_rels/.rels", root_rels)
            z.writestr("ppt/presentation.xml", pres_xml)
            z.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
            z.writestr("ppt/slides/slide1.xml", slide_xml)
            z.writestr("ppt/slides/_rels/slide1.xml.rels", slide_rels)
            z.writestr("ppt/slideLayouts/slideLayout1.xml", layout_xml)
            z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", layout_rels)
            z.writestr("ppt/slideMasters/slideMaster1.xml", master_xml)
            z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", master_rels)
            z.writestr("ppt/theme/theme1.xml", theme_xml)


# ---------------------------------------------------------------------------
# Dual Matplotlib + Native PPTX Drawing Canvas
# ---------------------------------------------------------------------------
class DualDiagramCanvas:
    def __init__(self, w_in: float, h_in: float, name: str):
        self.w = w_in
        self.h = h_in
        self.name = name
        self.fig = plt.figure(figsize=(w_in, h_in), dpi=150, facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w_in)
        self.ax.set_ylim(0, h_in)
        self.ax.axis("off")
        self.pptx = NativePptxSlide(w_in, h_in, title=name)

    def panel(self, x, y, w, h, fill, border, title="", title_pos="bottom",
              title_pt=11.0, dashed=False, lw=1.2, r=0.18):
        ls = "--" if dashed else "-"
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                           facecolor=fill, edgecolor=border, linewidth=lw, linestyle=ls, zorder=1)
        self.ax.add_patch(p)
        self.pptx.add_round_rect(x, y, w, h, fill=fill, border=border, lw_pt=lw,
                                 dashed=dashed, text="", radius=min(r / min(w, h), 0.12))
        if title:
            if title_pos == "bottom":
                ty = y + 0.16
                self.ax.text(x + w / 2, ty, title, ha="center", va="center",
                             fontsize=title_pt, fontweight="bold", color="#111827", zorder=6)
                self.pptx.add_textbox(x + 0.05, y + 0.02, w - 0.10, 0.30, title,
                                      font_pt=title_pt, bold=True, color="#111827")
            elif title_pos == "top":
                ty = y + h - 0.20
                self.ax.text(x + w / 2, ty, title, ha="center", va="center",
                             fontsize=title_pt, fontweight="bold", color="#111827", zorder=6)
                self.pptx.add_textbox(x + 0.05, y + h - 0.34, w - 0.10, 0.30, title,
                                      font_pt=title_pt, bold=True, color="#111827")
            elif title_pos == "top_right":
                self.ax.text(x + w - 0.18, y + h - 0.20, title, ha="right", va="center",
                             fontsize=title_pt, fontweight="bold", color="#111827", zorder=6)
                self.pptx.add_textbox(x + w * 0.45, y + h - 0.34, w * 0.52, 0.30, title,
                                      font_pt=title_pt, bold=True, color="#111827", align="r")

    def box(self, x, y, w, h, text, fill="#FFFFFF", border="#4A6B8A", lw=1.1,
            font_pt=9.5, bold=False, color="#111827", r=0.10, dashed=False,
            plain_text=None, align="center", zorder=4):
        ls = "--" if dashed else "-"
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                           facecolor=fill, edgecolor=border, linewidth=lw, linestyle=ls, zorder=zorder)
        self.ax.add_patch(p)
        tx = x + w / 2 if align == "center" else x + 0.10
        ha = "center" if align == "center" else "left"
        self.ax.text(tx, y + h / 2, text, ha=ha, va="center",
                     fontsize=font_pt, fontweight="bold" if bold else "normal",
                     color=color, linespacing=1.22, zorder=zorder + 1)
        ptxt = plain_text if plain_text is not None else text.replace("$", "")
        self.pptx.add_round_rect(x, y, w, h, fill=fill, border=border, lw_pt=lw, dashed=dashed,
                                 text=ptxt, font_pt=font_pt, bold=bold, color=color,
                                 align="ctr" if align == "center" else "l",
                                 radius=min(r / min(w, h), 0.22))

    def cylinder(self, x, y, w, h, text, fill="#FFF24D", border="#1C355E", lw=1.3, font_pt=9.8):
        # Cylinder visual: body + top/bottom ellipses
        eh = min(0.24, h * 0.22)
        rect = Rectangle((x, y + eh / 2), w, h - eh, facecolor=fill, edgecolor="none", zorder=4)
        self.ax.add_patch(rect)
        bot = Ellipse((x + w / 2, y + eh / 2), w, eh, facecolor=fill, edgecolor=border, linewidth=lw, zorder=4)
        self.ax.add_patch(bot)
        self.ax.plot([x, x], [y + eh / 2, y + h - eh / 2], color=border, lw=lw, zorder=5)
        self.ax.plot([x + w, x + w], [y + eh / 2, y + h - eh / 2], color=border, lw=lw, zorder=5)
        # Re-fill middle so bottom ellipse top arc is hidden
        rect2 = Rectangle((x + 0.01, y + eh / 2), w - 0.02, h - eh, facecolor=fill, edgecolor="none", zorder=4.5)
        self.ax.add_patch(rect2)
        top = Ellipse((x + w / 2, y + h - eh / 2), w, eh, facecolor="#FFF98A", edgecolor=border, linewidth=lw, zorder=5)
        self.ax.add_patch(top)
        self.ax.text(x + w / 2, y + (h - eh * 0.4) / 2, text, ha="center", va="center",
                     fontsize=font_pt, fontweight="bold", color="#111827", linespacing=1.18, zorder=6)
        self.pptx.add_cylinder(x, y, w, h, fill=fill, border=border, lw_pt=lw, text=text, font_pt=font_pt)

    def arrow(self, x1, y1, x2, y2, color="#1F2937", lw=1.25, dashed=False, head=True, ms=11, zorder=5):
        ls = "--" if dashed else "-"
        style = "-|>" if head else "-"
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms,
                              color=color, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=zorder)
        self.ax.add_patch(arr)
        self.pptx.add_arrow(x1, y1, x2, y2, color=color, lw_pt=lw, dashed=dashed, head=head)

    def poly_arrow(self, pts, color="#1F2937", lw=1.25, dashed=False, head=True, ms=11, zorder=5):
        for i in range(len(pts) - 1):
            is_last = head and (i == len(pts) - 2)
            self.arrow(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
                       color=color, lw=lw, dashed=dashed, head=is_last, ms=ms, zorder=zorder)

    def label(self, x, y, text, font_pt=8.8, bold=False, italic=False, color="#1F2937",
              ha="center", va="center", w_box=1.8, h_box=0.30, plain_text=None, zorder=7):
        self.ax.text(x, y, text, ha=ha, va=va, fontsize=font_pt,
                     fontweight="bold" if bold else "normal",
                     fontstyle="italic" if italic else "normal",
                     color=color, linespacing=1.18, zorder=zorder)
        ptxt = plain_text if plain_text is not None else text.replace("$", "")
        al = {"center": "ctr", "left": "l", "right": "r"}[ha]
        ox = x - w_box / 2 if ha == "center" else (x if ha == "left" else x - w_box)
        self.pptx.add_textbox(ox, y - h_box / 2, w_box, h_box, ptxt, font_pt=font_pt,
                              bold=bold, italic=italic, color=color, align=al)

    def circle_node(self, cx, cy, r, fill, border, lw=0.9):
        c = Circle((cx, cy), r, facecolor=fill, edgecolor=border, linewidth=lw, zorder=5)
        self.ax.add_patch(c)
        self.pptx.add_ellipse(cx, cy, r, r, fill=fill, border=border, lw_pt=lw)

    def export(self, stem: str):
        svg_p = FIG_DIR / f"{stem}.svg"
        pdf_p = FIG_DIR / f"{stem}.pdf"
        png_p = FIG_DIR / f"{stem}.png"
        pptx_p = FIG_DIR / f"{stem}.pptx"
        self.fig.savefig(svg_p, format="svg", facecolor="white")
        self.fig.savefig(pdf_p, format="pdf", facecolor="white")
        self.fig.savefig(png_p, format="png", dpi=600, facecolor="white")
        plt.close(self.fig)
        self.pptx.save(pptx_p)
        print(f"Exported {stem}: SVG, PDF, 600dpi PNG, editable PPTX")


# ===========================================================================
# Fig-Framework-01: Overall Experimental & Data-Isolation Protocol (M12-S/M13)
# ===========================================================================
def build_fig_framework_01():
    c = DualDiagramCanvas(14.2, 6.9, "Fig-Framework-01")

    # Top title banner strip (subtle, clean)
    c.label(7.1, 6.66, "Overall Experimental Pipeline and Strict Train / Validation / Test Data-Isolation Protocol (Final-A: M12-S & M13)",
            font_pt=12.0, bold=True, color="#0F172A", w_box=13.5, h_box=0.30)

    # 4 pastel panels matching author's original style
    # Panel 1: Dataset & Outer Split (Soft Periwinkle Blue)
    c.panel(0.20, 0.25, 3.05, 6.15, "#E6EEF9", "#9AB5E0", "1. Outer Repeated CV Split", title_pos="bottom", title_pt=10.5)
    # Panel 2: Sub-Training & M13 OOF (Soft Mint)
    c.panel(3.45, 0.25, 3.70, 6.15, "#E5F6F0", "#95D3BE", "2. Sub-Training & M13 OOF (80% of Train)", title_pos="bottom", title_pt=10.5)
    # Panel 3: Internal Validation & RCF Selection (Soft Lavender)
    c.panel(7.35, 0.25, 3.45, 6.15, "#EFEAF9", "#B9A7DF", "3. Internal Validation & Selection (20%)", title_pos="bottom", title_pt=10.5)
    # Panel 4: Independent Outer Test Evaluation (Soft Pink)
    c.panel(11.00, 0.25, 3.00, 6.15, "#FBE8EC", "#E2A6B3", "4. Independent Outer Test (20%)", title_pos="bottom", title_pt=10.5)

    # --- Panel 1 Contents ---
    c.cylinder(0.55, 5.10, 2.35, 1.05, "9 Core Datasets +\n2 External Benchmarks\n(Core & External Separated)", font_pt=8.8)
    c.box(0.45, 3.55, 2.55, 1.10,
          "Outer 5×5 Stratified\nRepeated Cross-Validation\n(Seeds 42–46; 25 folds/dataset)\nCore 9-DS & Abalone19_KEEL",
          fill="#C9D7EE", border="#5B78A8", font_pt=8.5, bold=True)
    c.arrow(1.725, 5.10, 1.725, 4.65)

    c.box(0.45, 2.40, 2.55, 0.72,
          "Outer Training Fold $D_{train}$ (80%)\nAll fitting restricted inside $D_{train}$",
          fill="#FCE3A6", border="#C59638", font_pt=8.4, bold=True,
          plain_text="Outer Training Fold D_train (80%)\nAll fitting restricted inside D_train")
    c.box(0.45, 1.38, 2.55, 0.68,
          "Outer Test Fold $D_{test}$ (20%)\nLabels $y_{test}$ strictly held out",
          fill="#FADAD8", border="#C26A6A", font_pt=8.4, bold=True,
          plain_text="Outer Test Fold D_test (20%)\nLabels y_test strictly held out")
    c.arrow(1.725, 3.55, 1.725, 3.12)
    c.poly_arrow([(0.45, 4.10), (0.30, 4.10), (0.30, 1.72), (0.45, 1.72)], color="#9B2C2C", lw=1.2)

    # External Mammography M-A callout box
    c.box(0.38, 0.56, 2.70, 0.65,
          "External Protocol Lock (M-A):\nMammography_OpenML (3,329-row group)\nbalanced_group_kfold, 100% group-isolated",
          fill="#FFF8E1", border="#B7791F", font_pt=7.5, dashed=True, color="#744210")

    # --- Panel 2 Contents ---
    c.box(3.70, 5.20, 3.20, 0.90,
          "Inner 80/20 Stratified Split\n$D_{sub}$ (64% of full data): Model fitting\n$D_{val}$ (16% of full data): Cal & selection",
          fill="#FCE3A6", border="#C59638", font_pt=8.4, bold=True,
          plain_text="Inner 80/20 Stratified Split\nD_sub (64% of full data): Model fitting\nD_val (16% of full data): Cal & selection")
    c.poly_arrow([(3.00, 2.76), (3.28, 2.76), (3.28, 5.65), (3.70, 5.65)], color="#1D4ED8", lw=1.35)

    c.box(3.70, 4.08, 3.20, 0.82,
          "Leakage-Free Preprocessing (Fit on $D_{sub}$ ONLY)\nMedian/mode imputation → One-hot encoding\n→ StandardScaler (transform-only on $D_{val}, D_{test}$)",
          fill="#DDF0D2", border="#639652", font_pt=8.1,
          plain_text="Leakage-Free Preprocessing (Fit on D_sub ONLY)\nMedian/mode imputation -> One-hot encoding\n-> StandardScaler (transform-only on D_val, D_test)")
    c.arrow(5.30, 5.20, 5.30, 4.90)

    c.box(3.70, 2.48, 3.20, 1.30,
          "M13 Target-Excluded 5-Fold Inner OOF\n• Teachers: LR, RF (3-fold Platt), XGB (Raw)\n• For inner fold $k$, calibrators & raw-Brier\n  weights fit ONLY on $D_{sub} \\backslash D_k$\n• Produces leak-free $p^T, H_i, T_i, \\bar{\\lambda}$",
          fill="#CFE6FA", border="#4A86C5", font_pt=8.0, align="left",
          plain_text="M13 Target-Excluded 5-Fold Inner OOF\n- Teachers: LR, RF (3-fold Platt), XGB (Raw)\n- For inner fold k, calibrators & raw-Brier\n  weights fit ONLY on D_sub \\ D_k\n- Produces leak-free p^T, H_i, T_i, bar-lambda")
    c.arrow(5.30, 4.08, 5.30, 3.78)

    c.box(3.70, 1.30, 3.20, 0.88,
          "Fit Base Models on $D_{sub}$ (Frozen for M12-S)\n• Final $D_{sub}$ Teachers {LR, RF, XGB}\n• EAKD Student MLP (64→32→1, EN BCE+KL+Brier)",
          fill="#F9D5BA", border="#C97A42", font_pt=8.1, bold=True, align="left",
          plain_text="Fit Base Models on D_sub (Frozen for M12-S)\n- Final D_sub Teachers {LR, RF, XGB}\n- EAKD Student MLP (64->32->1, EN BCE+KL+Brier)")
    c.arrow(5.30, 2.48, 5.30, 2.18)

    c.box(3.70, 0.56, 3.20, 0.56,
          "M12-S Guarantee: Same $D_{sub}$-trained models\npredict on BOTH $D_{val}$ and $D_{test}$ (no refit mismatch)",
          fill="#E0F2FE", border="#0369A1", font_pt=7.7, bold=True, color="#0C4A6E",
          plain_text="M12-S Guarantee: Same D_sub-trained models\npredict on BOTH D_val and D_test (no refit mismatch)")

    # --- Panel 3 Contents ---
    c.box(7.60, 4.95, 2.95, 1.15,
          "Predict on $D_{val}$ via Frozen $D_{sub}$ Models\nObtain $p^S_{val}$, $p^T_{val}$, and $\\{p^{(1..3)}_{val}\\}$\n(Transformed using $D_{sub}$ scaler only)",
          fill="#DCEAF9", border="#5B85BA", font_pt=8.2,
          plain_text="Predict on D_val via Frozen D_sub Models\nObtain p^S_val, p^T_val, and {p^(1..3)_val}\n(Transformed using D_sub scaler only)")
    # Arrow from Sub/Val split (D_val) and from Fit Base Models
    c.poly_arrow([(6.90, 5.65), (7.60, 5.65)], color="#6B46C1", lw=1.25)
    c.poly_arrow([(6.90, 1.74), (7.22, 1.74), (7.22, 5.30), (7.60, 5.30)], color="#C97A42", lw=1.25)

    c.box(7.60, 3.30, 2.95, 1.32,
          "RCF Candidate Pool Generation\n• fixed: $0.75 p^S + 0.25 p^T$ (always on)\n• rcf: 10-feat head ($|D_{val}| \\geq 60$, 2 cls)\n• teacher & LR/RF/XGB pool\n  (support gate: $\\min n_c(D_{sub}) > 40$)",
          fill="#E5DCF5", border="#7C5BB5", font_pt=8.0, align="left",
          plain_text="RCF Candidate Pool Generation\n- fixed: 0.75 p^S + 0.25 p^T (always on)\n- rcf: 10-feat head (|D_val| >= 60, 2 cls)\n- teacher & LR/RF/XGB pool\n  (support gate: min n_c(D_sub) > 40)")
    c.arrow(9.075, 4.95, 9.075, 4.62)

    c.box(7.60, 1.75, 2.95, 1.25,
          "Validation Calibration & Guarded Selection\n• Inner-CV Platt vs RAW per candidate\n• 199-pt MCC grid $\\tau \\in [0.01, 0.99]$\n• ECE/Brier guards + 0.005 tie tol\n→ Freeze Winner $C^*$ & Threshold $\\tau^*$",
          fill="#DDF0D2", border="#5C8E4A", font_pt=8.0, align="left",
          plain_text="Validation Calibration & Guarded Selection\n- Inner-CV Platt vs RAW per candidate\n- 199-pt MCC grid tau in [0.01, 0.99]\n- ECE/Brier guards + 0.005 tie tol\n-> Freeze Winner C* & Threshold tau*")
    c.arrow(9.075, 3.30, 9.075, 3.00)

    c.box(7.60, 0.56, 2.95, 0.88,
          "Zero Outer-Test Leakage\nAll parameters ($\\theta_S, \\theta_T$, calibrators,\nRCF head, $C^*, \\tau^*$) locked before $D_{test}$",
          fill="#FEF3C7", border="#B45309", font_pt=7.9, bold=True, color="#78350F",
          plain_text="Zero Outer-Test Leakage\nAll parameters (theta_S, theta_T, calibrators,\nRCF head, C*, tau*) locked before D_test")
    c.arrow(9.075, 1.75, 9.075, 1.44)

    # --- Panel 4 Contents ---
    c.box(11.25, 4.75, 2.50, 1.25,
          "Transform $X_{test}$ via\nFrozen $D_{sub}$ Preprocessor\n& Predict with Selected $C^*$\n(Fused 48.4% or Teacher 51.6%)",
          fill="#FCE0E6", border="#C96F82", font_pt=8.2, bold=True,
          plain_text="Transform X_test via\nFrozen D_sub Preprocessor\n& Predict with Selected C*\n(Fused 48.4% or Teacher 51.6%)")
    c.poly_arrow([(10.55, 2.38), (10.82, 2.38), (10.82, 5.45), (11.25, 5.45)], color="#1F2937", lw=1.35)
    # Test fold direct dashed red arrow along bottom to Panel 4 (clean separation below panels)
    c.poly_arrow([(3.00, 1.65), (3.16, 1.65), (3.16, 0.08), (10.90, 0.08), (10.90, 5.15), (11.25, 5.15)],
                 color="#9B2C2C", lw=1.25, dashed=True)
    c.box(4.05, 0.01, 6.00, 0.20,
          "Held-out $X_{test}$ (features only; $y_{test}$ never seen during training, calibration, or selection)",
          fill="#FFFFFF", border="#FFFFFF", lw=0.1, font_pt=7.6, color="#9B2C2C", r=0.02, zorder=8,
          plain_text="Held-out X_test (features only; y_test never seen during training, calibration, or selection)")

    c.box(11.25, 3.45, 2.50, 0.96,
          "Apply Frozen Calibration &\nDecision Threshold $\\tau^*$\n$\\hat{p}_{test} = \\mathrm{clip}(p_{C^*}, 10^{-8}, 1-10^{-8})$\n$\\hat{y}_{test} = \\mathbf{1}(\\hat{p}_{test} \\geq \\tau^*)$",
          fill="#F9E5D8", border="#C97A42", font_pt=8.1,
          plain_text="Apply Frozen Calibration &\nDecision Threshold tau*\np_hat = clip(p_C*, 1e-8, 1-1e-8)\ny_hat = I(p_hat >= tau*)")
    c.arrow(12.50, 4.75, 12.50, 4.41)

    c.box(11.25, 1.30, 2.50, 1.82,
          "Final Outer-Test Metrics\n• Classification:\n  MCC, F1, G-Mean, Recall, Prec.\n• Ranking:\n  AP (PRAUC), ROC-AUC\n• Proper Calibration:\n  ECE, Brier, Brier0, Brier1,\n  Balanced Brier, BSS, NLL ($10^{-8}$)",
          fill="#E4F2DA", border="#588A44", font_pt=7.9, align="left",
          plain_text="Final Outer-Test Metrics\n- Classification:\n  MCC, F1, G-Mean, Recall, Prec.\n- Ranking:\n  AP (PRAUC), ROC-AUC\n- Proper Calibration:\n  ECE, Brier, Brier0, Brier1,\n  Balanced Brier, BSS, NLL (1e-8)")
    c.arrow(12.50, 3.45, 12.50, 3.12)

    c.box(11.25, 0.56, 2.50, 0.54,
          "Perturbation Audit Passed:\nTest-label shift diff = 0.00e+00",
          fill="#DCFCE7", border="#15803D", font_pt=7.9, bold=True, color="#14532D")

    c.export("Fig-Framework-01")


# ===========================================================================
# Fig-Framework-02: Entropy-Driven Adaptive Knowledge Distillation (EAKD)
# ===========================================================================
def build_fig_framework_02():
    c = DualDiagramCanvas(14.0, 7.2, "Fig-Framework-02")

    c.label(7.0, 6.96, "Entropy-Driven Adaptive Knowledge Distillation (EAKD) Architecture and Frozen Mathematical Formulation",
            font_pt=12.0, bold=True, color="#0F172A", w_box=13.4, h_box=0.30)

    # Top Blue Tier: Teacher Models & M13 Adaptive Knowledge
    c.panel(1.90, 3.65, 11.90, 3.05, "#EDF6FE", "#89BFE8", "Teacher Pool & M13 Target-Excluded Adaptive Knowledge (Fit strictly inside $D_{sub}$)",
            title_pos="top_right", title_pt=10.0)
    # Bottom Pink Tier: Student MLP & Joint Loss
    c.panel(1.90, 0.25, 11.90, 3.15, "#FDF0F2", "#E4A4B0", "Student Model (MLP 64–32–1) & Effective-Number Joint Loss",
            title_pos="top_right", title_pt=10.0)

    # Left Input Box (Yellow rounded box matching author's Fig. 2)
    c.box(0.20, 2.85, 1.32, 1.35, "Standardized\nSub-Train\nInput\n$(X_{sub}, y_{sub})$",
          fill="#FFF24D", border="#1C355E", lw=1.4, font_pt=9.4, bold=True, r=0.16,
          plain_text="Standardized\nSub-Train\nInput\n(X_sub, y_sub)")

    # Arrows from Input to Teachers and to Student
    c.poly_arrow([(1.52, 3.55), (1.72, 3.55), (1.72, 5.20), (2.20, 5.20)], color="#1F2937", lw=1.3, head=False)
    c.poly_arrow([(2.20, 5.95), (2.20, 4.45)], color="#1F2937", lw=1.3, head=False)
    c.arrow(2.20, 5.95, 2.45, 5.95)
    c.arrow(2.20, 5.20, 2.45, 5.20)
    c.arrow(2.20, 4.45, 2.45, 4.45)
    c.poly_arrow([(1.52, 3.55), (1.72, 3.55), (1.72, 1.85), (2.15, 1.85)], color="#1F2937", lw=1.3)

    # --- Top Tier: 3 Heterogeneous Teachers ---
    c.box(2.45, 5.68, 1.75, 0.54, "LR Teacher\n(L2 Logistic Reg.)", fill="#BDD9F7", border="#5B91CC", font_pt=8.6, bold=True)
    c.box(2.45, 4.93, 1.75, 0.54, "RF Teacher\n(Random Forest)", fill="#BDD9F7", border="#5B91CC", font_pt=8.6, bold=True)
    c.box(2.45, 4.18, 1.75, 0.54, "XGBoost Teacher\n(GBDT)", fill="#BDD9F7", border="#5B91CC", font_pt=8.6, bold=True)

    # M13 Target-Excluded Calibration Column
    c.box(4.55, 5.68, 1.72, 0.54, "3-Fold Platt Cal.\n$p^{(1)}_{\\mathrm{OOF}}$", fill="#E3F2D8", border="#72A45A", font_pt=8.3,
          plain_text="3-Fold Platt Cal.\np^(1)_OOF")
    c.box(4.55, 4.93, 1.72, 0.54, "3-Fold Platt Cal.\n$p^{(2)}_{\\mathrm{OOF}}$", fill="#E3F2D8", border="#72A45A", font_pt=8.3,
          plain_text="3-Fold Platt Cal.\np^(2)_OOF")
    c.box(4.55, 4.18, 1.72, 0.54, "RAW_BY_DESIGN\n$p^{(3)}_{\\mathrm{OOF}}$", fill="#FEF3C7", border="#C59638", font_pt=8.3,
          plain_text="RAW_BY_DESIGN\np^(3)_OOF")
    for ymid in [5.95, 5.20, 4.45]:
        c.arrow(4.20, ymid, 4.55, ymid)

    # M13 dashed sub-container label
    c.label(4.35, 3.87, "M13 Target-Excluded 5-Fold Inner OOF: Calibrators & raw-Brier weights fit strictly on $D_{sub} \\backslash D_k$",
            font_pt=7.7, italic=True, color="#1E40AF", w_box=4.9, h_box=0.26,
            plain_text="M13 Target-Excluded 5-Fold Inner OOF: Calibrators & raw-Brier weights fit strictly on D_sub \\ D_k")

    # Quality Weighting & Unified Teacher Soft Target
    c.box(6.65, 4.55, 2.38, 1.35,
          "M13 Teacher Quality Aggregation\n$w_m \\propto \\left(\\mathrm{Brier}_{\\mathrm{raw}, m} + 10^{-6}\\right)^{-1}$\n$p^T_i = \\sum_{m=1}^{3} w_m p^{(m)}_i$\nClipped to $[10^{-8}, 1-10^{-8}]$",
          fill="#E5DCF5", border="#7F5FB8", font_pt=8.3, bold=False,
          plain_text="M13 Teacher Quality Aggregation\nw_m proportional to 1 / (Brier_raw,m + 1e-6)\np^T_i = sum_m w_m p^(m)_i\nClipped to [1e-8, 1-1e-8]")
    c.poly_arrow([(6.27, 5.95), (6.46, 5.95), (6.46, 5.22), (6.65, 5.22)], color="#1F2937", lw=1.2)
    c.arrow(6.27, 5.20, 6.65, 5.20)
    c.poly_arrow([(6.27, 4.45), (6.46, 4.45), (6.46, 5.22), (6.65, 5.22)], color="#1F2937", lw=1.2)

    # Dynamic Temperature Box
    c.box(9.45, 5.25, 4.10, 1.05,
          "Frozen Entropy-Driven Dynamic Temperature\n$H_i = -\\left[p^T_i \\log_2 p^T_i + (1-p^T_i)\\log_2(1-p^T_i)\\right] \\in [0, 1]$\n$T_i = T_{\\min} + (T_{\\max} - T_{\\min}) H_i^{\\gamma} = 1 + H_i^2 \\in [1, 2]$",
          fill="#FCE4B8", border="#C58B2B", font_pt=8.2,
          plain_text="Frozen Entropy-Driven Dynamic Temperature\nH_i = -[p^T_i log2 p^T_i + (1-p^T_i) log2(1-p^T_i)] in [0, 1]\nT_i = T_min + (T_max - T_min) H_i^gamma = 1 + H_i^2 in [1, 2]")

    # Global Fold-Level Reliability Box
    c.box(9.45, 3.85, 4.10, 1.22,
          "Fold-Level Global Reliability Strength (NOT Per-Sample)\n$r_i = y_i p^T_i + (1-y_i)(1-p^T_i)$,\n$\\ell_i = 0.05 + 0.45\\,\\mathrm{clip}\\left((r_i - 0.5)/0.5,\\,0,\\,1\\right)$\n$\\bar{\\lambda} = \\frac{1}{|D_{sub}|}\\sum_i \\ell_i \\in [0.05, 0.50]$  (broadcast scalar)",
          fill="#DDF2EC", border="#2C7A7B", font_pt=8.0,
          plain_text="Fold-Level Global Reliability Strength (NOT Per-Sample)\nr_i = y_i p^T_i + (1-y_i)(1-p^T_i),\nell_i = 0.05 + 0.45 * clip((r_i - 0.5)/0.5, 0, 1)\nbar-lambda = mean(ell_i) in [0.05, 0.50] (broadcast scalar)")

    c.poly_arrow([(9.03, 5.45), (9.24, 5.45), (9.24, 5.77), (9.45, 5.77)], color="#B7791F", lw=1.25)
    c.poly_arrow([(9.03, 4.95), (9.24, 4.95), (9.24, 4.46), (9.45, 4.46)], color="#2C7A7B", lw=1.25)

    # --- Bottom Tier: Node-Edge Student MLP (64 -> 32 -> 1) matching Author's Style ---
    # Input Layer nodes (x=2.35)
    in_ys = [2.42, 2.02, 1.12]
    h1_ys = [2.58, 2.22, 1.86, 1.04]
    h2_ys = [2.42, 2.04, 1.22]
    out_y = 1.85

    # Draw dense connections Input -> Hidden 1
    for y1 in in_ys:
        for y2 in h1_ys:
            c.ax.plot([2.38, 3.22], [y1, y2], color="#475569", lw=0.65, alpha=0.75, zorder=3)
            c.pptx.add_arrow(2.38, y1, 3.22, y2, color="#64748B", lw_pt=0.55, head=False)
    for y in in_ys:
        c.circle_node(2.38, y, 0.12, "#A8D0F5", "#3B77B8", lw=0.9)
    for dy in [1.70, 1.56, 1.42]:
        c.circle_node(2.38, dy, 0.025, "#1E293B", "#1E293B", lw=0.3)

    for y in h1_ys:
        c.circle_node(3.22, y, 0.12, "#FBC28B", "#C97532", lw=0.9)
    for dy in [1.58, 1.44, 1.30]:
        c.circle_node(3.22, dy, 0.025, "#1E293B", "#1E293B", lw=0.3)

    # ReLU + Dropout(0.1) blocks after Hidden 1
    c.box(3.60, 1.15, 0.56, 1.40, "R\ne\nL\nU", fill="#FCE79C", border="#C9A227", font_pt=8.4, bold=True, r=0.07)
    c.box(4.32, 1.15, 0.62, 1.40, "Drop\nout\n(0.1)", fill="#DDEFD2", border="#6F9D58", font_pt=7.8, bold=True, r=0.07)
    for y in h1_ys:
        c.arrow(3.34, y, 3.60, 1.85, color="#475569", lw=0.75, head=False)
    c.arrow(4.16, 1.85, 4.32, 1.85, lw=1.1)
    c.arrow(4.94, 1.85, 5.20, 1.85, lw=1.1)

    # Hidden Layer 2 (32 neurons — FIXED typo!)
    for y in h2_ys:
        c.circle_node(5.36, y, 0.12, "#D1C1F0", "#6B46C1", lw=0.9)
    for dy in [1.74, 1.60, 1.46]:
        c.circle_node(5.36, dy, 0.025, "#1E293B", "#1E293B", lw=0.3)

    c.box(5.72, 1.15, 0.56, 1.40, "R\ne\nL\nU", fill="#FCE79C", border="#C9A227", font_pt=8.4, bold=True, r=0.07)
    c.box(6.44, 1.15, 0.62, 1.40, "Drop\nout\n(0.1)", fill="#DDEFD2", border="#6F9D58", font_pt=7.8, bold=True, r=0.07)
    for y in h2_ys:
        c.arrow(5.48, y, 5.72, 1.85, color="#475569", lw=0.75, head=False)
    c.arrow(6.28, 1.85, 6.44, 1.85, lw=1.1)
    c.arrow(7.06, 1.85, 7.34, 1.85, lw=1.1)

    # Output node (1) -> Sigmoid -> p^S
    c.circle_node(7.50, out_y, 0.14, "#F7B8C4", "#B84A62", lw=1.0)
    c.box(7.84, 1.25, 0.72, 1.20, "Sig-\nmoid\n$\\sigma(z^S)$", fill="#FADCE2", border="#C46A7D", font_pt=8.0, bold=True, r=0.07,
          plain_text="Sig-\nmoid\nsigma(z^S)")
    c.arrow(7.64, out_y, 7.84, out_y, lw=1.1)

    # Layer caption labels underneath
    c.label(2.38, 0.68, "Input Layer\n($d$ features)", font_pt=8.2, bold=True, w_box=1.1, h_box=0.40, plain_text="Input Layer\n(d features)")
    c.label(3.22, 0.68, "Hidden 1\n(64 units)", font_pt=8.2, bold=True, w_box=1.0, h_box=0.40)
    c.label(5.36, 0.68, "Hidden 2\n(32 units)", font_pt=8.2, bold=True, w_box=1.0, h_box=0.40)
    c.label(7.50, 0.68, "Output\n(1 logit $z^S$)", font_pt=8.2, bold=True, w_box=1.1, h_box=0.40, plain_text="Output\n(1 logit z^S)")

    # Student Probability + Joint Loss Box on Right of Bottom Tier
    c.box(8.80, 2.15, 1.55, 0.72, "Student Prob.\n$p^S_i = \\sigma(z^S_i)$\n(Adam lr=0.01)",
          fill="#CFE6FA", border="#4A86C5", font_pt=8.2, bold=True,
          plain_text="Student Prob.\np^S_i = sigma(z^S_i)\n(Adam lr=0.01)")
    c.arrow(8.56, 1.85, 8.80, 2.50, lw=1.15)

    c.box(10.65, 2.15, 2.90, 0.72,
          "Hard Labels $y_i$ & Effective-Number Weights\n$c_y \\propto (1-\\beta)/(1-\\beta^{n_y}),\\;\\beta=0.999$\nApplied to BOTH BCE and $T_i^2 D_{\\mathrm{KL}}$",
          fill="#DDF0D2", border="#588A44", font_pt=7.9,
          plain_text="Hard Labels y_i & Effective-Number Weights\nc_y prop (1-beta)/(1-beta^n_y), beta=0.999\nApplied to BOTH BCE and T_i^2 D_KL")

    c.box(8.80, 0.42, 4.75, 1.46,
          "Frozen Joint Distillation Loss (Grad Clip 5.0, Patience 30)\n"
          "$\\mathcal{L} = \\frac{1}{N}\\sum_{i=1}^{N} c_{y_i}\\left[(1-\\bar{\\lambda})\\,\\mathcal{L}_{\\mathrm{BCE}}(z^S_i, y_i) + \\bar{\\lambda}\\,T_i^2\\,D_{\\mathrm{KL}}\\left(\\sigma(z^T_i/T_i)\\,\\|\\,\\sigma(z^S_i/T_i)\\right)\\right]$\n"
          "$\\quad\\; +\\; \\mu_B\\cdot\\frac{1}{N}\\sum_{i=1}^{N}(p^S_i - y_i)^2, \\qquad \\mu_B = 0.05$",
          fill="#F9C69F", border="#C46B2B", font_pt=8.2, bold=False,
          plain_text="Frozen Joint Distillation Loss (Grad Clip 5.0, Patience 30)\nL = mean[ c_{y_i} * ((1 - bar-lambda)*L_BCE + bar-lambda * T_i^2 * D_KL(sigma(z^T/T_i) || sigma(z^S/T_i))) ]\n    + mu_B * mean[(p^S_i - y_i)^2],  mu_B = 0.05")

    c.arrow(9.58, 2.15, 9.58, 1.88, lw=1.2)
    c.arrow(12.10, 2.15, 12.10, 1.88, lw=1.2)

    # Dashed distillation supervision arrows from Top Tier (p^T, T_i, bar-lambda) down to Joint Loss (routed clear of panel title)
    c.poly_arrow([(11.50, 3.85), (11.50, 3.52), (10.48, 3.52), (10.48, 1.88)],
                 color="#1D4ED8", lw=1.35, dashed=True)
    c.label(8.95, 3.52, "Distillation Supervision ($p^T_i, T_i, \\bar{\\lambda}$)",
            font_pt=8.4, bold=True, color="#1D4ED8", w_box=2.9, h_box=0.25,
            plain_text="Distillation Supervision (p^T_i, T_i, bar-lambda)")

    c.export("Fig-Framework-02")


# ===========================================================================
# Fig-Framework-03: Reliable Candidate Fusion and Selection (RCF)
# ===========================================================================
def build_fig_framework_03():
    c = DualDiagramCanvas(14.2, 7.0, "Fig-Framework-03")

    c.label(0.24, 6.72, "Reliable Candidate Fusion and Selection (RCF): Validation Selection vs. Deployment Inference Paths",
            font_pt=11.4, bold=True, color="#0F172A", w_box=9.8, h_box=0.30, ha="left")
    # Explicit Training/Validation vs Inference Flow Legend (R1-m08)
    c.box(10.45, 6.50, 3.55, 0.42, "", fill="#F8FAFC", border="#94A3B8", lw=0.9, r=0.06)
    c.arrow(10.58, 6.71, 11.05, 6.71, color="#1F2937", lw=1.3, dashed=False, ms=9)
    c.label(11.10, 6.71, "Val Selection ($D_{val}$)", font_pt=8.0, bold=True, ha="left", w_box=1.25, h_box=0.22,
            plain_text="Val Selection (D_val)")
    c.arrow(12.38, 6.71, 12.85, 6.71, color="#B91C1C", lw=1.3, dashed=True, ms=9)
    c.label(12.90, 6.71, "Inference ($D_{test}$)", font_pt=8.0, bold=True, color="#B91C1C", ha="left", w_box=1.08, h_box=0.22,
            plain_text="Inference (D_test)")

    # 4 clean vertical regions
    c.panel(0.20, 0.25, 2.85, 6.10, "#EDF6FE", "#89BFE8", "1. Frozen $D_{sub}$ Base Models", title_pos="bottom", title_pt=10.0)
    c.panel(3.25, 0.25, 3.80, 6.10, "#E9F6EE", "#8CCAA3", "2. Support-Gated Candidate Pool", title_pos="bottom", title_pt=10.0)
    c.panel(7.25, 0.25, 3.40, 6.10, "#EFEAF9", "#B9A7DF", "3. Validation Calibration & Guards", title_pos="bottom", title_pt=10.0)
    c.panel(10.85, 0.25, 3.15, 6.10, "#FBE8EC", "#E2A6B3", "4. Outer-Test Deployment Paths", title_pos="bottom", title_pt=10.0)

    # --- Region 1: Frozen D_sub Base Models ---
    c.box(0.42, 4.40, 2.40, 1.68,
          "EAKD Student MLP\nInput ($d$) → Hidden 1 (64)\n→ ReLU → Dropout(0.1)\n→ Hidden 2 (32) → ReLU\n→ Dropout(0.1) → Out (1)\nOutput: $p^S$",
          fill="#FADDE3", border="#C96F82", font_pt=8.2, bold=False,
          plain_text="EAKD Student MLP\nInput (d) -> Hidden 1 (64)\n-> ReLU -> Dropout(0.1)\n-> Hidden 2 (32) -> ReLU\n-> Dropout(0.1) -> Out (1)\nOutput: p^S")
    c.box(0.42, 2.55, 2.40, 1.48,
          "Heterogeneous Teachers\n• LR (Platt-calibrated): $p^{(1)}$\n• RF (Platt-calibrated): $p^{(2)}$\n• XGBoost (Raw): $p^{(3)}$\nWeighted Ensemble:\n$p^T = \\sum_{m=1}^{3} w_m p^{(m)}$",
          fill="#C9E2FA", border="#4E85C2", font_pt=8.1, align="left",
          plain_text="Heterogeneous Teachers\n- LR (Platt-calibrated): p^(1)\n- RF (Platt-calibrated): p^(2)\n- XGBoost (Raw): p^(3)\nWeighted Ensemble:\np^T = sum_m w_m p^(m)")
    c.box(0.42, 0.72, 2.40, 1.45,
          "10 Meta-Features $\\phi(x)$\n(For Dynamic RCF Head)\n$p^S, p^T, |p^S-p^T|, H(p^T)$,\n$\\mathrm{std}(p^{(m)}), p^{(1..3)}$,\nconfidence & agreement cues",
          fill="#FEF3C7", border="#C59638", font_pt=8.0,
          plain_text="10 Meta-Features phi(x)\n(For Dynamic RCF Head)\np^S, p^T, |p^S-p^T|, H(p^T),\nstd(p^(m)), p^(1..3),\nconfidence & agreement cues")

    # --- Region 2: Support-Gated Candidate Pool ---
    # Candidate 1: Fixed Fusion
    c.box(3.48, 4.92, 3.34, 1.16,
          "Candidate 1: Fixed Fusion (fixed)\n$p_{\\mathrm{fixed}} = 0.75\\,p^S + 0.25\\,p^T$\nGate: Always eligible (baseline fallback)\nCore 225 folds selected: 74 (32.89%)",
          fill="#DDF0D2", border="#588A44", font_pt=8.1, align="left",
          plain_text="Candidate 1: Fixed Fusion (fixed)\np_fixed = 0.75 p^S + 0.25 p^T\nGate: Always eligible (baseline fallback)\nCore 225 folds selected: 74 (32.89%)")

    # Candidate 2: Dynamic RCF
    c.box(3.48, 3.22, 3.34, 1.46,
          "Candidate 2: Dynamic Fusion (rcf)\n10-feature L2 logistic meta-head on $D_{val}$:\n$\\alpha(x) \\in [0.50, 0.95],\\; p_{\\mathrm{rcf}} = \\alpha(x)p^S + (1-\\alpha(x))p^T$\nGate: $|D_{val}| \\geq 60$ & both classes present\nCore 225 folds selected: 35 (15.56%)",
          fill="#FCE4B8", border="#C58B2B", font_pt=8.0, align="left",
          plain_text="Candidate 2: Dynamic Fusion (rcf)\n10-feature L2 logistic meta-head on D_val:\nalpha(x) in [0.50, 0.95], p_rcf = alpha*p^S + (1-alpha)*p^T\nGate: |D_val| >= 60 & both classes present\nCore 225 folds selected: 35 (15.56%)")

    # Candidate 3-6: Teacher Pool
    c.box(3.48, 1.05, 3.34, 1.92,
          "Candidates 3–6: Direct Teacher Pool\n• Weighted Ensemble (teacher): 27 (12.00%)\n• Single LR (teacher_pool:LR): 39 (17.33%)\n• Single RF (teacher_pool:RF): 28 (12.44%)\n• Single XGB (teacher_pool:XGB): 22 (9.78%)\nSupport Gate: $\\min(\\mathrm{bincount}(y_{sub})) > 40$\nTotal Direct Teacher: 116/225 (51.56%)",
          fill="#D2E6FA", border="#3B77B8", font_pt=8.0, align="left",
          plain_text="Candidates 3-6: Direct Teacher Pool\n- Weighted Ensemble (teacher): 27 (12.00%)\n- Single LR (teacher_pool:LR): 39 (17.33%)\n- Single RF (teacher_pool:RF): 28 (12.44%)\n- Single XGB (teacher_pool:XGB): 22 (9.78%)\nSupport Gate: min(bincount(y_sub)) > 40\nTotal Direct Teacher: 116/225 (51.56%)")

    # Clean non-crossing arrows from Region 1 -> Region 2
    c.arrow(2.82, 5.45, 3.48, 5.45, lw=1.2)
    c.poly_arrow([(2.82, 4.90), (3.12, 4.90), (3.12, 4.10), (3.48, 4.10)], lw=1.2)
    c.poly_arrow([(2.82, 3.45), (3.06, 3.45), (3.06, 5.20), (3.48, 5.20)], lw=1.15)
    c.poly_arrow([(2.82, 3.45), (3.12, 3.45), (3.12, 3.82), (3.48, 3.82)], lw=1.15)
    c.poly_arrow([(2.82, 2.95), (3.12, 2.95), (3.12, 2.00), (3.48, 2.00)], lw=1.2)
    c.poly_arrow([(2.82, 1.45), (3.18, 1.45), (3.18, 3.55), (3.48, 3.55)], lw=1.1)

    # --- Region 3: Validation Calibration, Thresholding & Guards ---
    c.box(7.48, 4.70, 2.94, 1.38,
          "1. Candidate Calibration ($D_{val}$)\nEvaluate each eligible candidate $c$\nin BOTH RAW and inner-CV Platt\ncalibrated probability forms\n(Strictly fit inside $D_{val}$)",
          fill="#E5DCF5", border="#7C5BB5", font_pt=8.1, align="left",
          plain_text="1. Candidate Calibration (D_val)\nEvaluate each eligible candidate c\nin BOTH RAW and inner-CV Platt\ncalibrated probability forms\n(Strictly fit inside D_val)")

    c.box(7.48, 3.12, 2.94, 1.32,
          "2. Threshold Search & Reliability Guards\n• 199-pt MCC grid $\\tau \\in [0.01, 0.99]$\n• Dynamic guard: $\\Delta\\mathrm{ECE}\\leq 0.03$,\n  $\\Delta\\mathrm{Brier}\\leq 0.015$\n• Teacher guard: $\\Delta\\mathrm{ECE}\\leq 0.04$,\n  $\\Delta\\mathrm{Brier}\\leq 0.020$",
          fill="#FCE4B8", border="#C58B2B", font_pt=8.0, align="left",
          plain_text="2. Threshold Search & Reliability Guards\n- 199-pt MCC grid tau in [0.01, 0.99]\n- Dynamic guard: dECE<=0.03, dBrier<=0.015\n- Teacher guard: dECE<=0.04, dBrier<=0.020")

    c.box(7.48, 1.48, 2.94, 1.38,
          "3. Guarded Selector & Fallback\n• Pick highest Val MCC among\n  guard-passing candidates\n• Tie tolerance: 0.005 (prefer simpler)\n• Fallback to fixed fusion if gates\n  or calibration guards fail",
          fill="#DDF0D2", border="#588A44", font_pt=8.0, align="left",
          plain_text="3. Guarded Selector & Fallback\n- Pick highest Val MCC among\n  guard-passing candidates\n- Tie tolerance: 0.005 (prefer simpler)\n- Fallback to fixed fusion if gates\n  or calibration guards fail")

    c.box(7.48, 0.68, 2.94, 0.56,
          "Selected Winner $C^*$, Calibrator, $\\tau^*$",
          fill="#F9C69F", border="#C46B2B", font_pt=8.6, bold=True,
          plain_text="Selected Winner C*, Calibrator, tau*")

    c.arrow(6.82, 5.50, 7.48, 5.50, lw=1.2)
    c.poly_arrow([(6.82, 3.95), (7.12, 3.95), (7.12, 5.25), (7.48, 5.25)], lw=1.2)
    c.poly_arrow([(6.82, 2.00), (7.16, 2.00), (7.16, 5.00), (7.48, 5.00)], lw=1.2)
    c.arrow(8.95, 4.70, 8.95, 4.44, lw=1.2)
    c.arrow(8.95, 3.12, 8.95, 2.86, lw=1.2)
    c.arrow(8.95, 1.48, 8.95, 1.24, lw=1.2)

    # --- Region 4: Two Explicit Deployment Inference Paths (Dashed Red = Inference) ---
    c.box(11.10, 4.35, 2.66, 1.72,
          "Path A: Fused Student+Teacher\n(109/225 Core Folds = 48.44%)\n• Selected $C^* \\in \\{\\mathrm{fixed},\\,\\mathrm{rcf}\\}$\n• Runs Student MLP + Teachers\n  on $X_{test}$ (and $\\alpha(x)$ if rcf)\n• Apply frozen calibrator & $\\tau^*$",
          fill="#E4F2DA", border="#4E833B", font_pt=8.0, align="left",
          plain_text="Path A: Fused Student+Teacher\n(109/225 Core Folds = 48.44%)\n- Selected C* in {fixed, rcf}\n- Runs Student MLP + Teachers\n  on X_test (and alpha(x) if rcf)\n- Apply frozen calibrator & tau*")

    c.box(11.10, 2.25, 2.66, 1.75,
          "Path B: Direct Teacher Output\n(116/225 Core Folds = 51.56%)\n• Selected $C^* \\in \\{\\mathrm{teacher, LR, RF, XGB}\\}$\n• Student MLP NOT invoked at\n  deployment inference!\n• Apply frozen calibrator & $\\tau^*$",
          fill="#CFE6FA", border="#2B6CB0", font_pt=8.0, align="left",
          plain_text="Path B: Direct Teacher Output\n(116/225 Core Folds = 51.56%)\n- Selected C* in {teacher, LR, RF, XGB}\n- Student MLP NOT invoked at\n  deployment inference!\n- Apply frozen calibrator & tau*")

    c.box(11.10, 0.72, 2.66, 1.18,
          "Final Outer-Test Output\nSanitized Prob. $\\hat{p}_{test} \\in [10^{-8}, 1-10^{-8}]$\nBinary Label $\\hat{y}_{test} = \\mathbf{1}(\\hat{p}_{test} \\geq \\tau^*)$\nNote: Reliability is a selection\ndesign, not a universal guarantee.",
          fill="#FADAD8", border="#B91C1C", font_pt=7.9, bold=False,
          plain_text="Final Outer-Test Output\nSanitized Prob. p_hat in [1e-8, 1-1e-8]\nBinary Label y_hat = I(p_hat >= tau*)\nNote: Reliability is a selection\ndesign, not a universal guarantee.")

    # Dashed red inference arrows from Winner C* -> Path A & Path B -> Output
    c.poly_arrow([(10.42, 0.96), (10.74, 0.96), (10.74, 5.20), (11.10, 5.20)], color="#B91C1C", lw=1.35, dashed=True)
    c.poly_arrow([(10.42, 0.96), (10.74, 0.96), (10.74, 3.12), (11.10, 3.12)], color="#B91C1C", lw=1.35, dashed=True)
    c.arrow(12.43, 4.35, 12.43, 4.00, color="#B91C1C", lw=0.0, head=False)  # spacer
    c.poly_arrow([(13.76, 5.20), (13.92, 5.20), (13.92, 1.32), (13.76, 1.32)], color="#B91C1C", lw=1.3, dashed=True)
    c.arrow(12.43, 2.25, 12.43, 1.90, color="#B91C1C", lw=1.3, dashed=True)

    c.export("Fig-Framework-03")


def write_captions_and_code_map():
    md = """# Framework Figures (Fig-Framework-01 to 03) — Bilingual Captions & Code-Mechanism Mapping

All three framework figures were generated from `src/p4_generate_framework_figures.py` using Times New Roman typography and the original manuscript's soft pastel visual palette. Each figure is delivered in four synchronized formats: `.svg` (vector), `.pdf` (vector), `.png` (600 dpi), and `.pptx` (natively editable DrawingML shapes & text).

---

## Fig-Framework-01 (Proposed Main Fig. 1)
- **Files**: `Fig-Framework-01.svg`, `Fig-Framework-01.pdf`, `Fig-Framework-01.png` (600 dpi), `Fig-Framework-01.pptx` (editable)
- **English Caption**:
  **Fig. 1. Overall experimental pipeline and strict train/validation/test data-isolation protocol of EAKD-RCF (Final-A: M12-S & M13).** Each dataset undergoes 5×5 repeated stratified cross-validation (seeds 42–46; external `Mammography_OpenML` uses pre-locked `M-A` `balanced_group_kfold` with 100% identical-feature group isolation while keeping the nine core datasets untouched). Within every outer training fold $D_{\\text{train}}$, an inner 80/20 split separates $D_{\\text{sub}}$ (preprocessing fitting, M13 target-excluded 5-fold inner OOF teacher generation, and EAKD student training) from $D_{\\text{val}}$ (candidate calibration, threshold search, and guarded RCF selection). Under protocol M12-S, the exact $D_{\\text{sub}}$-trained models predict on both $D_{\\text{val}}$ and $D_{\\text{test}}$ without a mismatched full-train refit; outer test labels $y_{\\text{test}}$ remain completely isolated until final metric computation (perturbation check `0.00e+00`).
- **中文图注**:
  **图1. EAKD-RCF（Final-A：M12-S 与 M13 协议）整体实验流程与严格训练/验证/测试数据隔离机制。** 各数据集采用 5 次重复×5 折外层分层交叉验证（随机种子 42–46；外部集 `Mammography_OpenML` 在保持核心九集协议不变的前提下单独采用预锁定 `M-A` 分组分层划分以保证同特征组 100% 隔离）。在每个外层训练集 $D_{\\text{train}}$ 内部再按 80/20 划分为 $D_{\\text{sub}}$（严格拟合预处理、执行 M13 目标折排除式 5 折内部 OOF 教师生成与 EAKD 学生训练）和 $D_{\\text{val}}$（候选概率校准、阈值搜索与带约束 RCF 选择）。依据 M12-S 协议，同一批在 $D_{\\text{sub}}$ 上训练的基模型同时预测 $D_{\\text{val}}$ 与外层测试集 $D_{\\text{test}}$，消除全训练集重训导致的分布失配；外层测试标签 $y_{\\text{test}}$ 绝不参与训练、校准或候选选择（标签扰动验收差异 `0.00e+00`）。
- **Code Mapping**:
  - Outer CV & Sub/Val split: `R145_resume_E/splits.py` (`make_splits`, seeds 42–46); External M-A: `R154_1_External_Validation/src/external_m_protocol.py`.
  - Fit-on-Sub preprocessing: `R145_resume_E/core.py` (`fit_preprocessor`, `transform_preprocessor`).
  - M12-S unified evaluation: `R145_resume_E/protocol.py`.
  - Metric sanitization (`eps=1e-8`): `R145_resume_E/core.py` L601–705.

---

## Fig-Framework-02 (Proposed Main Fig. 2)
- **Files**: `Fig-Framework-02.svg`, `Fig-Framework-02.pdf`, `Fig-Framework-02.png` (600 dpi), `Fig-Framework-02.pptx` (editable)
- **English Caption**:
  **Fig. 2. Entropy-driven adaptive knowledge distillation (EAKD) architecture and frozen mathematical formulation.** Inside $D_{\\text{sub}}$, heterogeneous teachers (LR and RF with 3-fold inner sigmoid Platt calibration; XGBoost kept `RAW_BY_DESIGN`) generate leak-free OOF probabilities under M13 target-fold exclusion ($D_{\\text{sub}} \\backslash D_k$) and are aggregated via inverse raw-Brier weights $w_m \\propto (\\text{Brier}_{\\text{raw},m} + 10^{-6})^{-1}$. Teacher binary entropy $H_i \\in [0,1]$ governs sample-specific smoothing temperature $T_i = 1 + H_i^2 \\in [1,2]$, whereas true-class reliability $r_i = y_i p_i^T + (1-y_i)(1-p_i^T)$ yields a **fold-level global scalar** distillation strength $\\bar{\\lambda} = \\text{mean}(\\ell_i) \\in [0.05, 0.50]$ broadcast across all $D_{\\text{sub}}$ samples (not a per-sample $\\lambda_i$ weight). The student MLP (`Input(d) -> Hidden 1 (64) -> ReLU -> Dropout(0.1) -> Hidden 2 (32) -> ReLU -> Dropout(0.1) -> Output (1) -> Sigmoid`) is optimized with Effective-Number class weights ($\\beta=0.999$) applied to both supervised BCE and $T_i^2 D_{\\text{KL}}$ terms plus an auxiliary Brier penalty ($\\mu_B = 0.05$).
- **中文图注**:
  **图2. 熵驱动自适应知识蒸馏（EAKD）架构与冻结数学机制。** 在 $D_{\\text{sub}}$ 内部，异构教师池（LR 与 RF 经 3 折内部 Platt 校准，XGBoost 按设计保持原始概率 `RAW_BY_DESIGN`）在 M13 目标折排除式 5 折嵌套 OOF 下生成无泄漏预测，并按原始 Brier 倒数权重 $w_m \\propto (\\text{Brier}_{\\text{raw},m} + 10^{-6})^{-1}$ 聚合为统一软目标 $p_i^T$。归一化二元熵 $H_i \\in [0,1]$ 控制动态温度 $T_i = 1 + H_i^2 \\in [1,2]$；真类可靠性 $r_i = y_i p_i^T + (1-y_i)(1-p_i^T)$ 经截断映射后取全折均值，形成**折级全局标量**蒸馏强度 $\\bar{\\lambda} = \\text{mean}(\\ell_i) \\in [0.05, 0.50]$ 并广播至所有训练样本（明确非逐样本 $\\lambda_i$）。学生 MLP（64→32→1，含 ReLU 与 Dropout 0.1）采用有效样本数类别权重（$\\beta=0.999$，同时作用于硬标签 BCE 与 $T_i^2 D_{\\text{KL}}$ 项）及辅助 Brier 正则（$\\mu_B=0.05$）联合优化。
- **Code Mapping**:
  - M13 teacher OOF, Platt calibration, raw-Brier weights: `R145_resume_E/learning.py` L45–88.
  - Dynamic temperature $T_i = 1 + H_i^2$ & global fold scalar $\\bar{\\lambda}$: `R145_resume_E/learning.py` L90–135.
  - Student MLP (`64-32`) & EN-weighted BCE+KL+Brier loss: `R145_resume_E/learning.py` & `core.py`.

---

## Fig-Framework-03 (Proposed Main Fig. 3)
- **Files**: `Fig-Framework-03.svg`, `Fig-Framework-03.pdf`, `Fig-Framework-03.png` (600 dpi), `Fig-Framework-03.pptx` (editable)
- **English Caption**:
  **Fig. 3. Reliable candidate fusion and selection (RCF) module distinguishing validation-stage selection flow (solid arrows) from outer-test deployment inference flow (dashed red arrows).** From the frozen $D_{\\text{sub}}$ student MLP (corrected `64 -> 32 -> 1` architecture) and heterogeneous teachers, RCF constructs up to six candidates: always-eligible fixed fusion (`0.75 p^S + 0.25 p^T`, selected in 74/225 core folds, 32.89%), dynamic 10-feature fusion (`alpha(x) in [0.50, 0.95]`, gated on $|D_{\\text{val}}| \\geq 60$ and two classes; 35/225, 15.56%), and support-gated direct teacher candidates (weighted ensemble 27, LR 39, RF 28, XGB 22; gated on $\\min(\\text{bincount}(y_{\\text{sub}})) > 40$; total 116/225 = 51.56%). Each eligible candidate is evaluated in RAW and inner-CV Platt forms over a 199-point MCC threshold grid ($\\tau \\in [0.01, 0.99]$) subject to calibration guards ($\\Delta\\text{ECE} \\leq 0.03/0.04$, $\\Delta\\text{Brier} \\leq 0.015/0.020$, tie tolerance `0.005`, fallback to `fixed`). At deployment, Path A executes fused inference (48.44%), whereas Path B outputs the selected teacher directly without invoking the student MLP (51.56%).
- **中文图注**:
  **图3. 可靠候选融合与选择（RCF）模块架构图（实线表示验证期校准与选择流，红色虚线表示测试期部署推理流）。** 基于 $D_{\\text{sub}}$ 冻结学生 MLP（已修正为 64→32→1 隐藏层标注）与异构教师池，RCF 构建最多 6 个候选：恒定可用的固定融合（`0.75 p^S + 0.25 p^T`，核心 225 折获选 74 次，32.89%）、动态 10 特征可靠性融合（$\\alpha(x) \\in [0.50, 0.95]$，门槛 $|D_{\\text{val}}| \\geq 60$ 且含双类，获选 35 次，15.56%）以及受少数类支持度门槛（$\\min(\\text{bincount}(y_{\\text{sub}})) > 40$）控制的直接教师候选（集成 27、LR 39、RF 28、XGB 22，合计 116/225 = 51.56%）。所有合格候选均在 $D_{\\text{val}}$ 上成对评估 RAW 与内部 Platt 校准及 199 点 MCC 阈值网格，并接受 ECE/Brier 校准约束与 `0.005` 平局容差（不满足时回退至固定融合）。测试推理期清晰分为路径 A（学生+教师融合输出，48.44%）与路径 B（直接教师输出、推理期无需调用学生模型，51.56%）。
- **Code Mapping**:
  - Candidate pool, support gates, 10-feature dynamic RCF head, ECE/Brier guards, fallback & tie tolerance: `R145_resume_E/selection.py`.
  - Exact 225-fold selection frequencies: `R153_Independent_Audit/publication/T10.csv` & `formal/folds.csv`.
"""
    (FIG_DIR / "FRAMEWORK_FIGURES_CAPTIONS_AND_CODE_MAP.md").write_text(md, encoding="utf-8")
    print("Wrote FRAMEWORK_FIGURES_CAPTIONS_AND_CODE_MAP.md")


if __name__ == "__main__":
    build_fig_framework_01()
    build_fig_framework_02()
    build_fig_framework_03()
    write_captions_and_code_map()
    print("DONE p4_generate_framework_figures.py")
