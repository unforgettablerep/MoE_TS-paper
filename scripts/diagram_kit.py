"""Describe a diagram once and write it as a vector PDF and as a Visio file.

Coordinates are millimetres at print size, with the origin at the top left. Labels are LaTeX strings.
In the PDF, LaTeX sets them in the fonts of the paper (this needs pdflatex with TikZ and txfonts).
The Visio file holds native shapes, and its labels are ordinary text in Times New Roman.
"""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
import unicodedata
import zipfile
from contextlib import contextmanager
from pathlib import Path
from xml.sax.saxutils import escape

MM = 1 / 25.4  # inches per millimetre
PT = 1 / 72  # inches per point
BLACK = "#000000"
MIN_SCRIPT = 6.0  # smallest size of subscripts and superscripts in points
SPARE = 1.35  # spare width of Visio text boxes, so that a wider substitute font does not wrap the labels


# ---------------------------------------------------------------- labels: from LaTeX to formatted text for Visio
SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "xi": "ξ", "pi": "π", "sigma": "σ",
    "tau": "τ", "phi": "ϕ", "Sigma": "Σ", "pm": "±", "div": "÷", "half": "½", ",": "\u2009", " ": " ",
}
ACCENTS = {"widehat": "\u0302", "widetilde": "\u0303", "bar": "\u0304"}


def _argument(s: str, i: int) -> tuple[str, int]:
    """Return the argument that starts at position i and the position after it."""
    if s[i] == "{":
        depth, j = 1, i + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        return s[i + 1:j - 1], j
    j = i + re.match(r"\\[A-Za-z]+|.", s[i:]).end()
    return s[i:j], j


def _math(s: str, bold: bool, script: int, out: list) -> None:
    i, start = 0, len(out)

    def spaced(sign: str) -> str:
        """Put no-break spaces around an operator that stands between two terms."""
        between = script == 0 and len(out) > start and i < len(s)
        return f"\u00a0{sign}\u00a0" if between else sign

    while i < len(s):
        ch = s[i]
        if ch in "_^":
            arg, i = _argument(s, i + 1)
            _math(arg, bold, 2 if ch == "_" else 1, out)
        elif ch == "\\":
            name = re.match(r"\\([A-Za-z]+|.)", s[i:]).group(1)
            i += len(name) + 1
            while name.isalpha() and s[i:i + 1] == " ":
                i += 1
            if name in {"mathbf", "bm", "mathcal", "mathrm"} | set(ACCENTS):
                arg, i = _argument(s, i)
                inner: list = []
                _math(arg, bold or name in {"mathbf", "bm"}, script, inner)
                if name in {"mathbf", "mathrm"}:
                    inner = [(text, b, False, pos) for text, b, _, pos in inner]
                elif name in ACCENTS:
                    text, *style = inner[0]
                    inner[0] = (unicodedata.normalize("NFC", text[0] + ACCENTS[name] + text[1:]), *style)
                out += inner
            elif name == "times":
                out.append((spaced("×"), bold, False, script))
            else:
                out.append((SYMBOLS[name], bold, name.isalpha() and name[0].islower() and name not in {"pm", "div", "half"}, script))
        else:
            i += 1
            if ch in "=+":
                out.append((spaced(ch), bold, False, script))
            elif ch == ",":
                out.append((",\u00a0" if script == 0 and i < len(s) else ch, bold, False, script))
            elif ch != " ":
                out.append(("−" if ch == "-" else ch, bold, ch.isalpha(), script))


def runs(label: str, bold: bool = False, italic: bool = False) -> list[tuple[str, bool, bool, int]]:
    """Split a label into (text, bold, italic, position); position 1 is a superscript, 2 a subscript."""
    out: list = []
    i = 0
    while i < len(label):
        if label[i] == "$":
            j = label.index("$", i + 1)
            _math(label[i + 1:j], bold, 0, out)
            i = j + 1
        elif label.startswith(r"\\", i):
            out.append(("\n", bold, italic, 0))
            i += 2
        elif label.startswith(r"\textit", i):
            arg, i = _argument(label, i + 7)
            out += runs(arg, bold, True)
        else:
            out.append((label[i], bold, italic, 0))
            i += 1
    merged: list = []
    for text, *style in out:
        if merged and merged[-1][1:] == tuple(style):
            text = merged.pop()[0] + text
        merged.append((text, *style))
    return merged


def label_width(label: str, size: float, bold: bool = False) -> float:
    """Estimate the width of the longest line in millimetres."""
    narrow, wide = set("ijltfrI.,:;'|()[] \u00a0\u2009/−-"), set("mwMWQOGDHNUXYVACKRTB±×=Σ")
    widths = [0.0]
    for text, b, _, pos in runs(label, bold):
        for ch in text:
            if ch == "\n":
                widths.append(0.0)
            elif not unicodedata.combining(ch):
                widths[-1] += (0.30 if ch in narrow else 0.74 if ch in wide else 0.48) * size * (0.75 if pos else 1) * (1.06 if b else 1)
    return max(widths) * PT / MM


# ---------------------------------------------------------------- scene
class Diagram:
    """A drawing of width x height mm. The margin keeps lines on the edge from being cut."""

    def __init__(self, width: float, height: float, title: str, margin: float = 0.3) -> None:
        self.width, self.height, self.title, self.margin = width, height, title, margin
        self.items: list[dict] = []

    @contextmanager
    def group(self, name: str):
        """Shapes added inside the block form one group in Visio."""
        outer, self.items = self.items, []
        try:
            yield
        finally:
            inner, self.items = self.items, outer
            self.items.append({"kind": "group", "name": name, "children": inner})

    def rect(self, x, y, w, h, fill=None, line=BLACK, lw=0.6, dash=None, r=0.0, text=None, **label) -> None:
        """Rectangle with corner radius r and an optional centered label (size, bold, color, rot)."""
        self.items.append(dict(kind="rect", box=(x, y, w, h), fill=fill, line=line, lw=lw, dash=dash, r=r, text=text, label=label))

    def oval(self, cx, cy, d, fill="#ffffff", line=BLACK, lw=0.6, dash=None, text=None, **label) -> None:
        """Circle with diameter d."""
        self.items.append(dict(kind="oval", box=(cx - d / 2, cy - d / 2, d, d), fill=fill, line=line, lw=lw, dash=dash, r=0.0, text=text, label=label))

    def _path(self, segments, closed=False, fill=None, line=BLACK, lw=0.6, dash=None, arrow="") -> None:
        self.items.append(dict(kind="path", segments=segments, closed=closed, fill=fill, line=line, lw=lw, dash=dash, arrow=arrow))

    def poly(self, points, **style) -> None:
        """Closed polygon."""
        self._path([[p] for p in points], closed=True, **style)

    def line(self, *points, **style) -> None:
        """Straight or bent line; arrow=">" puts an arrowhead at its end."""
        self._path([[p] for p in points], **style)

    def curve(self, points, **style) -> None:
        """Smooth curve through the points: Catmull-Rom splines as cubic Bezier segments."""
        ends = [points[0], *points, points[-1]]
        segments = [[points[0]]]
        for p0, p1, p2, p3 in zip(ends, ends[1:], ends[2:], ends[3:]):
            segments.append([(p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6), (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6), p2])
        self._path(segments, **style)

    def text(self, x, y, text, anchor="c", **label) -> None:
        """Free label; (x, y) is its center (c), the middle of its left side (l) or of its right side (r)."""
        self.items.append(dict(kind="text", at=(x, y), anchor=anchor, text=text, label=label))

    # -------------------------------------------------------- PDF
    def tikz(self) -> str:
        colors: set[str] = set()
        sizes: set[float] = set()

        def color(c: str) -> str:
            colors.add(c[1:].upper())
            return "c" + c[1:].upper()

        def style(it) -> str:
            out = [f"line width={it['lw']}pt", f"draw={color(it['line'])}" if it["line"] else "draw=none"]
            if it["fill"]:
                out.append(f"fill={color(it['fill'])}")
            if it["dash"]:
                out.append("dash pattern=on {}pt off {}pt".format(*it["dash"]))
            return ", ".join(out)

        def node(x, y, text, label, anchor="c") -> str:
            size = label.get("size", 8.0)
            sizes.add(size)
            font = rf"\fontsize{{{size}}}{{{1.13 * size:.2f}}}\selectfont" + (r"\bfseries" if label.get("bold") else "")
            side, align = {"c": ("center", "center"), "l": ("west", "left"), "r": ("east", "right")}[anchor]
            lines = r"\\".join(r"\strut " + part for part in text.split(r"\\"))
            return (rf"\node[inner sep=0pt, anchor={side}, align={align}, text={color(label.get('color', BLACK))}, rotate={label.get('rot', 0)}, font={font}]"
                    f" at ({x:.3f},{y + 0.014 * size:.3f}) {{{lines}}};")  # the shift centers capital letters

        def draw(items) -> list[str]:
            out = []
            for it in items:
                if it["kind"] == "group":
                    out += draw(it["children"])
                elif it["kind"] == "text":
                    out.append(node(*it["at"], it["text"], it["label"], it["anchor"]))
                elif it["kind"] == "path":
                    path = ""
                    for controls in it["segments"]:
                        points = [f"({px:.3f},{py:.3f})" for px, py in controls]
                        path += (" .. controls {} and {} .. {}" if len(points) == 3 else " -- {}" if path else "{}").format(*points)
                    arrow = ", -{Triangle[length=1.45mm, width=1.15mm]}" if it["arrow"] else ", line join=round"
                    out.append(rf"\draw[{style(it)}{arrow}] {path}{' -- cycle' if it['closed'] else ''};")
                else:
                    x, y, w, h = it["box"]
                    if it["kind"] == "rect":
                        out.append(rf"\path[{style(it)}, rounded corners={it['r']}mm] ({x:.3f},{y:.3f}) rectangle ({x + w:.3f},{y + h:.3f});")
                    else:
                        out.append(rf"\path[{style(it)}] ({x + w / 2:.3f},{y + h / 2:.3f}) circle [radius={w / 2:.3f}mm];")
                    if it["text"]:
                        out.append(node(x + w / 2, y + h / 2, it["text"], it["label"]))
            return out

        m, body = self.margin, draw(self.items)
        return "\n".join([
            r"\documentclass[border=0pt]{standalone}", r"\usepackage[T1]{fontenc}", r"\usepackage{amsmath,txfonts,bm,tikz}", r"\usetikzlibrary{arrows.meta}",
            r"\newcommand{\half}{\tfrac12}", r"\pdfinfoomitdate=1 \pdftrailerid{}",
            *(rf"\definecolor{{c{c}}}{{HTML}}{{{c}}}" for c in sorted(colors)),
            *(rf"\DeclareMathSizes{{{s}}}{{{s}}}{{{max(MIN_SCRIPT, round(0.72 * s, 2))}}}{{{MIN_SCRIPT}}}" for s in sorted(sizes)),
            r"\begin{document}", r"\begin{tikzpicture}[x=1mm, y=-1mm]", rf"\path[use as bounding box] ({-m},{-m}) rectangle ({self.width + m},{self.height + m});",
            *body, r"\end{tikzpicture}", r"\end{document}", ""])

    def write_pdf(self, path: Path) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "d.tex").write_text(self.tikz(), encoding="utf-8")
            run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "d.tex"], cwd=tmp, capture_output=True, text=True, errors="replace")
            if run.returncode:
                raise RuntimeError("\n".join(run.stdout.splitlines()[-25:]))
            Path(path).write_bytes(Path(tmp, "d.pdf").read_bytes())

    # -------------------------------------------------------- Visio
    def write_vsdx(self, path: Path) -> None:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
            for name, content in visio_parts(self).items():
                info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))  # fixed date: equal drawings give equal files
                info.compress_type = zipfile.ZIP_DEFLATED
                package.writestr(info, "<?xml version='1.0' encoding='utf-8'?>\n" + content)


# ---------------------------------------------------------------- Visio shapes
def cells(**values) -> str:
    """Cells of the ShapeSheet. A value can be a pair (value, formula)."""
    out = ""
    for name, value in values.items():
        value, formula = value if isinstance(value, tuple) else (value, None)
        value = f"{value:.8g}" if isinstance(value, float) else value
        out += f"<Cell N='{name}' V='{value}'" + (f" F='{formula}'" if formula else "") + "/>"
    return out


class VisioPage:
    """Turn the scene into shapes. Visio measures in inches from the lower left corner of the page or group."""

    def __init__(self, diagram: Diagram) -> None:
        self.d, self.count = diagram, 0

    def xml(self) -> str:
        return "".join(self.shape(it, -self.d.margin, self.d.height + self.d.margin) for it in self.d.items)

    def bounds(self, it) -> tuple[float, float, float, float]:
        """Left, top, right and bottom edge in millimetres."""
        if it["kind"] in {"rect", "oval"}:
            x, y, w, h = it["box"]
            return x, y, x + w, y + h
        if it["kind"] == "text":
            size, (x, y) = it["label"].get("size", 8.0), it["at"]
            need = label_width(it["text"], size, it["label"].get("bold", False)) + 0.4
            room = {"c": 2 * min(x, self.d.width - x), "l": self.d.width - x, "r": x}[it["anchor"]]
            w = max(need, min(SPARE * need + 2, room))
            h = (it["text"].count(r"\\") + 1) * size * 1.2 * PT / MM + 0.4
            left = {"c": x - w / 2, "l": x, "r": x - w}[it["anchor"]]
            return left, y - h / 2, left + w, y + h / 2
        if it["kind"] == "path":
            points = [p for controls in it["segments"] for p in controls]
            xs, ys = zip(*points)
            return min(xs), min(ys), max(xs), max(ys)
        lefts, tops, rights, bottoms = zip(*(self.bounds(child) for child in it["children"]))
        return min(lefts), min(tops), max(rights), max(bottoms)

    def shape(self, it, x_ref: float, y_ref: float) -> str:
        """x_ref and y_ref: left and bottom edge of the page or of the group around the shape."""
        self.count += 1
        kind = {"rect": "Box", "oval": "Circle", "path": "Line", "text": "Label", "group": "Group"}[it["kind"]]
        head = f"<Shape ID='{self.count}' NameU='{escape(it.get('name', kind))}.{self.count}' Type='{'Group' if kind == 'Group' else 'Shape'}' LineStyle='0' FillStyle='0' TextStyle='0'>"
        x0, y0, x1, y1 = self.bounds(it)
        w, h = (x1 - x0) * MM, (y1 - y0) * MM
        straight = kind == "Line" and not it["closed"] and [len(s) for s in it["segments"]] == [1, 1]
        if straight:  # a one-dimensional shape with a begin and an end
            (ax, ay), (bx, by) = it["segments"][0][0], it["segments"][1][0]
            ax, ay, bx, by = (ax - x_ref) * MM, (y_ref - ay) * MM, (bx - x_ref) * MM, (y_ref - by) * MM
            w, h = math.hypot(bx - ax, by - ay), 0.0
            place = dict(PinX=((ax + bx) / 2, "(BeginX+EndX)/2"), PinY=((ay + by) / 2, "(BeginY+EndY)/2"), Width=(w, "SQRT((EndX-BeginX)^2+(EndY-BeginY)^2)"), Height=0,
                         LocPinX=(w / 2, "Width*0.5"), LocPinY=(0, "Height*0.5"), Angle=(math.atan2(by - ay, bx - ax), "ATAN2(EndY-BeginY,EndX-BeginX)"))
            place.update(BeginX=ax, BeginY=ay, EndX=bx, EndY=by)
        else:
            place = dict(PinX=(x0 - x_ref) * MM + w / 2, PinY=(y_ref - y1) * MM + h / 2, Width=w, Height=h, LocPinX=(w / 2, "Width*0.5"), LocPinY=(h / 2, "Height*0.5"), Angle=0)
        body = head + cells(**place, FlipX=0, FlipY=0, ResizeMode=0)
        if kind == "Group":
            return body + "<Shapes>" + "".join(self.shape(child, x0, y1) for child in it["children"]) + "</Shapes></Shape>"
        text = ""
        if it.get("text"):
            layout, text = self.label(it, w, h)
            body += layout
        if kind != "Label":
            pattern = 0 if not it["line"] else 1 if not it["dash"] else 10 if it["dash"][0] < 1.5 else 9
            body += cells(LineWeight=it["lw"] * PT, LineColor=it["line"] or BLACK, LinePattern=pattern, FillForegnd=it["fill"] or "#ffffff", FillPattern=1 if it["fill"] else 0)
            if it.get("r"):
                body += cells(Rounding=it["r"] * MM)
            if it.get("arrow"):
                body += cells(EndArrow=4, EndArrowSize=1)
            body += self.geometry(it, x0, y1, w, h, straight)
        return body + text + "</Shape>"

    @staticmethod
    def geometry(it, x0: float, y1: float, w: float, h: float, straight: bool) -> str:
        filled = bool(it["fill"]) and (it["kind"] != "path" or it["closed"])
        out = "<Section N='Geometry' IX='0'>" + cells(NoFill=0 if filled else 1, NoLine=0, NoShow=0, NoSnap=0, NoQuickDrag=0)
        if it["kind"] == "oval":
            axes = dict(X=(w / 2, "Width*0.5"), Y=(h / 2, "Height*0.5"), A=(w, "Width*1"), B=(h / 2, "Height*0.5"), C=(w / 2, "Width*0.5"), D=(h, "Height*1"))
            return out + f"<Row T='Ellipse' IX='1'>{cells(**axes)}</Row></Section>"
        if it["kind"] == "rect":
            segments = [[(0, 0)], [(1, 0)], [(1, 1)], [(0, 1)], [(0, 0)]]
        elif straight:
            segments = [[(0, 0)], [(1, 0)]]
        else:
            segments = [[((x - x0) * MM / w if w else 0.0, (y1 - y) * MM / h if h else 0.0) for x, y in controls] for controls in it["segments"]]
            segments += [segments[0]] if it["closed"] else []
        for i, controls in enumerate(segments, 1):
            x, y = controls[-1]
            point = dict(X=float(x), Y=float(y))
            if len(controls) == 3:
                point.update(A=controls[0][0], B=controls[0][1], C=controls[1][0], D=controls[1][1])
            out += f"<Row T='{'RelMoveTo' if i == 1 else 'RelCubBezTo' if len(controls) == 3 else 'RelLineTo'}' IX='{i}'>{cells(**point)}</Row>"
        return out + "</Section>"

    @staticmethod
    def label(it, w: float, h: float) -> tuple[str, str]:
        """Return the cells of the text block, and its character formats with the text."""
        label, tw, th = it["label"], w, h
        size, angle = label.get("size", 8.0), math.radians(label.get("rot", 0))
        if angle:
            tw, th = h, w
        if it["kind"] != "text":
            tw = max(tw, (SPARE * label_width(it["text"], size, label.get("bold", False)) + 2) * MM)
        layout = cells(TxtPinX=(w / 2, "Width*0.5"), TxtPinY=(h / 2, "Height*0.5"), TxtWidth=tw, TxtHeight=th, TxtLocPinX=(tw / 2, "TxtWidth*0.5"),
                       TxtLocPinY=(th / 2, "TxtHeight*0.5"), TxtAngle=angle, LeftMargin=0, RightMargin=0, TopMargin=0, BottomMargin=0, VerticalAlign=1)
        formats = text = ""
        for i, (part, bold, italic, pos) in enumerate(runs(it["text"], label.get("bold", False))):
            points = max(size, 1.5 * MIN_SCRIPT + 0.2) if pos else size  # Visio draws subscripts at about two thirds of the size
            formats += f"<Row IX='{i}'>" + cells(Font="Times New Roman", Color=label.get("color", BLACK), Style=bold + 2 * italic, Case=0, Pos=pos, FontScale=1,
                                                 Size=points * PT, AsianFont="Times New Roman", LangID="en-US") + "</Row>"
            text += f"<cp IX='{i}'/>{escape(part)}"
        align = cells(HorzAlign={"c": 1, "l": 0, "r": 2}[it.get("anchor", "c")], SpLine=-1.05)
        return layout, f"<Section N='Character'>{formats}</Section><Section N='Paragraph'><Row IX='0'>{align}</Row></Section><Text><pp IX='0'/>{text}</Text>"


# ---------------------------------------------------------------- Visio package, see the specification MS-VSDX
def visio_parts(diagram: Diagram) -> dict[str, str]:
    w, h = (diagram.width + 2 * diagram.margin) * MM, (diagram.height + 2 * diagram.margin) * MM
    main = ("xmlns='http://schemas.microsoft.com/office/visio/2012/main' xmlns:r='http://schemas.openxmlformats.org/officeDocument/2006/relationships' xml:space='preserve'")
    package = "http://schemas.openxmlformats.org/package/2006"
    visio = "http://schemas.microsoft.com/visio/2010/relationships"

    def relations(*targets) -> str:
        items = "".join(f"<Relationship Id='rId{i}' Type='{kind}' Target='{target}'/>" for i, (kind, target) in enumerate(targets, 1))
        return f"<Relationships xmlns='{package}/relationships'>{items}</Relationships>"

    page_cells = cells(PageWidth=w, PageHeight=h, ShdwOffsetX=0.118, ShdwOffsetY=-0.118, PageScale=MM, DrawingScale=MM, DrawingSizeType=3, DrawingScaleType=0, InhibitSnap=0,
                       UIVisibility=0, DrawingResizeType=2, PageLeftMargin=0, PageRightMargin=0, PageTopMargin=0, PageBottomMargin=0, PrintPageOrientation=2)
    types = {"/visio/document.xml": "vnd.ms-visio.drawing.main", "/visio/pages/pages.xml": "vnd.ms-visio.pages", "/visio/pages/page1.xml": "vnd.ms-visio.page",
             "/docProps/core.xml": "vnd.openxmlformats-package.core-properties"}
    return {
        "[Content_Types].xml": f"<Types xmlns='{package}/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/>"
            "<Default Extension='xml' ContentType='application/xml'/>" + "".join(f"<Override PartName='{part}' ContentType='application/{kind}+xml'/>" for part, kind in types.items()) + "</Types>",
        "_rels/.rels": relations((f"{visio}/document", "visio/document.xml"), (f"{package}/relationships/metadata/core-properties", "docProps/core.xml")),
        "docProps/core.xml": f"<cp:coreProperties xmlns:cp='{package}/metadata/core-properties' xmlns:dc='http://purl.org/dc/elements/1.1/'><dc:title>{escape(diagram.title)}</dc:title></cp:coreProperties>",
        "visio/document.xml": f"<VisioDocument {main}>{DOCUMENT}</VisioDocument>",
        "visio/_rels/document.xml.rels": relations((f"{visio}/pages", "pages/pages.xml")),
        "visio/pages/pages.xml": f"<Pages {main}><Page ID='0' NameU='Page-1' Name='Page-1' ViewScale='-1' ViewCenterX='{w / 2:.6g}' ViewCenterY='{h / 2:.6g}'>"
            f"<PageSheet LineStyle='0' FillStyle='0' TextStyle='0'>{page_cells}</PageSheet><Rel r:id='rId1'/></Page></Pages>",
        "visio/pages/_rels/pages.xml.rels": relations((f"{visio}/page", "page1.xml")),
        "visio/pages/page1.xml": f"<PageContents {main}><Shapes>{VisioPage(diagram).xml()}</Shapes></PageContents>",
    }


def _document() -> str:
    """Settings, font and default style sheets that every Visio document has."""
    zeros = """HideForApply LineColor Rounding BeginArrow EndArrow LineCap LineColorTrans CompoundType FillBkgnd ShdwForegnd ShdwPattern FillForegndTrans FillBkgndTrans
        ShdwForegndTrans ShapeShdwType ShapeShdwOffsetX ShapeShdwOffsetY ShapeShdwObliqueAngle ShapeShdwBlur ShapeShdwShow LeftMargin RightMargin TopMargin BottomMargin
        TextBkgnd TextDirection TextBkgndTrans LockWidth LockHeight LockMoveX LockMoveY LockAspect LockDelete LockBegin LockEnd LockRotate LockCrop LockVtxEdit LockTextEdit
        LockFormat LockGroup LockCalcWH LockSelect LockCustProp NoObjHandles NonPrinting NoCtlHandles NoAlignBox UpdateAlignBox HideText DynFeedback GlueType WalkPreference
        ObjType IsDropSource NoLiveDynamics LocalizeMerge NoProofing Calendar IsDropTarget DontMoveChildren ShapePermeableX ShapePermeableY ShapePermeablePlace ShapeFixedCode
        ShapePlowCode ShapeRouteStyle ConFixedCode ConLineJumpCode ConLineJumpStyle ConLineJumpDirX ConLineJumpDirY""".split()
    base = cells(EnableLineProps=1, EnableFillProps=1, EnableTextProps=1, LineWeight=0.75 * PT, LinePattern=1, BeginArrowSize=2, EndArrowSize=2, FillForegnd=1, FillPattern=1,
                 ShapeShdwScaleFactor=1, VerticalAlign=1, DefaultTabStop=0.5, LangID="en-US", DropOnPageScale=1, SelectMode=1, DisplayMode=2, IsSnapTarget=1, IsTextEditTarget=1,
                 **dict.fromkeys(zeros, 0))
    character = cells(Font="Times New Roman", Color=0, Style=0, Case=0, Pos=0, FontScale=1, Size=8 * PT, DblUnderline=0, Overline=0, Strikethru=0, DoubleStrikethrough=0,
                      Letterspace=0, ColorTrans=0, AsianFont="Times New Roman", ComplexScriptFont="Times New Roman", ComplexScriptSize=-1, LangID="en-US")
    paragraph = cells(IndFirst=0, IndLeft=0, IndRight=0, SpLine=-1.2, SpBefore=0, SpAfter=0, HorzAlign=1, Bullet=0, BulletStr="", BulletFont=0, BulletFontSize=-1,
                      TextPosAfterBullet=0, Flags=0)
    sheet = "<StyleSheet ID='{0}' NameU='{1}' Name='{1}' IsCustomNameU='1' IsCustomName='1'{2}>{3}</StyleSheet>"
    styles = sheet.format(0, "No Style", "", f"{base}<Section N='Character'><Row IX='0'>{character}</Row></Section><Section N='Paragraph'><Row IX='0'>{paragraph}</Row></Section>"
                          "<Section N='Tabs'><Row IX='0'/></Section>")
    for i, name in enumerate(("Text Only", "None", "Normal", "Guide"), 1):
        styles += sheet.format(i, name, " LineStyle='0' FillStyle='0' TextStyle='0'", cells(EnableLineProps=1, EnableFillProps=1, EnableTextProps=1, HideForApply=0))
    return ("<DocumentSettings TopPage='0' DefaultTextStyle='3' DefaultLineStyle='3' DefaultFillStyle='3' DefaultGuideStyle='4'><GlueSettings>9</GlueSettings>"
            "<SnapSettings>295</SnapSettings><SnapExtensions>34</SnapExtensions><SnapAngles/><DynamicGridEnabled>1</DynamicGridEnabled><ProtectStyles>0</ProtectStyles>"
            "<ProtectShapes>0</ProtectShapes><ProtectMasters>0</ProtectMasters><ProtectBkgnds>0</ProtectBkgnds></DocumentSettings>"
            "<Colors><ColorEntry IX='0' RGB='#000000'/><ColorEntry IX='1' RGB='#FFFFFF'/></Colors>"
            "<FaceNames><FaceName NameU='Times New Roman' UnicodeRanges='-536859905 -1073711037 9 0' CharSets='1073742335 -65536' Panose='2 2 6 3 5 4 5 2 3 4' Flags='325'/></FaceNames>"
            f"<StyleSheets>{styles}</StyleSheets><DocumentSheet NameU='TheDoc' LineStyle='0' FillStyle='0' TextStyle='0'>{cells(OutputFormat=0, LockPreview=0)}</DocumentSheet>")


DOCUMENT = _document()
