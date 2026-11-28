"""Build the fixed 11-page technical report from editable JSON content.

Usage: python scripts/build_report.py
Optional dependencies: requirements-report.txt. No training is started.
Figures are rebuilt from the two committed experiment JSON files first.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Flowable, Frame, Image, Paragraph, Spacer, Table, TableStyle
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
NAVY = colors.HexColor('#183247')
TEAL = colors.HexColor('#217f85')
INK = colors.HexColor('#233b4c')
MUTED = colors.HexColor('#5a6f7e')
LIGHT = colors.HexColor('#edf4f5')
LINE = colors.HexColor('#d6e1e7')
PAGE_W, PAGE_H = 612, 792
MARGIN = 49
WIDTH = PAGE_W - 2 * MARGIN


def register_fonts():
    """Embed available DejaVu fonts; use PDF base fonts as a portable fallback."""
    root = Path('/usr/share/fonts/truetype/dejavu')
    files = {'Body': 'DejaVuSans.ttf', 'BodyBold': 'DejaVuSans-Bold.ttf',
             'BodyItalic': 'DejaVuSans-Oblique.ttf',
             'BodyBoldItalic': 'DejaVuSans-BoldOblique.ttf',
             'Mono': 'DejaVuSansMono.ttf'}
    if all((root / name).exists() for name in files.values()):
        for name, file in files.items():
            pdfmetrics.registerFont(TTFont(name, str(root / file)))
        pdfmetrics.registerFontFamily('Body', normal='Body', bold='BodyBold',
                                      italic='BodyItalic', boldItalic='BodyBoldItalic')
        return 'Body', 'BodyBold', 'Mono'
    return 'Helvetica', 'Helvetica-Bold', 'Courier'


FONT, BOLD, MONO = register_fonts()
STYLES = {
    'p': ParagraphStyle('body', fontName=FONT, fontSize=9.6, leading=14.1,
                        textColor=INK, spaceAfter=8.3),
    'h2': ParagraphStyle('subhead', fontName=BOLD, fontSize=11.2, leading=14,
                         textColor=NAVY, spaceBefore=8, spaceAfter=6),
    'caption': ParagraphStyle('caption', fontName=FONT, fontSize=8, leading=11.3,
                              textColor=MUTED, spaceAfter=8),
    'small': ParagraphStyle('small', fontName=FONT, fontSize=8.6, leading=12.2,
                            textColor=INK, spaceAfter=7),
    'formula': ParagraphStyle('formula', fontName=FONT, fontSize=10.1, leading=16,
                              textColor=NAVY, alignment=TA_CENTER,
                              spaceBefore=3, spaceAfter=8),
    'code': ParagraphStyle('code', fontName=MONO, fontSize=7.5, leading=11,
                           textColor=NAVY, spaceAfter=0),
    'cell': ParagraphStyle('cell', fontName=FONT, fontSize=8.4, leading=11.6,
                           textColor=INK),
    'thead': ParagraphStyle('thead', fontName=BOLD, fontSize=8.3, leading=11.5,
                            textColor=colors.white),
    'ref': ParagraphStyle('reference', fontName=FONT, fontSize=8.1, leading=11.5,
                          textColor=INK, spaceAfter=8),
}


class Rule(Flowable):
    def __init__(self, height=7):
        Flowable.__init__(self)
        self.width, self.height = WIDTH, height
    def draw(self):
        self.canv.setStrokeColor(LINE)
        self.canv.line(0, self.height / 2, self.width, self.height / 2)


class StatStrip(Flowable):
    def __init__(self, values):
        Flowable.__init__(self)
        self.values, self.width, self.height = values, WIDTH, 76
    def draw(self):
        c = self.canv
        gap = 10
        w = (self.width - gap * (len(self.values) - 1)) / len(self.values)
        for i, pair in enumerate(self.values):
            x = i * (w + gap)
            c.setFillColor(LIGHT)
            c.roundRect(x, 8, w, 63, 4, fill=1, stroke=0)
            c.setFillColor(TEAL); c.setFont(BOLD, 21)
            c.drawString(x + 11, 42, pair[0])
            c.setFillColor(INK); c.setFont(FONT, 7.8)
            for n, line in enumerate(pair[1].split('\n')):
                c.drawString(x + 11, 27 - 11 * n, line)


class RetrievalDiagram(Flowable):
    def __init__(self):
        Flowable.__init__(self)
        self.width, self.height = WIDTH, 139
    def draw(self):
        c = self.canv
        def box(x, y, w, h, title, sub, dark=False):
            c.setFillColor(NAVY if dark else LIGHT)
            c.roundRect(x, y, w, h, 4, fill=1, stroke=0)
            c.setFillColor(colors.white if dark else INK)
            c.setFont(BOLD, 8.5); c.drawCentredString(x+w/2,y+h-16,title)
            c.setFont(FONT, 7.6); c.drawCentredString(x+w/2,y+10,sub)
        def arrow(x1,y1,x2,y2):
            c.setStrokeColor(TEAL); c.setFillColor(TEAL); c.setLineWidth(1.2)
            c.line(x1,y1,x2,y2)
            if abs(y2-y1)>abs(x2-x1):
                p=c.beginPath();p.moveTo(x2,y2);p.lineTo(x2-3,y2+5);p.lineTo(x2+3,y2+5);p.close()
            else:
                p=c.beginPath();p.moveTo(x2,y2);p.lineTo(x2-5,y2-3);p.lineTo(x2-5,y2+3);p.close()
            c.drawPath(p,fill=1,stroke=0)
        box(0,91,245,43,'Past positive history','Masked mean -> query MLP -> unit vector')
        box(269,91,245,43,'Warm catalog IDs','Item MLP -> cached unit vectors')
        arrow(122,91,122,76); arrow(391,91,391,76)
        c.setStrokeColor(TEAL);c.line(122,76,391,76)
        arrow(257,76,257,64)
        box(115,20,284,44,'Exact retrieval with complete seen-item mask',
            'Top 10 directly, or top 100 for optional reranking',True)


def block(item):
    kind = item['kind']
    if kind in STYLES:
        return [Paragraph(item['text'], STYLES[kind])]
    if kind == 'space':
        return [Spacer(1, item.get('height', 6))]
    if kind == 'rule':
        return [Rule()]
    if kind == 'stats':
        return [StatStrip(item['values'])]
    if kind == 'diagram':
        return [RetrievalDiagram()]
    if kind == 'note':
        p = Paragraph(item['text'], STYLES['small'])
        t = Table([[p]], colWidths=[WIDTH])
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),LIGHT),
                              ('BOX',(0,0),(-1,-1),0.5,LINE),
                              ('LEFTPADDING',(0,0),(-1,-1),11),
                              ('RIGHTPADDING',(0,0),(-1,-1),11),
                              ('TOPPADDING',(0,0),(-1,-1),9),
                              ('BOTTOMPADDING',(0,0),(-1,-1),3)]))
        return [t, Spacer(1, 9)]
    if kind == 'codebox':
        lines = '<br/>'.join(escape(line).replace(' ', '&#160;') for line in item['lines'])
        t = Table([[Paragraph(lines, STYLES['code'])]], colWidths=[WIDTH])
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),LIGHT),
                              ('LEFTPADDING',(0,0),(-1,-1),10),
                              ('RIGHTPADDING',(0,0),(-1,-1),10),
                              ('TOPPADDING',(0,0),(-1,-1),9),
                              ('BOTTOMPADDING',(0,0),(-1,-1),9)]))
        return [t, Spacer(1,9)]
    if kind == 'figure':
        file = ROOT / item['path']
        from PIL import Image as PILImage
        with PILImage.open(file) as im:
            w, h = im.size
        out = [Image(str(file), width=WIDTH, height=WIDTH*h/w)]
        if item.get('caption'):
            out.append(Paragraph(item['caption'], STYLES['caption']))
        return out
    if kind == 'table':
        rows = [[Paragraph(str(x), STYLES['thead'] if i == 0 else STYLES['cell'])
                 for x in row] for i, row in enumerate(item['rows'])]
        ratios = item.get('widths', [1]*len(rows[0]))
        widths = [WIDTH*r/sum(ratios) for r in ratios]
        t = Table(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
        style = [('BACKGROUND',(0,0),(-1,0),NAVY),
                 ('VALIGN',(0,0),(-1,-1),'TOP'),
                 ('LEFTPADDING',(0,0),(-1,-1),8),
                 ('RIGHTPADDING',(0,0),(-1,-1),8),
                 ('TOPPADDING',(0,0),(-1,-1),6),
                 ('BOTTOMPADDING',(0,0),(-1,-1),6),
                 ('LINEBELOW',(0,0),(-1,0),0.6,NAVY)]
        for row in range(1,len(rows)):
            if row % 2:
                style.append(('BACKGROUND',(0,row),(-1,row),colors.HexColor('#f1f5f7')))
            style.append(('LINEBELOW',(0,row),(-1,row),0.35,LINE))
        t.setStyle(TableStyle(style))
        return [t, Spacer(1,9)]
    raise ValueError(f'Unknown report block {kind}')


def draw_page(c, page, index, total, meta):
    c.saveState()
    c.setFillColor(TEAL); c.rect(MARGIN, PAGE_H-38, 29, 3, fill=1, stroke=0)
    c.setFont(FONT, 7.2); c.setFillColor(MUTED)
    c.drawString(MARGIN+37, PAGE_H-38, 'SHUBO SUN  /  TECHNICAL REPORT')
    c.drawRightString(PAGE_W-MARGIN, PAGE_H-38, 'NOVEMBER 2026')
    c.setStrokeColor(LINE);c.line(MARGIN,45,PAGE_W-MARGIN,45)
    c.setFont(FONT,7.2);c.setFillColor(MUTED)
    c.drawString(MARGIN,30,'NEURAL MOVIE RECOMMENDATION')
    c.drawRightString(PAGE_W-MARGIN,30,f'{index:02d} / {total:02d}')
    c.bookmarkPage(f'page{index}')
    c.addOutlineEntry(page['title'].replace('\n',' '),f'page{index}',level=0,closed=False)
    c.setFillColor(TEAL);c.setFont(BOLD,8.1)
    c.drawString(MARGIN,719,page['kicker'].upper())
    if index == 1:
        c.setFillColor(NAVY);c.setFont(BOLD,28)
        for j,line in enumerate(page['title'].split('\n')):
            c.drawString(MARGIN,680-36*j,line)
        c.setFont(FONT,10.1);c.setFillColor(MUTED)
        c.drawString(MARGIN,620,page['subtitle'])
        c.setFont(BOLD,9.8);c.setFillColor(INK)
        c.drawString(MARGIN,598,'Shubo Sun | University of Miami')
        c.setFont(FONT,8.1);c.setFillColor(MUTED)
        c.drawString(MARGIN,581,'November 28, 2026  |  Research prototype  |  Source snapshot 523fea6')
        top=563
    else:
        c.setFillColor(NAVY);c.setFont(BOLD,22)
        c.drawString(MARGIN,686,page['title'])
        c.setFont(FONT,9.1);c.setFillColor(MUTED)
        c.drawString(MARGIN,665,page['subtitle'])
        top=646
    flow=[]
    for item in page['blocks']:
        flow.extend(block(item))
    while flow and isinstance(flow[-1], Spacer):
        flow.pop()
    frame=Frame(MARGIN,58,WIDTH,top-58,leftPadding=0,rightPadding=0,
                topPadding=0,bottomPadding=0,showBoundary=0)
    frame.addFromList(flow,c)
    if flow:
        raise RuntimeError(f'Page {index} overflow: {len(flow)} flowables remain; first={flow[0]!r}')
    meta.append({'page':index,'title':page['title'],'body_bottom_y':round(frame._y,2),
                 'body_top_y':top,'available_bottom_y':58})
    c.restoreState();c.showPage()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'output/pdf/Neural_Movie_Recommendation_Technical_Report.pdf')
    parser.add_argument('--skip-figures',action='store_true')
    parser.add_argument('--layout-json',type=Path)
    args=parser.parse_args()
    if not args.skip_figures:
        subprocess.run([sys.executable,str(ROOT/'scripts/build_report_figures.py')],check=True)
    data=json.loads((ROOT/'docs/report/content.json').read_text())
    assert len(data['pages'])==11,'The report must contain exactly 11 planned pages'
    args.out.parent.mkdir(parents=True,exist_ok=True)
    c=Canvas(str(args.out),pagesize=(PAGE_W,PAGE_H),pageCompression=1)
    c.setTitle('Neural Movie Recommendation: Technical Report')
    c.setAuthor('Shubo Sun')
    c.setSubject('Two-tower retrieval, GRU ranking, distillation, chronological evaluation, and CPU inference')
    meta=[]
    for i,page in enumerate(data['pages'],1):
        draw_page(c,page,i,len(data['pages']),meta)
    c.save()
    reader=PdfReader(args.out)
    assert len(reader.pages)==11
    assert all(len(p.extract_text().strip())>400 for p in reader.pages)
    if args.layout_json:
        args.layout_json.parent.mkdir(parents=True,exist_ok=True)
        args.layout_json.write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({'pdf':str(args.out),'pages':len(reader.pages),
                      'bytes':args.out.stat().st_size,'layout':meta},indent=2))


if __name__=='__main__':
    main()
