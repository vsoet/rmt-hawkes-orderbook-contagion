"""Render the six-page working note from aggregate results; no market tape is embedded."""
from pathlib import Path
from html import escape
import json
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle
from render_summary import NAMES

s=json.loads(Path('data/derived/study/summary.json').read_text())
n=json.loads(Path('data/derived/study/native.json').read_text())
p=s['pooled']; best=min(p,key=lambda k:p[k]['net_rms_bps'])
sky=colors.HexColor('#0c6068'); navy=colors.HexColor('#142943')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='LabelX',fontSize=10,leading=13,textColor=sky,spaceAfter=12,fontName='Helvetica-Bold'))
styles.add(ParagraphStyle(name='BodyX',fontSize=11,leading=16,textColor=navy,spaceAfter=12,fontName='Helvetica'))
styles.add(ParagraphStyle(name='CoverX',fontSize=33,leading=36,textColor=navy,spaceAfter=18,fontName='Helvetica-Bold'))
styles.add(ParagraphStyle(name='HeadX',fontSize=23,leading=27,textColor=navy,spaceAfter=14,fontName='Helvetica-Bold'))
elements=[]
def page(label,head,body,first=False):
    if not first:elements.append(PageBreak())
    elements.extend([Paragraph(label,styles['LabelX']),Paragraph(head,styles['CoverX' if first else 'HeadX'])])
    for text in body:elements.append(Paragraph(text,styles['BodyX']))
def table(rows,widths):
    t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#ecf3f5'),colors.white]),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7)]))
    elements.extend([t,Spacer(1,14)])
page('WORKING NOTE  /  ZERO-COST RECORDED MARKET STUDY','Covariance cleaning<br/>and execution excitation',[
    'Victor Soetens | RMT + Hawkes Order-Book Contagion',
    'We compare covariance estimates and long-only minimum-variance weights on seven nonconsecutive Nasdaq opening windows. The question is whether a fitted execution-history signal adds value beyond covariance cleaning and a simple activity gate.',
    f"The locked scoring pass retains {s['n_symbols']} instruments and {p['sample']['intervals']} common five-second intervals across two held-out days. {escape(NAMES[best])} has the lowest pooled net RMS on this sample. No result is evidence of market-wide contagion, positive alpha, or live execution quality.",
    'This is a reduced, single-venue companion study, not the originally proposed 25-session macro benchmark. Public artifacts do not include order messages, quotes, derived timestamps, or fitted market model weights.'
],True)
page('01 / DATA AND LEAKAGE','Recorded, but deliberately narrow',[
    'Source: the seven binary payloads linked from Nasdaq’s Historical TotalView-ITCH sample directory. Dates visible only as checksum sidecars are not observations. We use fixed 09:30–09:35 Eastern windows, and replay from the beginning of each file before scoring this interval.',
    'Use a 3/2/2 chronological fold split. The January 2019 development date belongs to training. Remove names only using observed training coverage. Fix the validation search space, chronological boundaries and evaluation costs before reading held-out metric results.',
    'ITCH records are length-prefixed. Reconstruct displayed queues by order reference; additions, executions, cancellations, deletions and replacements update sizes. Quotes at a decision edge exclude messages stamped exactly there. Confirm the start-of-market marker and coverage of the selected end time.',
    'Use the changed-order-state clock as a freshness proxy. Discard locked, crossed, one-sided, halted and stale marks rather than transforming them into zero price returns. Only Nasdaq liquidity is visible.'
])
page('02 / SPECTRAL METHODS','Clean in correlation units',[
    'Form sample log-midquote covariance on 60 one-second intervals. Normalize by sample standard deviations, estimate correlation, then restore volatility units. Raw sample and Ledoit–Wolf act as reference estimators.',
    'Marchenko–Pastur clipping pools eigenvalues within the ideal unit-variance bulk and preserves their sum; its interpretation assumes a noise model that need not fit real, asynchronous markets. The RIE is a finite-window plug-in using a regularized Stieltjes transform and a trace normalization. Validation selects the positive smoothing bandwidth.',
    'To preserve positive semidefiniteness the gate adds a nonnegative rank-one correction along the top sample correlation direction, never an arbitrary entry-by-entry blend. Null-space floors are explicit.',
    'The off-diagonal dependence captured here is predictive structure in a short sample. It is not a direct test of contagion causality or an independence test for the MP bulk.'
])
page('03 / EXCITATION AND EXECUTION','A causal gate, not a moving branching radius',[
    'Compute visible-execution counts in one-second bins. The binned model fits a nonnegative cross-excitation matrix to exponentially decayed history under a Poisson objective with ridge regularization. This approximates exponential Hawkes dynamics but is not an exact point-process likelihood.',
    'Hold fitted parameters fixed. The branching radius does not vary tick by tick; the excess intensity does. Thresholds come from training signal quantiles. The comparison with raw decayed execution activity asks whether the fitted cross-excitation matrix adds anything beyond busy-market conditions.',
    'Every five seconds calculate a constrained allocation from the preceding 60 returns and current holdings. Model fills at the next second, then score the five-second holding return. Cost equals execution half-spread plus a fixed 0.10 bp per unit of absolute weight traded. Allocate long-only, cap each name at 15%, and use a quadratic turnover proxy.',
    'The mark model cannot estimate queue position, fills at depth, cross-venue routing, or market impact. All strategies use the same simulated small-fill assumption.'
])
page('04 / HELD-OUT FINDINGS','Paired net risk and cost',[
    'Unannualized basis points over five-second intervals. Expected shortfall describes the worst one percent of pooled modeled net intervals, not an independently measured trading loss distribution.'
])
rows=[['Estimator','Gross RMS','Net RMS','Total costs','99% ES']]
for k,name in NAMES.items():
    rows.append([name.replace('–','-'),*[f'{p[k][f]:.3f}' for f in ('gross_rms_bps','net_rms_bps','total_cost_bps','es_99_bps')]])
table(rows,[148,67,67,77,70])
d=100*(p['hawkes']['net_rms_bps']/p['rie']['net_rms_bps']-1)
y=100*(p['hawkes']['net_rms_bps']/p['activity']['net_rms_bps']-1)
elements.append(Paragraph(f'Hawkes net RMS changed by {d:+.2f}% versus RIE and {y:+.2f}% versus the activity gate; each 99% ES averages only {p["hawkes"]["tail_count"]} intervals. Do not infer a repeatable advantage from two dates.',styles['BodyX']))
page('05 / ENGINEERING AND REPRODUCTION','An auditable engineering baseline',[
    f"The 30-name C++17 benchmark uses {n['n_steps']} synthetic updates. It exercises covariance, intensity arithmetic, smoothed spectral cleaning and projection under the Eigen runtime malloc guard. Full-loop median {n['all_us'][0]:.2f} us and p99 {n['all_us'][2]:.2f} us did not meet the 50 us target. The rolling covariance absolute error against full recomputation is {n['rolling_cov_abs_error']:.2e}. No complete Python/native real-data parity is claimed.",
    'The public site includes a stylized, synthetic eigenvalue illustration rather than an unauthorized timestamped historical replay. For local reproduction obtain the original free inputs, rerun the parsers, and compare the study checksums.',
    'References: Nasdaq TotalView-ITCH 5.0 specification and sample FAQ; the repository’s mathematical notes and executable protocol. See docs/FREE_OPENING_METHODS.md for commands and scope guardrails.',
    'Completion boundary: the no-cost opening comparison and engineering benchmark are reproducible. A 25-day real-data holdout, full native production parity, and licensed interactive market replay remain separate work.'
])
def foot(canvas, doc):
    canvas.setFillColor(sky);canvas.setFont('Helvetica',9)
    canvas.drawString(doc.leftMargin,.48*inch,'RMT + Hawkes | Recorded opening-window study')
    canvas.drawRightString(doc.pagesize[0]-doc.rightMargin,.48*inch,str(doc.page))
pdf=SimpleDocTemplate('docs/technical-note.pdf',author='Victor Soetens',title='RMT and Hawkes on the Nasdaq opening book',topMargin=.7*inch,bottomMargin=.7*inch)
pdf.build(elements,onFirstPage=foot,onLaterPages=foot)
