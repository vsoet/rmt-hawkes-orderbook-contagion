"""Render a public readout from already-aggregated session summaries."""
import argparse
import json
import html
import re
from pathlib import Path


def fmt(x, digits=3):
    return f'{x:,.{digits}f}'


def comparison(title, data):
    text = [f'### {title}', '',
            '| Method | Spread multiplier | Net RMS (bp) | 99% ES (bp) | Scored costs (bp) | Mean turnover |',
            '|---|---:|---:|---:|---:|---:|']
    for value in sorted(data.values(), key=lambda a:a['pooled']['net_rms_bps']):
        m=value['pooled']
        penalty=value.get('penalty')
        param='Legacy quadratic' if penalty is None else f'{penalty:g}'
        text.append(f"| {value['method']} | {param} | {fmt(m['net_rms_bps'])} | "
                    f"{fmt(m['es_99_bps'])} | {fmt(m['total_cost_bps'])} | {fmt(m['turnover_pct'])}% |")
    return '\n'.join(text)+'\n\n'


def render(s, native=None, parity=None):
    assert not s['pilot']
    n=s['sample_intervals']
    heldout=s['heldout_dates']
    m=s['selected']
    fixed=s['fixed_penalty_comparison']
    base=fixed['rie']['pooled']
    directional=fixed['directional']['pooled']
    strength=s['fixed_spread_penalty']
    high=s['total_high_excitation']
    leader=min((v for k,v in m.items() if not k.endswith('_l2')),key=lambda v:v['pooled']['net_rms_bps'])
    scales=s['stress_counts']
    text=f"""# Nasdaq session extension: results

The original archive was replayed from **09:35–16:00 ET** using **{s['n_symbols']} names** and the same chronological split. This produced **{n:,}** paired five-second observations across **{len(heldout)}** primary held-out sessions ({', '.join(heldout)}). The highest training-defined excitation quartile contains **{high:,}** holdout observations. Pooled 99% expected shortfall uses **{base['tail_count']}** scored observations per primary comparison; adjacent intervals are dependent and do not increase the number of held-out days.

- **Lowest net RMS among validation-selected policies:** {leader['method']}, {fmt(leader['pooled']['net_rms_bps'])} bp.
- **Paired comparison at identical spread multiplier {strength:g}:** directional Hawkes + RIE {fmt(directional['net_rms_bps'])} bp versus plain RIE {fmt(base['net_rms_bps'])} bp. Corresponding pooled expected shortfall: {fmt(directional['es_99_bps'])} versus {fmt(base['es_99_bps'])} bp.
- **What the model can identify:** using signed changes at the best quote, plus printable executions, tests whether directional excitation is informative in these particular tapes. It does not establish exogenous order-flow toxicity or a causal effect on market-wide correlation.

[Aggregate explorer](session-explorer.html) · [Replay inputs and provenance](SESSION_DATA.md) · [Study methods](FREE_SESSION_METHODS.md) · [Machine-readable aggregate results](session-summary.json)

{comparison('Primary holdout: validation-selected L1 policies and legacy controls',m)}
### Matched days, identical spread multiplier

| Date | Paired intervals | RIE net RMS (bp) | Directional Hawkes + RIE net RMS (bp) |
|---|---:|---:|---:|
"""
    r=fixed
    for d in heldout:
        a,b=r['rie']['daily'][d],r['directional']['daily'][d]
        text+=f"| {d} | {a['intervals']:,} | {fmt(a['net_rms_bps'])} | {fmt(b['net_rms_bps'])} |\n"
    text+="\nExcitation bins, from lowest to highest: "+', '.join(f'{v:,}' for v in scales)+".\n"
    top_a=r['rie']['top_training_quartile']
    top_b=r['directional']['top_training_quartile']
    if top_a and top_b:
        text+=(f"\nAt spread multiplier {strength:g} in the highest excitation quartile, directional Hawkes + RIE "
               f"recorded {fmt(top_b['net_rms_bps'])} bp net RMS versus {fmt(top_a['net_rms_bps'])} bp "
               f"for RIE, on {top_a['intervals']:,} paired intervals. Expected shortfall here uses "
               f"{top_a['tail_count']} intervals per policy.\n")
    supplemental=s.get('supplementary')
    if supplemental:
        sr=supplemental['results']
        names=('rie','directional')
        a,b=[sr.get(k+'_fixed',sr[k])['pooled'] for k in names]
        text+=(f"\n### Later replication (not pooled with the primary study)\n\n"
               f"On {', '.join(supplemental['dates'])}, the already frozen policies at a common spread "
               f"multiplier of {s['fixed_spread_penalty']:g} scored {a['intervals']:,} paired observations. "
               f"Directional Hawkes + RIE recorded {fmt(b['net_rms_bps'])} bp net RMS versus "
               f"{fmt(a['net_rms_bps'])} bp for plain RIE. Stationarity and cross-market transfer "
               "were not established.\n")
    else:
        text+="\n### Later replication\n\nTwo separately designated 2021 sessions are pending and are not included in the primary figures.\n"
    text+="\n[Session coverage and source checks](session-replay-audit.json).\n"
    if native is not None:
        before=native['baseline']['all_us'][0]
        after=native['optimized']['all_us'][0]
        passed=native['latency_gate']['pass_gate']
        text+=(f"\n### Native C++ and Python interface\n\nIn matched, allocation-guarded synthetic runs, "
               f"native median improved from {fmt(before)} to {fmt(after)} µs. "
               f"The strict 45 µs target {'passed' if passed else 'did not pass'}. This timing excludes the Python "
               "binding and directional model; VM scheduling affected tail timings. "
               "[Native benchmark](session-native-timing.json).\n")
    if parity:
        for p in parity:
            text+=(f"\nOn {p['covariance_windows']:,} recorded opening-study windows of width {p['window']} seconds across "
                   f"{p['n_sessions']} sessions, matched native-vs-Python maximum weight differences "
                   f"were {p['quadratic_weight_abs']:.3g} (quadratic) and {p['l1_weight_abs']:.3g} "
                   "(L1). This is kernel/allocator parity from matched holdings; full-session and whole-strategy native parity are not verified.\n")
    return text


def render_html(source):
    """Render only the headings, paragraphs, links and tables this report emits."""
    def inline(text):
        text=html.escape(text)
        text=re.sub(r'\[([^]]+)\]\(([a-zA-Z.][a-zA-Z0-9._-]*)\)',r'<a href="\2">\1</a>',text)
        return re.sub(r'\*\*([^*]+)\*\*',r'<strong>\1</strong>',text)
    lines=iter(source.splitlines())
    sections=[]
    for line in lines:
        if not line:
            continue
        if line.startswith('| '):
            headers=[c.strip() for c in line.strip('|').split('|')]
            next(lines)  # Markdown alignment row
            table=['<div class="scroll" tabindex="0" role="region" aria-label="Scroll results table"><table><thead><tr>']
            table.extend(f'<th scope="col">{inline(c)}</th>' for c in headers)
            table.append('</tr></thead><tbody>')
            for row in lines:
                if not row.startswith('| '):
                    break
                cells=[c.strip() for c in row.strip('|').split('|')]
                table.append('<tr><th scope="row">'+inline(cells[0])+'</th>'+
                             ''.join(f'<td>{inline(c)}</td>' for c in cells[1:])+'</tr>')
            table.append('</tbody></table></div>')
            sections.append(''.join(table))
        elif line.startswith('#'):
            label,txt=line.split(' ',1)
            level=1 if len(label)==1 else 2
            sections.append(f'<h{level}>{inline(txt)}</h{level}>')
        else:
            sections.append('<p>'+inline(line.removeprefix('- '))+'</p>')
    return """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Full-session results | RMT + Hawkes</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#0b1420;color:#eaf2fa;font:1rem/1.6 system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:24px clamp(16px,4vw,40px) 50px}a{color:#8eebed;text-underline-offset:3px}
nav{display:flex;gap:15px;flex-wrap:wrap}a:focus-visible,.scroll:focus-visible{outline:2px solid #ffca9f;outline-offset:4px}
h1{font-size:clamp(2rem,5vw,3.6rem);letter-spacing:-.045em;line-height:1.1}p{color:#b7cadd}strong{color:#eaf2fa}
.scroll{overflow:auto;border:1px solid #375269;border-radius:10px}
table{border-collapse:collapse;min-width:620px;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:10px 12px;text-align:left;border-bottom:1px solid #375269}thead{color:#8eebed}tr:nth-child(2n){background:#142536}
</style></head><body><main>
<nav><a href="./">Project overview</a><a href="session-explorer.html">Interactive explorer</a>
<a href="https://github.com/vsoet/rmt-hawkes-orderbook-contagion/blob/main/docs/FREE_SESSION_METHODS.md">Methods in GitHub</a></nav>
"""+'\n'.join(sections)+"</main></body></html>\n"


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary',type=Path)
    p.add_argument('--out',type=Path,default=Path('docs/SESSION_RESULTS.md'))
    p.add_argument('--native',type=Path)
    p.add_argument('--parity',type=Path,nargs='*',default=[])
    a=p.parse_args()
    def load(path):
        return json.loads(path.read_text('utf-8'))
    report=render(load(a.summary),load(a.native) if a.native else None,[load(path) for path in a.parity])
    a.out.write_text(report,'utf-8')
    (a.out.parent/'session-results.html').write_text(render_html(report),'utf-8')
