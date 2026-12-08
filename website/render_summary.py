"""Generate public presentation from local aggregate model scores only."""
from pathlib import Path
import argparse,json,html
NAMES=dict(equal='Equal-weight',sample='Sample covariance',lw='Ledoit–Wolf',mp='MP clipping',rie='Stieltjes RIE',activity='Activity + RIE',hawkes='Hawkes + RIE')
TEMPLATE="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="Reproducible zero-cost Nasdaq opening study on market covariance cleaning and a binned Hawkes signal."><title>RMT + Hawkes | Opening-window study</title>
<style>
:root{color-scheme:dark;--bg:#0b1420;--fg:#eaf2fa;--mut:#b7cadd;--sky:#8eebed;--panel:#142536;--edge:#375269;--warn:#ffca9f}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:1rem/1.58 system-ui,sans-serif}main{max-width:1060px;margin:auto;padding:24px clamp(16px,4vw,42px) 70px}nav,.actions{display:flex;gap:12px 22px;flex-wrap:wrap}a{color:var(--sky);text-underline-offset:3px}a:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--warn);outline-offset:4px}h1{font-size:clamp(2.4rem,7vw,4.75rem);line-height:1.02;letter-spacing:-.05em;margin:.3em 0}h2{font-size:clamp(1.5rem,3.5vw,2.6rem);line-height:1.16;margin:.3em 0 .5em}.overline{font-size:.8rem;letter-spacing:.13em;text-transform:uppercase;color:var(--sky);font-weight:650}header,section{margin:32px 0 45px}p{color:var(--mut)}.note{background:#25201d;border-left:3px solid var(--warn);padding:12px 15px;color:#ffe1c9;border-radius:5px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.panel{border-radius:10px;background:var(--panel);border:1px solid var(--edge);padding:15px}.num{font-size:1.75rem;font-weight:730;letter-spacing:-.03em}.table-wrap{overflow:auto;border:1px solid var(--edge);border-radius:8px}.table-wrap table{border-collapse:collapse;width:100%;min-width:555px;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:10px 11px;border-bottom:1px solid var(--edge)}thead th{color:var(--sky)}caption{text-align:left;padding:8px 11px;color:var(--mut)}.actions a{padding:8px 12px;border:1px solid var(--edge);border-radius:8px}.ghost{margin-top:16px}label{display:block;margin:8px 0}.sub{font-size:.88rem}footer{border-top:1px solid var(--edge);padding-top:15px;color:var(--mut)}svg{width:100%;display:block}
@media(max-width:620px){.grid{grid-template-columns:1fr}}
</style></head><body><main>
<nav aria-label="Research navigation"><a href="#results">Results</a><a href="#method">Methods</a><a href="session-explorer.html">Session explorer</a><a href="#demo">Synthetic visual</a><a href="https://github.com/vsoet/rmt-hawkes-orderbook-contagion">Code</a></nav>
<header><div class="overline">Quantitative microstructure · Offline research</div>
<h1>RMT + Hawkes on the Nasdaq opening book</h1><p>Does a causal execution-intensity signal improve risk estimates from high-dimensional covariance cleaning? A locked comparison on the free official sample archive.</p>
@@SESSION_HERO@@
<div class="note">Seven nonconsecutive sample dates, not the 25-session macro study. This is a single Nasdaq venue, not the consolidated book or a live trading strategy.</div>
<div class="actions ghost"><a href="#results">Inspect opening results</a><a href="session-explorer.html">Explore session diagnostics</a><a href="technical-note.pdf">Working note (PDF)</a><a href="FREE_OPENING_METHODS.md">Reproduction protocol</a><a href="opening-summary.json">Aggregate results (JSON)</a></div></header>
<section id="results"><div class="overline">01 / Recorded samples</div><h2>Held-out comparison</h2>
<div class="grid"><div class="panel"><div class="num">@@P@@</div> names retained on training coverage</div><div class="panel"><div class="num">@@N@@</div> paired held-out five-second intervals</div><div class="panel"><div class="num">@@BEST@@</div> lowest net RMS on these two dates</div></div>
<p>@@TAKE@@</p>
<div class="table-wrap" tabindex="0" role="region" aria-label="Scroll benchmark results table"><table><caption>Pooled holdout; risk and cost in basis points. Lower RMS is better.</caption>
<thead><tr><th scope="col">Estimator</th><th scope="col">Gross RMS</th><th scope="col">Net RMS</th><th scope="col">Total costs</th><th scope="col">99% ES</th></tr></thead><tbody>@@ROWS@@</tbody></table></div>
<p>@@REGIME@@</p>
<p>99% expected shortfall averages only @@TAIL@@ worst net intervals per method. The numbers describe this sample, not demonstrated market-wide tail protection. No individual quote, market record, trained parameter vector, or timestamped return series is hosted here.</p>
</section>
<section id="method"><div class="overline">02 / Reproducibility</div><h2>How the comparison was made</h2>
<div class="grid"><div class="panel"><h3>3 / 2 / 2 dates</h3><p>Chronological train, validation, and holdout. Replay 09:30–09:35 Eastern. Use one-second returns, a 60-second covariance window, and causal training-only symbol screening.</p></div>
<div class="panel"><h3>Frozen excitation</h3><p>A binned exponential-history Poisson fit estimates excitation. Its branching radius is fixed; the current intensity varies. A simple activity gate is the comparator.</p></div>
<div class="panel"><h3>Lagged, costed marks</h3><p>Long-only minimum-variance allocation, 15% per name. One-second execution lag, half-spread, and turnover fee. No order-queue or market impact model.</p></div></div>
<p>Benchmarked separately on a synthetic native fixture (30 names): <strong>@@NATIVE@@ µs</strong> median and <strong>@@P99@@ µs</strong> p99, above the 50 µs target. Eigen runtime allocation guard covers the tested kernels only, not an exchange-to-action pipeline. <a href="FREE_OPENING_METHODS.md">Read the full protocol and commands</a>.</p></section>
<section id="session-diagnostics"><div class="overline">03 / Recorded session diagnostics</div><h2>The risk–turnover trade-off</h2>
<p>Explore aggregated replay results by covariance-window ratio, excitation bucket, and turnover budget. The diagnostics use held-out groups, not an individual quote or return timeline.</p>
@@SESSION@@
<div class="actions"><a href="session-explorer.html">Open the aggregate explorer</a></div></section>
<section id="demo"><div class="overline">04 / Educational visual</div><h2>What bulk clipping does</h2>
<p>This is a stylized spectrum, <strong>not market data</strong>. Adjust the ratio of names to observations and toggle clipping. The colored band is the ideal unit-variance Marchenko–Pastur bulk; the outlier is kept.</p>
<div class="panel">
<label for="q">Aspect ratio q: <output id="readout" for="q">0.50</output></label><input id="q" type="range" min="0.2" max="0.8" step="0.01" value="0.5">
<label for="mode"><input id="mode" type="checkbox"> Show the trace-preserving clipped bulk</label>
<svg id="chart" viewBox="0 0 680 190" role="img" aria-label="Stylized elevation of eigenvalues relative to the Marchenko-Pastur bulk"></svg>
<p id="edges" class="sub" aria-live="polite"></p></div></section>
<footer>Research only. No raw or reconstructible exchange data redistributed. <a href="https://classic.nasdaqtrader.com/Content/TechnicalSupport/FAQs/ITCH_FAQ.pdf#page=4">Official Nasdaq sample reference</a>.</footer>
</main><script>
const q=document.querySelector('#q'),mode=document.querySelector('#mode'),out=document.querySelector('#edges'),svg=document.querySelector('#chart'),readout=document.querySelector('#readout');
const sample=Array.from({length:15},(_,i)=>.18+Math.pow(i/14,1.7)*2.12).concat(3.65);
function plot(){
 const f=+q.value,r=Math.sqrt(f),l=(1-r)**2,h=(1+r)**2, inside=sample.filter(x=>x>=l&&x<=h);
 const mean=inside.reduce((a,b)=>a+b,0)/inside.length;
 const x=v=>34+v*154;
 const vals=sample.map(v=>mode.checked&&v>=l&&v<=h?mean:v);
 svg.innerHTML='<rect x="'+x(l)+'" y="18" width="'+(x(h)-x(l))+'" height="125" rx="4" fill="#264d66"/><path d="M34 145H654" stroke="#b7cadd"/>'+[0,1,2,3,4].map(t=>'<text x="'+x(t)+'" y="172" text-anchor="middle" fill="#b7cadd" font-size="16">'+t+'</text>').join('')+vals.map((v,i)=>'<circle cx="'+x(v)+'" cy="'+(36+(i%5)*22)+'" r="5" fill="'+(sample[i]>h?'#ffca9f':'#8eebed')+'"/>').join('');
 readout.value=f.toFixed(2);out.textContent='Ideal bulk: '+l.toFixed(3)+' to '+h.toFixed(3)+'. '+inside.length+' of '+sample.length+' stylized values lie inside it.';
}
q.addEventListener('input',plot);mode.addEventListener('input',plot);plot();
</script></body></html>"""
def publish(s,native,dst,session=None):
    p=s['pooled']; best=min(p,key=lambda a:p[a]['net_rms_bps'])
    delta=100*(p['hawkes']['net_rms_bps']/p['rie']['net_rms_bps']-1)
    dg=100*(p['hawkes']['net_rms_bps']/p['activity']['net_rms_bps']-1)
    take=(f"The Hawkes gate changed pooled net RMS by {delta:+.2f}% versus plain RIE and {dg:+.2f}% versus the simpler activity gate. "
          "One narrow, two-date comparison cannot establish a stable advantage.")
    rows=''.join(f"<tr><th scope='row'>{name}</th>"+''.join(f"<td>{p[k][m]:.2f}</td>" for m in ('gross_rms_bps','net_rms_bps','total_cost_bps','es_99_bps'))+"</tr>" for k,name in NAMES.items())
    g=s['regimes']
    regime=' '.join(f"{label}: {g[k]['hawkes']['intervals']} intervals, net RMS {g[k]['hawkes']['net_rms_bps']:.2f} bps for Hawkes versus {g[k]['rie']['net_rms_bps']:.2f} for plain RIE." for k,label in (('calm','Calm'),('high_excitation','High excitation')) if 'hawkes' in g[k])
    t=dict(REGIME=regime,P=s['n_symbols'],N=p['hawkes']['intervals'],BEST=NAMES[best],TAKE=take,ROWS=rows,TAIL=p['hawkes']['tail_count'],
           NATIVE=f"{native['all_us'][0]:.2f}",P99=f"{native['all_us'][2]:.2f}")
    t['SESSION']=''
    t['SESSION_HERO']=''
    if session is not None:
        assert not session['pilot']
        r=session['fixed_penalty_comparison']
        dd=r['directional']['pooled']['net_rms_bps']
        rr=r['rie']['pooled']['net_rms_bps']
        t['SESSION_HERO']=(f'<div class="panel"><strong>Latest: full-session directional replay.</strong> '
                           f'{session["sample_intervals"]:,} paired held-out observations. '
                           '<a href="session-results.html">See the results</a> · '
                           '<a href="session-explorer.html">Explore the cost frontier</a>.</div>')
        t['SESSION']=(f"<p><strong>{session['sample_intervals']:,} paired five-second observations</strong> from "
                      f"09:35–16:00 ET. At the same spread penalty, directional Hawkes + RIE recorded "
                      f"{dd:.3f} bp net RMS versus {rr:.3f} bp for plain RIE.</p>"
                      '<p><a href="session-results.html">Full-session results</a> · '
                      '<a href="FREE_SESSION_METHODS.md">Methods</a> · '
                      '<a href="SESSION_DATA.md">Data and replay</a></p>')
    page=TEMPLATE
    for k,v in t.items():page=page.replace('@@'+k+'@@',str(v))
    assert '@@' not in page
    (dst/'index.html').write_text(page)
    # Fixed small allowlist of aggregate metrics: do not copy any local audit, model or input.
    z={k:s[k] for k in ('scope','n_symbols','n_days','interval_seconds','window','ratio','pooled','regimes')}
    z['native_synthetic']=native
    (dst/'opening-summary.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('data/derived/study'));p.add_argument('--out',type=Path,default=Path('docs'))
    p.add_argument('--session',type=Path)
    a=p.parse_args()
    publish(json.loads((a.data/'summary.json').read_text()),json.loads((a.data/'native.json').read_text()),a.out,
            json.loads(a.session.read_text()) if a.session else None)
