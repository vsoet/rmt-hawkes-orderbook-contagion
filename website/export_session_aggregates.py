"""Validate and copy coarse research diagnostics; never accept model state or tape bins."""
import argparse
import json
from pathlib import Path

STAT = set("""intervals net_rms_bps gross_rms_bps total_cost_bps mean_cost_bps
turnover_pct mean_net_bps es_99_bps tail_count max_proximal_displacement
p95_proximal_displacement median_optimizer_iterations capped_solver_share
no_trade_signal_share""".split())
ROW = STAT | set("q p_over_t penalty method regime mp_bulk_fraction pareto".split())
SUMMARY=set("""n_symbols session_window_et interval_seconds train_dates validation_dates heldout_dates
sample_intervals total_high_excitation stress_counts primary_q realized_p_over_t scored_coverage
selected fixed_spread_penalty fixed_penalty_comparison fixed_spread_penalty_one hawkes
validation_penalties pilot supplementary""".split())
PRIVATE_NAMES=set("""models kernel coeff intercept intensity_gates stress_cuts mark_scale quote mid
bars edges timestamps time_ns ofi_pos ofi_neg events gross_returns tick returns weights
fitted_parameters positions covariance tape""".split())


def iterate(x, context=()):
    if isinstance(x, list):
        assert len(x) <= (1000 if context==('rows',) else 40), context
        for v in x:
            iterate(v, context)
    elif isinstance(x, dict):
        for k,v in x.items():
            if k in PRIVATE_NAMES:
                raise ValueError(f'Unexpected unaggregated field at {context+(k,)}')
            iterate(v, context+(k,))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores',type=Path,default=Path('data/derived/session-study'))
    p.add_argument('--archive',type=Path,default=Path('configs/free_session_data.json'))
    p.add_argument('--panels',type=Path,default=Path('data/derived/session'))
    p.add_argument('--out',type=Path,default=Path('docs'))
    a=p.parse_args()
    s,d=(load(a.scores/f'{name}.json') for name in ('summary','diagnostics'))
    if s.get('pilot',True) or s['session_window_et']!='09:35–16:00' or d['sample']['window_et']!='09:35–16:00':
        raise ValueError('Only measured full-session outputs may be made public')
    assert set(s) <= SUMMARY, set(s)-SUMMARY
    assert set(d)=={'schema_version','sample','regimes','rows','hawkes','notes'}
    for row in d['rows']:
        assert set(row)<=ROW, set(row)-ROW
        assert row['intervals']>=100
    for obj in (s,d):
        iterate(obj)
    assert d['sample']['intervals']==s['sample_intervals']
    assert sum(s['stress_counts'])==s['sample_intervals'] and s['sample_intervals']<=4620*len(s['heldout_dates'])
    dates=load(a.archive)
    records=[]
    for role in ('train','validation','heldout','supplemental'):
        for day in dates.get(role,[]):
            path=a.panels/(day+'.audit.json')
            if role=='supplemental' and not path.exists():
                continue
            z=load(path)
            assert z['day']==day and z['completed_seconds']==23100 and z['reached_end']
            assert z['system']['Q']==z['system']['M']==1
            records.append(dict(day=day,role=role,complete_seconds=z['completed_seconds'],
                                messages_through_close=z['total_messages'],compressed_bytes_read=z['bytes'],
                                compressed_prefix_sha256=z['sha256'],min_name_quote_seconds=min(z['eligible']),
                                open_and_close_markers_checked=True))
    write(a.out/'session-replay-audit.json',records)
    write(a.out/'session-summary.json',s)
    write(a.out/'session-diagnostics.json',d)


if __name__=='__main__':
    main()
