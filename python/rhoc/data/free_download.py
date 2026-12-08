"""Bounded, resumable no-account fetch of Nasdaq sample prefixes."""
from pathlib import Path
import concurrent.futures,json,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[3]
CFG=ROOT/'configs/free_opening_study.json'
RAW=ROOT/'data/raw'
BASE='https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/'
def fetch(day, cap):
    year,month,date=day.split('-')
    name=f'{month}{date}{year}.NASDAQ_ITCH50.gz'
    final=RAW/(day+'.prefix.gz')
    if final.exists():
        if final.stat().st_size!=cap:raise ValueError('wrong saved size')
        return day
    part=RAW/(day+'.downloading')
    for _ in range(20):
        start=part.stat().st_size if part.exists() else 0
        if start==cap:part.replace(final);return day
        end=min(start+32*1024*1024,cap)-1
        tmp=RAW/(day+'.chunk'); hdr=RAW/(day+'.headers')
        r=subprocess.run(['curl','--fail','--silent','--show-error','--max-time','75','--range',f'{start}-{end}','--max-filesize',str(end-start+1),'-D',str(hdr),'-o',str(tmp),BASE+name],capture_output=True)
        if r.returncode or not tmp.exists():continue
        h=hdr.read_text().lower()
        if not re.search(rf'content-range:\s*bytes {start}-{end}/\d+',h) or tmp.stat().st_size!=end-start+1:
            raise RuntimeError(f'bad partial response: {day}')
        with part.open('ab') as f, tmp.open('rb') as src:
            while b:=src.read(1048576):f.write(b)
        tmp.unlink()
        if end+1==cap:part.replace(final);return day
    raise RuntimeError(f'bounded attempt incomplete: {day}, resume safely')
if __name__=='__main__':
    RAW.mkdir(parents=True,exist_ok=True)
    c=json.loads(CFG.read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as p:
        q={p.submit(fetch,k,c['prefix_bytes']):k for k in c['train']+c['validation']+c['heldout']}
        errs={}
        for f in concurrent.futures.as_completed(q):
            try: print(f.result(), 'ready',flush=True)
            except Exception as e: errs[q[f]]=str(e); print(q[f],e,flush=True)
    if errs:sys.exit(1)
