"""Stream official Nasdaq ITCH gzip ranges into a causal 1-second panel.

The source starts at byte zero so orders placed before the study window exist
in the replay. The compressed input need not fit on disk. No data are uploaded.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from free_download import BASE
from itch_pilot import LENGTHS, ntime
from open_panel import panel


class ArchiveRanges(io.RawIOBase):
    def __init__(self, day, size, prefix=None, name=None, chunk=32 << 20, prefetch=3, cache=None):
        super().__init__()
        yy, mm, dd = day.split('-')
        self.url = BASE + (name or f'{mm}{dd}{yy}.NASDAQ_ITCH50.gz')
        self.size, self.chunk, self.prefetch = size, chunk, prefetch
        self.prefix = prefix.open('rb') if prefix and prefix.is_file() else None
        self.pos = self.next_submit = 0
        self.buffer = memoryview(b'')
        self.jobs = {}
        self.pool = ThreadPoolExecutor(max_workers=prefetch)
        self.digest = hashlib.sha256()
        self.cache = cache
        if cache is not None:
            cache.mkdir(parents=True,exist_ok=True)

    def readable(self):
        return True

    def _range(self, a, b):
        key = None if self.cache is None else self.cache / f'{a}-{b}-{self.size}.range'
        if key and key.is_file():
            saved=key.read_bytes()
            if len(saved)==b-a+1:
                return saved
            key.unlink()
        if key and shutil.disk_usage(key.parent).free < (600 << 20):
            raise OSError('Not enough disk space for an interrupted range checkpoint')
        for attempt in range(4):
            with tempfile.TemporaryDirectory(prefix='rhoc-range-') as temp:
                header_path = Path(temp) / 'headers'
                p = subprocess.run(
                    ['curl', '-fSs', '--max-time', '110', '--range', f'{a}-{b}',
                     '--max-filesize', str(b-a+1), '-D', str(header_path), self.url],
                    capture_output=True,
                )
                headers = (header_path.read_text(errors='replace') if header_path.exists() else '')
                headers += '\n' + p.stderr.decode(errors='replace')
            if (p.returncode == 0 and len(p.stdout) == b-a+1 and
                    re.search(rf'^content-range:\s*bytes {a}-{b}/{self.size}\s*$', headers, re.I | re.M)):
                if key:
                    tmp=key.with_suffix('.part')
                    tmp.write_bytes(p.stdout)
                    tmp.replace(key)
                return p.stdout
            if attempt < 3:
                time.sleep(1.5**attempt)
        raise IOError(f'Nasdaq range {a}-{b}/{self.size} unavailable: {headers[-240:]}')

    def _fill(self):
        if self.prefix:
            buf = self.prefix.read(self.chunk)
            if buf:
                return buf
            self.prefix.close()
            self.prefix = None
            self.next_submit = self.pos
        while len(self.jobs) < self.prefetch and self.next_submit < self.size:
            a = self.next_submit
            self.next_submit = min(a+self.chunk, self.size)
            self.jobs[a] = self.pool.submit(self._range, a, self.next_submit-1)
        if self.pos == self.size:
            return b''
        return self.jobs.pop(self.pos).result()

    def readinto(self, dst):
        if not self.buffer:
            self.buffer = memoryview(self._fill())
        n = min(len(dst), len(self.buffer))
        dst[:n] = self.buffer[:n]
        self.digest.update(memoryview(dst)[:n])
        self.pos += n
        self.buffer = self.buffer[n:]
        return n

    def close(self):
        if not self.closed:
            self.pool.shutdown(wait=True, cancel_futures=True)
            if self.prefix:
                self.prefix.close()
        super().close()


def streamed_frames(g):
    while h := g.read(2):
        if len(h) != 2:
            raise EOFError('partial frame header')
        n = int.from_bytes(h, 'big')
        if not 11 <= n <= 512:
            raise ValueError(f'invalid frame length {n}')
        r = g.read(n)
        if len(r) != n:
            raise EOFError('partial message')
        typ = r[:1]
        if typ in LENGTHS and n != LENGTHS[typ]:
            raise ValueError(f'wrong frame length for {typ!r}')
        yield r


def run_day(cfg, day, raw, out, prefetch, cache):
    print(day, 'start', flush=True)
    p = raw / (day+'.prefix.gz')
    tmp = None if cache is None else cache/day
    with ArchiveRanges(day, cfg['archive_bytes'][day], p, name=cfg.get('archive_names',{}).get(day),
                       prefetch=prefetch, cache=tmp) as source:
        with io.BufferedReader(source, buffer_size=1 << 20) as bf, gzip.GzipFile(fileobj=bf) as g:
            if cfg.get('fast_frame_scan'):
                from itch_scan import SelectedFrames
                records = SelectedFrames(g,cfg)
            else:
                records = streamed_frames(g)
            result=panel(cfg, day, raw, out, records, source)
    if tmp:
        for path in tmp.iterdir():
            if path.is_file() and re.fullmatch(r'\d+-\d+-\d+\.(range|part)',path.name):
                path.unlink()
        if not any(tmp.iterdir()):
            tmp.rmdir()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/free_session_data.json'))
    p.add_argument('--raw', type=Path, default=Path('data/raw'))
    p.add_argument('--out', type=Path, default=Path('data/derived/session'))
    p.add_argument('--workers', type=int, default=7)
    p.add_argument('--prefetch', type=int, default=3)
    p.add_argument('--days', nargs='+')
    p.add_argument('--cache', type=Path, help='Private range checkpoints; each completed day is cleaned')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--fast', action='store_true', help='Use optional tested Numba frame scanner')
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    cfg['fast_frame_scan'] = a.fast
    if a.smoke:
        cfg.update(opening=['09:30:00','09:35:00'], require_market_close=False, replay_progress_seconds=0)
        if a.out == Path('data/derived/session'):
            a.out = Path('data/derived/session_smoke')
    if not a.smoke and ntime(cfg['opening'][1]) != ntime('16:00:00'):
        p.error('full replay requires 16:00 ET end')
    a.out.mkdir(parents=True, exist_ok=True)
    days = a.days or (cfg['heldout'] + cfg['train'] + cfg['validation'])
    bad = False
    with ProcessPoolExecutor(a.workers) as pool:
        pending = {pool.submit(run_day, cfg, d, a.raw, a.out, a.prefetch, a.cache):d for d in days
                   if not (a.out/(d+'.audit.json')).is_file()}
        for f in as_completed(pending):
            try:
                print(f.result(),flush=True)
            except Exception as e:
                print(pending[f], repr(e), flush=True)
                bad = True
    return int(bad)


if __name__ == '__main__':
    raise SystemExit(main())
