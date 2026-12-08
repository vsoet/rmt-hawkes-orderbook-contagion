import gzip
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'python/rhoc/data'))
from itch_pilot import ntime
from open_panel import panel
from session_archive import ArchiveRanges, streamed_frames


def frame(typ, t, payload=b'', locate=1):
    raw=typ + locate.to_bytes(2,'big') + b'\0\0' + t.to_bytes(6,'big') + payload
    return len(raw).to_bytes(2,'big') + raw


def order(t, key, side, qty, price):
    payload=key.to_bytes(8,'big') + side + qty.to_bytes(4,'big') + b'TEST    ' + price.to_bytes(4,'big')
    return frame(b'A',t,payload)


def execute(t,key,qty):
    return frame(b'E',t,key.to_bytes(8,'big')+qty.to_bytes(4,'big')+bytes(8))


class ArchiveTests(unittest.TestCase):
    def test_range_order_and_exact_hash_with_existing_prefix(self):
        data=bytes(range(199))*31
        class MemoryRanges(ArchiveRanges):
            def _range(self,a,b):
                return data[a:b+1]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'prefix'
            p.write_bytes(data[:507])
            with MemoryRanges('2020-01-30',len(data),p,chunk=239) as reader:
                with io.BufferedReader(reader,buffer_size=101) as b:
                    self.assertEqual(b.read(321) + b.read(),data)
                    self.assertEqual(reader.pos,len(data))
                    self.assertEqual(reader.digest.hexdigest(),hashlib.sha256(data).hexdigest())

    def test_frame_error(self):
        with self.assertRaises(EOFError):
            list(streamed_frames(io.BytesIO(b'\x00\x0cS\x00')))
        with self.assertRaises(ValueError):
            list(streamed_frames(io.BytesIO(b'\x00\x0dS'+bytes(12))))

    def test_trailing_edge_directions_and_market_close(self):
        t=ntime('15:59:58')
        data=b''.join([
            frame(b'S',ntime('09:30:00'),b'Q'),
            frame(b'R',t-10,b'TEST    '+bytes(20)),
            frame(b'H',t-9,b'TEST    T'+bytes(5)),
            order(t-8,1,b'B',100,99),order(t-7,2,b'S',100,101),
            execute(t+1,2,30),execute(t+2,1,40),
            order(t+10**9,3,b'B',60,100),  # exactly at edge: belongs to next bin
            frame(b'S',t+2*10**9,b'M'),
        ])
        cfg=dict(symbols=['TEST'],opening=['15:59:58','16:00:00'],quote_max_age_seconds=30,
                 directional=True,require_market_close=True)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            p=root/'2019-01-30.prefix.gz'
            p.write_bytes(gzip.compress(data))
            panel(cfg,'2019-01-30',root,root)
            with np.load(root/'2019-01-30.npz') as z:
                np.testing.assert_array_equal(z['ofi_pos'][:,0],[30,60])
                np.testing.assert_array_equal(z['ofi_neg'][:,0],[40,0])
                np.testing.assert_array_equal(z['ofi'][:,0],[-10,60])
                np.testing.assert_array_equal(z['ofi_up_count'][:,0],[1,1])
                np.testing.assert_array_equal(z['ofi_down_count'][:,0],[1,0])
                np.testing.assert_array_equal(z['exec_buy'][:,0],[1,0])
                np.testing.assert_array_equal(z['exec_sell'][:,0],[1,0])
                np.testing.assert_array_equal(z['quote'][:,0,0],[100,100.5])
            self.assertEqual(json.loads((root/'2019-01-30.audit.json').read_text())['system'],{'M':1,'Q':1})
            p.write_bytes(gzip.compress(data[:-14]))
            with self.assertRaisesRegex(RuntimeError,'coverage'):
                panel(cfg,'2019-01-30',root,root)


if __name__=='__main__':
    unittest.main()
