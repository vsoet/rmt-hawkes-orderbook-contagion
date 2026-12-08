import gzip,struct,tempfile,unittest
from pathlib import Path
from python.rhoc.data.itch_pilot import frames,Book,ntime

class PilotTests(unittest.TestCase):
    def test_depth_and_priority(self):
        a=Book()
        a.add(1,'B',20,101);a.add(2,'B',30,100);a.add(3,'B',15,101);a.add(4,'S',10,104)
        self.assertEqual(a.quote('B'),(101,35));a.take(1,5);self.assertEqual(a.quote('B'),(101,30));a.take(1);a.take(3)
        self.assertEqual(a.quote('B'),(100,30));self.assertEqual(a.quote('S'),(104,10))
        with self.assertRaises(ValueError):a.take(30)
    def test_prefix_requires_opt_in(self):
        raw=b'S'+b'\x00'*10+b'O'
        compressed=gzip.compress(struct.pack('>H',len(raw))+raw)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'input.gz';p.write_bytes(compressed[:-8])
            with self.assertRaises(EOFError):list(frames(p,False,{}))
            info={};self.assertEqual(list(frames(p,True,info)),[raw]);self.assertTrue(info['incomplete_gzip_prefix'])
    def test_timestamp(self):
        self.assertEqual(ntime('09:30:00'),34200000000000)
        with self.assertRaises(ValueError):ntime('09:62:00')
