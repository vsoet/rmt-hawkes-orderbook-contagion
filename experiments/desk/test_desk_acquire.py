import unittest
from datetime import datetime,timezone,timedelta
from urllib.parse import parse_qs,urlparse
from desk_acquire import pages

class Acquisition(unittest.TestCase):
    def test_only_old_sip_and_ordered_pages(self):
        calls=[]
        def get(url):
            calls.append(parse_qs(urlparse(url).query))
            k=len(calls)
            return {"trades":{"A":[{"t":f"2024-01-02T14:30:00.00000000{k}Z"}]},
                    "next_page_token":"page2" if k==1 else None}
        start=datetime(2024,1,2,14,30,tzinfo=timezone.utc)
        self.assertEqual(len(list(pages("trades",["A"],start,start+timedelta(minutes=30),
                                        get,pause=lambda _:None))),2)
        self.assertEqual(calls[-1]["feed"],["sip"])
        self.assertEqual(calls[-1]["page_token"],["page2"])
        with self.assertRaises(ValueError):
            list(pages("quotes",["A"],start,datetime.now(timezone.utc),get))
