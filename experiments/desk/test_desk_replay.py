import unittest

from desk_replay import Position, Quote, Tape, execute, fractional_es


class DeskReplayTests(unittest.TestCase):
    def test_boundary_future_and_stale(self):
        q = Quote(10, 99, 101, 4, 5)
        for future in (Quote(15, 199, 201, 4, 5), Quote(15, 299, 301, 9, 1)):
            tape = Tape([q, future])
            self.assertEqual(tape.prior(15, 10), q)
            self.assertIsNone(tape.prior(15, 4))
            self.assertEqual(tape.prior(16, 10), future)

    def test_delayed_partial_fill_keeps_submitted_shares_and_cash(self):
        # Order quantity was frozen before observing this fill quote.
        q = Quote(200, 99, 101, 7, 10)
        pos = Position(cash=1000, shares=12)
        f = execute(-16, q, depth=0.5, fee_bps=0)
        self.assertEqual((f.shares, f.rejected, f.price, f.cost), (-3, -13, 99, 3))
        pos.apply(f, q.mid)
        self.assertEqual((pos.shares, pos.cash), (9, 1297))
        self.assertEqual(pos.value(q.mid), 2197)
        pos.apply(execute(-17, None), q.mid)
        self.assertEqual((pos.shares, pos.cash), (9, 1297))

    def test_buy_fee_and_zero_cost(self):
        q = Quote(20, 99, 101, 4, 5)
        f = execute(30, q)
        self.assertEqual(f.shares, 5)
        self.assertAlmostEqual(f.cost, 5.00505)
        z = execute(5, q, spread=0, fee_bps=0)
        self.assertEqual(z.cost, 0.0)

    def test_es_uses_fractional_mass(self):
        self.assertAlmostEqual(fractional_es([4, 3, 2, 1], 0.625), 11 / 3)
        self.assertEqual(fractional_es([4, 1], 0.0), 2.5)
        self.assertEqual(fractional_es([4, 1], 0.99), 4)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Quote(1, 102, 101, 3, 3)
        with self.assertRaises(ValueError):
            execute(5, None, depth=1.1)


if __name__ == "__main__":
    unittest.main()
