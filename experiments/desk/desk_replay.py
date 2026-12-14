"""Desk-style hedge replay primitives; no live broker integration."""
from dataclasses import dataclass
import math
from bisect import bisect_left


@dataclass(frozen=True)
class Quote:
    time_ns: int
    bid: float
    ask: float
    bid_shares: int
    ask_shares: int

    def __post_init__(self):
        if not (math.isfinite(self.bid) and math.isfinite(self.ask)
                and 0 < self.bid <= self.ask
                and min(self.bid_shares, self.ask_shares) >= 0):
            raise ValueError("invalid quote")

    @property
    def mid(self):
        return (self.bid + self.ask) / 2


class Tape:
    """Use only quotes strictly before an edge, even if the edge is a fill time."""
    def __init__(self, quotes):
        self.quotes = tuple(quotes)
        self.times = tuple(q.time_ns for q in self.quotes)
        if any(a > b for a, b in zip(self.times, self.times[1:])):
            raise ValueError("quotes must be ordered")

    def prior(self, edge_ns, max_age_ns):
        if max_age_ns <= 0:
            raise ValueError("max_age_ns must be positive")
        i = bisect_left(self.times, edge_ns) - 1
        if i < 0 or edge_ns - self.times[i] > max_age_ns:
            return None
        return self.quotes[i]


@dataclass(frozen=True)
class Fill:
    shares: int
    rejected: int
    price: float | None
    fees: float
    cost: float


def execute(order, quote, *, depth=1.0, spread=1.0, fee_bps=0.1):
    """Immediate-or-cancel, top of book only; no queue or causal impact claim."""
    if not isinstance(order, int):
        raise TypeError("submit whole shares")
    if not (math.isfinite(depth) and 0 <= depth <= 1
            and math.isfinite(spread) and spread >= 0
            and math.isfinite(fee_bps) and fee_bps >= 0):
        raise ValueError("invalid execution assumptions")
    if quote is None or not order:
        return Fill(0, order, None, 0.0, 0.0)
    side = 1 if order > 0 else -1
    displayed = quote.ask_shares if side > 0 else quote.bid_shares
    shares = side * min(abs(order), int(depth * displayed))
    if not shares:
        return Fill(0, order, None, 0.0, 0.0)
    price = quote.mid + side * spread * (quote.ask - quote.bid) / 2
    if price <= 0:
        raise ValueError("stress implies nonpositive fill price")
    fees = abs(shares) * price * fee_bps * 1e-4
    return Fill(shares, order - shares, price, fees,
                shares * (price - quote.mid) + fees)


@dataclass
class Position:
    """Single-name cash ledger. The caller is responsible for exposure limits."""
    cash: float = 0.0
    shares: int = 0

    def value(self, mid):
        return self.cash + self.shares * mid

    def apply(self, fill, mid):
        if not fill.shares:
            return
        before = self.value(mid)
        cash = self.cash - fill.shares * fill.price - fill.fees
        shares = self.shares + fill.shares
        if not math.isclose(cash + shares * mid, before - fill.cost,
                            rel_tol=1e-10, abs_tol=1e-8):
            raise ArithmeticError("wealth and execution cost did not reconcile")
        self.cash, self.shares = cash, shares


def fractional_es(losses, confidence):
    """Weighted empirical worst-tail mean with fractional boundary mass."""
    if not 0 <= confidence < 1:
        raise ValueError("confidence must be in [0,1)")
    values = sorted(losses, reverse=True)
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("a finite, nonempty loss sample is required")
    mass = len(values) * (1 - confidence)
    whole = min(int(mass), len(values))
    total = math.fsum(values[:whole])
    if whole < len(values):
        total += (mass - whole) * values[whole]
    return total / mass
