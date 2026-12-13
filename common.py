"""Shared data loading, feature construction, loss functions and test statistics.

  * Target: next-day realised variance (Parkinson 1980 range estimator),
    identical for every model.
  * No winsorising and no full-sample scaling; any scaling is fitted on the
    training window of each re-estimation.
  * Chronological split: train < VAL_START <= validation < TEST_START <= test.
    Hyperparameters are chosen on the validation period only.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

ASSETS = {"BTC": "coin_Bitcoin.csv", "ETH": "coin_Ethereum.csv", "BNB": "coin_BinanceCoin.csv"}
# BTC volume is recorded as zero before late Dec 2013, so BTC starts in 2014.
START = {"BTC": "2014-01-01", "ETH": None, "BNB": None}
VAL_START = pd.Timestamp("2019-01-01")
TEST_START = pd.Timestamp("2020-01-01")
REFIT_EVERY = 63          # trading days between re-estimations in the test period
LN2x4 = 4.0 * np.log(2.0)

FEATURES = ["lrv_d", "lrv_w", "lrv_m", "ret", "absret", "dlv", "lvrel"]
SEQ_FEATURES = ["lrv_d", "ret", "dlv"]


def load(sym: str) -> pd.DataFrame:
    """Load a CoinMarketCap-style CSV (Date, High, Low, Open, Close, Volume)."""
    d = pd.read_csv(DATA / ASSETS[sym])
    d.columns = [c.strip().capitalize() for c in d.columns]
    d["Date"] = pd.to_datetime(d["Date"]).dt.normalize()
    d = d.sort_values("Date").drop_duplicates("Date").set_index("Date")
    if START[sym]:
        d = d.loc[START[sym]:]
    d = d[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    assert len(full) == len(d), f"{sym}: calendar gaps present"

    out = pd.DataFrame(index=d.index)
    out["ret"] = np.log(d["Close"]).diff()
    rv = np.log(d["High"] / d["Low"]) ** 2 / LN2x4
    floor = rv[rv > 0].min() / 2.0          # one BTC day has High == Low
    out["rv"] = rv.clip(lower=floor)
    out["r2"] = out["ret"] ** 2
    lv = np.log(d["Volume"] + 1.0)
    # Features dated t, all known at the close of day t
    out["lrv_d"] = np.log(out["rv"])
    out["lrv_w"] = np.log(out["rv"].rolling(5).mean())
    out["lrv_m"] = np.log(out["rv"].rolling(22).mean())
    out["rv_d"] = out["rv"]
    out["rv_w"] = out["rv"].rolling(5).mean()
    out["rv_m"] = out["rv"].rolling(22).mean()
    out["absret"] = out["ret"].abs()
    out["dlv"] = lv.diff()
    out["lvrel"] = lv - lv.rolling(22).mean()
    # Targets for day t+1 (forecast made at close of t)
    out["y_rv"] = out["rv"].shift(-1)
    out["y_r2"] = out["r2"].shift(-1)
    out["y_ret"] = out["ret"].shift(-1)
    out["target_date"] = out.index + pd.Timedelta(days=1)
    out = out.iloc[22:]                      # warm-up for 22-day windows
    return out


def blocks(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp | None, every: int):
    """Yield (origin_index_list) blocks of forecast origins whose target date is in [start, end)."""
    td = df["target_date"]
    mask = (td >= start) & (td < end if end is not None else td.notna()) & df["y_rv"].notna()
    idx = df.index[mask]
    for i in range(0, len(idx), every):
        yield idx[i:i + every]


# ------------------------------------------------------------------ losses
def qlike(y, h):
    y = np.asarray(y, float); h = np.asarray(h, float)
    return y / h - np.log(y / h) - 1.0


def qlike_r2(y, h):
    """Patton (2011) robust QLIKE form usable when the proxy can be zero."""
    y = np.asarray(y, float); h = np.asarray(h, float)
    return np.log(h) + y / h


def se(y, h):
    return (np.asarray(y, float) - np.asarray(h, float)) ** 2


def mz_r2(y, h):
    """Mincer-Zarnowitz R^2 of y on a constant and h."""
    y = np.asarray(y, float); h = np.asarray(h, float)
    c = np.corrcoef(y, h)[0, 1]
    return c ** 2


def dm_test(l1, l2, h=1):
    """Diebold-Mariano with Harvey-Leybourne-Newbold small-sample correction.
    d = l1 - l2; negative statistic => model 1 has lower loss."""
    from scipy import stats
    d = np.asarray(l1) - np.asarray(l2)
    n = len(d)
    dbar = d.mean()
    lag = int(np.floor(n ** (1 / 3)))           # Newey-West bandwidth
    gamma0 = np.var(d, ddof=0)
    lrv = gamma0
    for k in range(1, lag + 1):
        g = np.cov(d[k:], d[:-k], ddof=0)[0, 1]
        lrv += 2 * (1 - k / (lag + 1)) * g
    stat = dbar / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return stat, p


# ------------------------------------------------------------------ VaR backtests
def kupiec(hits, alpha):
    from scipy import stats
    n = len(hits); x = int(np.sum(hits))
    pi = x / n
    if x == 0:
        lr = -2 * (n * np.log(1 - alpha))
    elif x == n:
        lr = -2 * (n * np.log(alpha))
    else:
        lr = -2 * ((n - x) * np.log(1 - alpha) + x * np.log(alpha)
                   - (n - x) * np.log(1 - pi) - x * np.log(pi))
    return lr, stats.chi2.sf(lr, 1)


def christoffersen(hits, alpha):
    """Independence and conditional-coverage LR tests (Christoffersen 1998)."""
    from scipy import stats
    h = np.asarray(hits, int)
    a, b = h[:-1], h[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    def ll(p, k0, k1):
        p = min(max(p, 1e-12), 1 - 1e-12)
        return k0 * np.log(1 - p) + k1 * np.log(p)
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr_ind = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    lr_uc, _ = kupiec(h, alpha)
    lr_cc = lr_uc + lr_ind
    return lr_ind, stats.chi2.sf(lr_ind, 1), lr_cc, stats.chi2.sf(lr_cc, 2)
