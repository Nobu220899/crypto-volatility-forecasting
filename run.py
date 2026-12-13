"""Stage 1: hyper-parameter tuning and ablations on the validation year (2019).
Stage 2: walk-forward evaluation on the test period (2020-01-01 to end).
Usage:  python run.py tune | test | all
"""
import sys, json, itertools, time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from common import *
from models import CLASSIC
from nn import f_rnn

SEEDS = [0, 1, 2, 3, 4]
TUNE_SEEDS = [0, 1, 2]
RF_GRID = [dict(max_depth=d, min_samples_leaf=l) for d in (4, 8, 16) for l in (5, 20)]
LGB_GRID = [dict(num_leaves=n, n_estimators=e) for n in (7, 15, 31) for e in (150, 400)]
NN_GRID = [dict(seq_len=L, dropout=d, batch=b) for L in (10, 22, 60) for d in (0.0, 0.2) for b in (32, 64)]
FEATSETS = {"logRV only": ["lrv_d"], "logRV + return": ["lrv_d", "ret"],
            "logRV + return + volume": ["lrv_d", "ret", "dlv"]}

DFS = {s: load(s) for s in ASSETS}


def split_val(df):
    tr = df.index[df.target_date < VAL_START]
    blk = df.index[(df.target_date >= VAL_START) & (df.target_date < TEST_START)]
    return tr, blk


def _nn_job(args):
    sym, cell, cfg, seed, tr, blk, tag = args
    df = DFS[sym]
    p = f_rnn(df, tr, blk, cell=cell, seed=seed, **cfg)
    return sym, cell, json.dumps(cfg, sort_keys=True), seed, tag, p


def val_score(df, blk, p):
    y = df.loc[blk, "y_rv"]
    return qlike(y, p.loc[blk]).mean(), se(y, p.loc[blk]).mean()


def tune():
    rows, sel, valfc = [], {}, []
    for sym, df in DFS.items():
        tr, blk = split_val(df)
        sel[sym] = {}
        for name, f in CLASSIC.items():
            grid = RF_GRID if name == "RF" else LGB_GRID if name == "LightGBM" else [{}]
            best = None
            for cfg in grid:
                p = f(df, tr, blk, **cfg)
                q, m = val_score(df, blk, p)
                rows.append(dict(asset=sym, model=name, cfg=json.dumps(cfg, sort_keys=True), seed=0, qlike=q, mse=m))
                if best is None or q < best[0]:
                    best = (q, cfg, p)
            sel[sym][name] = best[1]
            valfc.append(pd.DataFrame(dict(asset=sym, model=name, seed=0, origin=blk,
                                           target_date=df.loc[blk, "target_date"].values,
                                           fc=best[2].loc[blk].values)))
            print(sym, name, best[1], f"val QLIKE {best[0]:.3f}", flush=True)
    # neural nets: grid x seeds
    jobs = [(sym, cell, cfg, s, *split_val(DFS[sym]), "grid")
            for sym in DFS for cell in ("LSTM", "GRU") for cfg in NN_GRID for s in TUNE_SEEDS]
    t = time.time()
    with Pool(2) as pool:
        res = pool.map(_nn_job, jobs, chunksize=1)
    print(f"NN grid done in {time.time()-t:.0f}s", flush=True)
    for sym, cell, cfg, seed, tag, p in res:
        df = DFS[sym]; _, blk = split_val(df)
        q, m = val_score(df, blk, p)
        rows.append(dict(asset=sym, model=cell, cfg=cfg, seed=seed, qlike=q, mse=m, epochs=p.attrs["epochs"]))
    tun = pd.DataFrame(rows)
    for sym in DFS:
        for cell in ("LSTM", "GRU"):
            t_ = tun[(tun.asset == sym) & (tun.model == cell)].groupby("cfg").qlike.mean()
            sel[sym][cell] = json.loads(t_.idxmin())
            print(sym, cell, sel[sym][cell], f"val QLIKE {t_.min():.3f}", flush=True)
    # feature ablation at selected config, and 5-seed validation forecasts for VaR calibration
    jobs = []
    for sym in DFS:
        tr, blk = split_val(DFS[sym])
        for cell in ("LSTM", "GRU"):
            for s in SEEDS:
                jobs.append((sym, cell, sel[sym][cell], s, tr, blk, "val"))
            for fname, fl in FEATSETS.items():
                for s in TUNE_SEEDS:
                    jobs.append((sym, cell, {**sel[sym][cell], "feats": fl}, s, tr, blk, "feat:" + fname))
    with Pool(2) as pool:
        res = pool.map(_nn_job, jobs, chunksize=1)
    for sym, cell, cfg, seed, tag, p in res:
        df = DFS[sym]; _, blk = split_val(df)
        if tag == "val":
            valfc.append(pd.DataFrame(dict(asset=sym, model=cell, seed=seed, origin=blk,
                                           target_date=df.loc[blk, "target_date"].values, fc=p.values)))
        else:
            q, m = val_score(df, blk, p)
            rows.append(dict(asset=sym, model=cell, cfg=tag, seed=seed, qlike=q, mse=m, epochs=p.attrs["epochs"]))
    pd.DataFrame(rows).to_csv(OUT / "tuning.csv", index=False)
    pd.concat(valfc).to_csv(OUT / "val_forecasts.csv", index=False)
    json.dump(sel, open(OUT / "selected.json", "w"), indent=1)


def test():
    sel = json.load(open(OUT / "selected.json"))
    fc, meta, jobs = [], [], []
    for sym, df in DFS.items():
        for blk in blocks(df, TEST_START, None, REFIT_EVERY):
            tr = df.index[df.target_date <= blk[0]]
            tr = tr[df.loc[tr, "y_rv"].notna()]
            for name, f in CLASSIC.items():
                p = f(df, tr, blk, **sel[sym][name]).loc[blk]
                fc.append(pd.DataFrame(dict(asset=sym, model=name, seed=0, origin=blk,
                                            target_date=df.loc[blk, "target_date"].values, fc=p.values)))
                if name == "ARIMA":
                    meta.append(dict(asset=sym, block=str(blk[0].date()), order=str(p.attrs.get("order"))))
                if name == "RF":
                    m = p.attrs["model"]
                    meta.append(dict(asset=sym, block=str(blk[0].date()), rf_importance=json.dumps(dict(zip(FEATURES, m.feature_importances_.round(4).tolist())))))
            for cell in ("LSTM", "GRU"):
                for s in SEEDS:
                    jobs.append((sym, cell, sel[sym][cell], s, tr, blk, "test"))
        print(sym, "classic done", flush=True)
    t = time.time()
    with Pool(2) as pool:
        res = pool.map(_nn_job, jobs, chunksize=1)
    print(f"NN test done in {time.time()-t:.0f}s", flush=True)
    for sym, cell, cfg, seed, tag, p in res:
        df = DFS[sym]
        fc.append(pd.DataFrame(dict(asset=sym, model=cell, seed=seed, origin=p.index,
                                    target_date=df.loc[p.index, "target_date"].values, fc=p.values)))
    pd.concat(fc).to_csv(OUT / "test_forecasts.csv", index=False)
    pd.DataFrame(meta).to_csv(OUT / "test_meta.csv", index=False)
    # one training history for the learning-curve figure (BTC, first test block)
    df = DFS["BTC"]; blk = next(blocks(df, TEST_START, None, REFIT_EVERY))
    tr = df.index[df.target_date <= blk[0]]; tr = tr[df.loc[tr, "y_rv"].notna()]
    hist = {}
    for cell in ("LSTM", "GRU"):
        p = f_rnn(df, tr, blk, cell=cell, seed=0, return_history=True, patience=100, max_epochs=100, **sel["BTC"][cell])
        hist[cell] = p.attrs["history"]
    json.dump(hist, open(OUT / "history.json", "w"))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("tune", "all"):
        tune()
    if stage in ("test", "all"):
        test()
