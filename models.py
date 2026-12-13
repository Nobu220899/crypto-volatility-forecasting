"""Forecasting models. Every function receives the asset frame `df`, the list of
training origins (all origins whose target is observed by the first forecast
origin of the block) and the block of forecast origins, and returns a Series of
one-day-ahead variance forecasts indexed by origin. Nothing after the block's
first origin is used for estimation; within a block parameters stay fixed and
only the conditioning information is updated day by day."""
import warnings
import numpy as np
import pandas as pd
from common import FEATURES

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- benchmarks
def f_rw(df, tr, blk, **_):
    return df.loc[blk, "rv"]


def f_mean(df, tr, blk, **_):
    m = df.loc[tr, "y_rv"].mean()
    return pd.Series(m, index=blk)


def f_ewma(df, tr, blk, lam=0.94, **_):
    r2 = df["r2"].values
    s2 = np.empty_like(r2)
    s2[0] = np.nanmean(r2[:30])
    for t in range(1, len(r2)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * r2[t]     # sigma^2_{t+1|t}
    return pd.Series(s2, index=df.index).loc[blk]


# ---------------------------------------------------------------- GARCH family
def _garch(df, tr, blk, vol="GARCH", o=0):
    from arch import arch_model
    r = df["ret"].loc[:blk[-1]] * 100.0
    t0 = blk[0]
    pos0 = r.index.get_loc(t0)
    am = arch_model(r.reset_index(drop=True), mean="Zero", vol=vol, p=1, o=o, q=1,
                    dist="t", rescale=False)
    res = am.fit(last_obs=pos0 + 1, disp="off", options={"maxiter": 500})
    fc = res.forecast(horizon=1, start=pos0, reindex=False).variance.iloc[:, 0].values
    return pd.Series(fc / 1e4, index=r.index[pos0:])


def f_garch(df, tr, blk, **_):
    return _garch(df, tr, blk, "GARCH", 0)


def f_gjr(df, tr, blk, **_):
    return _garch(df, tr, blk, "GARCH", 1)


def f_egarch(df, tr, blk, **_):
    return _garch(df, tr, blk, "EGARCH", 1)


# ---------------------------------------------------------------- HAR-RV
def f_har(df, tr, blk, **_):
    import statsmodels.api as sm
    cols = ["rv_d", "rv_w", "rv_m"]
    X = sm.add_constant(df.loc[tr, cols]); y = df.loc[tr, "y_rv"]
    b = sm.OLS(y, X).fit().params
    p = sm.add_constant(df.loc[blk, cols], has_constant="add") @ b
    floor = df.loc[tr, "rv"].min()
    return p.clip(lower=floor)


# ---------------------------------------------------------------- ARIMA on log RV
def f_arima(df, tr, blk, **_):
    from statsmodels.tsa.arima.model import ARIMA
    s = df["lrv_d"].loc[:blk[-1]].reset_index(drop=True)
    pos0 = df.index.get_loc(blk[0]) - df.index.get_loc(df.index[0])
    train = s.iloc[:pos0 + 1]
    best = None
    for p in range(3):
        for q in range(3):
            try:
                m = ARIMA(train, order=(p, 0, q), trend="c").fit()
            except Exception:
                continue
            if best is None or m.aic < best.aic:
                best = m
    res = best.apply(s)
    pr = res.get_prediction(start=pos0 + 1, end=len(s)).predicted_mean.values
    s2 = best.params["sigma2"]
    out = pd.Series(np.exp(pr + 0.5 * s2), index=df.loc[blk[0]:blk[-1]].index)
    out.attrs["order"] = best.model.order
    return out


# ---------------------------------------------------------------- tree ensembles
def _tree(make, df, tr, blk):
    X = df.loc[tr, FEATURES].values; y = np.log(df.loc[tr, "y_rv"].values)
    n_h = max(int(0.1 * len(tr)), 30)
    m = make(); m.fit(X[:-n_h], y[:-n_h])
    smear = np.mean(np.exp(y[-n_h:] - m.predict(X[-n_h:])))   # Duan (1983)
    m = make(); m.fit(X, y)
    p = np.exp(m.predict(df.loc[blk, FEATURES].values)) * smear
    out = pd.Series(p, index=blk)
    out.attrs["model"] = m
    return out


def f_rf(df, tr, blk, max_depth=8, min_samples_leaf=20, seed=0, **_):
    from sklearn.ensemble import RandomForestRegressor
    mk = lambda: RandomForestRegressor(n_estimators=300, max_depth=max_depth,
                                       min_samples_leaf=min_samples_leaf, max_features=0.6,
                                       n_jobs=2, random_state=seed)
    return _tree(mk, df, tr, blk)


def f_lgbm(df, tr, blk, num_leaves=15, n_estimators=300, seed=0, **_):
    import lightgbm as lgb
    mk = lambda: lgb.LGBMRegressor(num_leaves=num_leaves, n_estimators=n_estimators,
                                   learning_rate=0.03, min_child_samples=20, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                   random_state=seed, n_jobs=2, verbose=-1)
    return _tree(mk, df, tr, blk)


CLASSIC = {
    "RW": f_rw, "HistMean": f_mean, "EWMA": f_ewma,
    "GARCH": f_garch, "GJR-GARCH": f_gjr, "EGARCH": f_egarch,
    "HAR": f_har, "ARIMA": f_arima, "RF": f_rf, "LightGBM": f_lgbm,
}
