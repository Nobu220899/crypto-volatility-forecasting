"""Evaluation: tables (LaTeX and CSV), Diebold-Mariano tests, Model Confidence Set,
VaR backtests, volatility-direction accuracy and figures. Run after run.py."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from scipy import stats
from arch.bootstrap import MCS
from common import *

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
TAB = ROOT / "tables"; TAB.mkdir(exist_ok=True)
ORDER = ["RW", "HistMean", "EWMA", "GARCH", "GJR-GARCH", "EGARCH", "HAR", "ARIMA",
         "RF", "LightGBM", "LSTM", "GRU"]
NNS = ["LSTM", "GRU"]
SYMS = list(ASSETS)
SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300,
                     "legend.frameon": False, "font.family": "DejaVu Sans"})

DFS = {s: load(s) for s in SYMS}
test = pd.read_csv(OUT / "test_forecasts.csv", parse_dates=["origin", "target_date"])
val = pd.read_csv(OUT / "val_forecasts.csv", parse_dates=["origin", "target_date"])
tun = pd.read_csv(OUT / "tuning.csv")
sel = json.load(open(OUT / "selected.json"))


def ensemble(fc):
    """Seed-average NN forecasts; classical models have a single seed."""
    return fc.groupby(["asset", "model", "origin"], as_index=False).fc.mean()


def attach(fc, sym):
    df = DFS[sym]
    f = fc[fc.asset == sym].pivot(index="origin", columns="model", values="fc")[ORDER]
    y = df.loc[f.index]
    return f, y


E = ensemble(test)
results, dm_rows, mcs_rows, var_rows, da_rows, rob_rows = [], [], [], [], [], []

for sym in SYMS:
    f, y = attach(E, sym)
    n = len(f)
    yrv, yr2, yret, rv0 = y.y_rv.values, y.y_r2.values, y.y_ret.values, y.rv.values
    L_q = pd.DataFrame({m: qlike(yrv, f[m]) for m in ORDER})
    L_m = pd.DataFrame({m: se(yrv * 1e4, f[m] * 1e4) for m in ORDER})        # (%^2)^2
    L_q2 = pd.DataFrame({m: qlike_r2(yr2 * 1e4, f[m] * 1e4) for m in ORDER})
    L_m2 = pd.DataFrame({m: se(yr2 * 1e4, f[m] * 1e4) for m in ORDER})
    for m in ORDER:
        row = dict(asset=sym, model=m, n=n, QLIKE=L_q[m].mean(), MSE=L_m[m].mean(),
                   MAE_vol=np.mean(np.abs(np.sqrt(yrv) - np.sqrt(f[m]))) * 100,
                   MZ_R2=mz_r2(yrv, f[m]))
        if m in NNS:     # per-seed mean and SD
            per = []
            for s, g in test[(test.asset == sym) & (test.model == m)].groupby("seed"):
                h = g.set_index("origin").fc.loc[f.index].values
                per.append([qlike(yrv, h).mean(), se(yrv * 1e4, h * 1e4).mean(),
                            np.mean(np.abs(np.sqrt(yrv) - np.sqrt(h))) * 100, mz_r2(yrv, h)])
            per = np.array(per)
            row.update(QLIKE_seed_mean=per[:, 0].mean(), QLIKE_seed_sd=per[:, 0].std(ddof=1),
                       MSE_seed_mean=per[:, 1].mean(), MSE_seed_sd=per[:, 1].std(ddof=1),
                       MAE_seed_mean=per[:, 2].mean(), MAE_seed_sd=per[:, 2].std(ddof=1),
                       MZ_seed_mean=per[:, 3].mean(), MZ_seed_sd=per[:, 3].std(ddof=1),
                       n_seeds=len(per))
        results.append(row)
        rob_rows.append(dict(asset=sym, model=m, QLIKE_r2=L_q2[m].mean(), MSE_r2=L_m2[m].mean()))
        if m != "HAR":
            sq, pq = dm_test(L_q[m], L_q["HAR"]); sm_, pm = dm_test(L_m[m], L_m["HAR"])
            dm_rows.append(dict(asset=sym, model=m, DM_QLIKE=sq, p_QLIKE=pq, DM_MSE=sm_, p_MSE=pm))
    for lname, L in [("QLIKE", L_q), ("MSE", L_m)]:
      for meth in ("R", "max"):
        mcs = MCS(L.values, size=0.10, reps=5000, block_size=10, method=meth, seed=1234)
        mcs.compute()
        pv = mcs.pvalues.copy(); pv.index = [ORDER[i] for i in pv.index]
        for m in ORDER:
            mcs_rows.append(dict(asset=sym, loss=lname, stat=meth, model=m, p=float(pv.loc[m].iloc[0]),
                                 included=bool(pv.loc[m].iloc[0] >= 0.10)))
    # volatility-direction accuracy (RW predicts no change -> excluded)
    up = np.sign(yrv - rv0)
    for m in ORDER:
        if m == "RW":
            continue
        hit = (np.sign(f[m].values - rv0) == up).astype(int)
        k = hit.sum()
        da_rows.append(dict(asset=sym, model=m, DA=k / n,
                            p_binom=stats.binomtest(k, n, 0.5, alternative="greater").pvalue))
    # VaR: quantile of standardised returns calibrated on the validation year
    Ev = ensemble(val)
    fv = Ev[Ev.asset == sym].pivot(index="origin", columns="model", values="fc")[ORDER]
    yv = DFS[sym].loc[fv.index, "y_ret"]
    for m in ORDER:
        z = yv.values / np.sqrt(fv[m].values)
        for a in (0.01, 0.05):
            q = np.quantile(z, a)
            var = q * np.sqrt(f[m].values)
            hits = (yret < var).astype(int)
            lr_uc, p_uc = kupiec(hits, a)
            lr_ind, p_ind, lr_cc, p_cc = christoffersen(hits, a)
            var_rows.append(dict(asset=sym, model=m, alpha=a, exceed=hits.sum(), expected=a * n,
                                 rate=hits.mean(), p_uc=p_uc, p_ind=p_ind, p_cc=p_cc,
                                 avg_VaR=-var.mean() * 100))

R = pd.DataFrame(results); DM = pd.DataFrame(dm_rows); MC = pd.DataFrame(mcs_rows)
VR = pd.DataFrame(var_rows); DA = pd.DataFrame(da_rows); RB = pd.DataFrame(rob_rows)
for nm, d in [("metrics", R), ("dm", DM), ("mcs", MC), ("var", VR), ("da", DA), ("robust", RB)]:
    d.to_csv(TAB / f"{nm}.csv", index=False)

# ------------------------------------------------------------------ LaTeX tables
def stars(p):
    return "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""


def fmt_main(sym):
    r = R[R.asset == sym].set_index("model"); d = DM[DM.asset == sym].set_index("model")
    mc = MC[(MC.asset == sym) & (MC.stat == "R")].pivot(index="model", columns="loss", values="included")
    mx = MC[(MC.asset == sym) & (MC.stat == "max")].pivot(index="model", columns="loss", values="included")
    best_q = r.QLIKE.idxmin(); best_m = r.MSE.idxmin()
    lines = []
    for m in ORDER:
        q, ms = r.loc[m, "QLIKE"], r.loc[m, "MSE"]
        qs = f"{q:.3f}"; mss = f"{ms:.2f}"
        if m in d.index:
            qs += f"${stars(d.loc[m,'p_QLIKE'])}$" if stars(d.loc[m, "p_QLIKE"]) else ""
            mss += f"${stars(d.loc[m,'p_MSE'])}$" if stars(d.loc[m, "p_MSE"]) else ""
        if m == best_q: qs = r"\textbf{" + qs + "}"
        if m == best_m: mss = r"\textbf{" + mss + "}"
        mk = lambda a, b: "$^{" + ("\\dagger" if a else "") + ("\\ddagger" if b else "") + "}$" if (a or b) else ""
        qs += mk(mc.loc[m, "QLIKE"], mx.loc[m, "QLIKE"])
        mss += mk(mc.loc[m, "MSE"], mx.loc[m, "MSE"])
        rel = q / r.loc["HAR", "QLIKE"]
        extra = ""
        if m in NNS:
            extra = f" ({r.loc[m,'QLIKE_seed_mean']:.3f}$\\pm${r.loc[m,'QLIKE_seed_sd']:.3f})"
        lines.append(f"{m} & {qs}{extra} & {rel:.3f} & {mss} & {r.loc[m,'MAE_vol']:.3f} & {r.loc[m,'MZ_R2']:.3f} \\\\")
    return "\n".join(lines)


with open(TAB / "main_tables.tex", "w") as fh:
    for sym in SYMS:
        n = int(R[R.asset == sym].n.iloc[0])
        fh.write(f"%% {sym}\n\\midrule\n\\multicolumn{{6}}{{l}}{{\\textit{{{sym} ($n={n}$)}}}}\\\\\n")
        fh.write(fmt_main(sym) + "\n")

with open(TAB / "var_table.tex", "w") as fh:
    for sym in SYMS:
        v = VR[VR.asset == sym]
        fh.write(f"\\midrule\n\\multicolumn{{7}}{{l}}{{\\textit{{{sym}}}}}\\\\\n")
        for m in ORDER:
            a1 = v[(v.model == m) & (v.alpha == 0.01)].iloc[0]; a5 = v[(v.model == m) & (v.alpha == 0.05)].iloc[0]
            fh.write(f"{m} & {int(a1.exceed)} & {a1.p_uc:.2f} & {a1.p_cc:.2f} & {int(a5.exceed)} & {a5.p_uc:.2f} & {a5.p_cc:.2f} \\\\\n")

with open(TAB / "robust_table.tex", "w") as fh:
    piv_q = RB.pivot(index="model", columns="asset", values="QLIKE_r2").loc[ORDER, SYMS]
    piv_m = RB.pivot(index="model", columns="asset", values="MSE_r2").loc[ORDER, SYMS]
    for m in ORDER:
        cells = []
        for s in SYMS:
            q = piv_q.loc[m, s]; qs = f"{q:.3f}"
            if q == piv_q[s].min(): qs = r"\textbf{" + qs + "}"
            mm = piv_m.loc[m, s]; ms = f"{mm:.1f}"
            if mm == piv_m[s].min(): ms = r"\textbf{" + ms + "}"
            cells += [qs, ms]
        fh.write(f"{m} & " + " & ".join(cells) + " \\\\\n")

with open(TAB / "da_table.tex", "w") as fh:
    pv = DA.pivot(index="model", columns="asset", values="DA").loc[ORDER[1:], SYMS]
    for m in ORDER[1:]:
        fh.write(f"{m} & " + " & ".join(f"{pv.loc[m,s]:.3f}" for s in SYMS) + " \\\\\n")

# ------------------------------------------------------------------ tuning / ablation tables
nn = tun[tun.model.isin(NNS) & ~tun.cfg.str.startswith("feat:")].copy()
cf = nn.cfg.apply(json.loads)
nn["seq_len"] = cf.apply(lambda c: c["seq_len"]); nn["dropout"] = cf.apply(lambda c: c["dropout"]); nn["batch"] = cf.apply(lambda c: c["batch"])
abl = []
for fac in ["seq_len", "dropout", "batch"]:
    g = nn.groupby(["model", "asset", fac]).qlike.mean().unstack("asset")[SYMS]
    for (m, lev), row in g.iterrows():
        abl.append(dict(factor=fac, model=m, level=lev, **row.to_dict()))
feat = tun[tun.cfg.str.startswith("feat:", na=False)].copy(); feat["fs"] = feat.cfg.str[5:]
for (m, fs), g in feat.groupby(["model", "fs"]):
    abl.append(dict(factor="features", model=m, level=fs, **g.groupby("asset").qlike.mean().to_dict()))
ABL = pd.DataFrame(abl); ABL.to_csv(TAB / "ablation.csv", index=False)
with open(TAB / "ablation_table.tex", "w") as fh:
    lab = {"seq_len": "Window length", "dropout": "Dropout", "batch": "Batch size", "features": "Input features"}
    for fac in ["seq_len", "dropout", "batch", "features"]:
        fh.write(f"\\midrule\n\\multicolumn{{7}}{{l}}{{\\textit{{{lab[fac]}}}}}\\\\\n")
        a = ABL[ABL.factor == fac]
        levels = list(dict.fromkeys(a.level))
        for lev in levels:
            l_ = a[(a.level == lev) & (a.model == "LSTM")].iloc[0]; g_ = a[(a.level == lev) & (a.model == "GRU")].iloc[0]
            fh.write(f"{lev} & " + " & ".join(f"{l_[s]:.3f}" for s in SYMS) + " & " + " & ".join(f"{g_[s]:.3f}" for s in SYMS) + " \\\\\n")

sel_rows = []
for s in SYMS:
    for m in ["RF", "LightGBM", "LSTM", "GRU"]:
        sel_rows.append(dict(asset=s, model=m, cfg=json.dumps(sel[s][m])))
pd.DataFrame(sel_rows).to_csv(TAB / "selected.csv", index=False)

# descriptive statistics
desc = []
for s in SYMS:
    df = DFS[s]
    r = df.ret * 100
    desc.append(dict(asset=s, start=df.index[0].date(), end=df.index[-1].date(), N=len(df),
                     n_train=int((df.target_date < VAL_START).sum()),
                     n_val=int(((df.target_date >= VAL_START) & (df.target_date < TEST_START)).sum()),
                     n_test=int(((df.target_date >= TEST_START) & df.y_rv.notna()).sum()),
                     mean=r.mean(), sd=r.std(), skew=stats.skew(r), kurt=stats.kurtosis(r),
                     min=r.min(), max=r.max(), ann_vol=np.sqrt(df.rv.mean() * 365) * 100,
                     corr_pk_r2=np.corrcoef(df.rv, df.r2)[0, 1]))
pd.DataFrame(desc).to_csv(TAB / "descriptive.csv", index=False)
with open(TAB / "desc_table.tex", "w") as fh:
    fh.write(r"""\begin{table}[t]
\centering\small
\caption{Sample and descriptive statistics of daily log-returns (in \%). Ann.\ vol.\ is $\sqrt{365\,\overline{\widehat{\sigma}^2}}$; $\rho$ is the correlation between the Parkinson variance and the squared return.}
\label{tab:desc}
\begin{tabular}{lccc}
\toprule
 & BTC & ETH & BNB \\
\midrule
""")
    D = pd.DataFrame(desc).set_index("asset")
    rows = [("First day", lambda s: str(D.loc[s, "start"])), ("Last day", lambda s: str(D.loc[s, "end"])),
            ("Observations", lambda s: f"{D.loc[s,'N']:,}"),
            ("\\quad training / validation / test", lambda s: f"{D.loc[s,'n_train']} / {D.loc[s,'n_val']} / {D.loc[s,'n_test']}"),
            ("Mean", lambda s: f"{D.loc[s,'mean']:.3f}"), ("Std.\\ deviation", lambda s: f"{D.loc[s,'sd']:.2f}"),
            ("Skewness", lambda s: f"{D.loc[s,'skew']:.2f}"), ("Excess kurtosis", lambda s: f"{D.loc[s,'kurt']:.2f}"),
            ("Minimum", lambda s: f"{D.loc[s,'min']:.1f}"), ("Maximum", lambda s: f"{D.loc[s,'max']:.1f}"),
            ("Ann.\\ vol.\\ (Parkinson, \\%)", lambda s: f"{D.loc[s,'ann_vol']:.0f}"),
            ("$\\rho(\\widehat{\\sigma}^2_t, r_t^2)$", lambda s: f"{D.loc[s,'corr_pk_r2']:.2f}")]
    for lab, fn in rows:
        fh.write(lab + " & " + " & ".join(fn(s) for s in SYMS) + r" \\" + "\n")
    fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ADF on log RV, training window only
from statsmodels.tsa.stattools import adfuller
adf = [dict(asset=s, series=c, stat=(a := adfuller(DFS[s].loc[DFS[s].target_date < VAL_START, c].dropna(), autolag="AIC"))[0], p=a[1])
       for s in SYMS for c in ["ret", "lrv_d"]]
pd.DataFrame(adf).to_csv(TAB / "adf.csv", index=False)

# RF importances averaged over refits
meta = pd.read_csv(OUT / "test_meta.csv")
imp = meta.dropna(subset=["rf_importance"])
I = pd.DataFrame([dict(asset=a, **json.loads(j)) for a, j in zip(imp.asset, imp.rf_importance)])
I.groupby("asset").mean().to_csv(TAB / "rf_importance.csv")
meta.dropna(subset=["order"]).to_csv(TAB / "arima_orders.csv", index=False)

# ------------------------------------------------------------------ figures
# 1. realised-variance proxy with sample splits
fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.6), sharex=True)
for ax, s, c in zip(axes, SYMS, SER):
    df = DFS[s]
    ax.plot(df.index, np.sqrt(df.rv) * 100, color=c, lw=0.8)
    ax.axvspan(VAL_START, TEST_START, color="#cde2fb", alpha=0.5, lw=0)
    ax.axvspan(TEST_START, df.index[-1], color="#f0efec", alpha=0.9, lw=0)
    ax.set_yscale("log"); ax.set_ylabel(f"{s}\n daily vol (%)")
axes[0].text(VAL_START + pd.Timedelta(days=10), axes[0].get_ylim()[1] * 0.6, "validation", color=INK2, fontsize=8)
axes[0].text(TEST_START + pd.Timedelta(days=10), axes[0].get_ylim()[1] * 0.6, "test (walk-forward)", color=INK2, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig_rv_series.png"); plt.close(fig)

# 2. relative QLIKE heatmap (model / HAR), diverging around 1
rel = R.pivot(index="model", columns="asset", values="QLIKE").loc[ORDER, SYMS]
rel = rel / rel.loc["HAR"]
cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
fig, ax = plt.subplots(figsize=(4.6, 4.8))
vmax = min(float(np.nanmax(rel.values)), 2.0)
im = ax.imshow(rel.clip(upper=2).values, cmap=cmap, norm=TwoSlopeNorm(1.0, vmin=min(0.8, rel.values.min()), vmax=vmax), aspect="auto")
ax.set_xticks(range(len(SYMS)), SYMS); ax.set_yticks(range(len(ORDER)), ORDER); ax.grid(False)
for i in range(len(ORDER)):
    for j in range(len(SYMS)):
        ax.text(j, i, f"{rel.values[i,j]:.2f}", ha="center", va="center", fontsize=8, color=INK)
cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("QLIKE relative to HAR (<1 = better)")
fig.tight_layout(); fig.savefig(FIG / "fig_rel_qlike.png"); plt.close(fig)

# 3. forecasts vs proxy, BTC test period, four representative models
f, y = attach(E, "BTC")
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.plot(y.target_date, np.sqrt(y.y_rv) * 100, color="#b5b4ad", lw=0.8, label="Realised (Parkinson)")
for m, c in zip(["GARCH", "HAR", "RF", "LSTM"], SER):
    ax.plot(y.target_date, np.sqrt(f[m]) * 100, color=c, lw=1.4, label=m)
ax.set_yscale("log"); ax.set_ylabel("BTC daily volatility (%)")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig_btc_forecasts.png"); plt.close(fig)

# 4. learning curves
hist = json.load(open(OUT / "history.json"))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for ax, cell in zip(axes, NNS):
    h = np.array(hist[cell])
    ax.plot(range(1, len(h) + 1), h[:, 0], color=SER[0], lw=1.4, label="training")
    ax.plot(range(1, len(h) + 1), h[:, 1], color=SER[1], lw=1.4, label="early-stopping hold-out")
    ax.axvline(np.argmin(h[:, 1]) + 1, color=INK2, lw=0.8, ls="--")
    ax.set_title(f"{cell} (BTC, first test refit)", fontsize=9); ax.set_xlabel("Epoch")
axes[0].set_ylabel("MSE (standardised log RV)"); axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig_learning_curves.png"); plt.close(fig)

print(R.round(4).to_string()); print(DM.round(3).to_string()); print(MC[MC.included].groupby(["asset", "loss"]).model.apply(list))
print(VR.round(3).to_string()); print(DA.round(3).to_string()); print(ABL.round(3).to_string())
print(pd.DataFrame(desc).round(3).to_string()); print(pd.DataFrame(adf).round(4).to_string()); print(I.groupby("asset").mean().round(3))
print(RB.round(3).to_string())
