"""Generate the compact paper tables and the supplementary tables from the result CSVs."""
import json
import pandas as pd

T = "tables/"
OUT = "tables/generated/"
import os; os.makedirs(OUT, exist_ok=True)
R = pd.read_csv(T + "metrics.csv"); D = pd.read_csv(T + "dm.csv"); M = pd.read_csv(T + "mcs.csv")
V = pd.read_csv(T + "var.csv"); RB = pd.read_csv(T + "robust.csv"); A = pd.read_csv(T + "da.csv")
I = pd.read_csv(T + "rf_importance.csv").set_index("asset")
ORDER = ["RW", "HistMean", "EWMA", "GARCH", "GJR-GARCH", "EGARCH", "HAR", "ARIMA", "RF", "LightGBM", "LSTM", "GRU"]
NAME = {m: ("ARMA" if m == "ARIMA" else m) for m in ORDER}
SY = ["BTC", "ETH", "BNB"]


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def marks(a, m, loss, pcol):
    s = ""
    if m != "HAR":
        s += stars(D[(D.asset == a) & (D.model == m)][pcol].iloc[0])
    for stat, sym in (("R", r"\dagger"), ("max", r"\ddagger")):
        if M[(M.asset == a) & (M.model == m) & (M.loss == loss) & (M.stat == stat)].included.iloc[0]:
            s += sym
    return r"\sig{" + s + "}" if s else ""


def cell(a, m, col, loss, pcol, fmt):
    r = R[R.asset == a]
    v = r[r.model == m][col].iloc[0]
    txt = fmt.format(v)
    if v == r[col].min():
        txt = r"\textbf{" + txt + "}"
    return txt + marks(a, m, loss, pcol)


# ---------------- compact main table: models x (asset x {QLIKE, MSE})
rows = []
for m in ORDER:
    c = []
    for a in SY:
        c += [cell(a, m, "QLIKE", "QLIKE", "p_QLIKE", "{:.3f}"), cell(a, m, "MSE", "MSE", "p_MSE", "{:.0f}")]
    rows.append(f"{NAME[m]:<10}& " + " & ".join(c) + r" \\")
    if m in ("EGARCH", "LightGBM"):
        rows.append(r"\midrule")
    if m == "EWMA":
        rows.append(r"\midrule")
open(OUT + "main_rows.tex", "w").write("\n".join(rows) + "\n")

# ---------------- compact VaR table: exceedances, a = rejected by CC at 5%
rows = []
for m in ORDER:
    c = []
    for a in SY:
        for al in (0.01, 0.05):
            r = V[(V.asset == a) & (V.model == m) & (V.alpha == al)].iloc[0]
            t = str(int(r.exceed))
            if r.p_cc < 0.05:
                t = r"\textbf{" + t + r"}$^{\times}$"
            c.append(t)
    rows.append(f"{NAME[m]:<10}& " + " & ".join(c) + r" \\")
open(OUT + "var_rows.tex", "w").write("\n".join(rows) + "\n")

# ---------------- supplementary tables
sup = []
# S1 full accuracy (QLIKE/HAR, MAE, MZ)
s = [r"\begin{table}[h]\centering\footnotesize",
     r"\caption{Full out-of-sample accuracy, including relative QLIKE, MAE of the volatility forecast and Mincer--Zarnowitz $R^2$.}\label{tab:S_full}",
     r"\begin{tabular}{llccccc}\toprule Asset & Model & QLIKE & QLIKE/HAR & MSE & MAE (vol, pp) & MZ $R^2$ \\ \midrule"]
for a in SY:
    r = R[R.asset == a].set_index("model")
    for m in ORDER:
        s.append(f"{a} & {NAME[m]} & {r.loc[m,'QLIKE']:.3f} & {r.loc[m,'QLIKE']/r.loc['HAR','QLIKE']:.3f} & {r.loc[m,'MSE']:.1f} & {r.loc[m,'MAE_vol']:.3f} & {r.loc[m,'MZ_R2']:.3f} \\\\")
    s.append(r"\midrule" if a != "BNB" else "")
s += [r"\bottomrule\end{tabular}\end{table}"]
sup.append("\n".join(s))
# S2 Diebold-Mariano statistics
s = [r"\begin{table}[h]\centering\footnotesize",
     r"\caption{Diebold--Mariano tests against HAR (HLN-corrected). Negative statistics mean a lower loss than HAR.}\label{tab:S_dm}",
     r"\begin{tabular}{llcccc}\toprule Asset & Model & DM (QLIKE) & $p$ & DM (MSE) & $p$ \\ \midrule"]
for a in SY:
    for m in ORDER:
        if m == "HAR":
            continue
        d = D[(D.asset == a) & (D.model == m)].iloc[0]
        s.append(f"{a} & {NAME[m]} & {d.DM_QLIKE:.2f} & {d.p_QLIKE:.3f} & {d.DM_MSE:.2f} & {d.p_MSE:.3f} \\\\")
    s.append(r"\midrule" if a != "BNB" else "")
s += [r"\bottomrule\end{tabular}\end{table}"]
sup.append("\n".join(s))
# S3 full VaR with p-values
s = [r"\begin{table}[h]\centering\footnotesize",
     r"\caption{One-day VaR backtests with Kupiec (UC) and Christoffersen (CC) $p$-values; 553 test days.}\label{tab:S_var}",
     r"\begin{tabular}{llcccccc}\toprule & & \multicolumn{3}{c}{VaR 1\% (exp.\ 5.5)} & \multicolumn{3}{c}{VaR 5\% (exp.\ 27.7)} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8} Asset & Model & Exc. & $p_{UC}$ & $p_{CC}$ & Exc. & $p_{UC}$ & $p_{CC}$ \\ \midrule"]
for a in SY:
    for m in ORDER:
        r1 = V[(V.asset == a) & (V.model == m) & (V.alpha == 0.01)].iloc[0]; r5 = V[(V.asset == a) & (V.model == m) & (V.alpha == 0.05)].iloc[0]
        s.append(f"{a} & {NAME[m]} & {int(r1.exceed)} & {r1.p_uc:.2f} & {r1.p_cc:.2f} & {int(r5.exceed)} & {r5.p_uc:.2f} & {r5.p_cc:.2f} \\\\")
    s.append(r"\midrule" if a != "BNB" else "")
s += [r"\bottomrule\end{tabular}\end{table}"]
sup.append("\n".join(s))
# S4 seeds
s = [r"\begin{table}[h]\centering\footnotesize",
     r"\caption{Recurrent networks: per-seed test metrics, mean $\pm$ standard deviation over five seeds.}\label{tab:S_seeds}",
     r"\begin{tabular}{llcccc}\toprule Asset & Model & QLIKE & MSE & MAE (vol, pp) & MZ $R^2$ \\ \midrule"]
for a in SY:
    for m in ("LSTM", "GRU"):
        r = R[(R.asset == a) & (R.model == m)].iloc[0]
        s.append(f"{a} & {m} & {r.QLIKE_seed_mean:.3f} $\\pm$ {r.QLIKE_seed_sd:.3f} & {r.MSE_seed_mean:.0f} $\\pm$ {r.MSE_seed_sd:.0f} & {r.MAE_seed_mean:.3f} $\\pm$ {r.MAE_seed_sd:.3f} & {r.MZ_seed_mean:.3f} $\\pm$ {r.MZ_seed_sd:.3f} \\\\")
s += [r"\bottomrule\end{tabular}\end{table}"]
sup.append("\n".join(s))
# S5 RF importance
s = [r"\begin{table}[h]\centering\footnotesize",
     r"\caption{Random-forest feature importance (mean decrease in impurity), averaged over the nine test-period re-estimations.}\label{tab:S_rf}",
     r"\begin{tabular}{lccccccc}\toprule & $\ln\widehat\sigma^2_{d}$ & $\ln\overline\sigma^2_{w}$ & $\ln\overline\sigma^2_{m}$ & $r_t$ & $|r_t|$ & $\Delta\ln V_t$ & $\ln V_t$ rel. \\ \midrule"]
for a in SY:
    s.append(a + " & " + " & ".join(f"{v:.3f}" for v in I.loc[a]) + r" \\")
s += [r"\bottomrule\end{tabular}\end{table}"]
sup.append("\n".join(s))
# S6 robustness
s = [r"\begin{table}[h]\centering\footnotesize",
     r"\caption{Robustness: test-period losses with squared returns as the volatility proxy (QLIKE in the form $\ln h + y/h$; variances in \%$^2$).}\label{tab:S_rob}",
     r"\begin{tabular}{lcccccc}\toprule & \multicolumn{2}{c}{BTC} & \multicolumn{2}{c}{ETH} & \multicolumn{2}{c}{BNB} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7} Model & QLIKE & MSE & QLIKE & MSE & QLIKE & MSE \\ \midrule"]
for m in ORDER:
    c = []
    for a in SY:
        r = RB[(RB.asset == a) & (RB.model == m)].iloc[0]
        c += [f"{r.QLIKE_r2:.3f}", f"{r.MSE_r2:.1f}"]
    s.append(NAME[m] + " & " + " & ".join(c) + r" \\")
s += [r"\bottomrule\end{tabular}\end{table}"]
sup.append("\n".join(s))
# S7 direction accuracy
s = [r"\begin{table}[h]\centering\footnotesize",
     r"\caption{Share of test days on which the forecast correctly predicts whether volatility rises or falls relative to the current day.}\label{tab:S_da}",
     r"\begin{tabular}{lccc}\toprule Model & BTC & ETH & BNB \\ \midrule"]
for m in ORDER[1:]:
    s.append(NAME[m] + " & " + " & ".join(f"{A[(A.asset==a)&(A.model==m)].DA.iloc[0]:.3f}" for a in SY) + r" \\")
s += [r"\bottomrule\end{tabular}\end{table}"]
sup.append("\n".join(s))
open(OUT + "supp_tables.tex", "w").write("\n\n".join(sup) + "\n")
print(open(OUT + "main_rows.tex").read()); print(open(OUT + "var_rows.tex").read())
