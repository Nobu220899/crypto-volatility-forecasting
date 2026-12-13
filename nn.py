"""LSTM / GRU forecasters of next-day log realised variance (PyTorch).
Inputs are standardised with statistics of the training window only. The last
10% of the training window is held out for early stopping and for the Duan
smearing factor used to map log forecasts back to variance."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from common import SEQ_FEATURES

torch.set_num_threads(1)


class RNN(nn.Module):
    def __init__(self, n_in, cell="LSTM", h1=64, h2=32, dropout=0.2):
        super().__init__()
        C = nn.LSTM if cell == "LSTM" else nn.GRU
        self.r1 = C(n_in, h1, batch_first=True)
        self.d1 = nn.Dropout(dropout)
        self.r2 = C(h1, h2, batch_first=True)
        self.d2 = nn.Dropout(dropout)
        self.out = nn.Linear(h2, 1)

    def forward(self, x):
        x, _ = self.r1(x); x = self.d1(x)
        x, _ = self.r2(x); x = self.d2(x[:, -1, :])
        return self.out(x).squeeze(-1)


def _windows(A, pos, L):
    return np.stack([A[p - L + 1:p + 1] for p in pos])


def f_rnn(df, tr, blk, cell="LSTM", seq_len=22, dropout=0.2, batch=64, seed=0,
          feats=None, max_epochs=100, patience=10, lr=1e-3, return_history=False, **_):
    feats = feats or SEQ_FEATURES
    torch.manual_seed(seed); np.random.seed(seed)
    idx = df.index
    pos_tr = np.array([idx.get_loc(t) for t in tr]); pos_tr = pos_tr[pos_tr >= seq_len - 1]
    pos_bk = np.array([idx.get_loc(t) for t in blk])
    raw = df[feats].values.astype(np.float32)
    mu = raw[pos_tr].mean(0); sd = raw[pos_tr].std(0) + 1e-8
    A = (raw - mu) / sd
    ylog = np.log(df["y_rv"].values)
    ym, ys = ylog[pos_tr].mean(), ylog[pos_tr].std()
    n_h = max(int(0.1 * len(pos_tr)), 30)
    p_fit, p_hold = pos_tr[:-n_h], pos_tr[-n_h:]
    Xf = torch.tensor(_windows(A, p_fit, seq_len)); yf = torch.tensor(((ylog[p_fit] - ym) / ys).astype(np.float32))
    Xh = torch.tensor(_windows(A, p_hold, seq_len)); yh = torch.tensor(((ylog[p_hold] - ym) / ys).astype(np.float32))
    model = RNN(len(feats), cell, dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xf), generator=g)
        tl = 0.0
        for i in range(0, len(Xf), batch):
            b = perm[i:i + batch]
            opt.zero_grad(); l = lossf(model(Xf[b]), yf[b]); l.backward(); opt.step()
            tl += l.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xh), yh).item()
        hist.append((tl / len(Xf), vl))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        ph = model(Xh).numpy() * ys + ym
        smear = np.mean(np.exp(ylog[p_hold] - ph))
        pb = model(torch.tensor(_windows(A, pos_bk, seq_len))).numpy() * ys + ym
    out = pd.Series(np.exp(pb) * smear, index=blk)
    out.attrs["epochs"] = len(hist)
    if return_history:
        out.attrs["history"] = hist
    return out
