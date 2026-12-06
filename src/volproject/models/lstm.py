r"""Pooled LSTM forecaster. ``torch`` is imported lazily and never together with lightgbm (D-007).

Input at origin $t$: the last $L$ daily feature vectors $x_{t-L+1},\dots,x_t$ of that ticker,
standardised with pooled training-window means and standard deviations. Output: $\hat y_t$, the
forecast of $\ln RV^{(h)}_t$. Several seeds are trained, their $\hat y$ averaged in logs, and the
average is taken to the variance scale with Duan's smearing factor.
"""

from __future__ import annotations

import logging
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd

from volproject.config import spec_hash
from volproject.models.common import FloatArray, smearing_factor
from volproject.models.lgbm import inner_val_start
from volproject.walkforward.splits import inner_split

log = logging.getLogger("models")

TICKER = "ticker"
PREDICT_CHUNK = 4096  # rows per forward pass at prediction time (memory only; no effect on results)
CHECKPOINT_VERSION = 1  # raise when the training code changes, so older checkpoints are not reused


def resolve_device(name: str) -> str:
    """``auto`` picks Apple's ``mps`` backend when available, otherwise the CPU."""
    import torch

    if name != "auto":
        return name
    return "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass(frozen=True)
class Scaler:
    r"""Pooled standardisation $z=(x-\bar x)/s$ with $\bar x$, $s$ from training rows only."""

    mean: FloatArray
    std: FloatArray

    @staticmethod
    def fit(values: FloatArray) -> Scaler:
        finite = values[np.isfinite(values).all(axis=1)]
        if len(finite) == 0:
            raise ValueError("no complete feature rows to fit the scaler on")
        std = finite.std(axis=0)
        if (std <= 0).any():
            raise ValueError("a feature is constant in the training window; cannot standardise it")
        return Scaler(finite.mean(axis=0), std)

    def transform(self, values: FloatArray) -> FloatArray:
        return (values - self.mean) / self.std


def window_ends(tickers: np.ndarray, complete: np.ndarray, seq_len: int) -> np.ndarray:
    """Boolean mask of rows that can end a window: the row and the ``seq_len - 1`` rows before it
    belong to the same ticker and all have complete features. Rows must be sorted by (ticker, date).
    """
    run = np.zeros(len(tickers), dtype=np.int64)
    for i in range(len(tickers)):
        same = i > 0 and tickers[i] == tickers[i - 1]
        run[i] = (run[i - 1] + 1 if same else 1) if complete[i] else 0
    return run >= seq_len


def gather_windows(x: Any, ends: Any, seq_len: int) -> Any:
    """Windows ``x[e - seq_len + 1 : e + 1]`` for every end position ``e``, oldest row first.

    ``x`` is a (rows, features) tensor, ``ends`` a 1-d tensor of row positions; the result has
    shape (len(ends), seq_len, features). The last step of each window is row ``e`` itself.
    """
    import torch

    offsets = torch.arange(seq_len - 1, -1, -1, device=ends.device)
    return x[ends[:, None] - offsets]


def build_net(n_features: int, hidden: int, layers: int, dropout: float, n_tickers: int, emb_dim: int) -> Any:
    """LSTM over the window, dropout on the last hidden state, optional ticker embedding, linear head."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0
            )
            self.drop = nn.Dropout(dropout)
            self.emb = nn.Embedding(n_tickers, emb_dim) if n_tickers else None
            self.head = nn.Linear(hidden + (emb_dim if n_tickers else 0), 1)

        def forward(self, x: Any, ticker: Any) -> Any:
            out, _ = self.lstm(x)
            last = self.drop(out[:, -1])
            if self.emb is not None:
                last = torch.cat([last, self.emb(ticker)], dim=1)
            return self.head(last).squeeze(-1)

    return Net()


@dataclass
class _Panel:
    """Standardised features of a (ticker, date)-sorted frame on the device, plus window ends."""

    x: Any  # (rows, features) tensor
    codes: Any  # (rows,) ticker codes
    ends: np.ndarray  # positions of rows that end a complete window
    frame_index: pd.Index  # index labels of those rows in the source frame


class LstmForecaster:
    """Pooled LSTM, an ensemble over seeds.

    ``fit``, per seed: (1) train on the inner block with early stopping on the last
    ``inner_val_sessions`` sessions (the same split as LightGBM), keeping the best epoch count;
    (2) retrain on all realised training rows for that many epochs. The scaler of each step uses
    that step's training rows only. Rows whose window is incomplete (warm-up) are left out and
    counted. ``fit`` also keeps each ticker's last ``seq_len - 1`` feature rows, which ``predict``
    needs to form the windows of the first origins of the block.

    ``checkpoints`` (any mutable mapping) stores each finished seed, so an interrupted fit resumes
    at the first missing seed.
    """

    def __init__(
        self,
        name: str,
        features: list[str],
        *,
        seq_len: int,
        hidden: int,
        layers: int,
        dropout: float,
        ticker_embedding: bool,
        embedding_dim: int,
        lr: float,
        batch_size: int,
        max_epochs: int,
        patience: int,
        n_seeds: int,
        inner_val_sessions: int,
        embargo: int,
        seed: int,
        device: str,
        checkpoints: MutableMapping[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.config: dict[str, Any] = {
            "features": list(features),
            "seq_len": seq_len,
            "hidden": hidden,
            "layers": layers,
            "dropout": dropout,
            "ticker_embedding": ticker_embedding,
            "embedding_dim": embedding_dim,
            "lr": lr,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "n_seeds": n_seeds,
            "inner_val_sessions": inner_val_sessions,
            "embargo": embargo,
            "seed": seed,
            "device": device,
        }
        self.checkpoints: MutableMapping[str, Any] = {} if checkpoints is None else checkpoints
        self.diagnostics: dict[str, Any] = {}
        self._members: list[dict[str, Any]] = []
        self._tickers: list[str] = []
        self._tail: pd.DataFrame | None = None
        self._smear = 1.0
        self._seed_smear: list[float] = []

    # ---- data ------------------------------------------------------------------------------

    def _panel(self, frame: pd.DataFrame, scaler: Scaler, wanted: pd.Index | None = None) -> _Panel:
        """``frame`` sorted by (ticker, date). ``wanted``: restrict window ends to these labels."""
        import torch

        c = self.config
        raw = frame[c["features"]].to_numpy(dtype=np.float64)
        complete = np.isfinite(raw).all(axis=1)
        ends = window_ends(frame[TICKER].to_numpy(), complete, c["seq_len"])
        if wanted is not None:
            ends &= frame.index.isin(wanted)
        z = np.where(complete[:, None], scaler.transform(raw), 0.0).astype(np.float32)
        codes = pd.Categorical(frame[TICKER], categories=self._tickers).codes.astype(np.int64)
        if (codes < 0).any():
            raise ValueError(f"{self.name}: tickers not seen in training")
        device = resolve_device(c["device"])
        pos = np.flatnonzero(ends)
        return _Panel(
            torch.from_numpy(z).to(device), torch.from_numpy(codes).to(device), pos, frame.index[pos]
        )

    def _forward(self, net: Any, panel: _Panel, ends: Any) -> Any:
        return net(gather_windows(panel.x, ends, self.config["seq_len"]), panel.codes[ends])

    def _predict_panel(self, net: Any, panel: _Panel) -> FloatArray:
        import torch

        net.eval()
        out: list[Any] = []
        with torch.no_grad():
            ends = torch.from_numpy(panel.ends).to(panel.x.device)
            for start in range(0, len(ends), PREDICT_CHUNK):
                out.append(self._forward(net, panel, ends[start : start + PREDICT_CHUNK]).cpu())
        return torch.cat(out).numpy().astype(np.float64) if out else np.empty(0)

    # ---- training --------------------------------------------------------------------------

    def _new_net(self, seed: int) -> Any:
        import torch

        c = self.config
        torch.manual_seed(seed)
        n_tickers = len(self._tickers) if c["ticker_embedding"] else 0
        net = build_net(
            len(c["features"]), c["hidden"], c["layers"], c["dropout"], n_tickers, c["embedding_dim"]
        )
        return net.to(resolve_device(c["device"]))

    def _train(
        self,
        net: Any,
        panel: _Panel,
        y: FloatArray,
        seed: int,
        epochs: int,
        val: tuple[_Panel, FloatArray] | None,
    ) -> tuple[int, float]:
        """Train for at most ``epochs`` epochs. With ``val``, stop after ``patience`` epochs without
        improvement and return (best epoch count, best validation MSE); the net is left as trained."""
        import torch

        c = self.config
        device = panel.x.device
        opt = torch.optim.AdamW(net.parameters(), lr=c["lr"])
        gen = torch.Generator().manual_seed(seed)
        ends = torch.from_numpy(panel.ends).to(device)
        target = torch.from_numpy(y.astype(np.float32)).to(device)
        best_epoch, best, since = 0, float("inf"), 0
        for epoch in range(1, epochs + 1):
            net.train()
            order = torch.randperm(len(ends), generator=gen).to(device)
            for start in range(0, len(order), c["batch_size"]):
                batch = order[start : start + c["batch_size"]]
                loss = ((self._forward(net, panel, ends[batch]) - target[batch]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if val is None:
                continue
            score = float(((self._predict_panel(net, val[0]) - val[1]) ** 2).mean())
            if not np.isfinite(score):
                raise ValueError(f"{self.name}: validation loss is not finite at epoch {epoch} (seed {seed})")
            if score < best:
                best_epoch, best, since = epoch, score, 0
            else:
                since += 1
                if since >= c["patience"]:
                    break
        return (best_epoch, best) if val is not None else (epochs, float("nan"))

    def _early_stop(
        self, seed: int, inner: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame
    ) -> tuple[int, float, int, int]:
        """Train on the inner block with early stopping on the validation block. Returns the best
        epoch count, the validation MSE of $y$ at that epoch, and the two sample sizes."""
        scaler = Scaler.fit(inner[self.config["features"]].to_numpy(dtype=np.float64))
        p_inner, p_val = self._panel(full, scaler, inner.index), self._panel(full, scaler, val.index)
        y_inner = full.loc[p_inner.frame_index, "y"].to_numpy(dtype=np.float64)
        y_val = full.loc[p_val.frame_index, "y"].to_numpy(dtype=np.float64)
        mean, std = float(y_inner.mean()), float(y_inner.std())
        net = self._new_net(seed)
        val_set = (p_val, (y_val - mean) / std)
        epochs, score = self._train(
            net, p_inner, (y_inner - mean) / std, seed, self.config["max_epochs"], val_set
        )
        return epochs, score * std**2, len(p_inner.ends), len(p_val.ends)

    def _fit_seed(
        self, seed: int, rows: pd.DataFrame, inner: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame
    ) -> dict[str, Any]:
        r"""One ensemble member: early-stopped epoch count on the inner split, then a refit on all rows.

        The network is trained on the standardised target $(y-\bar y)/s_y$ (training rows only), so
        its output starts at the right level; forecasts are mapped back with the same $\bar y, s_y$.
        """
        epochs, score, n_inner, n_val = self._early_stop(seed, inner, val, full)
        scaler = Scaler.fit(rows[self.config["features"]].to_numpy(dtype=np.float64))
        panel = self._panel(full, scaler, rows.index)
        y = full.loc[panel.frame_index, "y"].to_numpy(dtype=np.float64)
        mean, std = float(y.mean()), float(y.std())
        net = self._new_net(seed)
        self._train(net, panel, (y - mean) / std, seed, epochs, None)
        return {
            "state": {k: v.cpu().numpy() for k, v in net.state_dict().items()},
            "mean": scaler.mean,
            "std": scaler.std,
            "y_mean": mean,
            "y_std": std,
            "epochs": epochs,
            "val_mse": score,
            "n_train": len(panel.ends),
            "n_inner": n_inner,
            "n_val": n_val,
        }

    def _member_predict(self, member: dict[str, Any], frame: pd.DataFrame, wanted: pd.Index) -> pd.Series:
        import torch

        panel = self._panel(frame, Scaler(member["mean"], member["std"]), wanted)
        net = self._new_net(0)
        net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in member["state"].items()})
        values = self._predict_panel(net, panel) * member["y_std"] + member["y_mean"]
        return pd.Series(values, index=panel.frame_index)

    def validation_score(self, train: pd.DataFrame) -> tuple[int, float]:
        """Early-stopped epoch count and validation MSE of the first seed on the inner split
        (used to choose the architecture; nothing is refitted or kept)."""
        c = self.config
        full = train.sort_values([TICKER, "date"])
        self._tickers = sorted(full[TICKER].unique())
        rows = full.loc[full["y"].notna()]
        calendar = pd.DatetimeIndex(np.sort(full["date"].unique()))
        inner, val = inner_split(rows, calendar, inner_val_start(full, c["inner_val_sessions"]), c["embargo"])
        epochs, score, _, _ = self._early_stop(c["seed"], inner, val, full)
        return epochs, score

    def fit(self, train: pd.DataFrame) -> Self:
        c = self.config
        full = train.sort_values([TICKER, "date"])
        self._tickers = sorted(full[TICKER].unique())
        rows = full.loc[full["y"].notna()]
        calendar = pd.DatetimeIndex(np.sort(full["date"].unique()))
        val_start = inner_val_start(full, c["inner_val_sessions"])
        inner, val = inner_split(rows, calendar, val_start, c["embargo"])
        ident = {"config": c, "device": resolve_device(c["device"]), "version": CHECKPOINT_VERSION}
        key = f"{self.name}_{spec_hash(ident)[:12]}/{calendar[-1]:%Y%m%d}"
        self._members = []
        for k in range(c["n_seeds"]):
            seed = c["seed"] + k
            if f"{key}/{seed}" not in self.checkpoints:
                self.checkpoints[f"{key}/{seed}"] = self._fit_seed(seed, rows, inner, val, full)
            member = self.checkpoints[f"{key}/{seed}"]
            self._members.append(member)
            log.info(
                "%s seed %d: %d epochs, validation MSE %.5f",
                self.name,
                seed,
                member["epochs"],
                member["val_mse"],
            )
        fitted = pd.concat([self._member_predict(m, full, rows.index) for m in self._members], axis=1)
        resid = full.loc[fitted.index, "y"].to_numpy(dtype=np.float64)[:, None] - fitted.to_numpy()
        self._seed_smear = [smearing_factor(resid[:, k]) for k in range(resid.shape[1])]
        self._smear = smearing_factor(resid.mean(axis=1))
        self._tail = full.groupby(TICKER, sort=False).tail(c["seq_len"] - 1)[["date", TICKER, *c["features"]]]
        dropped = len(rows) - len(fitted)
        if dropped:
            log.info(
                "%s: %d realised training rows without a complete %d-day window left out",
                self.name,
                dropped,
                c["seq_len"],
            )
        self.diagnostics["extra"] = {
            "epochs": [m["epochs"] for m in self._members],
            "val_mse": [m["val_mse"] for m in self._members],
            "seed_smear": self._seed_smear,
            "smear": self._smear,
            "n_train": self._members[0]["n_train"],
            "n_inner": self._members[0]["n_inner"],
            "n_val": self._members[0]["n_val"],
            "dropped_incomplete_window": dropped,
            "val_start": str(val_start.date()),
        }
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self._tail is None:
            raise ValueError(f"{self.name}: predict called before fit")
        c = self.config
        if X["date"].min() <= self._tail["date"].max():
            raise ValueError(f"{self.name}: the block must start after the refit date")
        block = X[["date", TICKER, *c["features"]]]
        frame = pd.concat([self._tail.assign(_block=False), block.assign(_block=True)], ignore_index=True)
        frame["_label"] = [*([None] * len(self._tail)), *X.index]
        frame = frame.sort_values([TICKER, "date"], ignore_index=True)
        wanted = frame.index[frame["_block"].to_numpy()]
        logs = pd.concat([self._member_predict(m, frame, wanted) for m in self._members], axis=1)
        if len(logs) != len(X):
            raise ValueError(f"{self.name}: {len(X) - len(logs)} block rows have no complete window")
        labels = frame.loc[logs.index, "_label"].to_numpy()
        values = np.exp(logs.to_numpy().mean(axis=1)) * self._smear
        seeds = np.exp(logs.to_numpy()) * np.asarray(self._seed_smear)[None, :]
        self.diagnostics["seed_forecasts"] = pd.DataFrame(
            seeds, index=pd.Index(labels), columns=[c["seed"] + k for k in range(seeds.shape[1])]
        ).reindex(X.index)
        return pd.Series(values, index=pd.Index(labels)).reindex(X.index)
