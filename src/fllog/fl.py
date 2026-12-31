"""Federated learning core: client, strategy, byte counter, persistent client state, driver.

Clients use the ``NumPyClient`` interface of Flower and aggregation uses the ``FedAvg`` strategy of Flower.
The round loop runs in an in-process sequential driver (much faster than the Ray backend on a single-GPU
machine and fully repeatable). The driver does what the Flower server does: it sends the global parameters
to the selected clients, collects the ``fit`` results and aggregates them with the ``aggregate_fit`` method
of the strategy.

Communication cost is measured by summing the ``nbytes`` of the arrays actually sent. The theoretical
formula is used only as a check.

Client state (parameters kept locally, the update of the previous round, μ_k) is held in a persistent store
keyed by client id. Client objects can be recreated in every round of a Flower simulation, so this state
lives in the store and never in the object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import torch
from flwr.client import NumPyClient
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from .protocol import dasi_candidates, dasi_loss, focal_loss, inverse_frequency_alpha, loss_fn
from .seed import make_rng
from .train import bucket_batches, free_cache, to_device
from .windows import WindowSet

BODY_PREFIXES = ("embedding.", "lstm.")
HEAD_PREFIXES = ("head.",)


def param_keys(model: torch.nn.Module, share: str = "all") -> list[str]:
    """Names of the shared parameters. share: all (full model) | body (embedding + LSTM) | lstm (LSTM only) | head (head only) | embhead (embedding + head) | lstmhead (LSTM + head)."""
    keys = list(model.state_dict().keys())
    if share == "all":
        return keys
    if share == "body":
        return [k for k in keys if k.startswith(BODY_PREFIXES)]
    if share == "lstm":
        return [k for k in keys if k.startswith("lstm.")]
    if share == "head":                                   # reverse partial sharing: head only
        return [k for k in keys if k.startswith(HEAD_PREFIXES)]
    if share == "embhead":                                # reverse partial sharing: embedding + head (LSTM stays local)
        return [k for k in keys if k.startswith(("embedding.",) + HEAD_PREFIXES)]
    if share == "lstmhead":                               # embedding stays local, the rest is shared (LG-FedAvg variant)
        return [k for k in keys if k.startswith(("lstm.",) + HEAD_PREFIXES)]
    raise ValueError(f"Unknown sharing type: {share}")


def get_arrays(model: torch.nn.Module, keys: Sequence[str]) -> list[np.ndarray]:
    sd = model.state_dict()
    return [sd[k].detach().cpu().numpy().copy() for k in keys]


def set_arrays(model: torch.nn.Module, keys: Sequence[str], arrays: Sequence[np.ndarray]) -> None:
    sd = model.state_dict()
    for k, a in zip(keys, arrays):
        sd[k].copy_(torch.from_numpy(np.asarray(a)).to(sd[k].device, sd[k].dtype))


def nbytes(arrays: Sequence[np.ndarray]) -> int:
    return int(sum(np.asarray(a).nbytes for a in arrays))


class ByteCounter:
    """Downlink (server → client) and uplink (client → server) traffic per round, in bytes."""

    def __init__(self) -> None:
        self.down: list[int] = []
        self.up: list[int] = []
        self.extra: dict[str, int] = {}          # one-off traffic (e.g. vocabulary setup)

    def start_round(self) -> None:
        self.down.append(0); self.up.append(0)

    def add_down(self, arrays: Sequence[np.ndarray], n_clients: int = 1) -> None:
        self.down[-1] += nbytes(arrays) * n_clients

    def add_up(self, arrays: Sequence[np.ndarray]) -> None:
        self.up[-1] += nbytes(arrays)

    def cumulative_mb(self) -> np.ndarray:
        return np.cumsum(np.array(self.down) + np.array(self.up)) / 2**20

    @staticmethod
    def theoretical_bytes(n_selected: int, p_down: int, p_up: int, bits: int = 32) -> int:
        """Traffic of one round = |S_t| · (P↓ + P↑) · b / 8."""
        return n_selected * (p_down + p_up) * bits // 8


class ClientStateStore:
    """Persistent state keyed by client id (local parameters, previous update, μ_k …)."""

    def __init__(self) -> None:
        self._state: dict[int, dict[str, object]] = {}

    def get(self, cid: int) -> dict[str, object]:
        return self._state.setdefault(int(cid), {})

    def save_arrays(self, cid: int, name: str, arrays: Sequence[np.ndarray]) -> None:
        self.get(cid)[name] = [np.array(a, copy=True) for a in arrays]

    def load_arrays(self, cid: int, name: str) -> list[np.ndarray] | None:
        return self.get(cid).get(name)  # type: ignore[return-value]


class CountingFedAvg(FedAvg):
    """Flower FedAvg plus counting of the uplink traffic. Aggregation is the own code of Flower."""

    def __init__(self, counter: ByteCounter, **kw):
        super().__init__(min_fit_clients=1, min_evaluate_clients=1, min_available_clients=1, inplace=False, **kw)
        self.counter = counter

    def aggregate_fit(self, server_round, results, failures):
        for _, res in results:
            self.counter.add_up(parameters_to_ndarrays(res.parameters))
        return super().aggregate_fit(server_round, results, failures)


class _Proxy(ClientProxy):
    """Minimal client proxy the driver uses to pass results to the Flower strategy."""

    def get_properties(self, *a, **k): raise NotImplementedError
    def get_parameters(self, *a, **k): raise NotImplementedError
    def fit(self, *a, **k): raise NotImplementedError
    def evaluate(self, *a, **k): raise NotImplementedError
    def reconnect(self, *a, **k): raise NotImplementedError


@dataclass
class LocalConfig:
    lr: float = 1e-3
    batch_size: int = 256
    local_epochs: int = 1
    max_local_samples: int = 4096      # local training budget per round (samples); a client with less data uses all of its data
    mode: str = "masked"
    mu: float = 0.0                    # FedProx coefficient: (μ/2)·‖θ_p − θ_p^g‖² is added to the local loss (shared parameters only)
    sfl_gamma: float = 0.0             # focusing exponent γ of the Sequence Focal Loss (0 = off)
    sfl_alpha: float = 0.0             # SFL inverse frequency exponent β_α (0 = no class weights); α_c from the local target frequency
    sfl_clip: float = 10.0             # upper bound of α_c
    dasi_lambda: float = 0.0           # DASI coefficient λ (0 = off): λ · unlikelihood is added to the loss
    dasi_k: int = 4                    # number of synthetic negatives per sample
    dasi_head_only: bool = False       # True: the DASI gradient is applied to the head only (the body is not affected by this loss)
    dgc: bool = False                  # DGC-FedProx: μ is dynamic per client and round; ``mu`` becomes the initial value μ₀
    dgc_beta: float = 0.5              # exponential smoothing
    dgc_min: float = 0.1               # μ_min = dgc_min · μ₀
    dgc_max: float = 1.5               # μ_max = dgc_max · μ₀


def flat(arrays: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def dgc_mu(mu_prev: float, cos: float, mu0: float, beta: float = 0.5, lo: float = 0.1, hi: float = 1.5) -> float:
    """DGC-FedProx: μ_k ← clip(β·μ_k + (1−β)·μ₀·(1 − cos), μ_min, μ_max), μ_min = lo·μ₀, μ_max = hi·μ₀.

    cos: cosine similarity between the local update of the client in the PREVIOUS round and the global update.
    With high alignment (cos → 1) μ falls to the lower bound (local freedom); with low or negative alignment it rises to the upper bound.
    """
    return float(np.clip(beta * mu_prev + (1.0 - beta) * mu0 * (1.0 - cos), lo * mu0, hi * mu0))


class LogClient(NumPyClient):
    """One client. The model object is shared by all clients (for memory and speed). On every ``fit`` call the
    shared parameters are loaded from the server and the local ones from the client state."""

    def __init__(self, cid: int, model: torch.nn.Module, train_ws: WindowSet, cfg: LocalConfig, store: ClientStateStore, device,
                 share: str, seed: int, init_arrays: Sequence[np.ndarray] | None = None):
        self.cid, self.model, self.ws, self.cfg, self.store, self.device, self.seed = cid, model, train_ws, cfg, store, device, int(seed)
        self._mu_now = float(cfg.mu)
        self._alpha = None
        if cfg.sfl_alpha > 0:                               # α_c is computed from the own training targets of the client only
            V = model.state_dict()["head.bias"].shape[0]
            self._alpha = inverse_frequency_alpha(train_ws.targets(), V, cfg.sfl_alpha, cfg.sfl_clip).to(device)
        self._dasi = None
        if cfg.dasi_lambda > 0:                             # the candidate matrix is built from the own training data of the client only
            V = model.state_dict()["head.bias"].shape[0]
            xa, _, ya, _ = train_ws.batch(np.arange(len(train_ws)))
            self._dasi = dasi_candidates(xa, ya, V).to(device)
        self.shared = param_keys(model, share)
        self.local = [k for k in model.state_dict().keys() if k not in self.shared]
        if self.local and store.load_arrays(cid, "local") is None and init_arrays is not None:
            store.save_arrays(cid, "local", init_arrays)

    def get_parameters(self, config):
        return get_arrays(self.model, self.shared)

    def _load(self, parameters) -> None:
        set_arrays(self.model, self.shared, parameters)
        if self.local:
            set_arrays(self.model, self.local, self.store.load_arrays(self.cid, "local"))

    def _train(self, rnd: int) -> tuple[float, int]:
        # Sampling is derived from the triple (seed, client, round): the client object is stateless and
        # the result does not depend on the order in which clients are run.
        rng = make_rng(self.seed, "fit", self.cid, rnd)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        mu = float(self._mu_now)
        if mu > 0:                                         # FedProx (Li et al., 2020): the global shared parameters at the start of the round are the anchor
            named = dict(self.model.named_parameters())
            prox = [(named[k], named[k].detach().clone()) for k in self.shared]
        n = len(self.ws)
        total, seen = 0.0, 0
        gen = torch.Generator().manual_seed(int(rng.integers(0, 2**31 - 1))) if self._dasi is not None else None
        for _ in range(self.cfg.local_epochs):
            subset = None if n <= self.cfg.max_local_samples else np.sort(rng.choice(n, self.cfg.max_local_samples, replace=False))
            for idx in bucket_batches(self.ws, self.cfg.batch_size, rng, subset=subset):
                self.model.train()
                x, l, y = to_device(self.ws.batch(idx)[:3], self.device)
                hid = self.model.drop(self.model.encode(x, l))
                logits = self.model.head(hid)
                if self.cfg.sfl_gamma > 0 or self._alpha is not None:
                    loss = focal_loss(logits, y, self.cfg.mode, self.cfg.sfl_gamma, self._alpha)
                else:
                    loss = loss_fn(logits, y, self.cfg.mode)
                if self._dasi is not None:
                    lg = self.model.head(hid.detach()) if self.cfg.dasi_head_only else logits
                    ul, _ = dasi_loss(lg, x, y, self._dasi, self.cfg.dasi_k, gen)
                    loss = loss + self.cfg.dasi_lambda * ul
                opt.zero_grad(set_to_none=True); loss.backward()
                if mu > 0:                                 # ∇[(μ/2)·‖θ − θ^g‖²] = μ·(θ − θ^g); not applied to the parameters that stay local
                    with torch.no_grad():
                        for prm, anchor in prox:
                            if prm.grad is not None:
                                prm.grad.add_(prm.detach() - anchor, alpha=mu)
                opt.step()
                total += float(loss.detach()) * len(idx); seen += len(idx)
        return total / max(seen, 1), seen

    def _dgc_step(self, parameters) -> tuple[float, float]:
        """The μ_k of this round and the cosine used. The computation is entirely local: the client stores the global
        parameters it downloaded in the previous round it took part in and its own update in that round. The global
        update is the difference of two consecutive downloaded global parameters (no extra communication). On first participation μ_k = μ₀."""
        st = self.store.get(self.cid)
        mu0 = float(self.cfg.mu)
        prev_g, prev_u = st.get("dgc_prev_global"), st.get("dgc_prev_update")
        if prev_g is None or prev_u is None:
            return mu0, float("nan")
        cos = cosine(prev_u, flat(parameters) - prev_g)
        return dgc_mu(float(st.get("dgc_mu", mu0)), cos, mu0, self.cfg.dgc_beta, self.cfg.dgc_min, self.cfg.dgc_max), cos

    def fit(self, parameters, config):
        self._load(parameters)
        cos = float("nan")
        if self.cfg.dgc and self.cfg.mu > 0:
            self._mu_now, cos = self._dgc_step(parameters)
        else:
            self._mu_now = float(self.cfg.mu)
        loss, seen = self._train(int(config.get("round", 0)))
        if self.local:
            self.store.save_arrays(self.cid, "local", get_arrays(self.model, self.local))
        out = get_arrays(self.model, self.shared)
        if self.cfg.dgc and self.cfg.mu > 0:
            st = self.store.get(self.cid)
            g = flat(parameters)
            st["dgc_prev_global"], st["dgc_prev_update"], st["dgc_mu"] = g, flat(out) - g, self._mu_now
        return out, len(self.ws), {"loss": loss, "seen": seen, "mu": float(self._mu_now), "cos": cos}

    def load_for_eval(self, parameters) -> None:
        """Loads the model as seen by this client for evaluation (shared + local parameters)."""
        self._load(parameters)


@dataclass
class FLHistory:
    rounds: list = field(default_factory=list)
    train_loss: list = field(default_factory=list)
    down_bytes: list = field(default_factory=list)
    up_bytes: list = field(default_factory=list)
    evals: list = field(default_factory=list)       # [(round, result dictionary)]
    drift: list = field(default_factory=list)       # client drift measures per round
    mu: list = field(default_factory=list)          # μ_k values of the clients per round (in the order of the selected clients)
    cos: list = field(default_factory=list)         # cosines used by DGC
    selected: list = field(default_factory=list)    # clients selected per round


def drift_stats(deltas: Sequence[np.ndarray], delta_g: np.ndarray) -> dict:
    """Client drift measures (one round). Δ_k = θ_k − θ^g(old), Δ^g = θ^g(new) − θ^g(old).

    cos_global   cosine of the client update with the global update (mean, minimum)
    cos_pair     mean of the pairwise cosines between client updates
    ratio        ‖Δ^g‖ / mean ‖Δ_k‖; near 1 the updates point the same way, near 0 they cancel out
    """
    norms = np.array([np.linalg.norm(d) for d in deltas])
    cg = np.array([cosine(d, delta_g) for d in deltas])
    U = np.stack([d / n if n > 0 else d for d, n in zip(deltas, norms)])
    G = U @ U.T
    iu = np.triu_indices(len(deltas), 1)
    return {"cos_global_mean": float(cg.mean()), "cos_global_min": float(cg.min()), "cos_pair_mean": float(G[iu].mean()) if len(iu[0]) else 1.0,
            "norm_client_mean": float(norms.mean()), "norm_global": float(np.linalg.norm(delta_g)),
            "ratio": float(np.linalg.norm(delta_g) / norms.mean()) if norms.mean() > 0 else 0.0}


def run_fedavg(model, clients: Sequence[LogClient], rounds: int, participation: float, rng: np.random.Generator, device,
               eval_fn: Callable[[int, list[np.ndarray]], dict] | None = None, eval_rounds: Sequence[int] = ()) -> tuple[list[np.ndarray], FLHistory, ByteCounter]:
    """FedAvg round loop (in-process equivalent of the Flower server).

    Every round: a client subset is selected → the global shared parameters are sent (downlink is counted) →
    every client trains locally → the results are averaged by Flower FedAvg with weights given by sample counts
    (uplink is counted).
    """
    counter = ByteCounter()
    strategy = CountingFedAvg(counter)
    keys = clients[0].shared
    global_arrays = get_arrays(model, keys)
    hist = FLHistory()
    K = len(clients)
    m = max(1, int(round(participation * K)))
    for t in range(1, rounds + 1):
        counter.start_round()
        selected = np.sort(rng.choice(K, m, replace=False)) if m < K else np.arange(K)
        counter.add_down(global_arrays, n_clients=len(selected))
        results, losses, deltas, mus, coss = [], [], [], [], []
        g_old = flat(global_arrays)
        for k in selected:
            arrays, n_k, metrics = clients[k].fit(global_arrays, {"round": t})
            results.append((_Proxy(str(k)), FitRes(Status(Code.OK, ""), ndarrays_to_parameters(arrays), n_k, {"loss": metrics["loss"], "seen": metrics["seen"]})))
            losses.append((metrics["loss"], metrics["seen"]))
            deltas.append(flat(arrays) - g_old); mus.append(metrics.get("mu", 0.0)); coss.append(metrics.get("cos", float("nan")))
        params, _ = strategy.aggregate_fit(t, results, [])
        global_arrays = parameters_to_ndarrays(params)
        hist.drift.append(drift_stats(deltas, flat(global_arrays) - g_old))
        hist.mu.append([float(x) for x in mus]); hist.cos.append([float(x) for x in coss]); hist.selected.append([int(k) for k in selected])
        hist.rounds.append(t)
        hist.train_loss.append(float(sum(l * s for l, s in losses) / max(sum(s for _, s in losses), 1)))
        hist.down_bytes.append(counter.down[-1]); hist.up_bytes.append(counter.up[-1])
        if eval_fn is not None and t in eval_rounds:
            hist.evals.append((t, eval_fn(t, global_arrays)))
        free_cache(device)
    set_arrays(model, keys, global_arrays)
    return global_arrays, hist, counter


def run_local_only(model, clients: Sequence[LogClient], rounds: int, init_arrays: Sequence[np.ndarray], device,
                   eval_fn: Callable[[int, list[list[np.ndarray]]], dict] | None = None, eval_rounds: Sequence[int] = ()) -> tuple[list[list[np.ndarray]], FLHistory]:
    """Local only: every client trains alone from the same initialisation with the same local budget. There is no communication."""
    keys = clients[0].shared
    per_client = [[np.array(a, copy=True) for a in init_arrays] for _ in clients]
    hist = FLHistory()
    for t in range(1, rounds + 1):
        losses = []
        for k, c in enumerate(clients):
            arrays, _, metrics = c.fit(per_client[k], {"round": t})
            per_client[k] = arrays
            losses.append((metrics["loss"], metrics["seen"]))
        hist.rounds.append(t)
        hist.train_loss.append(float(sum(l * s for l, s in losses) / max(sum(s for _, s in losses), 1)))
        hist.down_bytes.append(0); hist.up_bytes.append(0)
        if eval_fn is not None and t in eval_rounds:
            hist.evals.append((t, eval_fn(t, per_client)))
        free_cache(device)
    return per_client, hist
