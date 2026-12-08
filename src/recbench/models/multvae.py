"""Mult-VAE: a variational autoencoder for collaborative filtering (PyTorch).

Input:  one user's like vector over all items (1 = liked), L2-normalized, with dropout.
Network (default, as in the paper):  items -> 600 -> 200 (latent) -> 600 -> items, tanh.
  * The encoder outputs a mean and log-variance for a Gaussian over the latent "taste".
  * During training a latent vector is sampled (reparameterization trick); for scoring
    the mean is used.
  * The decoder outputs one logit per item; softmax turns them into a distribution.

Loss = reconstruction + beta * KL
  * multinomial likelihood (default): -sum_i x_i log softmax(logits)_i, so all items
    compete for a fixed probability budget, which suits ranking
  * gaussian likelihood (ablation):   sum_i (x_i - logits_i)^2, items scored independently
  * KL annealing: beta grows linearly from 0 to beta_cap over anneal_steps updates
    (ablation: anneal=False keeps beta fixed at beta_cap, e.g. 1.0 for a standard VAE)
  * variational=False (Mult-DAE ablation): same network without sampling or KL term

New users need no special handling: the encoder computes their latent vector from
whatever likes they have. During training the validation users are scored every
`eval_every` epochs and the weights of the best epoch are kept.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Recommender


def _dense_rows(X: sp.csr_matrix, rows, device) -> torch.Tensor:
    """Rows of a binary sparse matrix as a dense float tensor on `device`."""
    sub = X[rows].tocoo()
    out = torch.zeros(sub.shape, device=device)
    if sub.nnz:
        r = torch.as_tensor(sub.row, dtype=torch.long, device=device)
        c = torch.as_tensor(sub.col, dtype=torch.long, device=device)
        out[r, c] = 1.0
    return out


class _Net(nn.Module):
    def __init__(self, n_items: int, hidden_dim: int, latent_dim: int, dropout: float, variational: bool):
        super().__init__()
        self.variational, self.latent_dim = variational, latent_dim
        self.drop = nn.Dropout(dropout)
        self.enc1 = nn.Linear(n_items, hidden_dim)
        self.enc2 = nn.Linear(hidden_dim, 2 * latent_dim if variational else latent_dim)
        self.dec1 = nn.Linear(latent_dim, hidden_dim)
        self.dec2 = nn.Linear(hidden_dim, n_items)
        for layer in (self.enc1, self.enc2, self.dec1, self.dec2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.normal_(layer.bias, std=0.001)

    def forward(self, x: torch.Tensor):
        h = self.drop(F.normalize(x, dim=1))
        h = self.enc2(torch.tanh(self.enc1(h)))
        if self.variational:
            mu, logvar = h[:, :self.latent_dim], h[:, self.latent_dim:]
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
            kl = 0.5 * torch.sum(-logvar + logvar.exp() + mu.pow(2) - 1.0, dim=1).mean()
        else:
            # Mult-DAE (as in the reference code): tanh at the bottleneck too.
            z, kl = torch.tanh(h), torch.zeros((), device=x.device)
        return self.dec2(torch.tanh(self.dec1(z))), kl


class MultVAE(Recommender):
    uses_validation = True
    file_ext = ".pt"

    def __init__(self, hidden_dim: int = 600, latent_dim: int = 200, dropout: float = 0.5,
                 lr: float = 1e-3, weight_decay: float = 0.0, batch_size: int = 500,
                 n_epochs: int = 200, beta_cap: float = 0.2, anneal_steps: int = 200_000,
                 anneal: bool = True, likelihood: str = "multinomial", variational: bool = True,
                 patience: int | None = None, eval_every: int = 1, seed: int = 0,
                 device: str = "auto", tf32: bool = True, verbose: bool = False):
        if likelihood not in ("multinomial", "gaussian"):
            raise ValueError("likelihood must be 'multinomial' or 'gaussian'")
        self.params_ = dict(hidden_dim=int(hidden_dim), latent_dim=int(latent_dim), dropout=float(dropout),
                            lr=float(lr), weight_decay=float(weight_decay), batch_size=int(batch_size),
                            n_epochs=int(n_epochs), beta_cap=float(beta_cap), anneal_steps=int(anneal_steps),
                            anneal=bool(anneal), likelihood=likelihood, variational=bool(variational),
                            patience=None if patience is None else int(patience), eval_every=int(eval_every),
                            seed=int(seed), device=device, tf32=bool(tf32), verbose=bool(verbose))
        for k, v in self.params_.items():
            setattr(self, k, v)
        self.net_ = None

    # ------------------------------------------------------------------ helpers
    def _device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _build(self, n_items: int):
        torch.backends.cuda.matmul.allow_tf32 = self.tf32
        torch.backends.cudnn.allow_tf32 = self.tf32
        self.device_ = self._device()
        self.n_items_ = n_items
        self.net_ = _Net(n_items, self.hidden_dim, self.latent_dim, self.dropout, self.variational).to(self.device_)

    def _beta(self, step: int) -> float:
        if not self.variational:
            return 0.0
        if not self.anneal:
            return self.beta_cap
        return min(self.beta_cap, step / self.anneal_steps)

    @torch.no_grad()
    def val_ndcg(self, X_in: sp.csr_matrix, X_out: sp.csr_matrix, k: int = 100, batch: int = 2000) -> float:
        """NDCG@k computed on the GPU (same definition as recbench.metrics.ndcg_at_k)."""
        self.net_.eval()
        discount = 1.0 / torch.log2(torch.arange(2, k + 2, device=self.device_, dtype=torch.float32))
        cum = torch.cat([torch.zeros(1, device=self.device_), torch.cumsum(discount, 0)])
        total, n = 0.0, 0
        for s in range(0, X_in.shape[0], batch):
            rows = np.arange(s, min(s + batch, X_in.shape[0]))
            xin, xout = _dense_rows(X_in, rows, self.device_), _dense_rows(X_out, rows, self.device_)
            logits, _ = self.net_(xin)
            logits[xin > 0] = -float("inf")
            top = torch.topk(logits, k, dim=1).indices
            dcg = (xout.gather(1, top) * discount).sum(1)
            idcg = cum[xout.sum(1).long().clamp(max=k)]
            total += (dcg / idcg).sum().item()
            n += len(rows)
        return total / n

    # ------------------------------------------------------------------ training
    def fit(self, X_train: sp.csr_matrix, X_val_in: sp.csr_matrix | None = None,
            X_val_out: sp.csr_matrix | None = None) -> "MultVAE":
        torch.manual_seed(self.seed)
        rng = np.random.RandomState(self.seed)
        X_train = X_train.tocsr()
        self._build(X_train.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        has_val = X_val_in is not None and X_val_out is not None

        step, best, best_state, since_best = 0, -1.0, None, 0
        self.history_ = []
        for epoch in range(1, self.n_epochs + 1):
            t0 = time.time()
            self.net_.train()
            perm = rng.permutation(X_train.shape[0])
            loss_sum, n_batches = 0.0, 0
            for s in range(0, len(perm), self.batch_size):
                x = _dense_rows(X_train, perm[s:s + self.batch_size], self.device_)
                logits, kl = self.net_(x)
                if self.likelihood == "multinomial":
                    recon = -(F.log_softmax(logits, dim=1) * x).sum(1).mean()
                else:
                    recon = (x - logits).pow(2).sum(1).mean()
                beta = self._beta(step)
                loss = recon + beta * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step += 1
                loss_sum += loss.item()
                n_batches += 1
            rec = {"epoch": epoch, "loss": loss_sum / n_batches, "beta": beta, "train_s": time.time() - t0}

            if has_val and epoch % self.eval_every == 0:
                ndcg = self.val_ndcg(X_val_in, X_val_out)
                rec["val_ndcg@100"] = ndcg
                if ndcg > best:
                    best, since_best = ndcg, 0
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.net_.state_dict().items()})
                    self.best_epoch_ = epoch
                else:
                    since_best += self.eval_every
            self.history_.append(rec)
            if self.verbose:
                msg = f"  epoch {epoch}/{self.n_epochs}: loss {rec['loss']:.2f}  beta {beta:.3f}  {rec['train_s']:.1f}s"
                if "val_ndcg@100" in rec:
                    msg += f"  val ndcg@100 {rec['val_ndcg@100']:.4f}  best {best:.4f}"
                print(msg, flush=True)
            if self.patience is not None and has_val and since_best >= self.patience:
                if self.verbose:
                    print(f"  early stop: no improvement for {since_best} epochs", flush=True)
                break

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.best_val_ndcg_ = best if has_val else None
        return self

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def score(self, X_in: sp.csr_matrix) -> np.ndarray:
        self.net_.eval()
        x = _dense_rows(X_in.tocsr(), np.arange(X_in.shape[0]), self.device_)
        logits, _ = self.net_(x)
        return logits.float().cpu().numpy()

    # ------------------------------------------------------------------ save / load
    def save(self, path) -> None:
        torch.save({"params": self.params_, "n_items": self.n_items_,
                    "state_dict": {k: v.detach().cpu() for k, v in self.net_.state_dict().items()}}, path)

    @classmethod
    def load(cls, path, device: str = "auto") -> "MultVAE":
        ckpt = torch.load(path, map_location="cpu")
        params = dict(ckpt["params"], device=device)
        model = cls(**params)
        model._build(ckpt["n_items"])
        model.net_.load_state_dict(ckpt["state_dict"])
        return model
