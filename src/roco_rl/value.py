"""Learned value function for visible-state search leaf evaluation.

The value net maps the 182-dim player-visible observation to ``P(player wins)``.
It is trained on self-play / mixture games by ``roco_rl.train_value`` and used
optionally by ``roco_rl.search`` at search leaves (instead of only a handcrafted
HP/energy heuristic).  Inference needs NumPy only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


class NumpyValueNet:
    """Two-hidden-layer tanh MLP (obs_dim -> h1 -> h2 -> 1) -> win prob."""

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w3: np.ndarray,
        b3: np.ndarray,
        obs_mean: np.ndarray | None = None,
        obs_std: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.w1 = np.asarray(w1, dtype=np.float32)
        self.b1 = np.asarray(b1, dtype=np.float32)
        self.w2 = np.asarray(w2, dtype=np.float32)
        self.b2 = np.asarray(b2, dtype=np.float32)
        self.w3 = np.asarray(w3, dtype=np.float32).reshape(-1, 1)
        self.b3 = np.asarray(b3, dtype=np.float32).reshape(1)
        self.obs_dim = int(self.w1.shape[0])
        if obs_mean is None:
            obs_mean = np.zeros(self.obs_dim, dtype=np.float32)
        if obs_std is None:
            obs_std = np.ones(self.obs_dim, dtype=np.float32)
        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)
        self.obs_std = np.where(np.abs(self.obs_std) < 1e-6, 1.0, self.obs_std)
        self.metadata = dict(metadata or {})

    @classmethod
    def load(cls, path: str | Path) -> "NumpyValueNet":
        p = Path(path)
        with np.load(p, allow_pickle=False) as z:
            meta = {}
            if "metadata_json" in z:
                try:
                    meta = json.loads(str(z["metadata_json"]))
                except Exception:
                    meta = {}
            return cls(
                w1=z["w1"], b1=z["b1"], w2=z["w2"], b2=z["b2"],
                w3=z["w3"], b3=z["b3"],
                obs_mean=z["obs_mean"] if "obs_mean" in z else None,
                obs_std=z["obs_std"] if "obs_std" in z else None,
                metadata=meta,
            )

    def save(self, path: str | Path,
             extra: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {**self.metadata, **(extra or {})}
        np.savez_compressed(
            p,
            w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2,
            w3=self.w3, b3=self.b3,
            obs_mean=self.obs_mean, obs_std=self.obs_std,
            metadata_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
        )
        return p

    def logit(self, obs: np.ndarray) -> float:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.shape[0] != self.obs_dim:
            raise ValueError(f"observation dim {x.shape[0]} != value model {self.obs_dim}")
        x = (x - self.obs_mean) / self.obs_std
        h1 = np.tanh(x @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        return float((h2 @ self.w3 + self.b3)[0])

    def prob(self, obs: np.ndarray) -> float:
        return float(_sigmoid(np.asarray([self.logit(obs)], dtype=np.float32))[0])
