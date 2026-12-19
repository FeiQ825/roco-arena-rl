"""Deployable NumPy MLP policy and BattleAgent adapter for ranked PVP."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np

from .features import (
    ACTION_DIM,
    OBS_DIM,
    action_mask_and_map,
    encode_observation,
    get_default_data,
)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


class NumpyMLPPolicy:
    """Two-hidden-layer MLP scoring 28 fixed ranked-PVP actions.

    Saved as a single ``.npz`` file (weights + observation normalization);
    inference needs only NumPy and works without torch / SB3 / the simulator.
    """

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
        self.w3 = np.asarray(w3, dtype=np.float32)
        self.b3 = np.asarray(b3, dtype=np.float32)
        self.obs_dim = int(self.w1.shape[0])
        self.action_dim = int(self.w3.shape[1])
        if obs_mean is None:
            obs_mean = np.zeros(self.obs_dim, dtype=np.float32)
        if obs_std is None:
            obs_std = np.ones(self.obs_dim, dtype=np.float32)
        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)
        self.obs_std = np.where(np.abs(self.obs_std) < 1e-6, 1.0, self.obs_std)
        self.metadata = dict(metadata or {})

    @classmethod
    def load(cls, path: str | Path) -> "NumpyMLPPolicy":
        p = Path(path)
        with np.load(p, allow_pickle=False) as z:
            meta = {}
            if "metadata_json" in z:
                import json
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

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        import json
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {**self.metadata, **(extra or {})}
        np.savez_compressed(
            p,
            w1=self.w1, b1=self.b1,
            w2=self.w2, b2=self.b2,
            w3=self.w3, b3=self.b3,
            obs_mean=self.obs_mean, obs_std=self.obs_std,
            metadata_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
        )
        return p

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.shape[0] != self.obs_dim:
            raise ValueError(f"observation dim {x.shape[0]} != model {self.obs_dim}")
        x = (x - self.obs_mean) / self.obs_std
        h1 = _relu(x @ self.w1 + self.b1)
        h2 = _relu(h1 @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3

    def masked_probs(self, obs: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(action_mask, dtype=bool).reshape(-1)
        if mask.shape[0] != self.action_dim:
            raise ValueError(f"action mask dim {mask.shape[0]} != model {self.action_dim}")
        z = self.logits(obs)
        z = np.where(mask, z, -1e9).astype(np.float64)
        z -= np.max(z)
        ex = np.exp(z) * mask
        s = float(ex.sum())
        if s <= 0:
            # no valid action: return all-zero; caller must handle
            return np.zeros_like(ex)
        return (ex / s).astype(np.float32)

    def act(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        deterministic: bool = True,
        rng: random.Random | None = None,
        temperature: float = 1.0,
    ) -> int:
        mask = np.asarray(action_mask, dtype=bool).reshape(-1)
        if not mask.any():
            return 0
        if deterministic:
            z = self.logits(obs)
            z = np.where(mask, z, -1e9)
            return int(np.argmax(z))
        probs = self.masked_probs(obs, mask)
        if temperature != 1.0 and temperature > 0:
            z = np.log(np.maximum(probs, 1e-12)) / temperature
            z = np.where(mask, z, -1e9)
            z -= np.max(z)
            probs = np.exp(z) * mask
            probs = probs / max(1e-12, float(probs.sum()))
        r = (rng or random).random()
        acc = 0.0
        for i, p in enumerate(probs):
            if not mask[i]:
                continue
            acc += float(p)
            if r <= acc:
                return int(i)
        return int(np.flatnonzero(mask)[-1])


class PolicyAgent:
    """``roco_arena.agents.base.BattleAgent`` adapter around ``NumpyMLPPolicy``."""

    def __init__(
        self,
        model_path: str | Path,
        side_id: str = "player",
        *,
        deterministic: bool = True,
        seed: int = 0,
        data: Any = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.policy = NumpyMLPPolicy.load(self.model_path)
        self.side_id = side_id
        self.deterministic = deterministic
        self.rng = random.Random(seed)
        self._data = data

    def _get_data(self, ctx):
        if self._data is not None:
            return self._data
        tools = getattr(ctx, "tools", None) or {}
        d = tools.get("data")
        if d is not None:
            self._data = d
            return d
        self._data = get_default_data()
        return self._data

    def decide(self, obs, ctx):
        from roco_arena.agents.base import AgentDecision
        data = self._get_data(ctx)
        vec = encode_observation(obs, data)
        mask, mapping = action_mask_and_map(obs.legal_actions)
        if not mask.any():
            # 极端兜底：直接取第一个 legal action（不应发生）
            action = obs.legal_actions[0] if obs.legal_actions else None
            return AgentDecision(action=action, confidence=0.0, rationale="no_legal")
        idx = self.policy.act(
            vec, mask,
            deterministic=self.deterministic,
            rng=self.rng,
        )
        action = mapping.get(idx)
        if action is None:
            idx = int(np.flatnonzero(mask)[0])
            action = mapping[idx]
        probs = self.policy.masked_probs(vec, mask)
        confidence = float(probs[idx]) if idx < len(probs) else 0.0
        return AgentDecision(action=action, confidence=confidence,
                             rationale=f"roco_rl_policy idx={idx}")
