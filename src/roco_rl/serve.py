"""Small HTTP inference service for external clients / future live adapters.

The service accepts a serializable visible state + legal actions, runs the
NumPy policy (single model or comma-separated ensemble), and returns a legal
fixed action index. It does not connect to any game server and does not perform
hidden-state lookups.  Search modes (``expectimax``) need a full BattleEngine
context, so this stateless service only reports the recommended search mode in
``/health``; use ``roco_rl.search.SearchAgent`` for engine-backed play.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .features import action_index, action_mask_and_map, encode_observation
from .policy import load_policy


def _resolve_profile(profile_path: str | Path) -> dict[str, Any]:
    doc = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("deployment profile must be a JSON object")
    return doc


def create_app(model_path: str | Path = "models/roco_policy_best.npz",
               profile_path: str | Path | None = None):
    try:
        from fastapi import FastAPI
        from pydantic import BaseModel, Field
    except ImportError as exc:  # pragma: no cover - optional serve extra
        raise RuntimeError(
            "serve extras missing; install with: uv pip install -e '.[serve]'"
        ) from exc

    class ActionIn(BaseModel):
        kind: str
        move_slot: int | None = None
        switch_slot: int | None = None
        item_id: str | None = None
        target: str | None = None
        magic_target: int | None = None
        choice: int | None = None

    class PredictIn(BaseModel):
        state: dict[str, Any]
        legal_actions: list[ActionIn] = Field(default_factory=list)

    profile: dict[str, Any] = {}
    if profile_path is not None:
        profile = _resolve_profile(profile_path)
        model_path = str(profile.get("model") or model_path)
    policy = load_policy(str(model_path))
    data = None
    try:
        from .features import get_default_data
        data = get_default_data()
    except Exception:
        data = None

    app = FastAPI(title="roco-arena-rl", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        search = profile.get("search") if isinstance(profile, dict) else None
        out = {
            "status": "ok",
            "mode": "ranked-5001",
            "model": str(model_path),
            "obs_dim": policy.obs_dim,
            "action_dim": policy.action_dim,
            "activation": policy.activation,
            "members": len(getattr(policy, "policies", [policy])),
        }
        if isinstance(search, dict):
            out["recommended_search"] = search
        return out

    @app.post("/predict")
    def predict(payload: dict[str, Any]) -> dict[str, Any]:
        raw_actions = payload.get("legal_actions") or []
        legal = [ActionIn(**a) if isinstance(a, dict) else a for a in raw_actions]
        state = payload.get("state") or {}
        if not legal:
            return {"action_index": None, "action": None, "reason": "no legal actions"}
        mask, mapping = action_mask_and_map(legal)
        if not mask.any():
            return {"action_index": None, "action": None, "reason": "unmapped legal actions"}
        # 只读取可见 state；不会调用 engine 或读取隐藏队伍。
        vec = encode_observation(state, data)
        mask[19] = False  # ranked policy default: do not flee
        idx = int(policy.act(vec, mask, deterministic=True))
        action = mapping.get(idx)
        if action is None:
            valid = [int(i) for i in mask.nonzero()[0]]
            idx = valid[0] if valid else 0
            action = mapping.get(idx)
        action_dict = action.model_dump() if hasattr(action, "model_dump") else None
        return {"action_index": idx, "action": action_dict, "confidence": 1.0}

    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Roco ranked PVP inference API")
    ap.add_argument("--model", default="models/roco_policy_best.npz",
                    help="single .npz or comma-separated ensemble spec")
    ap.add_argument("--profile", default=None,
                    help="deployment profile JSON (overrides --model with its 'model')")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args(argv)
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("serve extras missing; install with uv pip install -e '.[serve]'") from exc
    app = create_app(args.model, profile_path=args.profile)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
