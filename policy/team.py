"""Team policy: SmolVLA behind the Reality Check v3 contract.

manifest.json entry_point: "policy.team:TeamPolicy".

Weights (/weights = RC_WEIGHTS_DIR, our Hugging Face snapshot, read-only, offline):
    /weights/policy/                          fine-tuned SmolVLA checkpoint (preferred when present)
    /weights/smolvla_base/                    lerobot/smolvla_base, used when there is no policy/ (baseline only)
    /weights/SmolVLM2-500M-Video-Instruct/    VLM config, tokenizer and processor (KSI-009: the checkpoints name
                                              the hub id HuggingFaceTB/SmolVLM2-500M-Video-Instruct; we point
                                              vlm_model_name and the tokenizer here instead)

Model I/O (read from the checkpoint's config, so one class serves both the base model and our fine-tunes):
    state:   7-D [6 joint_pos rad, gripper 0 closed..1 open] for a checkpoint trained on the Reality Check data;
             6-D joint_pos for smolvla_base.
    cameras: observation.images.{wrist,left,right} by name when the checkpoint has them; otherwise the three
             views in (wrist, left, right) order fill the checkpoint's camera slots (smolvla_base: camera1..3).
    action:  absolute joint targets (rad) + gripper target, like the dataset's `action`. Converted here to
             joint_delta against the command tracked from HOME_Q (policy/motion.py). A 6-D action (base model)
             gets gripper GRIPPER_DEFAULT.

Settings (environment variables, read at load):
    CHUNK_LEN        actions per /act call, 1-16 (default 8: ~150 calls per 1,200-step repetition)
    CHUNK_LEN_LONG   actions per call once the budget guard trips (default 16)
    BUDGET_GUARD_S   estimated /act seconds per repetition after which CHUNK_LEN_LONG is used (default 60 of 90;
                     0 disables)
    ACT_OVERHEAD_S   transport time per call added to our own timing for that estimate (default 0.025)
    POLICY_SUBDIR    checkpoint folder under /weights (default: policy, else smolvla_base)
    POLICY_DTYPE     bfloat16 (default) or float32
    GRIPPER_DEFAULT  gripper target when the model has no gripper output (default 1.0 = open)
"""

from __future__ import annotations

import base64
import io
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from rc_sdk.contract import CAMERA_VIEWS
from rc_sdk.policy import Policy

from policy.motion import (
    EpisodeTracker, chunk_length, gripper_targets, make_chunk, targets_to_deltas)

VLM_DIRNAME = "SmolVLM2-500M-Video-Instruct"
IMAGE_PREFIX = "observation.images."
STATE_KEY = "observation.state"
ACTION_KEY = "action"
MEMO_SIZE = 64


def _log(message: str) -> None:
    print(f"[team] {message}", flush=True)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _decode_jpeg(payload: str):
    """base64 JPEG -> HxWx3 uint8 RGB array."""
    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


class TeamPolicy(Policy):
    def load(self) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self._torch = torch
        root = weights_dir()
        subdir = os.environ.get("POLICY_SUBDIR") or ("policy" if (root / "policy").is_dir() else "smolvla_base")
        policy_dir, vlm_dir = root / subdir, root / VLM_DIRNAME
        for path in (policy_dir / "config.json", vlm_dir / "config.json"):
            if not path.is_file():
                raise RuntimeError(f"{path} is missing from the weights snapshot")

        self.chunk_len = _env_int("CHUNK_LEN", 8)
        self.chunk_len_long = _env_int("CHUNK_LEN_LONG", 16)
        self.budget_guard_s = _env_float("BUDGET_GUARD_S", 60.0)
        self.act_overhead_s = _env_float("ACT_OVERHEAD_S", 0.025)
        self.gripper_default = _env_float("GRIPPER_DEFAULT", 1.0)
        if not (1 <= self.chunk_len <= 16 and 1 <= self.chunk_len_long <= 16):
            raise RuntimeError("CHUNK_LEN and CHUNK_LEN_LONG must be in 1..16")
        dtype_name = os.environ.get("POLICY_DTYPE", "bfloat16")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
        if self.device == "cpu":
            self.dtype = torch.float32

        t0 = time.perf_counter()
        config = PreTrainedConfig.from_pretrained(policy_dir)
        config.device = self.device
        config.vlm_model_name = str(vlm_dir)  # KSI-009: never the hub id
        # model.safetensors already holds the VLM layers SmolVLA uses; skip loading the full VLM first.
        config.load_vlm_weights = False
        self.policy = SmolVLAPolicy.from_pretrained(str(policy_dir), config=config)
        self.policy.to(device=self.device, dtype=self.dtype).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=str(policy_dir),
            preprocessor_overrides={
                "device_processor": {"device": self.device},
                "tokenizer_processor": {"tokenizer_name": str(vlm_dir)},  # KSI-009
            },
        )

        cfg = self.policy.config
        self.camera_keys = self._camera_slots(cfg.input_features)
        self.state_dim = int(cfg.input_features[STATE_KEY].shape[0])
        self.action_dim = int(cfg.output_features[ACTION_KEY].shape[0])
        if self.state_dim not in (6, 7) or self.action_dim not in (6, 7):
            raise RuntimeError(f"expected 6- or 7-D state and action, got {self.state_dim} / {self.action_dim}")
        if max(self.chunk_len, self.chunk_len_long) > cfg.chunk_size:
            raise RuntimeError(f"CHUNK_LEN exceeds the model's chunk_size {cfg.chunk_size}")

        self.tracker = EpisodeTracker()
        self._memo: OrderedDict[tuple[Any, Any], dict] = OrderedDict()
        self._guard_logged: Any = None
        _log(f"loaded {policy_dir} in {time.perf_counter() - t0:.1f} s on {self.device} ({self.dtype}); "
             f"cameras {dict(zip(CAMERA_VIEWS, self.camera_keys))}, state {self.state_dim}-D, "
             f"action {self.action_dim}-D, chunk {self.chunk_len} (long {self.chunk_len_long} after "
             f"{self.budget_guard_s:.0f} s)")
        if subdir == "smolvla_base":
            _log("WARNING: running the untrained smolvla_base: a pipeline check, not a scoring policy")

        t0 = time.perf_counter()
        self._infer(np.zeros((360, 640, 3), np.uint8), np.zeros(7), "warm up")
        _log(f"warm-up inference {1000 * (time.perf_counter() - t0):.0f} ms")

    @staticmethod
    def _camera_slots(features: dict) -> list[str]:
        slots = [k for k in features if k.startswith(IMAGE_PREFIX)]
        named = [IMAGE_PREFIX + v for v in CAMERA_VIEWS]
        if set(named) <= set(slots):
            return named
        if len(slots) < len(CAMERA_VIEWS):
            raise RuntimeError(f"checkpoint has {len(slots)} camera slots, need {len(CAMERA_VIEWS)}: {slots}")
        return sorted(slots)[: len(CAMERA_VIEWS)]

    def _infer(self, images, proprio, task: str) -> np.ndarray:
        """One model call -> (chunk_size, action_dim) absolute actions as float64.

        `images` is a dict view -> HxWx3 uint8, or one array used for every view (warm-up)."""
        torch = self._torch
        frame: dict[str, Any] = {"task": task}
        for key, view in zip(self.camera_keys, CAMERA_VIEWS):
            array = images if isinstance(images, np.ndarray) else images[view]
            frame[key] = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).float().div_(255.0)
        frame[STATE_KEY] = torch.as_tensor(np.asarray(proprio, np.float32)[: self.state_dim])
        batch = self.preprocess(frame)
        batch = {k: v.to(self.dtype) if torch.is_tensor(v) and v.is_floating_point() else v
                 for k, v in batch.items()}
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batch)  # (1, chunk_size, action_dim), normalised
            chunk = self.postprocess(chunk.float())
        return chunk.reshape(-1, self.action_dim).detach().cpu().numpy().astype(np.float64)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        key = (obs["episode_id"], obs["step"])
        if key in self._memo:  # same request again: same answer, no state change
            return self._memo[key]

        proprio = obs["proprio"]
        step = int(obs["step"])
        command, note = self.tracker.begin(obs["episode_id"], step, proprio["joint_pos"])
        if note:
            _log(note)
        used = self.tracker.act_seconds
        n = chunk_length(self.chunk_len, self.chunk_len_long, used, self.budget_guard_s)

        images = {view: _decode_jpeg(obs["images"][view]) for view in CAMERA_VIEWS}
        state = [*proprio["joint_pos"], proprio["gripper"]]  # gripper in the contract's 0 closed..1 open
        self._torch.manual_seed(step)  # reproducible flow-matching noise for a given step
        chunk = self._infer(images, state, obs["instruction"])[:n]

        deltas, new_command = targets_to_deltas(chunk[:, :6], command)
        grippers = gripper_targets(chunk[:, 6] if self.action_dim >= 7 else None, len(chunk), self.gripper_default)
        action = make_chunk(deltas, grippers)

        spent = time.perf_counter() - t0 + self.act_overhead_s
        self.tracker.commit(step, len(chunk), new_command, spent)
        if n != self.chunk_len and self._guard_logged != obs["episode_id"]:
            self._guard_logged = obs["episode_id"]
            _log(f"budget guard: {used:.1f} s of /act used by step {step}; now {n} actions per call")
        self._memo[key] = action
        while len(self._memo) > MEMO_SIZE:
            self._memo.popitem(last=False)
        return action
