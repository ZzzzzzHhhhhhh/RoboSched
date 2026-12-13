"""RoboScope Kit Policy adapter for 3B Pi0.5 (PI0Pytorch) on LIBERO with native `act_batch`.

Supports both:
- `--eval-mode strict`: serial single-observation `act()` calls (B=1)
- `--eval-mode fast`: zero-delay dynamic coalesced micro-batching via `act_batch()` (up to B=12)

Loads a LoRA checkpoint (`pi05_lora.pt` + `PI05_BASE_WEIGHTS`). The optional pipeline
entry point can compile full batches. Uses per-(episode_id, step) deterministic initial
noise so batched execution remains reproducible.

Environment variables (configure per host):
- `PI05_CODE_DIR`: directory containing `icml_pi05_vla.py` if not already importable
- `PI05_BASE_WEIGHTS`: path to base `model.safetensors` (for LoRA checkpoints)
- `PI05_TOKENIZER_PATH`: path to PaliGemma SentencePiece `tokenizer.model`
- `ROBOSCOPE_KIT_SRC`: optional path to `RoboScope-Kit/packages/roboscope-kit/src`
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

for env_key in ("PI05_CODE_DIR", "ROBOSCOPE_KIT_SRC"):
    path = os.environ.get(env_key, "")
    if path and os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)

from roboscope_kit import ActionChunk, Observation, Policy, PolicyCapabilities, SessionContext, run


def quat_xyzw_to_axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


class Pi05BatchedLiberoPolicy(Policy):
    def __init__(
        self, execute_horizon: int = 5, max_batch_size: int = 12, num_steps: int = 10,
        *, compile_full_batch: bool = False, canonical_batch: bool | None = None,
    ) -> None:
        self.execute_horizon = int(execute_horizon)
        self.max_batch_size = int(max_batch_size)
        self.num_steps = int(num_steps)
        self.compile_full_batch = compile_full_batch
        self.canonical_batch = (
            os.environ.get("SIPB_CANONICAL_B", "0") == "1"
            if canonical_batch is None
            else bool(canonical_batch)
        )
        self._full_sampler = None
        self.model = None
        self.tokenizer = None
        self.device = None
        self._obs_cls = None
        self._norm_fn = None
        self._unnorm_fn = None
        self.s_q01 = None
        self.s_q99 = None
        self.a_q01 = None
        self.a_q99 = None
        self.raw_adim = 7
        self._batch_calls = 0
        self._total_items = 0
        self._max_seen_batch = 0

    def load(self, context: SessionContext) -> PolicyCapabilities:
        import torch
        import icml_pi05_vla as pi05_mod

        torch._dynamo.config.disable = True
        torch.cuda.set_device(0)
        self.device = torch.device("cuda", 0)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        ckpt_path = Path(context.checkpoint_path)
        if ckpt_path.is_dir():
            cand = ckpt_path / "pi05_lora.pt"
            if cand.is_file():
                ckpt_path = cand

        base_weights = os.environ.get("PI05_BASE_WEIGHTS") or pi05_mod.DEFAULT_PI05_PT
        tok_path = os.environ.get("PI05_TOKENIZER_PATH") or pi05_mod.DEFAULT_TOKENIZER

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model, _, _ = pi05_mod.build_pi05_lora_model(
            base_weights,
            lora_rank=int(ckpt["lora_rank"]),
            train_vision=bool(ckpt["train_vision"]),
            device=self.device,
        )
        model.load_state_dict(ckpt["trainable_state"], strict=False)
        model.eval()

        self.model = model
        self.tokenizer = pi05_mod.Pi05PromptTokenizer(tok_path, max_len=200)
        self._obs_cls = pi05_mod._model.Observation
        self._norm_fn = pi05_mod.normalize_quantile
        self._unnorm_fn = pi05_mod.unnormalize_quantile

        ns = ckpt["norm_stats"]
        self.s_q01 = np.asarray(ns["state_q01"], dtype=np.float32)
        self.s_q99 = np.asarray(ns["state_q99"], dtype=np.float32)
        self.a_q01 = np.asarray(ns["action_q01"], dtype=np.float32)
        self.a_q99 = np.asarray(ns["action_q99"], dtype=np.float32)
        self.raw_adim = int(ns.get("action_dim_raw", 7))
        self._full_sampler = None
        if self.compile_full_batch:
            if context.eval_mode != "fast":
                raise ValueError("Full batch compilation requires fast mode")
            self._warm_full_sampler()

        vram_gib = torch.cuda.memory_allocated() / (1024**3)
        print(
            f"[pi05-batched] Loaded {ckpt_path.parent.name}/{ckpt_path.name} "
            f"(H={self.execute_horizon}, NFE={self.num_steps}, VRAM={vram_gib:.2f} GiB)",
            file=sys.stderr,
            flush=True,
        )

        return PolicyCapabilities(
            supported_benchmarks=("libero",),
            required_features=(
                "images.primary",
                "images.wrist",
                "state.proprioception",
                "language.instruction",
            ),
            supported_suites={
                "libero": (
                    "libero_spatial",
                    "libero_object",
                    "libero_goal",
                    "libero_10",
                    "libero_90",
                ),
            },
            supported_action_chunk_sizes=(self.execute_horizon,),
            action_representations={"libero": "libero.delta-eef-v1"},
            observation_strides={"libero": self.execute_horizon},
            max_batch_size=self.max_batch_size,
            coalesce_action_requests=True,
            policy_name="pi05-3b-libero-batched",
        )

    def _warm_full_sampler(self) -> None:
        """Compile one shape before accepting RPCs. Exercise the normal preprocessing path."""
        import torch

        if os.environ.get("PI05_STOCHASTIC_NOISE", "0") == "1":
            raise ValueError("The compilation check needs deterministic per-observation noise")
        rng = np.random.default_rng(42)
        probes = tuple(
            Observation(
                episode_id=f"compile-probe-{i}",
                step=0,
                features={
                    "images.primary": rng.integers(256, size=(256, 256, 3), dtype=np.uint8),
                    "images.wrist": rng.integers(256, size=(256, 256, 3), dtype=np.uint8),
                    "state.proprioception": np.array([0.1, 0.0, 0.2, 0, 0, 0, 1, 0, 0] + [0]*7, dtype=np.float32),
                    "language.instruction": "pick up the bowl",
                },
            )
            for i in range(self.max_batch_size)
        )
        start = time.monotonic()
        devices = [self.device] if self.device.type == "cuda" else []
        counters = self._batch_calls, self._total_items, self._max_seen_batch
        with torch.random.fork_rng(devices=devices):
            reference = np.stack([chunk.actions for chunk in self.act_batch(probes)])
        sampler = self.model.sample_actions
        # Some OpenPI revisions install their own compiled wrapper during construction.
        sampler = getattr(sampler, "_torchdynamo_orig_callable", sampler)
        with torch.random.fork_rng(devices=devices), torch._dynamo.config.patch(disable=False):
            self._full_sampler = torch.compile(sampler, dynamic=False, mode="default")
            candidate = np.stack([chunk.actions for chunk in self.act_batch(probes)])
        self._batch_calls, self._total_items, self._max_seen_batch = counters
        if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
            raise RuntimeError("Nonfinite action in full-batch compilation check")
        error = float(np.max(np.abs(candidate - reference)))
        print(
            f"[pi05-compile] B={len(probes)} setup_s={time.monotonic()-start:.3f} "
            f"synthetic_probe_max_abs_error={error:.8g}",
            file=sys.stderr, flush=True,
        )
        # This is a smoke test. Real paired episodes must still be checked.
        np.testing.assert_allclose(candidate, reference, rtol=1e-4, atol=1e-4)

    def act(self, observation: Observation) -> ActionChunk:
        return self.act_batch((observation,))[0]

    def act_batch(self, observations: tuple[Observation, ...]) -> tuple[ActionChunk, ...]:
        import torch
        import torch.nn.functional as F

        b = len(observations)
        avs = []
        wrs = []
        st_pad = np.zeros((b, 32), dtype=np.float32)
        toks = np.zeros((b, 200), dtype=np.int64)
        masks = np.zeros((b, 200), dtype=np.bool_)
        seeds = []

        for i, obs in enumerate(observations):
            f = obs.features
            avs.append(np.ascontiguousarray(f["images.primary"], dtype=np.uint8))
            wrs.append(np.ascontiguousarray(f["images.wrist"], dtype=np.uint8))
            raw = np.asarray(f["state.proprioception"], dtype=np.float32).reshape(-1)
            st = np.concatenate([raw[0:3], quat_xyzw_to_axisangle(raw[3:7]), raw[7:9]]).astype(
                np.float32
            )
            st_n = self._norm_fn(st, self.s_q01, self.s_q99)
            st_pad[i, : len(st_n)] = st_n
            tk, mk = self.tokenizer.encode(str(f["language.instruction"]), st_n)
            toks[i] = tk
            masks[i] = mk
            step_i = int(getattr(obs, "step", 0))
            if os.environ.get("PI05_STOCHASTIC_NOISE", "0") == "1":
                seeds.append(None)
            else:
                # Cross-process deterministic seed (immune to PYTHONHASHSEED randomization)
                # to fix the noise stream. Cross-device numeric differences can still affect outcomes.
                key = f"{obs.episode_id}:{step_i}".encode("utf-8")
                digest = hashlib.blake2b(key, digest_size=4).digest()
                seeds.append(int.from_bytes(digest, "big") & 0x7FFFFFFF)

        target_b = self.max_batch_size if (self.canonical_batch and b < self.max_batch_size) else b
        pad_n = target_b - b
        if pad_n > 0:
            avs.extend([avs[0]] * pad_n)
            wrs.extend([wrs[0]] * pad_n)
            st_pad = np.concatenate([st_pad, np.repeat(st_pad[:1], pad_n, axis=0)], axis=0)
            toks = np.concatenate([toks, np.repeat(toks[:1], pad_n, axis=0)], axis=0)
            masks = np.concatenate([masks, np.repeat(masks[:1], pad_n, axis=0)], axis=0)
            seeds.extend([seeds[0]] * pad_n)

        av_t = torch.from_numpy(np.stack(avs, axis=0)).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float()
        wr_t = torch.from_numpy(np.stack(wrs, axis=0)).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float()
        if av_t.shape[-2:] != (224, 224):
            av_t = F.interpolate(av_t, size=(224, 224), mode="bilinear", align_corners=False)
        if wr_t.shape[-2:] != (224, 224):
            wr_t = F.interpolate(wr_t, size=(224, 224), mode="bilinear", align_corners=False)
        av_t = av_t / 255.0 * 2.0 - 1.0
        wr_t = wr_t / 255.0 * 2.0 - 1.0
        zero_img = torch.zeros_like(av_t)

        obs_t = self._obs_cls(
            images={"base_0_rgb": av_t, "left_wrist_0_rgb": wr_t, "right_wrist_0_rgb": zero_img},
            image_masks={
                "base_0_rgb": torch.ones(target_b, dtype=torch.bool, device=self.device),
                "left_wrist_0_rgb": torch.ones(target_b, dtype=torch.bool, device=self.device),
                "right_wrist_0_rgb": torch.zeros(target_b, dtype=torch.bool, device=self.device),
            },
            state=torch.from_numpy(st_pad).to(self.device, non_blocking=True),
            tokenized_prompt=torch.from_numpy(toks).to(self.device, non_blocking=True),
            tokenized_prompt_mask=torch.from_numpy(masks).to(self.device, non_blocking=True),
        )

        noise_parts = []
        for sd_val in seeds:
            if sd_val is None:
                noise_parts.append(torch.randn((1, 10, 32), device=self.device, dtype=torch.float32))
            else:
                gen = torch.Generator(device=self.device).manual_seed(int(sd_val))
                noise_parts.append(
                    torch.randn((1, 10, 32), device=self.device, dtype=torch.float32, generator=gen)
                )
        noise = torch.cat(noise_parts, dim=0)

        with torch.inference_mode():
            if self._full_sampler is not None and target_b == self.max_batch_size:
                with torch._dynamo.config.patch(disable=False):
                    raw = self._full_sampler(self.device, obs_t, noise=noise, num_steps=self.num_steps)
            else:
                raw = self.model.sample_actions(self.device, obs_t, noise=noise, num_steps=self.num_steps)
            acts_n = raw[:b, :, : self.raw_adim].float().cpu().numpy()
        acts_all = np.clip(self._unnorm_fn(acts_n, self.a_q01, self.a_q99), -1.0, 1.0).astype(
            np.float32
        )

        self._batch_calls += 1
        self._total_items += b
        if b > self._max_seen_batch:
            self._max_seen_batch = b
        if self._batch_calls % 100 == 0:
            avg_b = self._total_items / max(1, self._batch_calls)
            print(
                f"[pi05-batched] calls={self._batch_calls} items={self._total_items} "
                f"avg_B={avg_b:.2f} max_B={self._max_seen_batch}",
                file=sys.stderr,
                flush=True,
            )

        h = self.execute_horizon
        return tuple(
            ActionChunk(np.ascontiguousarray(acts_all[i, :h, :7], dtype=np.float32))
            for i in range(b)
        )

    def unload(self) -> None:
        if self._batch_calls > 0:
            avg_b = self._total_items / max(1, self._batch_calls)
            print(
                f"[pi05-batched] FINAL calls={self._batch_calls} items={self._total_items} "
                f"avg_B={avg_b:.2f} max_B={self._max_seen_batch}",
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    run(Pi05BatchedLiberoPolicy(execute_horizon=5, max_batch_size=12, num_steps=10))
