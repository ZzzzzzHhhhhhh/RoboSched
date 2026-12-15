"""RoboSched Native SHM SIPB Policy Server for GR00T-N1.7 on LIBERO-Goal."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")


import numpy as np
import torch
from cache_vlm_features import NATIVE_SOURCE, make_pretrained_symlink_dir

sys.path.insert(0, str(NATIVE_SOURCE))

import gr00t.model  # noqa: F401
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import MessageType, VLAStepData
from gr00t.policy.gr00t_policy import Gr00tPolicy
from transformers.feature_extraction_utils import BatchFeature

from robosched.serving.microbatch import MicroBatchPolicyServer
from robosched.serving.sipb import pad_collated_batch, pad_sequence_tensors, query_seed


class GrootSIPBEngine:
    def __init__(
        self,
        initial_checkpoint: Path,
        *,
        mode: str = "sipb",
        canonical_b: int = 12,
        canonical_l: int = 180,
        flow_steps: int = 4,
        base_seed: str = "97",
        memory_fraction: float = 0.85,
        cache_heads_in_ram: bool = True,
    ) -> None:
        self.mode = mode
        self.canonical_b = 1 if mode == "b1" else max(1, int(canonical_b))
        self.canonical_l = int(canonical_l) if mode == "sipb" else 0
        self.flow_steps = int(flow_steps)
        self.base_seed = str(base_seed)
        self.cache_heads_in_ram = bool(cache_heads_in_ram)

        torch.cuda.set_device(0)
        self.device = torch.device("cuda", 0)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if 0.0 < memory_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(memory_fraction, self.device)

        t0 = time.perf_counter()
        self._head_cache: dict[
            str, tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, int]]
        ] = {}
        ckpt_path = Path(initial_checkpoint).resolve()
        sd_bf16, stats_dict, meta = self._load_head_from_disk(ckpt_path)

        proc_dir = ckpt_path.parent / "processor"
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="gr00t_sipb_mdl_")
        mdl_dir = Path(self._tmp_dir.name)
        make_pretrained_symlink_dir(mdl_dir, proc_dir)

        self.policy = Gr00tPolicy(
            "new_embodiment", str(mdl_dir), device="cuda:0", strict=True
        )
        self.horizon = meta["horizon"]
        self.action_dim = meta["action_dim"]
        self.state_dim = meta["state_dim"]
        self.max_action_horizon = meta["max_action_horizon"]
        self.max_action_dim = meta["max_action_dim"]

        head = self.policy.model.action_head
        head.action_dim = self.max_action_dim
        head.action_horizon = self.max_action_horizon
        head.num_inference_timesteps = self.flow_steps
        head.config.max_action_dim = self.max_action_dim
        head.config.action_horizon = self.max_action_horizon
        head.config.num_inference_timesteps = self.flow_steps

        self._apply_head(sd_bf16, stats_dict)
        self.policy.model.eval()
        self.policy.processor.eval()
        self.pad_id = 151643
        try:
            tok = self.policy.processor.processor.tokenizer
            if tok.pad_token_id is not None:
                self.pad_id = int(tok.pad_token_id)
        except AttributeError:
            self.pad_id = 151643

        self.active_ckpt = str(ckpt_path)
        self.boot_s = time.perf_counter() - t0
        self.calls = 0
        self.real_queries = 0
        self.padded_slots = 0
        self.real_b_hist: Counter[int] = Counter()
        self.prep_ms_total = 0.0
        self.gpu_ms_total = 0.0
        self.decode_ms_total = 0.0
        self.cold_head_loads = 1
        self.hot_head_swaps = 0
        self.reload_events: list[dict[str, Any]] = []

        self._warmup()
        torch.cuda.reset_peak_memory_stats(self.device)
        print(
            f"[groot-sipb] Ready mode={self.mode} B*={self.canonical_b} L*={self.canonical_l} "
            f"boot={self.boot_s:.2f}s vram={torch.cuda.memory_allocated() / 2**30:.2f}GiB "
            f"ckpt={ckpt_path.parent.name}",
            flush=True,
        )

    def _load_head_from_disk(self, ckpt_path: Path):
        key = str(ckpt_path)
        if self.cache_heads_in_ram and key in self._head_cache:
            return self._head_cache[key]
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        proc_dir = Path(ckpt.get("processor_dir", ""))
        if not proc_dir.is_dir():
            proc_dir = ckpt_path.parent / "processor"
        stats_dict = json.loads(
            (proc_dir / "statistics.json").read_text(encoding="utf-8")
        )
        raw_sd = ckpt["action_head_state_dict"]
        sd_bf16 = {
            k: (
                v.to(device=self.device, dtype=torch.bfloat16).cpu()
                if self.cache_heads_in_ram
                else v
            )
            for k, v in raw_sd.items()
        }
        meta = {
            "horizon": int(ckpt.get("horizon", 16)),
            "action_dim": int(ckpt.get("action_dim", 7)),
            "state_dim": int(ckpt.get("state_dim", 8)),
            "max_action_horizon": int(ckpt.get("max_action_horizon", 40)),
            "max_action_dim": int(ckpt.get("max_action_dim", 132)),
        }
        if self.cache_heads_in_ram:
            self._head_cache[key] = (sd_bf16, stats_dict, meta)
        return sd_bf16, stats_dict, meta

    def _apply_head(
        self, sd: dict[str, torch.Tensor], stats_dict: dict[str, Any]
    ) -> None:
        head = self.policy.model.action_head
        gpu_sd = {
            k: v.to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
            for k, v in sd.items()
        }
        missing, unexpected = head.load_state_dict(gpu_sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Head state_dict mismatch: missing={missing}, unexpected={unexpected}"
            )
        self.policy.processor.set_statistics(stats_dict, override=True)
        torch.cuda.synchronize(self.device)

    def reload(self, ckpt_str: str) -> None:
        ckpt_path = Path(ckpt_str).resolve()
        key = str(ckpt_path)
        if key == self.active_ckpt:
            return
        t0 = time.perf_counter()
        cached = self.cache_heads_in_ram and key in self._head_cache
        sd, stats_dict, meta = self._load_head_from_disk(ckpt_path)
        if any(getattr(self, name) != value for name, value in meta.items()):
            raise ValueError("Incompatible checkpoint geometry for head-only reload")
        self._apply_head(sd, stats_dict)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.active_ckpt = key
        if cached:
            self.hot_head_swaps += 1
        else:
            self.cold_head_loads += 1
        self.reload_events.append(
            {"ckpt": ckpt_path.parent.name, "cached": cached, "ms": round(dt_ms, 2)}
        )
        kind = "RAM-hit" if cached else "disk-load"
        print(
            f"[groot-sipb] Hot-swapped head -> {ckpt_path.parent.name} ({kind}) in {dt_ms:.1f}ms",
            flush=True,
        )

    def _warmup(self) -> None:
        av = np.full((224, 224, 3), 120, dtype=np.uint8)
        wr = np.full((224, 224, 3), 80, dtype=np.uint8)
        st = np.zeros(8, dtype=np.float32)
        dummy = {
            "frames": {"agentview": av, "wrist": wr},
            "state": st.tolist(),
            "prompt": "open the middle drawer of the cabinet",
            "episode_key": "warmup/00/0000",
            "step": 0,
        }
        self.act_batch([dummy], count_stats=False)

    @torch.inference_mode()
    def act_batch(
        self, obs_list: list[dict[str, Any]], *, count_stats: bool = True
    ) -> list[list[list[float]]]:
        return self.execute(self.prepare(obs_list), count_stats=count_stats)

    @torch.inference_mode()
    def prepare(self, obs_list: list[dict[str, Any]]):
        t_prep0 = time.perf_counter()
        real_b = len(obs_list)
        samples = []
        states_list = []
        seeds: list[int] = []
        for obs in obs_list:
            frames = obs["frames"]
            av = frames["agentview"]
            wr = frames["wrist"]
            st_1 = np.asarray(obs["state"], dtype=np.float32).reshape(1, self.state_dim)
            states_list.append(st_1)
            step = VLAStepData(
                images={"agentview": [av], "wrist": [wr]},
                states={"state": st_1},
                actions={},
                text=str(obs["prompt"]),
                embodiment=EmbodimentTag.NEW_EMBODIMENT,
            )
            samples.append(
                self.policy.processor(
                    [{"type": MessageType.EPISODE_STEP.value, "content": step}]
                )
            )
            ep_key = str(obs.get("episode_key", "ep0"))
            step_i = int(obs.get("step", 0))
            seeds.append(query_seed(self.base_seed, ep_key, step_i))

        collated_raw = self.policy.processor.collator(samples)["inputs"]
        collated_dict = dict(collated_raw)

        pad_n = 0
        if self.mode == "sipb":
            if self.canonical_l > 0:
                pad_sequence_tensors(
                    collated_dict, self.canonical_l, self.pad_id, pad_side="left"
                )
            if real_b < self.canonical_b:
                pad_n = self.canonical_b - real_b
                collated_dict = pad_collated_batch(
                    collated_dict, real_b, self.canonical_b
                )
                seeds.extend([seeds[0]] * pad_n)

        inp = BatchFeature(collated_dict)
        eff_b = real_b + pad_n
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0
        return inp, states_list, seeds, real_b, pad_n, eff_b, prep_ms

    @torch.inference_mode()
    def execute(self, inputs, *, count_stats: bool = True) -> list[list[list[float]]]:
        inp, states_list, seeds, real_b, pad_n, eff_b, prep_ms = inputs
        t_gpu0 = time.perf_counter()
        model = self.policy.model
        head = model.action_head
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bb_in, ac_in = model.prepare_input(inp)
            bb_out = model.backbone(bb_in)
            feats = head._encode_features(bb_out, ac_in)

            vl_embeds = feats.backbone_features
            state_features = feats.state_features
            emb_id = ac_in.embodiment_id
            img_mask = bb_out.image_mask
            bb_attn_mask = bb_out.backbone_attention_mask

            noise_parts = []
            for s in seeds:
                gen = torch.Generator(device=self.device).manual_seed(int(s))
                noise_parts.append(
                    torch.randn(
                        (1, head.config.action_horizon, head.action_dim),
                        dtype=vl_embeds.dtype,
                        device=self.device,
                        generator=gen,
                    )
                )
            actions = torch.cat(noise_parts, dim=0)

            n_steps = self.flow_steps
            dt = 1.0 / float(n_steps)
            for t_idx in range(n_steps):
                t_discretized = int(
                    (t_idx / float(n_steps)) * head.num_timestep_buckets
                )
                timesteps_tensor = torch.full(
                    (eff_b,), fill_value=t_discretized, device=self.device
                )
                action_features = head.action_encoder(actions, timesteps_tensor, emb_id)
                if head.config.add_pos_embed:
                    pos_ids = torch.arange(
                        action_features.shape[1], dtype=torch.long, device=self.device
                    )
                    action_features = action_features + head.position_embedding(
                        pos_ids
                    ).unsqueeze(0)
                sa_embs = torch.cat((state_features, action_features), dim=1)
                if head.config.use_alternate_vl_dit:
                    model_output = head.model(
                        hidden_states=sa_embs,
                        encoder_hidden_states=vl_embeds,
                        timestep=timesteps_tensor,
                        image_mask=img_mask,
                        backbone_attention_mask=bb_attn_mask,
                    )
                else:
                    model_output = head.model(
                        hidden_states=sa_embs,
                        encoder_hidden_states=vl_embeds,
                        timestep=timesteps_tensor,
                    )
                pred = head.action_decoder(model_output, emb_id)
                pred_velocity = pred[:, -head.action_horizon :]
                actions = actions + dt * pred_velocity

        acts_n = (
            actions[:real_b, : self.horizon, : self.action_dim].float().cpu().numpy()
        )
        gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0

        t_dec0 = time.perf_counter()
        st_batch = np.stack(states_list, axis=0)
        dec = self.policy.processor.decode_action(
            acts_n, EmbodimentTag.NEW_EMBODIMENT, {"state": st_batch}
        )["action"]
        acts_out = np.clip(dec, -1.0, 1.0).astype(np.float32)
        out_list = [acts_out[i].tolist() for i in range(real_b)]
        dec_ms = (time.perf_counter() - t_dec0) * 1000.0

        if count_stats:
            self.calls += 1
            self.real_queries += real_b
            self.padded_slots += pad_n
            self.real_b_hist[real_b] += 1
            self.prep_ms_total += prep_ms
            self.gpu_ms_total += gpu_ms
            self.decode_ms_total += dec_ms
        return out_list

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "canonical_b": self.canonical_b,
            "canonical_l": self.canonical_l,
            "boot_s": round(self.boot_s, 3),
            "calls": self.calls,
            "real_queries": self.real_queries,
            "padded_slots": self.padded_slots,
            "avg_real_b": round(self.real_queries / max(1, self.calls), 3),
            "prep_ms_total": round(self.prep_ms_total, 2),
            "gpu_ms_total": round(self.gpu_ms_total, 2),
            "decode_ms_total": round(self.decode_ms_total, 2),
            "real_b_hist": {str(k): v for k, v in sorted(self.real_b_hist.items())},
            "cold_head_loads": self.cold_head_loads,
            "hot_head_swaps": self.hot_head_swaps,
            "reload_events": self.reload_events,
            "peak_vram_gib": round(
                torch.cuda.max_memory_allocated(self.device) / (1024**3), 3
            ),
            "cur_vram_gib": round(
                torch.cuda.memory_allocated(self.device) / (1024**3), 3
            ),
        }

    def close(self) -> None:
        self._tmp_dir.cleanup()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial-checkpoint", type=Path, required=True)
    ap.add_argument("--sock", type=Path, required=True)
    ap.add_argument("--mode", choices=("b1", "dynamic", "sipb"), default="sipb")
    ap.add_argument("--canonical-b", type=int, default=12)
    ap.add_argument("--canonical-l", type=int, default=180)
    ap.add_argument("--wait-ms", type=float, default=15.0)
    ap.add_argument("--flow-steps", type=int, default=4)
    ap.add_argument("--base-seed", default="97")
    ap.add_argument("--memory-fraction", type=float, default=0.85)
    ap.add_argument("--stats-out", type=Path, default=None)
    ap.add_argument("--adaptive-wait", action="store_true")
    ap.add_argument("--input-stage", choices=("serial", "ahead"), default="serial")
    ap.add_argument("--batch-order", choices=("fifo", "remaining", "drain", "caps", "slots"), default="fifo")
    ap.add_argument("--order-workers", type=int, default=0)
    ap.add_argument("--episode-count", type=int, default=0)
    ap.add_argument("--service-wait", action="store_true")
    ap.add_argument("--cycle-wait-ms", type=float, default=0.0)
    ap.add_argument("--period-wait-ms", type=float, default=0.0)
    ap.add_argument("--sim-slots", type=int, default=0)
    ap.add_argument("--sim-order", default="fcfs")
    ap.add_argument("--session", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    engine = GrootSIPBEngine(
        args.initial_checkpoint,
        mode=args.mode,
        canonical_b=args.canonical_b,
        canonical_l=args.canonical_l,
        flow_steps=args.flow_steps,
        base_seed=args.base_seed,
        memory_fraction=args.memory_fraction,
    )
    from robosched.serving.ahead import InputStages

    stages = InputStages(engine.prepare, engine.execute)
    if args.input_stage == "ahead" and args.mode != "sipb":
        ap.error("Input overlap requires a fixed canonical adapter")
    if args.session:
        from session import serve_jobs

        try:
            if args.mode != "sipb":
                raise ValueError("Session requires the canonical adapter")
            serve_jobs(args, engine.act_batch, engine.summary, stages=stages)
        finally:
            engine.close()
        return
    server = MicroBatchPolicyServer(
        engine.act_batch,
        input_stages=stages if args.input_stage == "ahead" else None,
        batch_order=args.batch_order, episode_count=args.episode_count, order_workers=args.order_workers,
        socket_path=args.sock,
        max_batch_size=engine.canonical_b,
        max_wait_ms=(0.1 if args.mode == "b1" else args.wait_ms),
        reload_fn=engine.reload,
        canonical_batch=False,
        adaptive_wait=args.adaptive_wait,
        service_wait=args.service_wait,
        cycle_wait_ms=args.cycle_wait_ms,
        period_wait_ms=args.period_wait_ms,
        sim_slots=args.sim_slots, sim_order=args.sim_order,
        record_timing=True,
        initial_checkpoint=str(args.initial_checkpoint.resolve()),
    )

    stop_ev = threading.Event()

    def _sig(_signum, _frame):
        stop_ev.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    server.start()
    print(f"[groot-sipb] Listening on {args.sock}", flush=True)
    try:
        while not stop_ev.is_set():
            stop_ev.wait(0.25)
    finally:
        server.stop()
        from session import policy_runtime

        st = {"engine": engine.summary(), "server": server.stats(),
              "runtime": policy_runtime(),
              "device": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "cpus": sorted(os.sched_getaffinity(0))}
        if args.stats_out is not None:
            args.stats_out.parent.mkdir(parents=True, exist_ok=True)
            args.stats_out.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
        print(f"[groot-sipb-summary] {json.dumps(st['engine'])}", flush=True)
        engine.close()


if __name__ == "__main__":
    main()
