"""Deterministic CPU fixture for a continuous multi-checkpoint CLI smoke test."""

from robosched.worker import run_worker_loop

active = None


def load(checkpoint_id, checkpoint_path):
    global active
    active = checkpoint_id


def evaluate(ctx):
    assert ctx.checkpoint_id == active, (ctx.checkpoint_id, active)
    assert ctx.env_seed == ctx.payload["episode"]
    cutoff = {"early": 4, "late": 16, "middle": 9}[active]
    ok = ctx.env_seed < cutoff
    # Inverted auxiliary metric catches accidental progress-based screening.
    return dict(success=ok, progress=float(not ok), steps=30 if ok else 80)


if __name__ == "__main__":
    run_worker_loop(evaluate, load_ckpt_fn=load)
