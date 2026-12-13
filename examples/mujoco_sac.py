"""Inference-only deterministic SB3 SAC actors. Fetch pinned tensor archives only."""

import hashlib
import io
import os
import subprocess
from pathlib import Path

import torch
from torch.nn.functional import linear

FILES = {
    "Hopper": (
        "8346bf5c56f201f0e38ad9acb06e093aad582a44",
        "3c43eb58b075defb19a82834dcc5b5f04d1d0cae57e00720fcb57ad52b0588fa",
    ),
    "Walker2d": (
        "82149cc39deff447604a2af02e735af3f0f9521a",
        "d7b59fa5c3657f168f957b251f1c14b84d03b6563362e4b175471d1f042473a0",
    ),
    "HalfCheetah": (
        "2c3dce7557c363bdb11e89589053e2036359e3c0",
        "942fe8c0a1b40802b8699cd4ccb18dafe8f442d5f693b27667be3298a2b7dc40",
    ),
}


def actor(name, cache=None, *, download=False):
    rev, sha = FILES[name]
    p = Path(
        cache
        or os.environ.get(
            "ROBOSCHED_SAC_CACHE", Path.home() / ".cache" / "robosched" / "sac"
        )
    ) / (name + ".pth")
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        if not download:
            raise FileNotFoundError(
                f"{p} missing. Use python examples/mujoco_sac.py {name} to fetch the model."
            )
        model = f"sac-{name}-v3"
        url = f"https://huggingface.co/sb3/{model}/resolve/{rev}/{model}/policy.pth"
        data = subprocess.check_output(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "90", url]
        )
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Downloaded hash mismatch")
        import tempfile

        with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
            f.write(data)
        Path(f.name).replace(p)
    data = p.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Hash mismatch for {p}")
    state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    return [
        tuple(state[f"actor.{l}.{s}"] for s in ("weight", "bias"))
        for l in ("latent_pi.0", "latent_pi.2", "mu")
    ]


def predict(x, weights, mode):
    if mode == "single" and len(x) != 1:
        raise ValueError("Reference calls are single observations")
    for j, (w, b) in enumerate(weights):
        if mode == "grouped":
            # One matrix-vector product per item. Empirical parity is device-specific.
            x = torch.baddbmm(
                b.view(1, 1, -1), x.unsqueeze(1), w.T.expand(len(x), -1, -1)
            ).squeeze(1)
        elif mode in ("native", "single"):
            x = linear(x, w, b)
        else:
            raise ValueError(mode)
        if j < 2:
            x = x.relu()
    return x.tanh()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", choices=tuple(FILES), nargs="+")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    for name in args.names:
        actor(name, args.cache, download=True)
        print(name, "verified", FILES[name][1])
