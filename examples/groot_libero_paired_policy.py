"""Optional matched GR00T evaluations with one seeded request per batch.

Pass this script as --policy-cmd to both reference and candidate. All policy
loads, image processing and model calls use the existing batched adapter.
"""

import hashlib

from groot_libero_batched_policy import GrootN17LiberoBatchedPolicy, run


def seed_for(episode, step):
    key = f"robosched-query-v1/42/{episode}/{step}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") & (
        (1 << 63) - 1
    )


class MatchedPolicy(GrootN17LiberoBatchedPolicy):
    def load(self, context):
        from dataclasses import replace

        return replace(
            super().load(context), coalesce_action_requests=False, max_batch_size=1
        )

    def act_batch(self, observations):
        import torch

        if len(observations) != 1:
            raise RuntimeError("Paired evaluation requires single-request execution")
        obs = observations[0]
        torch.cuda.manual_seed(seed_for(obs.episode_id, obs.step))
        return super().act_batch(observations)


if __name__ == "__main__":
    run(MatchedPolicy(execute_horizon=8, max_batch_size=12))
