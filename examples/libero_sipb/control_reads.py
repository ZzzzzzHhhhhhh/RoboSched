"""Optional shared reads for the pinned robosuite 1.4.0 OSC Panda.

Only the state refresh and the gripper's static actuator mapping change.
The controller, action cadence, solver and policy feedback remain upstream.
Install for a single step. A clean reset can replace the controller.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

# The two Linux installations have different MuJoCo bindings. Refuse a
# locally modified controller even when the package version looks identical.
SOURCES = {
    "controllers/base_controller.py": ("61f99a2daeb4eb6e39bfb996d94c5a5689ef3bc771d030d070193ea56d6a8332",),
    "controllers/osc.py": ("cfa62a0e719bc53ef0c701efa66f7b3e2272d4fca2150ec73c05bb145eba85cb",),
    "robots/manipulator.py": ("d37ff4c00112cfba9bf4b96bf48ad5664422fd824dd4fbcd1eebda650a451b64",),
    "robots/single_arm.py": ("d233b1b785e8f88ffb5df1357666b02a397ae930ce98181b079e0496ab35fc57",),
    "models/grippers/panda_gripper.py": ("a3760a8fc4599fa6f79914304b82466f3c1bda1a945943ca693bb57f00dc59eb",),
    "utils/binding_utils.py": (
        "f5c8aada3bc85d3e66b9c4719c62892f0a32e4ea3489f66cc9abcaa170282c04",
        "38b4e5c79d0a0ff268ca1e9d7b323fcf787e9d416d635fdbaca8a5d8b9f68e2f",
    ),
}


@lru_cache(None)
def verify_installation(root):
    for name, known in SOURCES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() not in known:
            raise RuntimeError(f"Unrecognized robosuite {name}. Use --controller stock.")


def pair(nv):
    import numpy as np

    # Independent arrays, as in get_site_jacp/r. Stacking them in a
    # (2,3,nv) buffer misaligns the second input for odd nv and can change
    # the rounding path taken by BLAS even with identical matrix entries.
    a = np.zeros((3, nv), dtype=np.float64)
    b = np.zeros((3, nv), dtype=np.float64)
    if a.ctypes.data % 16 or b.ctypes.data % 16:
        raise RuntimeError("Unexpected Jacobian alignment")
    return a, b


class SharedReads:
    """One position and orientation Jacobian evaluation per state update."""

    def __init__(self, robot, sim, mj):
        import numpy as np
        import robosuite
        from robosuite.controllers.base_controller import Controller
        from robosuite.controllers.osc import OperationalSpaceController
        from robosuite.models.grippers.panda_gripper import PandaGripper
        from robosuite.robots.manipulator import Manipulator

        verify_installation(Path(robosuite.__file__).parent)
        c, gr = robot.controller, robot.gripper
        self.robot, self.ctrl, self.grip = robot, c, gr
        if (type(c) is not OperationalSpaceController or c.sim is not sim
                or type(gr) is not PandaGripper or gr.dof != 1
                or c.update.__func__ is not Controller.update
                or robot.grip_action.__func__ is not Manipulator.grip_action
                or "update" in vars(c) or "grip_action" in vars(robot)):
            raise RuntimeError("Shared reads require the unchanged Panda OSC and gripper")
        self.counts = counts = [0, 0]
        m, d = sim.model._model, sim.data._data
        ip, iv = (np.asarray(idx, dtype=np.intp).copy() for idx in (c.qpos_index, c.qvel_index))
        site = sim.model.site_name2id(c.eef_name)
        actuator = np.array([sim.model.actuator_name2id(k) for k in gr.actuators], dtype=np.intp)
        if (ip.shape != (7,) or iv.shape != (7,) or actuator.shape != (2,)
                or not 0 <= site < m.nsite or m.opt.timestep != .002):
            raise RuntimeError("Unexpected Panda state layout or timestep")
        pos, rot = pair(m.nv)
        mass = np.empty((m.nv, m.nv))
        square = np.ix_(iv, iv)
        low, high = m.actuator_ctrlrange[actuator].T
        center, scale = (high + low) * .5, (high - low) * .5
        direction = gr.speed * np.array([-1., 1.])

        def refresh(force=False):
            if not (c.new_update or force):
                return
            sim.forward()
            mj.mj_jacSite(m, d, pos, rot, site)
            mj.mj_fullM(m, mass, d.qM)
            c.ee_pos = d.site_xpos[site].copy()
            c.ee_ori_mat = d.site_xmat[site].reshape(3, 3).copy()
            # Keep the full length and the order of both dot products.
            c.ee_pos_vel = np.dot(pos, d.qvel)
            c.ee_ori_vel = np.dot(rot, d.qvel)
            c.joint_pos, c.joint_vel = d.qpos[ip], d.qvel[iv]
            c.J_pos, c.J_ori = pos[:, iv], rot[:, iv]
            c.J_full = np.concatenate((c.J_pos, c.J_ori))
            c.mass_matrix = mass[square].copy(order="F")
            c.new_update = False
            counts[0] += 1

        def actuate(gripper, gripper_action):
            if gripper is not gr or len(gripper_action) != 1:
                raise RuntimeError("Unexpected gripper command")
            # Apply every increment, even if the commanded sign is unchanged.
            signal = gr.current_action + direction * np.sign(gripper_action)
            gr.current_action = np.minimum(1., np.maximum(-1., signal))
            d.ctrl[actuator] = center + scale * gr.current_action
            counts[1] += 1

        self.refresh, self.actuate = refresh, actuate

    def step(self, original, action):
        if self.robot.controller is not self.ctrl or self.robot.gripper is not self.grip:
            raise RuntimeError("Panda configuration changed during an episode")
        self.ctrl.update, self.robot.grip_action = self.refresh, self.actuate
        try:
            return original(action)
        finally:
            del self.ctrl.update, self.robot.grip_action

    def stats(self):
        return dict(jacobian_updates=self.counts[0], gripper_updates=self.counts[1])
