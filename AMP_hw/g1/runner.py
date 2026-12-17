"""The authors' AMPOnPolicyRunner, unchanged, with our G1 reference data in place of their A1 AMPLoader.

Their runner module imports `AMPLoader` from `amp_rsl_rl.datasets.motion_loader` (A1 mocap text files, needs
pybullet_utils) and builds it with
    AMPLoader(device, time_between_frames=env.dt, preload_transitions=True, num_preload_transitions=N,
              motion_files=cfg["amp_motion_files"])
AMPPPO then only calls `amp_data.feed_forward_generator(num_mini_batch, mini_batch_size)` -> (s, s') batches, and
the runner reads `amp_data.observation_dim`. G1AMPLoader offers exactly that, from the frozen AMP motion file
(AMP/outputs/motions/walk.npz, same features as our AMP). It is registered under the module name the runner imports
BEFORE the runner is imported, so their runner file stays verbatim.
"""
import sys
import types

import torch

from AMP.core.motion_lib import MotionLib

_LOADER_MODULE = "AMP_hw.amp_rsl_rl.datasets.motion_loader"


class G1AMPLoader:
    def __init__(self, device, time_between_frames, data_dir="", preload_transitions=False,
                 num_preload_transitions=1000000, motion_files=()):
        assert len(motion_files) == 1, "one AMP motion file (AMP/data/export.py output)"
        self.device = device
        self.lib = MotionLib(motion_files[0], device=device)
        assert abs(self.lib.dt - time_between_frames) < 1e-6, \
            f"motion dt {self.lib.dt} != env dt {time_between_frames}"
        self.observation_dim = self.lib.dim

    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        d = self.observation_dim
        for _ in range(num_mini_batch):
            x = self.lib.sample_pairs(mini_batch_size)
            yield x[:, :d], x[:, d:]


def _register():
    mod = sys.modules.get(_LOADER_MODULE)
    if mod is not None and getattr(mod, "AMPLoader", None) is not G1AMPLoader:
        raise RuntimeError(f"{_LOADER_MODULE} was imported before AMP_hw.g1.runner; import this module first")
    m = types.ModuleType(_LOADER_MODULE)
    m.AMPLoader = G1AMPLoader
    sys.modules[_LOADER_MODULE] = m


_register()
from AMP_hw.amp_rsl_rl.runners.amp_on_policy_runner import AMPOnPolicyRunner  # noqa: E402  (after _register)


def train_cfg(motion_file, num_steps=24, save_interval=100, min_normalized_std=0.05, init_noise_std=1.0):
    """The authors' a1_amp_config.py A1AMPCfgPPO (+ LeggedRobotCfgPPO base) values. G1-specific: the motion file and
    min_normalized_std (theirs is per A1 joint [hip 0.05, thigh 0.02, calf 0.05] x 4; we use one value x 29)."""
    return dict(
        runner=dict(policy_class_name="ActorCritic", algorithm_class_name="AMPPPO", num_steps_per_env=num_steps,
                    save_interval=save_interval, amp_reward_coef=2.0, amp_motion_files=[str(motion_file)],
                    amp_num_preload_transitions=2000000, amp_task_reward_lerp=0.3, amp_discr_hidden_dims=[1024, 512],
                    min_normalized_std=[min_normalized_std] * 29),
        algorithm=dict(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.01,
                       num_learning_epochs=5, num_mini_batches=4, learning_rate=1e-3, schedule="adaptive",
                       gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0, amp_replay_buffer_size=1000000),
        policy=dict(init_noise_std=init_noise_std, actor_hidden_dims=[512, 256, 128],
                    critic_hidden_dims=[512, 256, 128], activation="elu"),
    )
