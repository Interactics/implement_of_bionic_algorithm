"""Adapter: the authors' AMPOnPolicyRunner / AMPPPO (AMP_hw.amp_rsl_rl, verbatim) drive OUR G1 Isaac Lab env
(AMP/sim/isaaclab/g1_amp_env.py, imported, never edited). AMP_hw ADR 0001 (option G1), table "who decides what".

Their env interface (legged_gym LeggedRobot, as used by amp_on_policy_runner.py):
  reset() -> (obs, privileged_obs)
  step(a) -> (obs, privileged_obs, rewards, dones, infos, reset_env_ids, terminal_amp_states)
  get_observations(), get_privileged_observations(), get_amp_observations()
  num_envs, num_obs, num_privileged_obs, num_actions, dt, include_history_steps, dof_pos_limits,
  episode_length_buf, max_episode_length

Everything is built from tensors our env already keeps after a step, so no env code changes:
  env.amp_s       (N, 80) AMP features of the CURRENT state (after resets): q, qd, v_b, w_b, hands/feet, z, g_b
  env.amp_s_next  (N, 80) features after the physics step, BEFORE resets  -> terminal_amp_states
  env.cmd (N, 3), env.actions (N, 29) = what our env applied (q* = q_stand + 0.5 * env.actions), env.q_stand

Authors' side kept here:
  action    q* = q_stand + 0.25 a, a clipped to +-100: we pass a/2 to our env (scale 0.5); our env clamps its
            input to +-5, so |a| <= 10 is applied (their clip 100 never binds in practice), then the ctrl range
  obs       actor (93)  = g_b | cmd * (2, 2, 0.25) | q - q_stand | 0.05 qd | a          (their a1 layout, scales)
            critic (99) = 2 v_b | 0.25 w_b | actor                                     (asymmetric, as theirs)
            clipped to +-100; no observation noise (env side = ours: no DR, no noise)
  reward    the env's task reward; with cfg.task_reward_form="squared", sigma 0.25 it is their
            1.5 exp(-|e_v|^2/0.25) + 0.5 exp(-e_w^2/0.25); their runner then lerps in the style reward
  dones     terminated | time-out (long); infos["time_outs"] for their bootstrapping; infos["episode"] = env log
"""
import torch

NJ = 29
ACTION_SCALE_THEIRS = 0.25
ACTION_SCALE_OURS = 0.5            # AMP/sim/isaaclab/g1_amp_env.py ACTION_SCALE (checked at construction)
CLIP_ACTIONS = 100.0
CLIP_OBS = 100.0
OBS_SCALES = dict(lin_vel=2.0, ang_vel=0.25, dof_pos=1.0, dof_vel=0.05)   # legged_robot_config.py normalization
NUM_OBS = 3 + 3 + 3 * NJ           # 93
NUM_PRIV = 6 + NUM_OBS             # 99

# feature slices of AMP/core/features.py state_features (80): q 29 | qd 29 | v_b 3 | w_b 3 | ee 12 | z 1 | g_b 3
F_Q, F_QD, F_V, F_W, F_G = slice(0, 29), slice(29, 58), slice(58, 61), slice(61, 64), slice(77, 80)


def their_obs(feat, cmd, q_stand, a_theirs):
    """-> (actor obs (N, 93), critic obs (N, 99)) in the authors' layout and scales."""
    s = OBS_SCALES
    cmd_scale = torch.tensor([s["lin_vel"], s["lin_vel"], s["ang_vel"]], device=feat.device)
    actor = torch.cat([feat[:, F_G], cmd * cmd_scale, (feat[:, F_Q] - q_stand) * s["dof_pos"],
                       feat[:, F_QD] * s["dof_vel"], a_theirs], -1)
    critic = torch.cat([feat[:, F_V] * s["lin_vel"], feat[:, F_W] * s["ang_vel"], actor], -1)
    return actor.clamp(-CLIP_OBS, CLIP_OBS), critic.clamp(-CLIP_OBS, CLIP_OBS)


class TheirG1Env:
    """Wraps a constructed G1AmpEnv (or a fake with the same attributes) into the authors' VecEnv interface."""

    def __init__(self, env, action_scale_ours=ACTION_SCALE_OURS):
        assert action_scale_ours == ACTION_SCALE_OURS
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.num_obs, self.num_privileged_obs, self.num_actions = NUM_OBS, NUM_PRIV, NJ
        self.include_history_steps = None
        self.dt = float(env.step_dt)
        self.max_episode_length = env.max_episode_length
        self.dof_pos_limits = torch.stack([env.ctrl_lo, env.ctrl_hi], -1)     # (29, 2), MuJoCo joint order
        self.k = ACTION_SCALE_THEIRS / ACTION_SCALE_OURS                       # 0.5
        self.obs_buf = self.priv_buf = None

    @property
    def episode_length_buf(self):
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, v):
        self.env.episode_length_buf = v

    def _a_theirs(self):
        """The action in the authors' units as our env holds it (also after an RSI reset, which sets it from q)."""
        return self.env.actions / self.k

    def _obs(self):
        self.obs_buf, self.priv_buf = their_obs(self.env.amp_s, self.env.cmd, self.env.q_stand, self._a_theirs())
        return self.obs_buf, self.priv_buf

    def reset(self):
        self.env.reset()
        return self._obs()

    def get_observations(self):
        return self.obs_buf

    def get_privileged_observations(self):
        return self.priv_buf

    def get_amp_observations(self):
        return self.env.amp_s

    def step(self, actions):
        a = torch.clip(actions, -CLIP_ACTIONS, CLIP_ACTIONS).to(self.device)
        _, rew, terminated, truncated, extras = self.env.step(a * self.k)
        dones = (terminated | truncated).long()
        reset_env_ids = dones.nonzero(as_tuple=False).flatten()
        terminal_amp_states = self.env.amp_s_next[reset_env_ids]
        infos = {"time_outs": truncated, "episode": dict(extras.get("log", {}))}
        obs, priv = self._obs()
        return obs, priv, rew, dones, infos, reset_env_ids, terminal_amp_states
