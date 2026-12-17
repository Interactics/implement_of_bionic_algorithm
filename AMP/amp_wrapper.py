"""rsl_rl VecEnv wrapper that turns the env's task reward into the AMP reward (AMP ADR 0001), without patching rsl_rl.

Each step: read extras["amp_obs"] = (s, s'), style reward r_s = max[0, 1 - 0.25 (D(s, s') - 1)^2] with the current
discriminator (no gradient), return r = w_task r_g + w_style c r_s to PPO (0.35, 0.65, c = 1 by default), and
store (s, s') in the replay buffer for the discriminator update (AMP/train.py, iteration callback). Simulator-free: works with any rsl_rl VecEnv that puts
amp_obs in extras.
"""
import torch

from rsl_rl.env import VecEnv

from AMP.core.reward import W_STYLE, W_TASK, mix


class AmpVecEnv(VecEnv):
    def __init__(self, env, disc, replay, w_task=W_TASK, w_style=W_STYLE, style_coef=1.0):
        self.env, self.disc, self.replay = env, disc, replay
        self.w_task, self.w_style, self.style_coef = w_task, w_style, style_coef
        self.num_envs, self.num_actions = env.num_envs, env.num_actions
        self.device, self.cfg = env.device, env.cfg

    @property
    def max_episode_length(self):
        return self.env.max_episode_length

    @property
    def episode_length_buf(self):
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, v):
        self.env.episode_length_buf = v

    def __getattr__(self, name):                 # anything else (unwrapped, reset, close, ...) -> the wrapped env
        return getattr(self.__dict__["env"], name)

    def get_observations(self):
        return self.env.get_observations()

    def step(self, actions):
        obs, r_g, dones, extras = self.env.step(actions)
        amp = extras["amp_obs"].to(self.replay.data.device)
        was_training = self.disc.training
        self.disc.eval()                         # no normalizer update while scoring
        r_s = self.disc.style_reward(amp).to(r_g.device)
        self.disc.train(was_training)
        self.replay.insert(amp)
        r = mix(r_g, r_s, self.w_task, self.w_style, self.style_coef)
        log = extras.setdefault("log", {})
        log["/amp/r_style"] = r_s.mean()
        log["/amp/r_task"] = r_g.mean()
        log["/amp/r_total"] = r.mean()
        return obs, r, dones, extras
