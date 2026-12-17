"""Log the style reward of the authors' runner without editing it (their runner logs only the mixed reward).

install(runner) wraps runner.alg.discriminator.predict_amp_reward (instance attribute; the class is untouched): every
call is passed through unchanged; d is recorded, r_s = max(0, 1 - 0.25 (d - 1)^2) in [0, 1] (same scale as our AMP's
/amp/r_style), and once per iteration (num_steps_per_env calls) the means go to TensorBoard as
AMP_hw/r_style and AMP_hw/d_policy (D on the policy's own rollout transitions).
"""
import torch


def install(runner):
    disc = runner.alg.discriminator
    orig = disc.predict_amp_reward
    st = dict(n=0, rs=0.0, d=0.0, calls=0)

    def wrapped(state, next_state, task_reward, normalizer=None):
        r, d = orig(state, next_state, task_reward, normalizer=normalizer)
        rs = torch.clamp(1 - 0.25 * (d - 1) ** 2, min=0)
        st["rs"] += rs.sum().item(); st["d"] += d.sum().item(); st["n"] += d.numel(); st["calls"] += 1
        if st["calls"] % runner.num_steps_per_env == 0:
            it = runner.current_learning_iteration + st["calls"] // runner.num_steps_per_env - 1
            if runner.writer is not None:
                runner.writer.add_scalar("AMP_hw/r_style", st["rs"] / st["n"], it)
                runner.writer.add_scalar("AMP_hw/d_policy", st["d"] / st["n"], it)
            st.update(n=0, rs=0.0, d=0.0)
        return r, d

    disc.predict_amp_reward = wrapped
    return st
