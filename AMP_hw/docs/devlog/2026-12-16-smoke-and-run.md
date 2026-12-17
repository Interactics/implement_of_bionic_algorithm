# 2026-12-16 — Port on the GPU: smoke test and `hw_g1_seed1`

**Why.** The user asked to run both versions ("그러면 AMP for Hardware랑 둘다 돌릴 수 있나?", then "일단 우리가 만든 AMP 돌려보고,
돌리는 과정에 AMP for Hardware를 포팅하는거야 어때."). The port runs after our `pilot2_code` had finished and been evaluated,
so only one GPU job ran at a time.

## Smoke test (20:01 UTC, 64 envs, 20 iterations): passed, no code changes needed
```
python -m AMP_hw.train_g1 --iters 20 --envs 64 --seed 1 --run hw_smoke --save-every 10
python -m AMP_hw.g1.eval_rollout --checkpoint AMP_hw/outputs/runs/hw_smoke/model_20.pt --vx 0.8 --wz 0 --repeats 2 --seconds 2
```
- Their runner, PPO and D ran unchanged on our env through the adapter; `vendor --check` and `pin check` were clean.
- The style logger wrote `AMP_hw/r_style` and `AMP_hw/d_policy`, and `AMP_hw.compare` read every tag.
- Already at iteration 19: D(ref) 0.85 / D(π) −0.94, $r_s$ 0.12. The shared learning rate dropped to 1.6e-5 (adaptive
  KL). Noise on the targets is 0.25 rad, as intended.
- The rollout path for port checkpoints works (2 rollouts written).

## `hw_g1_seed1` (started 20:02:56 UTC, tmux `amp_hw_g1`)
```
python -m AMP_hw.train_g1 --iters 2000 --envs 4096 --seed 1 --run hw_g1_seed1 --save-every 100
```
- 0.85 s/iteration (ours 0.58: 20 D steps inside PPO plus the CPU-side numpy normalizer), ETA about 28 min.
- Results: devlog `2026-12-16-hw-g1-seed1.md` once evaluated.
