# 2026-12-16 — Port of AMP for Hardware: start (CPU only)

User (2026-12-16 20:34 Berlin): "그래? 그러면 일단 우리가 만든 AMP 돌려보고, 돌리는 과정에 AMP for Hardware를
포팅하는거야 어때." Our `pilot2_code` trains on the GPU (AMP devlog), so this work is CPU only.

## What happened
- Original on Isaac Gym is not an option here: Python ≤ 3.8 plus an old PyTorch, and there is no build for the RTX 5090.
- Cloned `https://github.com/escontra/AMP_for_hardware` at `bfb0dbdcf32bdf83a916790bddf193fffc7e79b8` into
  `third_party/`.
  - Size 58 MB: `.git` 36 MB, `logs/` 13 MB (the released A1 checkpoint `model_36450.pt`), `resources/` 8.8 MB (A1
    URDF and meshes), `datasets/` 0.5 MB (dog mocap: pace, trot, turns, hopturn).
  - **Git-ignored**: too big, a nested git repo, and the checkpoint and meshes are not ours to re-publish. Exact
    re-creation by clone and checkout (README).
- Vendored their `rsl_rl/rsl_rl` as `AMP_hw.amp_rsl_rl` (`vendor.py`).
  - 22 files. **The only edits are 21 import lines** (`rsl_rl.` → `AMP_hw.amp_rsl_rl.`); the diff is in
    `amp_rsl_rl/VENDOR_DIFF.txt` and the hashes in `VENDOR.json`.
  - It imports next to the installed rsl_rl 6.1.0. Nothing was installed.
  - The runner and `AMPLoader` need `pybullet_utils`, which is not installed. They are not imported by the tests.
- CPU tests (`tests/test_cpu.py`, 8/8 pass):
  - their GP equals $10\,\overline{\lVert\nabla D\rVert^2}$, and their loss is $0.5(\text{MSE}_E + \text{MSE}_P)$;
  - their reward is $0.7 \cdot 2\max(0, 1 - 0.25(d-1)^2) + 0.3\,r_g$;
  - replay wraparound, normalizer (clip ±10);
  - **their vs our D, identical weights and tensors**: with identity normalization, expert loss, policy loss, GP, total
    loss (our `gp_form="code"`) and reward (our mix with 0.3 / 0.7 / coefficient 2) agree to 1e-4. So our D and
    reward are the same math as theirs.
  - Two real differences, measured:
    - their GP is taken on the **raw** expert batch while D trains on normalized inputs (ratio to ours 1.25 in the
      test; depends on data);
    - their normalizer is updated with **already-normalized** states. A true mean of 3 is estimated as 1.23 after 50
      updates.
- ADR 0001 (Proposed) lays out options G1, A1 and the ladder (recommended).

## Next
Wait for the user's scope choice. Then build the G1 adapter (or the A1 env). No GPU use while `pilot2_code` runs.
