# Running ReActor on the RTX 5090 workstation (Isaac Sim 6.2.0 + Isaac Lab 3.0.0)

Step-by-step for the workstation. Commands are from the Isaac Lab 3.0 install guide (develop docs, Dec 2026);
lines marked *(inferred)* follow its pattern but are not quoted from it. Plan and design: ADR 0009.
The ReActor env (`g1_tracking_env.py`) is not written yet; steps 1–4 can be done now, step 6 after the code lands.

## 0. Check the machine
```bash
nvidia-smi                      # RTX 5090 visible; driver ≥ 595.58.03 (Linux x86_64) for the CUDA 13 stack
lsb_release -a                  # Ubuntu 22.04 or newer
ldd --version | head -1         # GLIBC ≥ 2.35 (Isaac Sim wheels need it)
free -g                         # ≥ 32 GB RAM recommended
```
Isaac Sim 6.x needs **Python 3.12**; the venv must match.

## 1. Is Isaac Lab already installed?
```bash
pip list 2>/dev/null | grep -iE "isaaclab|isaacsim|rsl"
```
If `isaaclab 3.0.0` and `isaacsim 6.2.0.x` are listed in a venv you can use, skip to step 3.

## 2. Create a venv and install (no conda)
```bash
uv venv --python 3.12 ~/venvs/reactor-isaac
source ~/venvs/reactor-isaac/bin/activate
```
Isaac Lab + Isaac Sim 6.2 (the overrides file is required: Isaac Sim 6.2 pins packages that conflict with Isaac Lab):
```bash
uv pip install "isaaclab[isaacsim]==3.0.0" \
  --overrides "https://raw.githubusercontent.com/isaac-sim/IsaacLab/v3.0.0/tools/wheel_builder/uv-overrides.txt" \
  --extra-index-url https://pypi.nvidia.com \
  --torch-backend cu130 \
  --index-strategy unsafe-best-match
```
rsl_rl is an Isaac Lab **extra named `rsl-rl`** (hyphen; also part of `all`). The docs say extras go inside the
brackets, e.g. `isaaclab[isaacsim,all]`, so simplest is to install both at once in the command above:
`"isaaclab[isaacsim,rsl-rl]==3.0.0"` *(documented pattern; this exact string is not shown in the docs)*.
Then the packages ReActor's shared code needs:
```bash
uv pip install mujoco==3.12.0 tensordict tensorboard matplotlib pillow
```
**mujoco 3.12.0 here, not the Mac's 4.0.1**: Isaac Lab's overrides pin `mujoco~=3.12.0` (mujoco-warp 3.12 and
isaacsim-core are built against it). Same MuJoCo on CPU and GPU is also what the sim-to-sim check wants.
ReActor's PPO config is written for **rsl_rl 6.1** (same as the Mac). Check what the extra installed:
```bash
pip show rsl-rl-lib | grep Version
```
If it is not 6.1.x, pin it (Isaac Lab's wrapper should accept it; if Isaac Lab refuses, tell me the error):
```bash
uv pip install rsl-rl-lib==6.1.0
```
(`mujoco` stays: the IK for the RSI start poses runs on the CPU with the same code as on the Mac.)

If torch ends up without CUDA 13 (check below), fix it with:
```bash
uv pip install -U torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
```
Non-interactive shells (ssh, tmux scripts) need the EULA accepted:
```bash
export OMNI_KIT_ACCEPT_EULA=yes
```

## 3. Check the install
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
isaacsim                        # first launch downloads extensions, can take > 10 min
```
Smoke test with Isaac Lab's own RL example (16 envs). Isaac Lab 3.0's **default physics backend is Newton (MJWarp,
MuJoCo on the GPU)**, selected with `physics=<backend>`:
```bash
isaaclab train --help           # confirm flags (e.g. whether --max_iterations exists) before relying on them
isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 16 --max_iterations 20 physics=newton_mjwarp
```
(No `--headless` flag in 3.0: kitless is the default. Measured 2026-12-10: 4096 envs ≈ 960 k steps/s on Cartpole,
driver 580 works for this kitless path.)
(The docs show this with `uv run` in front for a source checkout; in an activated venv the plain command should work.
OV PhysX is the other backend: `physics=ovphysx`, needs the `ovphysx` extra.)
Note how many env steps per second it reports at 4096 envs (`--num_envs 4096`); that number replaces the
50–100 k/s estimate in ADR 0009.

## 4. Get the project and data onto the workstation
```bash
git clone <your repo URL> reactor && cd reactor
```
Not in git (copy from the Mac, e.g. with `rsync -av`):
- `dataset/` (AMASS CMU clips used by `Reactor/core/motion.py`)
- `Reactor/outputs/s1b_ik/` (IK start poses `ik.npz` per clip)
- optional: `Reactor/outputs/s2_tracking/all5/model_1999.pt` (MuJoCo policy, for reference only; the Isaac Lab runs
  start from scratch so S2 and S3 get the same budget)

Check the shared code runs on Linux:
```bash
python -m Reactor.core.reward && python -m Reactor.core.upper
```

## 5. First check: is the Isaac Lab G1 the same robot as the MuJoCo G1?
Once per machine, convert the MJCF to USD with Kit (the pip install has the MJCF importer only as a Kit extension, so
a kitless spawn fails with `No module named 'isaacsim.asset'`; later kitless runs reuse the cached USD):
```bash
python -m Reactor.sim.isaaclab.convert_usd
python -m Reactor.sim.isaaclab.check_asset --envs 1024
```
It prints five lines. What to expect:
1. names ok (29 joints, 14 paired bodies); if it stops here, the MJCF import renamed something
2. mass ≈ 33.34 kg on both sides
3. FK position diff ≲ 1 mm, orientation ≲ 0.1°; larger means a frame convention problem, stop and report it
4. standing pelvis height close in both (a few mm); a big gap means PD gains or contacts differ
5. env steps/s (the real number for the 2 B-sample budget)

`convert_usd.py` writes the USD into `Reactor/outputs/isaaclab/usd/`; rerun it if `g1.xml` or the spawn cfg changes
(the cache key is a hash of the spawn cfg).
Write the five numbers into the devlog.

## 6. Smoke test, then the training runs
Smoke test (1 minute):
```bash
python -m Reactor.train --sim isaaclab --envs 256 --steps 24 --clips 07_01 --iters 5 --run is_smoke
```
S2 baseline ($p = 0$) and S3 (TTSA), both from scratch with the same budget:
```bash
python -m Reactor.train --sim isaaclab --envs 4096 --steps 24 --clips 07_01 02_01 05_02 05_06 60_01 --iters 20000 --run is_s2
python -m Reactor.train --sim isaaclab --envs 4096 --steps 24 --clips 07_01 02_01 05_02 05_06 60_01 --iters 20000 --run is_s3 --ttsa --eta 1e-4
```
Isaac Lab launcher options (e.g. `--device cuda:0`) go after the ReActor options. Run each in `tmux` so an ssh drop
does not kill it. TensorBoard:
```bash
tensorboard --logdir Reactor/outputs/s2_tracking --port 6006
```
From the Mac: `ssh -L 6006:localhost:6006 <workstation>` and open http://localhost:6006.
Checkpoints (`model_*.pt`, `p_*.npz`) can be copied back and evaluated on the Mac with
`-m Reactor.sim.mujoco.eval_tracking` (same joint order, sim-to-sim check).

## If something breaks
- Import error about Kit/omni at start: the env module is imported before `launch_simulation`; move the
  `Reactor.sim.isaaclab` import in `train.py` inside the `with` block.
- MJWarp contact overflow warnings: raise `njmax` / `nconmax` in `G1TrackingEnvCfg.sim`.
- MJCF import fails kitless (`No module named 'isaacsim.asset'`): run `python -m Reactor.sim.isaaclab.convert_usd`.

## Sources
- Isaac Lab 3.0 installation (develop docs): https://isaac-sim.github.io/IsaacLab/develop/source/isaaclab/installation.html
- Isaac Sim 6.2 cross-product compatibility: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/compatibility.html
