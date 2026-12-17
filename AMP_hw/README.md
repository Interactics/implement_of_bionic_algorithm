# AMP_hw — the authors' AMP for Hardware, ported to our Isaac Lab stack

Separate from `Reactor/` and `AMP/`; neither is modified from here. Plan and scope: `docs/adr/0001-port-plan.md`.
History: `docs/devlog/`, `CHANGELOG.md`.

## Layout
```
AMP_hw/
├── third_party/AMP_for_hardware/   git-ignored clone, pinned commit (see below)
├── amp_rsl_rl/                     their rsl_rl 1.0.2 fork, vendored: only imports renamed (VENDOR_DIFF.txt)
├── vendor.py                       (re)creates / checks amp_rsl_rl from the clone
├── tests/test_cpu.py               their algorithm on CPU + their-vs-our discriminator cross-check
└── docs/{adr,devlog}/
```

## Re-create the clone and the vendored package
```
cd AMP_hw/third_party
git clone https://github.com/escontra/AMP_for_hardware.git
git -C AMP_for_hardware checkout bfb0dbdcf32bdf83a916790bddf193fffc7e79b8
cd ../..
python -m AMP_hw.vendor --check        # or without --check to re-create amp_rsl_rl/
CUDA_VISIBLE_DEVICES= python -m unittest AMP_hw.tests.test_cpu
```
Licence: BSD-3 (ETH Zurich, NVIDIA), `amp_rsl_rl/LICENSE`.
