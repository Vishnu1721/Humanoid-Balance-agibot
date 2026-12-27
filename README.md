# ChallengesRobo — Challenge 1

**Simulation only**: A3 Ultra T3.0 alternates single-leg stance on a flat plane.
No robot SDK, ROS network, DDS, external forces, or fixed-base constraints.

## Quick start (macOS / Linux)

From the extracted project:

```bash
cd ~/Downloads/ChallengesRobo
bash scripts/setup.sh
bash scripts/run.sh
bash scripts/run.sh --viewer
.venv/bin/python -m pytest -q
.venv/bin/ruff check challenges tests
```

On macOS the viewer script uses `mjpython`. If MuJoCo 4.2.0 is unavailable on
your platform, use your existing compatible MuJoCo environment and rerun tests;
the code supports the pre-4.2 and 4.2 inertia-matrix APIs. Do not use the simulator
controller with physical hardware.

## Source and algorithm

Official source: https://github.com/AgibotTech/A3-A3U-robot-model
Pinned revision: `4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77`.
The setup downloads only the `a3_ultra_t3d0` subdirectory (plus root metadata).
The model's missing flat-terrain include is replaced in memory by a standard floor.
The original vendor XML and meshes are not edited.

1. Construct a double-support initial pose from the vendor model.
2. A finite-state sequence plans stand, shift left, lift right, hold, lower,
   transfer right, lift left, hold, lower, and return to double support.
3. Bounded least-squares IK tracks both foot poses and the center-of-mass
   projection, generating a smooth reference trajectory.
4. A full-body inverse-dynamics controller with joint/free-root PD feedback solves
   the foot-contact generalized forces for the current support mode and computes
   model-limited motor torque commands. Finger position drives remain separate.
5. Step the unrestrained MuJoCo floating-base model, measuring ground contacts,
   clearance, support force and height. The planned free-root trajectory is
   **not teleported into the simulated state**; only the initial pose is assigned.
6. Reject a demo that simply elapsed: acceptance additionally requires positive
   swing-foot clearance, no swing-foot contact force, support force, sustained
   holds and a final double-support state.

## Verified results (headless MuJoCo 4.2.0, Python 3.12)

- 25 seconds simulated; 1250 samples spaced about 20 ms.
- Left-leg hold: 100 samples (about 2 s), raised right foot 3.77–3.93 cm,
  left ground contact force 586.6–588.7 N, right ground force 0 N.
- Right-leg hold: 99 samples (about 2 s), raised left foot 3.90–4.01 cm,
  right ground force 588.3–588.9 N, left ground force 0 N.
- Returned to double support.
- All 4 acceptance checks pass. See `artifacts/report.json`.
- 11 pytest tests pass; Ruff clean.

The nominal IK lift is 6 cm; the realized dynamic clearance is about 4 cm.
No claim of perfect trajectory tracking, robustness to pushes, uneven terrain,
or sim-to-real certification. The contact solver uses a least-squares contact
estimate, not a friction-constrained QP. The actual MuJoCo contact physics
enforces unilateral contact. Controller gain tuning is simulation-specific.
The graphical viewer has not been opened in this environment.

## Files

- `challenges/balance.py`: model loader, state machine, IK, inverse dynamics,
  contact metrics, acceptance evaluation, and viewer/headless entry point.
- `tests/test_balance.py`: config, phases, IK/model, missing asset, acceptance tests.
- `scripts/setup.sh`: pinned official vendor checkout plus isolated environment.
- `scripts/run.sh`: headless or Mac/Linux viewer.
- `artifacts/report.json`: real headless simulation telemetry and acceptance results.
- `RB_Labs_Hackathon_Styled.html`: updated task 1 architecture/decisions.

Cancel with Ctrl+C or close viewer; no hardware operations exist.
