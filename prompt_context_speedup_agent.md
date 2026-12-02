# Context for agent: evaluate `speedup_editor` against the real datasets

You get the whole project (the claude.ai Project docs + the `speedup_editor` package) and direct
access to Gilberto's datasets. Your job is to **evaluate**, not to implement the remaining tasks:
run what exists on real data, verify the assumptions that the synthetic tests could not, and
produce a gap list for what is missing. Write code, comments and docs in **English**; write your
final report to Gilberto in **Spanish**.

## Read first (in this order)

1. `claude/spec-editor-speedup.md` — design of the speedup editor (floors, single shared clock,
   elevator-style profile, zero-phase filter, QA gates, multi-speed with prompt prefix).
2. `claude/dct-frecuencia-knobs.md` and `claude/metodo-probe-inversion.md` — GCP findings: on-manifold
   knobs are DC / low temporal frequency, off-manifold is high frequency (jitter). Validated on
   push-v3 (single arm, Δxyz actions).
3. The package `README.md` and the task list for the spectral extension (tasks 1–8: spectrum,
   spectral filter + caps, Lipschitz fragility, `jerk_budget` gate, post-training adherence,
   editor panel, tests, optional runtime boundary guidance).

## Ground truth about the datasets (confirmed by Gilberto)

- LeRobot format (v2.x and/or v3.x), used to fine-tune GR00T (N1.6) with behavior cloning; policy
  action horizon H = 16; fps from `meta/info.json`.
- **Arms**: 7-DoF, but both **state and action are absolute Cartesian wrist poses**, not joint
  angles: wrist position (xyz) + orientation as **6D rotation** (two columns of the rotation matrix,
  continuous representation; not unit-norm/orthogonal after linear operations).
- **Hands**: 5-finger dexterous hands, in **joint space** (absolute).
- Bimanual humanoid on a mobile base (laundry collection task); some episodes are single-hand.

## Package status

- Done and tested on synthetic data: core pipeline (floors, zones, filter, caps, two-pass profile,
  τ(u) warp, resample, 11 QA gates), LeRobot v2.x/v3.x I/O with streamed video, offline `convert`,
  `report`, `plan` (sidecar), online `RetimedDataset` (offline = sidecar = online is tested),
  FastAPI + three.js editor, and **task 1** (`speedup-editor spectrum`).
- Task 1 outcome on synthetic data (motion < ~2.5 Hz, jitter at 6 Hz coherent / 11 Hz independent):
  - `--repr absolute`: k_spec = 0 always (posture dominates the DC) → reported as non-separable.
  - `--repr delta` (spec PCA method): participation-ratio r swallows jitter PCs (differencing boosts
    high frequencies), so k_spec lands in the jitter band (6–12).
  - `--exclude-hf-pcs`: remaining PCs are pure DC (the push-v3 finding), k_spec = 0; with H = 16 a
    DCT bin is 0.94 Hz wide, so this is useless as a filter cutoff.
  - SNR crossover (`f_snr`, added diagnostic: cruise chunk energy vs still-arm noise floor) gave
    1.4–2.3 Hz, close to the truth. **Open decision**: use `f_snr` as the spectral cutoff for task 2
    and keep the PCA as a manifold diagnostic — to be confirmed on real data.
- Tasks 2–8 are not implemented. Pyarrow and FastAPI were never available in the build sandbox:
  real parquet I/O and the FastAPI routes are untested; three.js rendering was only checked with a stub.

## What to verify — the Cartesian-arm representation is the main risk

The package was built and tested with joint-space arms. Check each item and report pass/fail with
evidence (file, line, numbers):

1. **Layout inference** (`io/layout.py`). Print the inferred `ChannelLayout` for each dataset
   (`meta/info.json` names, `meta/modality.json`). Confirm: arm groups contain the EE position and
   orientation channels; hand groups contain the finger joints; nothing is misclassified (e.g.
   names ending in `_rot` are classified as "joint"; quaternions detected by name go to a global
   `quat_groups` that is NOT per arm and NOT in `motion_idx()`; the modality.json path never
   detects quaternions). Write an explicit `layout:` block in a `speedup.yaml` if needed.
2. **6D rotation (known gap: the package has no rot6d support).** Today the 6 rotation channels
   will be inferred as ordinary arm "joints" and treated as Euclidean everywhere. Confirm and
   quantify the impact on real episodes:
   - interpolation (`core/resample.py`): linear rot6d at fractional τ is not a valid rotation →
     needs Gram–Schmidt re-orthonormalization after interpolation (or rot6d → R → SLERP → rot6d).
     Measure the orthonormality error of interpolated outputs.
   - zero-phase filter (`core/filtering.py`): same issue after filtering; measure it.
   - kinematics (`core/caps.py`, `core/qa.py` velocity/accel/jerk limits and gates, `core/spectral.py`
     delta representation): finite differences of rot6d are not angular velocity. Compare against
     the angular velocity from log(R_tᵀ R_{t+1}) and say whether the Euclidean proxy is acceptable
     for limits/gates/spectrum or must be replaced.
   - normalization: `core/signals.motion_scale` and the spectrum use one scale per arm group,
     mixing meters (xyz) and the dimensionless rot6d entries. Position and rotation must be separate
     sub-groups (spectrum, speed normalization, path_fidelity scale).
   - Propose the minimal API change (e.g. `ArmSpec.pos` + `ArmSpec.rot6d` index lists) and list every
     function that must use it.
3. **Hands**: confirm they are excluded from motion/spectrum channels, drive grasp events
   (`core/events.hand_signals` uses the mean of hand joints as a closure signal; check the sign,
   `floors.hand_closed_high`, and the stall detection if `observation.state` has finger joints).
4. **State vs action mapping**: both are Cartesian, so map each arm's action channels to the
   matching state channels (`state_joints`) and set `ArmSpec.ee_pos` to the state wrist xyz (used by
   the 3D view, hand–hand proximity floors and the absolute zone mode). Check whether the inferred
   layout does this; if not, write it explicitly. With `measured_next`, the rot6d part has the same
   orthonormality issue as item 2. Also check that state and action poses share the frame (base vs
   world) and units, and how a moving base affects absolute wrist poses.
5. **Run task 1 on real data**, with an explicit layout that splits each arm into a position-only
   group (xyz, the closest analogue to push-v3's Δxyz) and a rot6d-only group, and compare with the
   default per-arm group:
   ```bash
   speedup-editor spectrum DATASET --out spectrum.json      --horizon 16
   speedup-editor spectrum DATASET --out spectrum_xhf.json  --horizon 16 --exclude-hf-pcs
   speedup-editor spectrum DATASET --out spectrum_abs.json  --horizon 16 --repr absolute
   ```
   For each group report r, explained variance, k_spec, f_spec / f_cut, hf_pcs, f_snr,
   both separation flags and the number of still-arm noise chunks. Plot or tabulate `snr_by_k` and
   `pc_cum_energy`. State whether a clear crossover exists and what cutoff you recommend.
6. **Run the existing pipeline** on a subset (e.g. 20 episodes): `speedup-editor report DATASET
   --out qa.html`, then `convert` with `--episodes 0-19`. Report the speedup per gain, which gates
   fail and why, and whether the floors (grasp/release per hand) match what you see in the video
   (`speedup-editor serve DATASET`).
7. Run `pytest tests` in an environment with pyarrow and fastapi (the FastAPI test is skipped
   without it) and report the results.

## Invariants (do not break; flag any change that would)

- `core/` stays numpy/scipy only; anything that needs the policy enters precomputed.
- g = 1 is the exact identity. Floors stay raw (no filter, no projection). Discrete/gripper channels
  are not filtered.
- Offline = sidecar = online. New inputs (spectrum.json, lipschitz_*.npy, feedback.json) must enter
  the config hash and the provenance.
- Fail-safe: a missing or inconclusive signal falls back to the current behaviour.
- Thresholds in per-episode/dataset percentiles or robot units, never scene constants.
- Out of scope: using x₀ to go faster, per-arm speeds, filtering/projecting inside floors.

## Deliverable (report in Spanish)

1. Dataset facts: versions, fps, episode count, channel names, rotation representation, state contents.
2. Verification table for items 1–7 (pass/fail, evidence, impact).
3. Spectrum results and a recommendation on the cutoff (f_snr vs PCA) per arm and sub-group.
4. Gap list against the task list 2–8, ordered by priority, with what each gap needs. Separate
   "required because of the Cartesian representation" from "pending from the spec".
5. Anything you could not run, stated explicitly.
