# AGENTS.md

## Mission
Build an end-to-end experiment pipeline to measure TM5-900 end-effector positioning accuracy on a **fixed base** and on a **moving platform**. The gripper holds a pen (provided by the user). The system must repeatedly align the **pen tip** to a chosen **AprilTag corner** and execute **back-and-forth motions** at multiple speeds, logging pose error over time.

## Priority Sensor Stack
Primary: **RealSense D455** (preferred, higher capability; includes full calibration/registration workflow).  
Secondary/backup: **TM5-900 onboard 2D camera** (implement as an alternative pipeline and for cross-checking).

The agent should aim to support **both** methods and allow switching via config, but must prioritize D455-first milestones.

## Key Requirements
- Detect AprilTag(s); choose a target corner (e.g., top-left) and estimate it as a 3D target in the robot base frame.
- Plan and generate smooth trajectories to approach, align, dwell, and retreat while respecting velocity/acceleration limits.
- Execute trajectories via **techmanpy** (Python) using “follow trajectory” style commands.
- For each speed, run multiple round trips (N cycles) and compute:
  - corner alignment error at key timestamps (approach / dwell / depart)
  - tracking error along the path (pose deviation vs commanded)
  - summary stats (mean, RMS, max, drift over cycles)

## D455 Calibration & Registration (Must Implement)
- **Intrinsics**: read from device; validate and store snapshot in versioned config.
- **Extrinsics to robot** (critical): implement and document a robust hand–eye workflow.
  - Preferred: eye-to-hand (camera fixed on platform) or eye-in-hand (camera on robot), depending on mounting.
  - Provide a repeatable data collection routine (capture tag pose + robot pose across many viewpoints).
  - Solve and persist `T_base_camera` (or the correct chain) in YAML/JSON, including frame definitions.
- **AprilTag corner 3D**: use depth to lift corner pixels into 3D; include filtering (temporal smoothing, outlier rejection).
- Provide validation utilities: reprojection error checks and a simple “pointing test” to confirm transforms before full trajectories.

## Resources You May Use
- Existing TM5-900 camera usage code already in this repository.
- RealSense SDK bindings for Python, and a standard AprilTag detector.
- Visualization/logging helpers (plots, CSV/JSON logs) as needed.

## Implementation Expectations
- Deliver incremental, testable milestones:
  1) D455 capture + tag detection + depth-based 3D point
  2) initial extrinsic calibration routine and saved transforms
  3) single-point alignment (hover/touch) with feedback loop
  4) trajectory generation + multi-speed cycle runner + logging
  5) moving-platform robustness (relocalization, smoothing, repeatability checks)
  6) add TM camera pipeline as alternative / cross-check
- All transforms must be explicit and documented (camera, tag, tool/flange, base). Persist calibration artifacts in versioned configs.
- Include a “dry-run/sim” mode that skips robot motion and validates math + visualization/logging.

## Safety & Operational Constraints
- Conservative defaults, soft limits, clear e-stop guidance in code.
- Ensure any “touch” behavior is optional and guarded by safe approach distances and speed caps.

## Collaboration Style
Explain each step and next actions clearly, and propose a minimal plan for what to do next whenever you finish a milestone.  
**Important:** Code comments and all communication/explanations to the user must be in **Traditional Chinese (繁體中文)**.
