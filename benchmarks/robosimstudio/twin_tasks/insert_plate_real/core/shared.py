"""The real-cell pieces this task shares with tape_v3_real (one source, no copies): base MJCF (arms, cameras and their
refined calibration, mat, backdrop, fixtures), appearance (core/realcell.py), randomization of the common groups,
command path (core/real_control.py), native CPU install (core/native_cpu.py) and policy sensors."""
try:  # inside RSS: task directories are sibling subpackages of the root's synthetic package
    from ...tape_v3_real.core import realcell, visual_dr, native_cpu, real_control, student_sensors, wide_dr, randomize as tape_randomize
    from ...tape_v3_real import staging as tape_staging_module_name  # noqa: F401  (registers the shared embodiment/rig/renderer)
except (ImportError, ValueError):  # standalone (task root on sys.path)
    from tape_v3_real.core import realcell, visual_dr, native_cpu, real_control, student_sensors, wide_dr, randomize as tape_randomize
TAPE_CORE=tape_randomize.ROOT
TAPE_BASE=tape_randomize.BASE
