"""Minimal stand-in for robosuite in the ManiSkill GaP venv (no robosuite / MuJoCo there).

GaP's OSC servo (gap.connector.core.Connector._servo_to_pose) imports exactly two pure-numpy helpers from robosuite:
robosuite.utils.control_utils.orientation_error and robosuite.utils.transform_utils.quat2mat. They are copied verbatim
from robosuite 1.4.0 (MIT license, ARISE Initiative). harness/backends/maniskill/backend.py puts this folder on sys.path
only when the real robosuite is not importable.
"""
__version__ = "shim-1.4.0-servo-math"
