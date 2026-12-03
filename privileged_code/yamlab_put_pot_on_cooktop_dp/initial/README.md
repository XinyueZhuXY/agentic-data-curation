# Initial privileged code: SimScale Put Pot on Cooktop

Vision-only GaP privileged code written by the coding agent for the bimanual YAM robot. Inputs: RGB-D images,
camera calibration and proprioception (no simulator object poses).

The graph in `workflow/` chains four subtasks: `perceive` (pot, wire handles and cooktop) -> `grasp` (both arms
pinch the wire handles) -> `transport` (lift, carry, lower onto the cooktop) -> `release`, with a `recover`
subgraph and one retry of each subtask. Shared geometry helpers are in `workflow/scripts/pot/potlib.py`.

Held-out success: 500/500 (100.0%).
