# MimicGen Coffee D1: final privileged code

Scripted Python privileged code that replaces the GaP graph (see `../CHANGES.md`). `program.py` defines
`make_program(env)`, which returns an object with `reset(obs)`, `act(obs)` and `done()`; `program_utils.py` holds
shared motion helpers. Privileged simulator state: it reads the pod and pod-holder poses from the simulator
(`program_utils.object_pose`) in every subtask. The lid hinge position is a fixed constant in the holder frame.
