## Demonstrations for imitation learning

The privileged code's episodes are demonstrations for training a vision policy. At every control step the policy's only
input is the current RGB images from {cameras}, each at **{image_size}**, and the robot's current joint readings.
It must be able to imitate the privileged code from that input alone. Success alone is not enough.

> Good demonstrations for imitation learning should cover diverse initial states, exhibit predictable behavior,
> tolerate execution errors, and reach stable handoff states that limit error propagation across task stages.

In practice:

1. **Observable decisions.** Every action is determined by the current observation. No decision depends on
   earlier frames, privileged simulator state, or a camera the policy does not have. Whatever a decision depends on
   (the target, the held object, the remaining offset) is clearly visible in the policy's images at {image_size}
   when the decision is made: large enough, unoccluded and unambiguous. If it is not, reposition the cameras or arms
   until it is.
2. **Predictable behavior.** Every episode runs the same phases in the same order. Scenes that look similar in the
   policy's observations get similar actions: a small change in the scene causes a small change in the motion, not
   a switch to a different approach. Where different kinds of scene need different approaches, the kind is obvious
   from the observations.
3. **Tolerance to execution errors.** The policy will not execute exactly like the privileged code, so the privileged code's
   behavior must still succeed when a motion ends slightly off: it leaves margin rather than relying on exact poses,
   and when a motion does go off (a grasp a few millimetres off, the held object slipping or swinging), it corrects
   within the ongoing motion and completes the phase. It does not stop and retry, and its corrections do not
   overshoot back and forth.
4. **Stable handoff states.** Each phase ends in a settled, predictable state, so the next phase always starts from
   a similar condition and errors do not propagate.
5. **Coverage of diverse initial states.** The privileged code succeeds from every initial state the randomization
   produces, with comparable episode durations across scene types.
6. **Efficient execution.** Complete the task as quickly as stability allows: continuous motion, no idle pauses or
   unnecessary waypoints. Speed never comes at the cost of stability; slow down only where precision or contact
   requires it. Keep motions as simple as the task allows: move only what the current phase needs, and keep the
   other arm and joints still rather than moving them without a reason. Shorter, simpler episodes are easier to
   learn.
