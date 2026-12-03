# RoboSimStudio: Tape in Drawer (ACT, LeRobot)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 98.2 | N/A | 6.5 | **97.5** |

Held-out success (%) on 200 held-out evaluation scenes; privileged code on 500 held-out scenes. The task is a
simulation digital twin of a real task and ships no demonstrations, so there are no benchmark data.

**What the agent changed:**
- **Drawer closed in one push:** the initial code pushed the drawer 2 to 6 times. Policies copied the loop and kept
  pushing and backing off, so the final code closes the drawer in one push in most demonstrations.
- **Wider jaw at the grasp:** the same 75 mm opening in every scene instead of the tape wall thickness plus 12 mm per
  side, so a grasp a few millimetres off still closes on the rim. A grasp that closes on nothing opens again and is
  repeated from the tape's current position.
- **No settle waits at the grasp, the carry and the release:** the hand closes on arrival, goes down to the release
  pose in one move without a hover over the drawer, and retreats as soon as the jaws are open. Moves
  are retimed with a smooth start and a slow landing instead of a wait at the end.
- **No look move at the start:** the tape pose comes from the simulator and the drawer from the right wrist view at
  the start pose, so every demonstration begins with the pick.
- **Open-hand push:** the drawer is pushed closed with the hand open (jaws at 80 mm, fingers spread across the drawer
  front), at a 15 degree pitch and 60% of the front's height, the same in every demonstration. The jaws open to 80 mm
  while the hand rises over to the push.
- **Release over the middle of the opening:** the tape is released over the middle of the visible drawer opening, at
  least 35 mm from the drawer's front wall and 20 mm from the housing front, instead of at a fixed distance behind the
  front panel.
- **More data:** 1,200 demonstrations from `v19` (the initial code data have 200).
- **Checkpoint at 20,000** of the 100,000 training steps.

**Final data and training:** 1,200 demonstrations, six collections of 200 from `final/v19`, without noise or pushes;
official ACT recipe, training seed 202, 20,000-step checkpoint, 20 actions per chunk.
