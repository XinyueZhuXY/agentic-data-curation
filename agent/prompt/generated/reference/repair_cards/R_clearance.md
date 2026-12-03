---
id: R_clearance
question: Can the intended motion get through?
kind: defect in the privileged code
step: 1
---

# R_clearance: remove obstructions, including the ones the privileged code works around

## 1. When to use

- **Symptom:** policies push without progress, get stuck, are knocked off course, or wait where the privileged code
  program gives up and moves on.
- **Cause:** unintended contact, a joint limit or other geometry blocks or diverts the motion. The privileged code
  often hides it: its motion stalls, then a timeout or retry ends the step. A mode of the privileged code can be blocked
  in every scene where it is used.
- **Goal:** the intended motion proceeds unobstructed, and the intended interaction is unchanged.

## 2. Evidence

- **In the failure analysis:**
  - *Robot contacts*: a robot part touching something in the privileged code's demos, or much more often in failed
    runs;
  - *Code hesitations* with "nothing else changes: yes" in the node where failures start: a stalled motion
    waiting out a timer;
  - *Code modes*: one group longer or with more still steps before it ends, and its policy runs failing much
    more often.
- **Measure yourself:**
  - in the privileged code's demos and failed runs: commanded motion against actual progress, and the first
    unintended contact or limit (which bodies, when);
  - whether the privileged code's step ends on its intended condition or on a timeout (read its code and log it).
- **Supports it if:**
  - the motion makes no progress, then a timeout or retry follows;
  - the obstruction comes before the stall and is much more common in failures, or tracks one mode of the privileged code
    mode.

## 3. Rule out

- **Wrong diagnosis if:**
  - the contact appears only after an earlier loss;
  - the motion progresses normally through it in comparable runs.

## 4. Not to confuse with

- `R_visible`: the hold is a hidden timer with no obstruction behind it.
- `R_precision`: the contact is caused by an off-target arrival, or the intended contact is too tight.
- `R_goal`: the motion completes, but the end state is unclear.

## 5. How to repair

- **Principle:** change the path, the arm posture or the mode so the obstruction disappears, keeping the intended
  interaction.
- **Options:**
  - remove or penalise the mode of the privileged code that is blocked (often the smallest change);
  - a different approach direction, side or height around the obstacle;
  - an arm posture that keeps the robot's links clear.
- **Hard limits:**
  - never hide the stall with a longer or shorter timeout;
  - the new path must keep clearance when the hand is off by the policies' typical error, not only on the privileged code
    program's exact path.
- **Example:** in some of the privileged code's demos, a trailing robot link touches a fixture while an object is
  lowered; the privileged code waits out a timeout and releases. Policies in that pose wait indefinitely.
  Penalising the arm posture that leads there removes both the stall and the hidden timeout.

## 6. Before collecting data from the new privileged code

Check on a few of its episodes, against the privileged code it replaces:
- the targeted mode, hesitation or contact is gone in its demos;
- privileged code success under noise injection (`fx code-check --action-noise`) is not lower than before;
- entry states of later nodes unchanged, or the change is explained.

## 7. After training

- **Should improve:** the *Robot contacts* line falls or disappears; fewer failures at the node; the blocked
  mode's policy runs no longer fail more often.
- **If it does not help:** the obstruction remains, or the new path adds another one (check *Robot contacts* for
  new lines). If it is gone but success did not improve, another cause is now exposed.
