---
id: R_goal
question: Does each step end at a clear, stable state?
kind: either
step: 3
---

# R_goal: end each step at one clear, stable state

## 1. When to use

- **Symptom:** policies finish a step but leave things unfinished, drifting or different each time; an object
  they keep interacting with (a drawer, a lid, a door) is left half-way and later steps start badly.
- **Cause:** the privileged code moves on at a state that does not reliably meet the goal or the next step's
  starting conditions, or leaves a shared object mid-range where policies' later motions disturb it.
- **Goal:** each step ends at one clear, stable physical state that the next step can start from.

## 2. Evidence

- **In the failure analysis:**
  - *Failure endings*: unfinished or drifting states;
  - *Failure starts*: failures at the start of the node after the step;
  - *Precise moments*: an articulated joint or an object position at a release far from the privileged code's
    range.
- **Measure yourself:** the state at the end of the step and whether it keeps changing afterwards; the next
  step's starting state, in the privileged code's demos and in successful and failed runs.
- **Supports it if:**
  - the goal is not reached, or does not persist, before the next step starts;
  - the drift starts **before** the failure (drift that starts after it is a consequence).

## 3. Rule out

- **Wrong diagnosis if:** the privileged code already ends at a stable, correct state and the failure began
  earlier.

## 4. Not to confuse with

- `R_visible`: the end state is right, but the switch to the next step uses a hidden cue.
- `R_precision`: policies fail before reaching the end of the step.
- `R_clearance`: the end is never reached because the motion is blocked.

## 5. How to repair

- **Principle:** define "done" as a physical condition the policy can see, and give the next step a stable start.
- **Options:**
  - drive an object to an end stop or resting state before moving on (for example, a part fully open against its
    stop rather than mid-range);
  - move on when the object rests against something visible, not on a timer or a speed threshold;
  - split a step whose parts have different completion conditions.
- **Hard limits:**
  - a completion condition must not hide a blocked motion behind a longer wait;
  - any added wait stays short and ends on a visible event.
- **Example:** the privileged code releases a hinged part mid-range, where it keeps drifting; later the hand bumps
  it and the next step starts from a different state each time. Driving the part to its end stop and moving on
  once it rests there gives one stable end state.

## 6. Before collecting data from the new privileged code

Check on a few of its episodes, against the privileged code it replaces:
- the end state of the node is tighter (or unchanged) and entry states of the next node match it;
- no new hesitation.

## 7. After training

- **Should improve:** fewer unfinished or drifting endings; fewer failures at the next node's start.
- **If it does not help:** the condition is unreachable or still unstable, or the handoff got worse; if endings
  improved but success did not, look for another cause.
