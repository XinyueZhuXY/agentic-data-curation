---
id: R_visible
question: Can the policy see when and which way the privileged code acts?
kind: defect in the privileged code
step: 1
---

# R_visible: base every privileged code decision on what the policy observes

## 1. When to use

- **Symptom:** policies switch to the next action too early, too late or never; or they act halfway between two
  ways of doing a step, or fail on a way the privileged code uses only sometimes.
- **Cause:** the privileged code decides **when** to switch (a timer, a counter, a fixed hold, a timeout) or
  **which way** to act (an internal cost, a random draw, a tie broken inconsistently) from information the policy
  cannot observe. The same observations then call for different actions.
- **Goal:** every switch and every choice follows from something the policy observes, including its recent
  history.

## 2. Evidence

- **In the failure analysis:**
  - *Code hesitations*: a part where the hand is nearly still for many steps, "nothing else changes: yes",
    especially when its length varies (a long tail in 10% of demos) and failures start there;
  - *Code modes*: two groups of the privileged code's demos, with policies in one group failing much more often;
  - *Failure endings*: runs ending held and still, or *Failure starts* at the node after a hold.
- **Measure yourself:**
  - in the privileged code's code: timers, counters, fixed holds, timeouts, retry loops, random draws, cost-based
    choices;
  - what the policy observes just before the switch or choice, in the privileged code's demos where it goes one
    way and where it goes the other.
- **Supports it if:**
  - the switch time or the choice cannot be predicted from the observations;
  - failed runs switch at the wrong moment, or sit between the modes, far more often than successful ones.

## 3. Rule out

- **Wrong diagnosis if:**
  - the switch or the choice is already predictable from what the policy observes;
  - the policy acted correctly but something physically blocked the motion (`R_clearance`).

## 4. Not to confuse with

- `R_clearance`: the hold or timeout ends a **blocked** motion; the timer is a symptom, remove the obstruction.
- `R_goal`: the switch is visible but happens at an unclear or unstable end state.
- `R_precision`: the switch is visible, but policies arrive too far off for the step to work.

## 5. How to repair

- **Principle:** make the switch or the choice a function of an observable condition, or remove the hidden one.
- **Options:**
  - switch on a visible event: contact made, a height or position reached, an object coming to rest against
    something, the fingers stopping on an object;
  - remove idle holds and fixed waits before a switch;
  - choose the mode by a fixed rule on visible state (for example, the shorter turn given the object's pose), or
    remove a redundant mode; keep modes needed for feasibility;
  - if no observable condition exists, have the privileged code create one.
- **Hard limits:**
  - "the hand has slowed down or settled" is not a visible event: speed is not visible in one observation;
  - keep a visible, non-zero gap between two consecutive phases; a switch that follows the previous action with
    no distinct state in between lets policies blend the two;
  - a new behaviour must appear in every scene in the same way, or be chosen from visible state only (count the
    share of demos showing it).
- **Example:** the privileged code closes on an object, holds still for a fixed number of steps, then lifts;
  failed runs lift during the hold or never. Lifting when the fingers stop closing on the object, with a short,
  visible pause between closing and lifting, makes the switch predictable.

## 6. Before collecting data from the new privileged code

Check on a few of its episodes, against the privileged code it replaces:
- the targeted hesitation or mode is gone or no longer depends on hidden information;
- no new hesitation in other nodes;
- node lengths and entry states of later nodes unchanged, or the change is explained.

## 7. After training

- **Should improve:** fewer failures starting at the node; the hesitation or mode line disappears or the failure
  rate of its policy runs falls; fewer "held, still" endings.
- **If it does not help:** if the switch is now visible but policies still stall, check the phase gap and whether
  failures moved to the next node; if failures moved to the committing moment, look at its precise moments
  (`R_precision`).
