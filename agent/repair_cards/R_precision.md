---
id: R_precision
question: Is the policy's error at the committing moment within what the step tolerates?
kind: policy error
step: 2
---

# R_precision: match the incoming error to the step's tolerance

## 1. When to use

- **Symptom:** policies reach the precise step (closing, inserting, releasing) near the target, but the step
  fails: the grasp is off-centre or slips, the insertion jams, the release misses.
- **Cause:** at the committing moment, policies' error exceeds what the step tolerates. Either the approach does
  not shrink the error (it ends at constant speed and switches abruptly), or the step's tolerance is smaller than
  the error policies will always have from imitation.
- **Goal:** policies' error at the committing moment lies within the step's tolerance.

## 2. Evidence

- **In the failure analysis:**
  - *Precise moments*: a quantity at the committing moment whose failure rate rises steeply beyond the privileged code
    program's range;
  - *Spread vs tolerance*: how far beyond the privileged code's range policies are (policy spread) against how far
    they can be and still succeed (tolerance seen);
  - *Approach profile*: whether failed runs' error shrinks on the way in like the privileged code's.
- **Measure yourself:** the privileged code's speed against the remaining distance before the committing moment;
  for a step that can be made more tolerant, how success changes when the privileged code is nudged off by
  policy-sized amounts.
- **Supports it if:**
  - failed runs sit beyond the tolerance seen, and successful runs inside it;
  - the approach profile of failed runs stays large or grows while the privileged code's shrinks.

**Choose the branch from spread vs tolerance:**
- **Spread larger than tolerance → widen the tolerance.** No approach can make imitation precise enough.
- **Spread within tolerance, but failed runs arrive off target → shrink the incoming error.**
- Both can be needed.

## 3. Rule out

- **Wrong diagnosis if:**
  - the quantity separates failed from successful runs only because of a later event (it is measured after the
    run was already lost);
  - successful and failed runs have the same error at the committing moment.

## 4. Not to confuse with

- `R_coverage`: failed runs arrive in a region the privileged code never demonstrates (one side, or much farther
  off); the question is what the demos contain, not how precise the approach is.
- `R_clearance`: an unintended obstruction stops the step.
- `R_visible`: policies act at the wrong time, though the step is tolerant enough.

## 5. How to repair

- **Principle:** make the step tolerate the policies' error, or make the approach bring the error within the
  step's tolerance.
- **Options (widen the tolerance):**
  - end the motion against a physical stop (a surface or a limit), so overshoot cannot happen;
  - aim slightly past the planned point, so acting a little early still lands inside the working range;
  - a pose or contact arrangement with more room for error; some give on contact so a near miss slides in.
- **Options (shrink the incoming error):**
  - keep correcting toward the target based on the remaining error, at normal speed;
  - start the committing motion only once the remaining error is small (a visible condition);
  - line up the orientation before contact.
- **Hard limits:**
  - slowing down is not a repair by itself: if policies act a few steps early or late, their error is speed times
    those steps; show its effect on the error at the moment;
  - any added slow part stays short and ends on a visible event; check *Code hesitations* before collecting
    data;
  - a moved target must keep every nearby clearance under the policies' typical error.
- **Example:** policies close the gripper a few steps early while the hand is still moving, and the miss is the
  same at any approach speed. Ending the approach against a physical stop slightly past the planned point means
  early closes still land in the working range, and full approaches end where the privileged code does.

## 6. Before collecting data from the new privileged code

Check on a few of its episodes, against the privileged code it replaces:
- the moment quantity in its demos moved as intended;
- privileged code success under noise injection (`fx code-check --action-noise`) not lower than before (a
  tolerance repair should raise it);
- no new hesitation; entry states of later nodes unchanged, or the change is explained.

## 7. After training

- **Should improve:** the failed median and the policy spread of the moment quantity fall, or the tolerance seen
  grows; fewer failures start at the node.
- **If it does not help:** if the error at the moment did not shrink, the approach change was not learned; if the
  error shrank but success did not, the tolerance is the limit (widen it); if failures moved to a neighbouring
  node, a neighbouring margin shrank.
