---
id: R_coverage
question: Do the demos contain the states the policy actually reaches?
kind: policy error
step: 2
---

# R_coverage: demonstrate the way back from where the policy really is

## 1. When to use

- **Symptom:** policies arrive somewhere the privileged code never is (to one side, too low, too far off) and
  carry on as if they were on track; or after a slip they continue with nothing held.
- **Cause:** the privileged code is always on its nominal path, so its demos contain no states like the ones
  policies reach and no correction from them. Policies correct only along directions in which the demos vary.
- **Goal:** the demos include the states policies actually reach, each followed by the correction back to the
  nominal path, without teaching policies to leave it.

## 2. Evidence

- **In the failure analysis:**
  - *Precise moments*, "below / above the range": failed runs mostly on one side of the privileged code's range;
  - *Approach profile*: failed runs off target already well before the moment, never converging;
  - *Failure endings*: carrying on with nothing held, or after an earlier loss.
- **Measure yourself:** at the entry of the node, the range of the relevant quantity in failed runs against the
  privileged code's demos (which side, how far); whether the privileged code's code ever corrects from there.
- **Supports it if:**
  - failed runs enter or arrive in a region no demo of the privileged code visits;
  - successful runs stay inside the demonstrated region.

## 3. Rule out

- **Wrong diagnosis if:**
  - the privileged code's demos already span the policies' region and the step still fails there (`R_precision`);
  - the deviation cannot be seen by the policy, or no feasible way back exists.

## 4. Not to confuse with

- `R_precision`: policies are inside the demonstrated region but outside the step's tolerance.
- `R_goal`: the normal end of a step is unclear, not the region policies reach.
- `R_visible`: policies reach the right states but act at the wrong time.

## 5. How to repair

- **Principle:** start some of the privileged code's motion from realistic off-nominal states and show it
  converging back, so off-nominal states appear in the data together with their correction.
- **Options:**
  - vary where the privileged code starts an approach (heights, sides, offsets) well before the precise step, so
    every demo shows the correction back to nominal;
  - after a visible failure (fingers closing on nothing), show a retry in a small, fixed share of demos;
  - when no way back is feasible, stop safely (a separate outcome, not a success).
- **Hard limits:**
  - the deliberate offset is at most **1.5 × the tolerance seen** at the next committing moment;
  - it is corrected **before** the committing motion starts, never during it (never descend, insert or close
    while off target on purpose);
  - it stays within the side and size of errors policies actually make (*Precise moments*, below / above);
  - off-nominal starts appear in every scene in the same way, or are chosen from visible state only.
- **Example:** policies correct errors along one direction but not another, because the privileged code's demos
  vary along the first and never along the second. Starting the approach from a range of offsets along the second
  direction, well before the precise step and corrected before it, shows that correction in every demo.

## 6. Before collecting data from the new privileged code

Check on a few of its episodes, against the privileged code it replaces:
- at the committing moment its demos are on target as before (the offset is gone by then);
- privileged code success under noise injection (`fx code-check --action-noise`) not lower than before;
- entry states of later nodes unchanged.

## 7. After training

- **Should improve:** fewer failed runs on the uncovered side; the approach profile of failed runs converges.
- **If it does not help:** if policies now arrive off target **more** often, they copied the offset rather than
  the correction: remove it or make it smaller. If coverage improved but the step still fails, the tolerance is
  the limit (`R_precision`).
