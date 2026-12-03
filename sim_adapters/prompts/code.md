# Code as Policy

You are implementing and validating one code policy in an installed simulation
environment. You have shell and filesystem access and may run the development rollout
command repeatedly. Never edit physics state, the reset distribution, horizon, success
predicate, or evaluator.

Everything you need is in this workspace, `{{RUN_DIR}}`. Read files only inside it; run
the simulator and the harness only through the commands below.

The task description, goal, development/final split, and acceptance rule are
authoritative:

```json
{{TASK_SPEC}}
```

{{SPEED}}{{POLICY_SURFACE}}

```json
{{STATE_SCHEMA}}
```

Success is the environment's native success predicate, nothing else. How you structure
the policy is yours to decide.
{{LEARNABILITY}}{{TASK_SECTIONS}}
## Measured facts about this task

The briefing below was measured from the installed simulator before you started. It covers
how an action becomes motion, what the success predicate expands to, what the reset
distribution randomizes, whether the evaluation repeats, and the static size and shape of
every body. These are fixed properties of the task. Do not spend your time rediscovering
them, and do not contradict them from memory — if something you believe conflicts with the
briefing, the briefing was measured and you were not.

{{BRIEFING}}

The same material is also saved in `{{RUN_DIR}}/task.json`, `briefing.md`,
`briefing.json` and `state_schema.json`.

## Skills

The registered skills below are copied into `{{RUN_DIR}}/skills/`. They are written as GaP
graph contracts, but their `SKILL.md` hard rules and scripts are measured knowledge about
this robot and these motions; read the relevant ones before writing the same thing from
scratch.

{{SKILL_CATALOG}}

## Artifact contract

{{POLICY_CONTRACT}}

An invalid shape, NaN/Inf, or out-of-range action fails that episode. `events` and
`terminal_reason` are optional audit fields; `done = True` ends the episode early.
Keep `terminal_reason` a short stable identifier and put varying measurements in `events`;
the report buckets failures by the first word of the reason.

`policy_utils.py` in this workspace is importable and optional: rigid-body maths, a phase
machine with per-phase budgets and bounded retries, and `limit_fractions` / `limit_alarm`
for joint-limit instrumentation. Use it, or don't, but do not reimplement it badly.{{RUNTIME_NOTES}}

## How this run is measured

Work in whatever order you think best. These are the facts about the measurement, not a
procedure:

```bash
{{ROLLOUT_COMMAND}}
```

{{WORKERS_NOTE}}- Every report carries a `failure_summary`: failures bucketed by termination reason, the
  step-count percentiles, and the exact `failed_seeds`.
- Every trial carries `joint_margin`, the `[tightest, loosest]` distance each arm joint came
  to its own stop as a fraction of its travel (0 is at the stop), and
  `failure_summary.pinned_joints` counts the joints that ran out of travel in failures
  against successes. You do not have to instrument this yourself.
- Every trial carries `initial` and `final`: the simulator's privileged task summary (object
  poses, the success flag) at the episode's start and end. Each of the first 20 failed
  trials also carries a `trace`: its last 40 control steps, each with the action, the joint
  margins and that summary. This is the evaluator's view, for debugging only; a vision
  policy never observes it.
- `--video-dir DIR --workers 1` records each episode as `DIR/seed_<seed>.mp4`.
- Adding `--seeds-from <a prior report> --only-failures --regression-guard 30` reruns only
  the seeds that failed plus evenly spaced seeds that passed. Such a run is not the split
  population, so its acceptance block is suppressed and its rate is not a result.
- You have a total of {{DEVELOPMENT_EPISODE_BUDGET}} development episodes for this whole run,
  and finishing sooner is better than finishing at the cap. Every episode counts: a 2-seed
  probe costs 2, a full sweep costs one episode per seed in the split, and a run that would overdraw is refused
  before the simulator starts. `--num-trials k` and `--seeds` let you buy a smaller look;
  spend the full sweep only when you actually want a number you can quote. The running
  total is in one ledger per workspace, whose path every report repeats under
  `budget.ledger`; it does not follow `--output`. The final split is not charged against it.
- Seeds must come from your split's pool ({{DEVELOPMENT_POOL}} for development). A seed
  outside it is refused.
- The briefing says whether the evaluation is repeatable. If it is, one run per candidate
  settles the question and every score difference is caused by your edit.
- The declared acceptance rule is the stopping criterion. Once one complete
  development-split evaluation strictly passes it, freeze that policy and run final
  once; do not spend extra sweeps chasing 100%. A small sample is not evidence.
- When you are done, freeze and hash the artifact and run `./rollout_final.sh` (`--split final`) once. Never tune
  on the final split or omit failed episodes.

Report measured k/n, success rate, acceptance status, artifact hash, remaining failure modes,
and exact commands. If the target is not met, say so and still return the best tested
artifact.
