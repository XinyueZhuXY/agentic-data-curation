# Graph as Policy

You are implementing and validating one executable GAP workflow in an installed
simulation environment. You have shell and filesystem access and may run the development
rollout command repeatedly. Never edit physics state, the reset distribution, horizon,
success predicate, or evaluator. The graph is the policy: do not first develop an
end-to-end Python controller and later wrap it as a graph.

Everything you need is in this workspace, `{{RUN_DIR}}`. Read files only inside it; run
the simulator, the harness and GaP only through the commands below.

The task description, goal, development/final split, and acceptance rule are
authoritative:

```json
{{TASK_SPEC}}
```

{{SPEED}}{{POLICY_SURFACE}}

```json
{{STATE_SCHEMA}}
```

Success is the environment's native success predicate, nothing else. How you break the
task into subgraphs is yours to decide.
{{LEARNABILITY}}{{TASK_SECTIONS}}{{SEED_GRAPH}}
## Measured facts about this task

The briefing below was measured from the installed simulator before you started. It covers
how an action becomes motion, what the success predicate expands to, what the reset
distribution randomizes, whether the evaluation repeats, and the static size and shape of
every body. These are fixed properties of the task. Do not spend your time rediscovering
them, and do not contradict them from memory — if something you believe conflicts with the
briefing, the briefing was measured and you were not.

{{BRIEFING}}

The same material is also saved in `{{RUN_DIR}}/graph_task.md`, `task.json`,
`briefing.md`, `briefing.json` and `state_schema.json`.

## Skill-first construction

Before writing custom motion code, select the closest registered skill for each
manipulation phase and read its full `SKILL.md`, especially `hard_rules`,
`canonical_scripts` and exit conditions. Start from that contract and specialize only
what the measured task evidence shows is different. Custom skills remain allowed when no
registered contract fits.

{{SKILL_CATALOG}}

## Graph artifact contract

Directly author `{{RUN_DIR}}/workflow` in this session using the installed GAP builder
and graph format, active skill contracts, and the permitted policy tool surface. Follow GAP's
normal workflow/subgraph/checkpoint structure and validator. You may tune skill parameters,
adapt a skill inside this workflow, or create a generated skill when a needed capability is
genuinely missing.{{RUNTIME_NOTES}}

Do not call `gap generate`, configure Vertex or OpenRouter, or launch another LLM to
construct the graph.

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

The graph representation additionally exposes its own execution structure:

- Every trial carries `graph.trace_summary`, one row per node that ran: status, visits,
  wall time, error, its output, `sim_steps`, and `boundary` -- for each visit, the control
  step it entered and left and the privileged summary and joint margins as it left. Each of
  the first 20 failed trials also carries `graph_failure_context` (the failing nodes and the
  last six nodes). The report's `graph_analysis` aggregates per node and per subgraph
  (reach, errors, visits, steps, time), the failure clusters, the node each failure ended
  at, failed checkpoints, `failure_logs`, and the numeric differences between one success
  and one failure.
- To record a diagnostic, return it in a script's output or log it:
  `logging.getLogger(__name__).info("tilt", extra={"data": {"deg": 28.1}})`. Script log
  records at INFO and above appear on their node as `logs`, including those of a node that
  then raised and so returned nothing. A raised exception's message becomes the trial's
  `termination_reason`: put the measured value in it.
- Each seed's GaP trace stays under `graph.trace_path`: per node `resolved_inputs.json`,
  `output.json`, every tool call's request and response under `calls/`, and the camera
  images it received under `assets/`; beside them `steps.jsonl` (every control step: action,
  joint margins, privileged summary) and `logs.jsonl`. `--trace-level summary` (the default)
  keeps camera images only for failed seeds, `full` keeps them all, and `none` deletes each
  trace once the report holds its evidence. `--summary-only` keeps the report small: it
  keeps `graph_analysis` and compact per-seed rows and drops the per-node payloads.
- `--stop-after-node <subgraph>.<node>` runs a copy of your workflow that ends right after
  that node (or after a whole subgraph, given a top-level node); `workflow/` itself is never
  touched. Such a trial ends with `stopped_after_node` and still costs its episode.
- Run `{{GRAPH_VIEW_COMMAND}}`
  for a terminal rendering of the subgraphs, their nodes, their exits including error
  routes, and each subgraph's selected skill.
- Static edges into completed nodes are skipped. An executable retry must use a conditional
  backward edge and a positive `max_visits` budget; contract and SK1-SK4 validation runs
  before the harness spends an episode.
- Conditional recovery loops must put a positive `max_visits` on a node in the cycle and
  route exhaustion through the subgraph `on_error` path. Provide a top-level failure end;
  `graph_lint` warns about missing failure ends and unbounded cycles.

All task-strategy simulator trials must execute the GAP workflow through the graph rollout
command. Temporary diagnosis must still execute through graph nodes. A checkpoint
(`workflow/checkpoints/<subgraph>.py`) is checked against privileged ground truth when its
subgraph exits; give it `validate=True` and its result and diagnostics land in the trial's
`graph.checkpoints` without ever stopping the episode (this runtime skips `validate=False`
checkpoints). Do not step the environment from an ad-hoc
probe, OSC loop, notebook or separate controller, and do not hide the complete task in one
script node.

- The declared acceptance rule is the stopping criterion. Once one complete
  development-split evaluation strictly passes it, freeze that graph and run final
  once; do not spend extra sweeps chasing 100%. A small sample is not evidence.
- When you are done, freeze and hash the artifact and run `./rollout_final.sh` (`--split final`) once. Never tune
  on the final split or omit failed episodes.
- Only the native success predicate counts as success. Checkpoints are diagnostic
  feedback, not alternative success definitions.

Report measured k/n, success rate, acceptance status, artifact hash, remaining failure modes,
and exact commands (and, when this task lists demonstration rules above, one line per rule). If the target is not met, say so and still return the best tested
artifact.
