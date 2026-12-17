# Graph as Policy

You are writing one executable GaP workflow (a graph whose nodes are Python scripts) that does the task below, and
checking it in an installed simulation environment.

You have shell and filesystem access and may run the development rollout command repeatedly.

The graph is the policy: build it as a graph from the start, not as an end-to-end Python controller wrapped later.

Your workspace is `{{RUN_DIR}}`; everything you need is in it.

- Read files only inside it.
- Run the simulator, the harness and GaP only through the commands given here.

The task specification is `task.json`. Its description, goal, development/final split and acceptance rule are
authoritative.

Every number in `briefing.md` was measured from the installed simulator before you started. These are fixed
properties of the task: treat them as given rather than rediscovering them, and do not contradict them from memory.

If something you believe conflicts with the briefing, the briefing was measured and you were not.

Work in whatever order you think best.

## 1. The task

### Goal

{{TASK_SUMMARY}}

How you break the task into subgraphs is yours to decide.

### Success

{{SUCCESS}}

### Target

{{TARGET}}

{{VARIES}}{{PARTS}}{{TASK_SECTIONS}}
## 2. The robot and what it senses

### What the graph observes

{{SURFACE}}
{{ROBOT}}

## 3. Rules

{{RULES}}
{{LEARNABILITY}}
## 4. How to build the graph

### The workflow

Directly author `{{RUN_DIR}}/workflow` (`workflow.json` and `scripts/`) in this session. Use the installed GaP builder
and graph format, the active skill contracts and the permitted tool surface.

Follow GaP's normal workflow/subgraph/checkpoint structure and validator.

You may tune skill parameters, adapt a skill inside this workflow, or create a generated skill when a needed
capability is genuinely missing.
{{RUNTIME_NOTES}}{{SEED_GRAPH}}
### Tools

{{TOOLS}}

### Skills first

Before writing custom motion code, select the closest registered skill for each manipulation phase. Read its full
`SKILL.md`, especially `hard_rules`, `canonical_scripts` and exit conditions.

Start from that contract and specialize only what the measured task evidence shows is different. Custom skills remain
allowed when no registered contract fits.

{{SKILLS}}

### Graph structure

- Static edges into completed nodes are skipped.
- An executable retry uses a conditional backward edge with a positive `max_visits` budget on a node in the cycle.
- Route exhaustion through the subgraph's `on_error` path.
- Provide a top-level failure end. `graph_lint` warns about missing failure ends and unbounded cycles.
- Contract and SK1-SK4 validation runs before the harness spends an episode.
- `{{GRAPH_VIEW_COMMAND}}` prints a terminal rendering of the subgraphs, their nodes, their exits including error
  routes, and each subgraph's selected skill.

### Checkpoints

- A checkpoint (`workflow/checkpoints/<subgraph>.py`, `validate=True`) is checked against privileged ground truth when
  its subgraph exits.
- Its result and diagnostics land in the trial's `graph.checkpoints` without ever stopping the episode.
- This runtime skips `validate=False` checkpoints.{{CHECKPOINT_NOTES}}

### Diagnostics

To record a diagnostic, return it in a script's output or log it:

```python
logging.getLogger(__name__).info("tilt", extra={"data": {"deg": 28.1}})
```

- Script log records at INFO and above appear on their node as `logs`, including those of a node that then raised and
  so returned nothing.
- A raised exception's message becomes the trial's `termination_reason`: put the measured value in it.

## 5. How to test and finish

### Run

The development rollout:

```bash
{{ROLLOUT_COMMAND}}
```

{{WORKERS_NOTE}}- Seeds must come from your split's pool ({{DEVELOPMENT_POOL}} for development); a seed outside it is refused.
- `--num-trials k` and `--seeds` buy a smaller look.
- `--seeds-from <a prior report> --only-failures --regression-guard 30` reruns only the seeds that failed plus evenly
  spaced seeds that passed. Such a run is not the split population, so its acceptance block is suppressed and its
  rate is not a result.
- `--stop-after-node <subgraph>.<node>` runs a copy of your workflow that ends right after that node (or after a whole
  subgraph, given a top-level node); `workflow/` itself is never touched. Such a trial ends with `stopped_after_node`
  and still costs its episode.
- `--video-dir DIR --workers 1` records each episode as `DIR/seed_<seed>.mp4`.
- `--trace-level summary` (the default) keeps camera images only for failed seeds, `full` keeps them all, and `none`
  deletes each trace once the report holds its evidence.
- `--summary-only` keeps the report small: it keeps `graph_analysis` and compact per-seed rows and drops the per-node
  payloads.

### Budget

You have a total of {{DEVELOPMENT_EPISODE_BUDGET}} development episodes for this whole run. Finishing sooner is better
than finishing at the cap.

- Every episode counts: a 2-seed probe costs 2, and a full sweep costs one episode per seed in the split.
- A run that would overdraw is refused before the simulator starts.
- Spend the full sweep only when you actually want a number you can quote.
- The running total is in one ledger per workspace, whose path every report repeats under `budget.ledger`. It does
  not follow `--output`.
- The final split is not charged against it.

### Repeatability

{{REPEATABLE}}

### What a report gives you

{{REPORT_STATE}}

- `failure_summary`: failures bucketed by termination reason, the step-count percentiles, and the exact
  `failed_seeds`.
- Per trial, `joint_margin`: the `[tightest, loosest]` distance each arm joint came to its own stop as a fraction of
  its travel (0 is at the stop). `failure_summary.pinned_joints` counts the joints that ran out of travel in failures
  against successes. You do not have to instrument this yourself.
- Per trial, `initial` and `final`: the simulator's privileged task summary (object poses, the success flag) at the
  episode's start and end.
- Each of the first 20 failed trials also carries a `trace` (its last 40 control steps, each with the action, the
  joint margins and that summary) and `graph_failure_context` (the failing nodes and the last six nodes).
- Per trial, `graph.trace_summary`: one row per node that ran, with status, visits, wall time, error, its output,
  `sim_steps`, and `boundary` (for each visit, the control step it entered and left and the privileged summary and
  joint margins as it left).
- `graph_analysis`: per node and per subgraph (reach, errors, visits, steps, time), the failure clusters, the node each
  failure ended at, failed checkpoints, `failure_logs`, and the numeric differences between one success and one
  failure.
- Each seed's GaP trace under `graph.trace_path`: per node `resolved_inputs.json`, `output.json`, every tool call's
  request and response under `calls/`, the camera images it received under `assets/`. Beside them are `steps.jsonl`
  (every control step: action, joint margins, privileged summary) and `logs.jsonl`.

### Finish

- The declared acceptance rule is the stopping criterion.
- Once one complete development-split evaluation strictly passes it, freeze that graph and run final once. Do not
  spend extra sweeps chasing 100%.
- A small sample is not evidence.
- When you are done, freeze and hash the artifact and run `./rollout_final.sh` (`--split final`) once.
- Never tune on the final split or omit failed episodes.
- Report measured k/n, success rate, acceptance status, artifact hash, remaining failure modes, and exact
  commands{{REPORT_RULES}}.
- If the target is not met, say so and still return the best tested artifact.

### Reference files in this workspace

{{REFERENCE_FILES}}
