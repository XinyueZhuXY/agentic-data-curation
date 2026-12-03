# Run Agentic Data Curation on MimicGen Coffee

A coding agent starts from the initial privileged code in [`privileged_code/`](privileged_code) and improves an ACT
policy on *MimicGen Coffee* on its own. It collects demonstrations, trains the policy, analyzes failures and refines
the code, the data and the training.

## 🚀 Run it

```bash
bash setup/mimicgen.sh                    # once, installs the environment in envs/mimicgen
bash examples/mimicgen_coffee/run.sh      # starts the run on GPU 0
```

Needs Linux, an NVIDIA GPU and the [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI.

Results are written to `work/`. The agent's held-out results are in `work/workspaces/<run>/results`.

## ⏱️ How long it takes

- **Initial policy.** By default the run first collects 1,000 demonstrations and trains the initial policy for the
  official 100,000 steps.
- **Quick start.** `run.sh --initial-n 200 --initial-steps 3000` hands over to the agent after about an hour, from a
  weaker initial policy.
- **Agent.** The agent then works for up to `--agent-hours` (default 10) of its own time. Its jobs run between its
  turns.

## ⚙️ Options

| Command | What it does |
|---|---|
| `bash examples/mimicgen_coffee/run.sh --dry-run` | prints every step and runs nothing |
| `bash examples/mimicgen_coffee/run.sh --agent stub` | one collect, train, evaluate and analyze cycle without a model |
| `GPUS=0,1 bash examples/mimicgen_coffee/run.sh` | uses two GPUs |

## 🛑 Stopping a run

- **Before the agent starts**, press Ctrl-C.
- **After the agent starts**, run `echo DONE > work/workspaces/<run>/STATE`. The agent stops within a minute and no
  new jobs start.
- **Running jobs** finish on their own. To stop one now, run `tools/fx kill JOB` inside `work/workspaces/<run>`.
- **The local scheduler** stops with `pkill -f "sched.py --runs $PWD/work/runs"`.

## 🧩 Start from your own code

[`privileged_code/`](privileged_code) is a copy of `privileged_code/mimicgen_coffee_act/initial`, a
[graph-as-policy (GaP)](https://graph-robots.github.io/gap/) program. The graph is in `workflow/workflow.json` and
the node scripts are in `workflow/scripts/`. Edit it to start from your own code. The paper's final code for this
task is in [`privileged_code/mimicgen_coffee_act/final`](../../privileged_code/mimicgen_coffee_act/final).
