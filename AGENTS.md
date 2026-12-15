# Instructions for coding agents

### 📦 What this repo is

Agentic Data Curation is an Agentic Robotics paradigm in which a coding agent writes privileged code that generates
demonstrations, trains a policy on them, analyzes its failures and refines the code, the data and the training.
The final policy is evaluated on held-out scenes.

- `privileged_code/<setting>/{initial,final}`: initial and final privileged code (GaP programs) per setting
- `agent/`: the improvement loop (prompt, `tools/fx`, controller, driver); `scripts/`: entry points (`--help` on each)
- `benchmarks/`, `policies/`, `policies/recipes/`: simulator adapters and fixed training recipes; `sim_adapters/`: writing initial code
- `evaluation/heldout_scenes/`: held-out evaluation scenes; `evaluation/results/`: paper tables; `scripts/release/`: released checkpoints and demonstrations

### 🧭 Common requests

Run everything from the repository root. `PY` below is the benchmark's interpreter, `envs/<benchmark>/bin/python`
(MimicGen: `envs/mimicgen/bin/python`). The two RoboCasa settings also need `export PYTHONHASHSEED=0`.

| Request | Commands |
|---|---|
| "Try it" | `bash try.sh` (installs MimicGen if needed, evaluates a released *MimicGen Coffee* policy; `--n N`, `--gpu ID`) |
| "Run ADC on Coffee" | `bash setup/mimicgen.sh` once, then `GPUS=<id> bash examples/mimicgen_coffee/run.sh` |
| | check first with `--dry-run` (prints every step, runs nothing) or `--agent stub` (one cycle without a model) |
| | quick run: `--initial-n 200 --initial-steps 3000` (weaker initial policy); `--from-scratch` also writes the initial code first (`scripts/adc.py run`) |
| Evaluate a released policy | `PY scripts/download.py --setting S --column final_code`, then `PY scripts/eval.py --setting S --run downloads/S/final_code --out S.json` |
| Reproduce a policy | `PY scripts/collect.py --setting S --out data/S`, `PY scripts/train.py --setting S --data data/S --out runs/S`, `PY scripts/eval.py --setting S --run runs/S --out S_repro.json` |
| Another benchmark | its block in [`docs/install.md`](docs/install.md), then `PY scripts/check_env.py --setting S` (settings with released privileged code) |
| Run ADC on a task from scratch | `PY scripts/adc.py run --setting S --gpus <id>`: step 1 writes the initial privileged code, step 2 (only at ≥97% held-out) collects the initial data, trains the initial policy and starts the improvement agent. At any time `PY scripts/adc.py status --setting S` says where the task stands and prints the next command; `write` and `improve` run one step. For DexMimicGen, Adroit and RoboCasa see [`docs/new_tasks.md`](docs/new_tasks.md) |
| List the settings | `PY scripts/eval.py --help` (ids defined in `scripts/settings.py`) |

More: [`docs/reproduction.md`](docs/reproduction.md), [`scripts/README.md`](scripts/README.md),
[`agent/README.md`](agent/README.md), [`examples/mimicgen_coffee/README.md`](examples/mimicgen_coffee/README.md).

### 🛑 Monitoring and stopping a run

- Progress: `work/control/<run>/driver.log`; the agent's held-out results: `work/workspaces/<run>/results`.
- Stop the agent: `echo DONE > work/workspaces/<run>/STATE` (it stops within a minute, no new jobs start).
- Stop a running job: `tools/fx kill JOB` inside `work/workspaces/<run>`.
- Stop the local scheduler: `pkill -f "sched.py --runs $PWD/work/runs"`.

### ✅ Rules for agents

- Run `--dry-run` first, and read each script's `--help` before using options.
- Use one idle GPU (`nvidia-smi`) unless the user says otherwise; pass it with `GPUS=<id>`, `--gpus <id>` or `--gpu <id>`.
- Never edit `privileged_code/*/final`, `evaluation/heldout_scenes/` or `evaluation/results/`.
- Report held-out success as the result, never development success.
- Tell the user before long runs. The default initial policy trains for the official 100,000 steps and the agent
  then works for up to `--agent-hours`. Don't quote hardware time estimates.
- Python is `envs/<benchmark>/bin/python`; setup scripts build it (`setup/<benchmark>.sh`), no root needed.

### 📖 Terms

- **Privileged code** (the teacher) reads simulator state and generates demonstrations; the **policy** (the student) learns from them.
- **Initial code / final code**: the privileged code before and after Agentic Data Curation.
- **Initial code data / final code data**: demonstrations from each; **published benchmark data** (benchmark data): the
  benchmark's published demonstrations.
- **Held-out** scenes and success (never "test"); **development** scenes are for the agent's own evaluations.
