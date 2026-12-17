# sim_adapters

What the privileged code needs beyond the public [Graph-as-Policy (GaP)](https://graph-robots.github.io/gap/)
runtime, which this repository installs as a pinned dependency (`pyproject.toml`). GaP provides the graph format, the
executor, the builder, verification checkpoints, the robosuite connector and the privileged `sim.*` tools; this
package connects it to each benchmark and to the authoring agent.

```
backends/         one per simulator family: how an episode is built, which tools a graph sees, how success is read
  base.py           the backend interface and load_backend (a task's environment.adapter = "module:Class")
  robosuite/        robomimic, MimicGen and LIBERO tasks on robosuite (in process)
  robotwin/         RoboTwin 2.0 (out of process, under RoboTwin's interpreter)
  aloha/            ALOHA sim insertion on the ACT repository's simulator (sims/aloha_sim)
  maniskill/        ManiSkill3 LiftPegUpright (robosuite_shim/ supplies two numpy helpers GaP's servo imports)
  yamlab/           SimScale Put Pot on Cooktop (Isaac Sim)
  benchmark/        DexMimicGen, Adroit and RoboCasa tasks, whose robots have their own connector (benchmarks/gap_common)
tasks/            task files per benchmark: environment, cameras, success, splits, tool profile
profiles.py       the tool profiles (hybrid, vision, privileged), the read-only simulator-tool allowlist, skill registry views
privileged_spec.py   the privileged sim.* tools every backend implements: names, arguments, results, conditions
privileged.py     their one implementation, over a small per-backend scene provider (backends/*/privileged.py)
spec.py           task-file loading (task_path resolves names relative to tasks/)
rollout.py        run a graph on development or held-out scenes:  python -m sim_adapters.rollout --help
workspace.py      build an authoring workspace (used by scripts/write_initial_code.py)
prompt.py, prompts/   the authoring prompt (graph.md; graph_legacy.md) and how it is filled; briefing.py renders
                  measured simulator facts
evidence.py, graph_report.py, episodes.py   per-step evidence, per-node trace summaries, episode pools
perturb/          perception-error presets for camera programs (vision and hybrid)
site.py           machine-specific settings (all optional; copy example.toml to sim_adapters.toml at the repository root)
```

VABAR and RoboSimStudio programs run in RoboSimStudio's own GaP integration (see `benchmarks/vabar/README.md`).

## Profiles

A program runs under one of three profiles (`profiles.py`):

| Profile | The program sees | Simulator (`sim.*`) tools |
|---|---|---|
| `hybrid` (default for new programs) | the calibrated RGB-D cameras, proprioception, `robot.*` / `motion.*` tools | the read-only ones |
| `vision` | the calibrated RGB-D cameras, proprioception, `robot.*` / `motion.*` tools | none |
| `privileged` | proprioception, `robot.*` / `motion.*` tools | the read-only ones |

Simulator tools only read the simulator under every profile: a `sim.*` tool outside `profiles.READONLY_SIM_TOOLS`
(reset, step, video, scene edits) is refused by the static check before an episode, removed from the connector, refused
at call time and reported by the trace audit (the episode then counts as failed). The authoring prompt
(`prompts/graph.md`) states the hybrid rule as: "Your program may use both the cameras (vision tools) and the
simulator's state (object poses and other `sim.*` tools); use whichever serves the task best."

Under `vision` the static check also refuses, in the program's scripts, imports of a simulator, of this package or of
interpreter introspection (`profiles.VISION_FORBIDDEN_IMPORTS`) and private attributes such as `ctx._tool_registry`
(`profiles.script_escapes`); the program's own helper modules are scanned in turn. Under `hybrid` and `privileged`
the program reads the simulator state as above. Under every profile the development reports carry the simulator's
privileged state for debugging.

A released program records the profile it was written under (`gap_program.json`, `self_learning.profile`; a task
file without `graph_profile` runs as `privileged`) and the collectors run it under that profile. `$GAP_GRAPH_PROFILE`
overrides it: the improvement loop (`scripts/improve.py`) sets it to `hybrid`, so every code version runs
with the cameras and the read-only simulator tools. `python -m sim_adapters.rollout --graph-profile P` and
`scripts/write_initial_code.py --profile P` choose the profile explicitly.

## Authoring prompt

`workspace.py` writes the workspace's reference files (`task.json`, `briefing.md` / `briefing.json`,
`state_schema.json`, `tools.md`, `skill_catalog.md` and `skills/`, `graph_task.md`, `policy_surface.json`, a
backend's own files such as `randomization.md`, `README.md`) and then `prompt.md` from `prompts/graph.md`, in five
parts: the task, the robot and what the program observes under its profile, the rules, how to build the graph, and how
to test and finish; it names the reference files rather than repeating them. `--prompt legacy`
(`scripts/write_initial_code.py`, `python -m sim_adapters.runner`) writes `prompts/graph_legacy.md` instead, the
prompt the released initial privileged code was written with (the task JSON, observation schema and briefing inline).
The workspace's `rollout_final.sh` runs the held-out split once (it stops when `final.json` exists).

## Privileged tools

Every backend except `benchmark` (below) implements the same small set of read-only tools, with the same arguments, results and
semantics (`privileged_spec.py`; implementation `privileged.py`). It is the surface the core privileged skills read
the scene through.

| Tool | Answers |
|---|---|
| `sim.list_objects` | every entity: name, kind (object / articulation / fixture), movable, position, parts, features |
| `sim.get_object_pose` | an entity's root pose |
| `sim.get_object_obb` | an entity's oriented bounding box of its collision geometry (half extents) and grasp yaw (degrees) |
| `sim.get_part_obb` | the box of one part (body or link) of an entity |
| `sim.list_features` / `sim.get_feature` | an entity's named geometric features; one as a SceneFeature (with a FunctionalFeature for a functional kind) |
| `sim.get_entity_state` | an entity as a SceneEntity: pose, box, velocity, parts, features, articulations |
| `sim.list_articulations` / `sim.get_articulation` | prismatic and revolute joints: kind, world axis and pivot, limits, position, progress |
| `sim.evaluate_condition` | one condition on the live state: `holding`, `touching`, `inside`, `on`, `near`, `settled`, `upright`, `articulation`, `success`, combined with `all` / `any` / `not` |
| `sim.get_success` | the task's own success check now, and the step count |

Frames are each backend's connector world frame, quaternions `{x, y, z, w}`, extents half sizes. A backend may add
fields to a result and read-only tools of its own (RoboTwin: `sim.get_object_joints`; GaP's robosuite connector:
`sim.get_contacts`, `sim.get_task_flags`, ...). What each backend draws from its simulator:

| Backend | Entities | Boxes | Parts, features, articulations | Velocity, contacts, grasps |
|---|---|---|---|---|
| robosuite (robomimic, MimicGen, LIBERO) | the task's objects and the table (GaP's MuJoCo scene adapter) | collision geoms | sub-bodies, named geoms, slide and hinge joints | MuJoCo; grasp = both finger pads touching |
| RoboTwin 2.0 | the task's actors | PhysX collision shapes | links and active joints of articulated objects | SAPIEN; grasp = two finger links touching |
| ALOHA sim | `peg`, `socket`, `table` | box geoms (table: its mesh) | named geoms | MuJoCo; grasp = both finger geoms of one arm touching |
| ManiSkill3 | the task's actors and the table | PhysX collision shapes | none | SAPIEN; grasp = ManiSkill's `is_grasping` |
| SimScale | `pot`, `cooktop` | the assets' `asset_size.json` boxes | none | Isaac Lab velocities; grasp = SimScale's per-arm grasp detection; no contact sensors (`touching` is refused) |

A condition that needs an answer the simulator cannot give is refused with an error, never guessed.

The `benchmark` backend uses the connectors of [`benchmarks/gap_common`](../benchmarks/gap_common) instead. Their read-only
tools are `sim.list_objects`, `sim.get_object_pose`, `sim.get_object_obb`, `sim.get_feature`, `sim.get_articulation`,
`sim.get_scene_state`, `sim.evaluate_condition` and `sim.get_success`, in the world frame with quaternions `{w, x, y, z}`.
The workspace prompt holds the tool table and the simulator facts of the task
(`agent/prompt/reference/<setting>/privileged_code_graph.md`).

## Skills

The release ships no skill registry; name registries in `sim_adapters.toml` (`[skills] vision`, `privileged`,
optionally `hybrid`) or `$GAP_SKILL_REGISTRIES`. Every profile loads its registries as views (symlinks, under
`skill_views/` next to the runs folder; the sources are not modified):

- the bundles that need the cuRobo planner (`grasping-short-axis`, `grasping-with-planner`,
  `registering-held-objects`) are left out of every profile;
- a registry that only the privileged list names (e.g. sim-privileged-skills) contributes the core privileged
  skills only: `perceiving-objects`, `perceiving-objects-oneshot`, `perceiving-object-parts`, `perceiving-next-item`,
  `perceiving-functional-features`, `verifying-conditions`, `manipulating-articulations`, `actuating-controls`,
  `placing-on-support`, `placing-in-container`, `pushing-to-region`;
- hybrid uses the vision registries, then the privileged ones; a privileged bundle whose name a vision bundle
  already uses is listed as `<name>-privileged`, and a graph written under the privileged profile runs with its skill
  names mapped to those bundles.
