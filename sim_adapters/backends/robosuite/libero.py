"""LIBERO (every classic suite) on robosuite.

A task file selects the suite and task index; the backend resolves its BDDL, builds the
official environment, restores the benchmark's initial states, and exposes the same
privileged state contract as the MimicGen tasks. The LIBERO checkout is
`backends.libero.root` in site.toml (or `environment.libero_root` in the task).
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from sim_adapters import site
from sim_adapters.backends.robosuite.common import state as rs
from sim_adapters.backends.robosuite.common.backend import RobosuiteBackend
from sim_adapters.profiles import camera_size, cameras, uses_cameras


def _raw_env(env: Any) -> Any:
    """Return the robosuite task under LIBERO's ControlEnv wrapper."""
    inner = getattr(env, "env", None)
    return inner if inner is not None else env


def _flag_name(index: int, predicate: Any) -> str:
    parts = [re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_") for value in predicate]
    return f"goal_{index}_{'_'.join(part for part in parts if part)}"


class LiberoBackend(RobosuiteBackend):
    """Shared by ``libero_spatial``, ``libero_object``, ``libero_goal`` and LIBERO-100."""

    def __init__(self, task: Mapping[str, Any]):
        super().__init__(task)
        environment = task["environment"]
        self.suite = str(environment.get("suite") or environment.get("suite_name") or "libero_10").lower()
        self.task_id = int(environment.get("task_id", 0))
        self.controller = str(environment.get("controller", "OSC_POSE"))
        self.control_freq = int(environment.get("control_freq", 20))
        self.settle_steps = int(environment.get("settle_steps", 10))
        # `environment.fixture_samplers`: how resets treat the fixture samplers LIBERO appends to
        # `object_property_initializers` on every hard reset. "single" (default) clears the list so
        # each reset draws with one fresh set; "fresh_env" keeps the set the constructor added, so
        # every reset draws exactly like the first reset of a newly built LIBERO env (the scene
        # `make_env(task)` + `reset(seed)` of a benchmark harness that builds its env anew).
        self.fixture_samplers = str(environment.get("fixture_samplers", "single")).lower()
        if self.fixture_samplers not in ("single", "fresh_env"):
            raise ValueError("environment.fixture_samplers must be 'single' or 'fresh_env'")
        # `environment.progress_flags: true` also reports each BDDL goal predicate as a task
        # flag. Off by default: those flags are a decomposition of the task.
        self.progress_flags = bool(environment.get("progress_flags", False))
        # `environment.initial_states`: "official" (default) restores one of LIBERO's 50
        # benchmark initial states (seed modulo 50); "sampled" keeps the scene LIBERO's own
        # BDDL placement samplers draw at reset, seeded by the trial seed -- the same
        # distribution the official bank was drawn from, but with unlimited distinct seeds.
        self.initial_states = str(environment.get("initial_states", "official")).lower()
        if self.initial_states not in ("official", "sampled"):
            raise ValueError("environment.initial_states must be 'official' or 'sampled'")
        configured_root = environment.get("libero_root") or site.get("backends.libero.root")
        self.libero_root = Path(configured_root).expanduser().resolve()
        self._task_language = ""
        self._goal_predicates: tuple[tuple[str, ...], ...] = ()

    def vision_sim_tools(self) -> frozenset[str]:
        # vision graphs move only through robot.* / motion.* tools; no sim.* tool at all. Tasks opt in with `environment.vision_sim_tools: []`
        # (the fx_libero10 tasks); older LIBERO tasks keep the earlier profile so their workspaces still reproduce.
        listed = self.task["environment"].get("vision_sim_tools")
        if listed is not None:
            return frozenset(str(name) for name in listed)
        return super().vision_sim_tools()

    def _configure_import(self) -> None:
        package_root = self.libero_root / "libero"
        package = package_root / "libero"
        if not package.is_dir():
            raise RuntimeError(
                f"LIBERO source not found at {self.libero_root}. Set backends.libero.root in "
                "site.toml or environment.libero_root in the task."
            )
        path = str(self.libero_root)
        if path not in sys.path:
            sys.path.insert(0, path)

        default_config = site.runs_root().parent / "libero" / "config"
        config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", default_config)).expanduser().resolve()
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
        config_path = config_dir / "config.yaml"
        datasets = site.runs_root().parent / "libero" / "datasets"
        datasets.mkdir(parents=True, exist_ok=True)
        desired = {
            "benchmark_root": str(package),
            "bddl_files": str(package / "bddl_files"),
            "init_states": str(package / "init_files"),
            "datasets": str(datasets),
            "assets": str(package / "assets"),
        }
        if not config_path.exists() or yaml.safe_load(config_path.read_text()) != desired:
            config_path.write_text(yaml.safe_dump(desired, sort_keys=True))

    def _imports(self) -> tuple[Any, Any, Any]:
        self._configure_import()
        try:
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv
        except Exception as error:
            raise RuntimeError(
                "LIBERO dependencies are missing. Install the optional simulator dependencies "
                "(at minimum bddl==1.0.1, easydict, future and gym==0.25.2)."
            ) from error
        return benchmark, get_libero_path, OffScreenRenderEnv

    def _suite_task(self) -> tuple[Any, Any, str]:
        benchmark, get_libero_path, _ = self._imports()
        benchmarks = benchmark.get_benchmark_dict()
        if self.suite not in benchmarks:
            available = ", ".join(sorted(benchmarks))
            raise RuntimeError(f"unknown LIBERO suite {self.suite!r}; available: {available}")
        suite = benchmarks[self.suite]()
        if not 0 <= self.task_id < suite.n_tasks:
            raise RuntimeError(
                f"LIBERO task_id {self.task_id} is outside {self.suite}'s 0..{suite.n_tasks - 1}"
            )
        task = suite.get_task(self.task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        return suite, task, bddl

    def make_env(
        self, *, render: bool, camera: str, width: int, height: int, render_gpu: int
    ) -> Any:
        _, _, OffScreenRenderEnv = self._imports()
        suite, task, bddl = self._suite_task()
        horizon = max(int(split["horizon"]) for split in self.task["evaluation"]["splits"].values())
        vision = uses_cameras(self.task)
        camera_width, camera_height = camera_size(self.task, width, height) if vision else (width, height)
        # Cameras render the scene and never change the simulation; a vision graph sees every
        # profile camera as RGB-D.
        env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_names=cameras(self.task, camera) if vision else [camera],
            camera_heights=camera_height,
            camera_widths=camera_width,
            camera_depths=vision,
            controller=self.controller,
            control_freq=self.control_freq,
            horizon=horizon,
            ignore_done=True,
            render_gpu_device_id=render_gpu,
            use_camera_obs=bool(render or vision),
        )
        env._selflearn_libero_init_states = suite.get_task_init_states(self.task_id)
        env._selflearn_libero_suite = self.suite
        env._selflearn_libero_task_id = self.task_id
        env._selflearn_libero_task_name = task.name
        env._selflearn_libero_language = task.language
        self._task_language = str(task.language)
        raw = _raw_env(env)
        self._goal_predicates = tuple(tuple(map(str, item)) for item in raw.parsed_problem.get("goal_state", ()))
        env._selflearn_libero_ctor_samplers = len(getattr(raw, "object_property_initializers", ()) or ())
        if self.fixture_samplers == "fresh_env":
            # GaP's robosuite connector resets with numpy seeded to the trial seed (LIBERO's own
            # `seed` is exactly np.random.seed) and then a plain `env.reset()`. Route that call
            # through this backend's reset so a graph episode starts from the same scene, fixture
            # samplers and settle steps as `reset(env, seed)` and the benchmark's Env.
            plain_reset = env.reset
            env._selflearn_libero_plain_reset = plain_reset

            def libero_reset(*args: Any, **kwargs: Any) -> Any:
                if args or kwargs:
                    return plain_reset(*args, **kwargs)
                return self._reset_seeded(env, None)

            env.reset = libero_reset
        return env

    def reset(self, env: Any, seed: int | None = None) -> Mapping[str, Any]:
        trial = 0 if seed is None else int(seed)
        seed_env = getattr(env, "seed", None)
        if callable(seed_env):
            seed_env(trial)
        return self._reset_seeded(env, trial)

    def _reset_seeded(self, env: Any, trial: int | None) -> Mapping[str, Any]:
        """The reset after seeding. `trial` None = a graph episode's plain reset (numpy already seeded)."""
        # LIBERO appends its open/close samplers to `object_property_initializers` every
        # time a hard reset reloads the model and never clears the list, so the k-th reset
        # of one env instance makes k extra RNG draws before placing fixtures. The official
        # initial state restores qpos but not fixture body poses, so without this a
        # microwave or cabinet landed up to ~2 cm apart for the same seed depending on how
        # many episodes the worker had already run. The reload re-adds one fresh set.
        raw = _raw_env(env)
        if getattr(raw, "hard_reset", False) and hasattr(raw, "object_property_initializers"):
            if self.fixture_samplers == "fresh_env":
                keep = int(getattr(env, "_selflearn_libero_ctor_samplers", 0))
                raw.object_property_initializers = list(raw.object_property_initializers[:keep])
            else:
                raw.object_property_initializers = []
        observation = getattr(env, "_selflearn_libero_plain_reset", env.reset)()
        initial_states = getattr(env, "_selflearn_libero_init_states", None)
        if self.initial_states == "official" and initial_states is not None and len(initial_states):
            if trial is None:
                raise RuntimeError("official initial states need the trial seed; use initial_states 'sampled' "
                                   "with fixture_samplers 'fresh_env'")
            observation = env.set_init_state(initial_states[trial % len(initial_states)])
        if self.settle_steps:
            action = np.zeros(tuple(self.action_spec()["shape"]), dtype=np.float64)
            action[-1] = -1.0
            for _ in range(self.settle_steps):
                observation, _, _, _ = env.step(action)
        return observation

    def _goal_flags(self, env: Any) -> dict[str, bool]:
        raw = _raw_env(env)
        predicates = self._goal_predicates or tuple(
            tuple(map(str, item)) for item in raw.parsed_problem.get("goal_state", ())
        )
        flags: dict[str, bool] = {}
        for index, predicate in enumerate(predicates):
            flags[_flag_name(index, predicate)] = bool(raw._eval_predicate(predicate))
        return flags

    def task_flags(self, env: Any) -> Mapping[str, Any]:
        if not self.progress_flags:
            return {"native_success": self.success(env)}
        return {"native_success": self.success(env), **self._goal_flags(env)}

    def state(self, env: Any, observation: Mapping[str, Any], timestep: int) -> Mapping[str, Any]:
        return rs.privileged_state(_raw_env(env), observation, timestep, self.task_flags(env))

    def observation(self, env: Any) -> Mapping[str, Any]:
        return _raw_env(env)._get_observations(force_update=True)

    def success(self, env: Any) -> bool:
        check = getattr(env, "check_success", None)
        return bool(check() if callable(check) else _raw_env(env)._check_success())

    def action_spec(self) -> Mapping[str, Any]:
        return {
            "controller": f"normalized {self.controller}",
            "shape": [7],
            "range": [-1.0, 1.0],
            "components": ["dx", "dy", "dz", "dax", "day", "daz", "gripper"],
            "strict_validation": True,
        }

    def state_schema(self, env: Any | None = None) -> Mapping[str, Any]:
        raw = _raw_env(env) if env is not None else None
        result = rs.state_schema(raw)
        result["benchmark"] = {
            "name": "LIBERO",
            "suite": self.suite,
            "task_id": self.task_id,
            "language": self._task_language or self.task.get("language_description", ""),
            "official_initial_states": self.initial_states == "official",
        }
        flags = {"native_success": "LIBERO's native BDDL goal conjunction"}
        for index, predicate in enumerate(self._goal_predicates if self.progress_flags else ()):
            flags[_flag_name(index, predicate)] = " ".join(predicate)
        result["task_flags"] = flags
        return result

    def trial_summary(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        return {
            "suite": self.suite,
            "task_id": self.task_id,
            "language": self._task_language,
            **dict(state.get("task_flags", {})),
        }

    def graph_runtime_digest(self, env: Any) -> Mapping[str, Any]:
        """The GAP runtime contract (TCP pose convention, tool matrix, checkpoint rules).

        LIBERO runs the same robosuite OSC connector as the MimicGen tasks, and the
        contract's TCP formula was measured to hold exactly on LIBERO's MountedPanda
        (zero position and rotation error against robot.get_ee_pose), with the same 41
        registered tools, so the one contract is shared rather than restated.
        """
        from sim_adapters.backends.robosuite.mimicgen import MimicGenBackend

        return MimicGenBackend.graph_runtime_digest(self, env)

    def control_digest(self, env: Any) -> Mapping[str, Any]:
        digest = dict(rs.control_digest(_raw_env(env)))
        digest["gripper"] = (
            "action[6] is the normalized gripper command; negative opens and positive closes."
        )
        digest["coupling"] = (
            "Position and orientation share one operational-space solve. Commanding both at "
            "once makes the controller trade position error against orientation error, and a "
            "fixed orientation is not free either because the wrist can reach a joint stop "
            "holding it. Check state['joint_limits'] before blaming the servo gains."
        )
        if self.initial_states == "official":
            digest["official_reset"] = (
                f"Each trial selects one of LIBERO's benchmark-provided initial states by seed modulo "
                f"the state-bank size, then runs {self.settle_steps} open-gripper settling steps."
            )
        else:
            digest["sampled_reset"] = (
                "Each trial seeds LIBERO with the trial seed and keeps the scene its BDDL placement "
                "samplers draw at reset (the distribution LIBERO's official initial states come "
                f"from), then runs {self.settle_steps} open-gripper settling steps. Every seed is a "
                "distinct, reproducible scene."
            )
        return digest

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        raw = _raw_env(env)
        predicates = self._goal_predicates or tuple(raw.parsed_problem.get("goal_state", ()))
        terms = {f"{p[0]}({', '.join(p[1:])})": self._explain_predicate(raw, p) for p in predicates}
        return {
            "source": "LIBERO BDDL goal evaluated by the environment's native _check_success",
            "predicate": " AND ".join(f"{p[0]}({', '.join(p[1:])})" for p in predicates)
                         + ", all on the same step",
            "terms": terms,
            "language": getattr(env, "_selflearn_libero_language", self._task_language),
            "conjunction": [list(map(str, predicate)) for predicate in predicates],
            "observable_from_state": True,
        }

    @staticmethod
    def _explain_predicate(raw: Any, predicate: tuple[str, ...]) -> str:
        """One goal predicate in observable terms, read from LIBERO's own check."""
        kind, args = predicate[0].lower(), predicate[1:]
        sites = getattr(raw, "object_sites_dict", {})
        if kind == "in" and len(args) == 2 and args[1] in sites:
            obj, region = args
            site = sites[region]
            mat = raw.sim.data.get_site_xmat(region)
            half = np.abs(mat @ np.asarray(site.size, dtype=float))
            return (
                f"the origin of body {obj}_main lies strictly inside the axis-aligned box centred "
                f"on site {region!r} with half-sizes x {half[0]:.3f}, y {half[1]:.3f}, "
                f"z {half[2]:.3f} m, its lower z bound extended down by a further 0.010 m "
                "(a point test on the body origin; no contact is required)"
            )
        if kind in ("open", "close") and len(args) == 1 and args[0] in sites:
            region = args[0]
            joints = list(getattr(sites[region], "joints", []))
            parent = sites[region].parent_name if hasattr(sites[region], "parent_name") else None
            obj = raw.get_object(parent) if parent else None
            ranges = getattr(obj, "object_properties", {}).get("articulation", {}) if obj is not None else {}
            if kind == "close" and ranges.get("default_close_ranges"):
                bound = min(ranges["default_close_ranges"])
                return f"every joint of {region!r} ({', '.join(joints)}) has qpos > {bound}"
            if kind == "open" and ranges.get("default_open_ranges"):
                bound = max(ranges["default_open_ranges"])
                return f"any joint of {region!r} ({', '.join(joints)}) has qpos < {bound}"
            return f"LIBERO {kind} check on joints {', '.join(joints)} of {region!r}"
        return f"LIBERO's native {predicate[0]} predicate on {', '.join(args)}"

    def kinematic_digest(self, env: Any) -> Mapping[str, Any]:
        return rs.kinematic_digest(_raw_env(env))

    def anchor_frames(self, env: Any) -> Mapping[str, Any]:
        return rs.anchor_frames(_raw_env(env))

    def embodiment_digest(self, env: Any) -> Mapping[str, Any]:
        return rs.embodiment_digest(_raw_env(env))

    def render(self, env: Any, camera: str, width: int, height: int) -> Any:
        return env.sim.render(width=width, height=height, camera_name=camera)[::-1].copy()
