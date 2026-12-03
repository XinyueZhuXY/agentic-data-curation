"""RoboTwin 2.0 (SAPIEN) scene for the failure analysis package -- the multi-task variant of the single-task RoboTwin scene.

Differences from the single-task scene (everything else is the same):
- task.json is the one beside this file; agent/controller/failure_analysis_by_task.py gives every task its own copy of the
  package with task.json = tasks/<task>.json, and names the task in the view's demo.hdf5 env_args (env_name), which
  benchmarks/robotwin/failure_analysis_scene.py reads to rebuild scenes.
- task objects also include lists of Actors (place_bread_basket's `bread` -> `bread_0`, `bread_1`), bare sapien
  Entities (stamp_seal's visual-only `target`) and articulated Actors (turn_switch's `switch`, move_can_pot's `pot`:
  the root link under the attribute name, other links as `<attr>_<link name>`), as the GaP backend's sim.* tools
  name them.
- task.json "primary_arm": "by_side" + "side_object": O picks the primary arm per episode: left if O starts at
  x < 0, else right (RoboTwin's arm_tag rule for one-arm tasks).

The package reads simulators through a small MuJoCo-shaped surface (model.ngeom/nbody/nsite, geom_bodyid,
body_parentid/rootid, names, data.xpos/xmat/geom_xpos/geom_xmat/site_xpos/site_xmat/qpos, contacts() as id pairs).
SAPIEN has entities and links with names but no global integer ids, so this scene builds that surface per episode:
one "body" (= one "geom") per collision entity of the scene (task actors under their task attribute name, robot
links under their link names, everything else under its entity name), contacts mapped by entity identity (two actors
may share an entity name, e.g. two bottles), and one site, `gripper0_grip_site`, at the PRIMARY arm's end effector.
Robot fields: both arms are robot parts; the finger sets hold both arms' fingers (so `<object>.held` = held by
either hand); arm joints, joint limits and the gripper opening are the primary arm's (task.json "primary_arm",
default right). Episodes are rebuilt and states written by benchmarks/robotwin/failure_analysis_scene.py.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .scene_base import BODY, GEOM, JOINT, SITE, SceneBase

RT = Path(os.environ.get("ROBOTWIN_ADAPTER") or Path(__file__).resolve().parents[4] / "benchmarks" / "robotwin")
if str(RT) not in sys.path:
    sys.path.insert(0, str(RT))


def quat_mat(q):   # w x y z -> 3x3
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


_IN_WORKER = False


def _state_key(state) -> bytes:
    """cache key of one recorded state: its values as float64 (the same state read as float32 elsewhere still hits)"""
    return np.ascontiguousarray(state, dtype=np.float64).tobytes()


def _worker_init(gpus=None, slot=None):
    global _IN_WORKER
    _IN_WORKER = True                                 # workers never prefill themselves
    if gpus and slot is not None:                     # FX_FAILURE_ANALYSIS_SCENE_GPUS: workers dealt round-robin over GPUs
        with slot.get_lock():                         # (a GPU slot limits concurrent SAPIEN renderers)
            i = slot.value
            slot.value += 1
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus[i % len(gpus)]


_WORKER_SCENES = {}


def _worker_scene(run_dir):
    """the worker's one Scene (one RoboTwin task object per class inside it, reused for every episode: building a
    task object loads and warms up two CuRobo planners, ~16 s; a reused one rebuilds an episode's scene in ~1 s)"""
    sc = _WORKER_SCENES.get(run_dir)
    if sc is None:
        sc = _WORKER_SCENES[run_dir] = Scene(run_dir)
        import rt_common                              # setup_demo without planning (need_plan=False): identical object
        rt = sc.rt                                    # layout and per-frame contacts (checked on 3 seeds)
        rt._args = rt_common.task_args(rt.task, rt.task_config, need_plan=False, save_data=False, render_freq=0)
    return sc


def _episode_cache(job):
    """worker: build one episode's scene once and snapshot every recorded state of it (the serial path's frames)"""
    import h5py
    run_dir, kind, seed = job
    sc = _worker_scene(run_dir)
    srcs = [sc.sources["demos"]] if kind == "demo" else [p for ps in sc.sources.get("runs", {}).values() for p in ps]
    states = None
    for p in srcs:
        with h5py.File(p, "r") as f:
            g = f["data"] if "data" in f else f
            for k in g:
                if "states" in g[k] and int(g[k].attrs["seed"]) == seed:
                    states = g[k]["states"][()]
                    break
        if states is not None:
            break
    try:
        sc._open(kind, seed)
        for s in states if states is not None else []:
            sc.set_state(s)
        c = sc._cache.pop((kind, seed))
    except Exception as ex:                           # this episode is left to the serial path (identical results)
        print(f"scene prefill: {kind} {seed} not prefilled ({type(ex).__name__}: {ex})", file=sys.stderr, flush=True)
        sc._cache.pop((kind, seed), None)
        sc._live = None                               # rebuild whatever the next job asks for
        c = None
    return (kind, seed), c


class _Model(SimpleNamespace):
    def body(self, name):
        return SimpleNamespace(id=self._names[BODY].index(name))

    def joint(self, name):
        raise KeyError(f"no joint {name} in this scene")


class Scene(SceneBase):
    def __init__(self, run_dir):
        super().__init__(run_dir)
        from failure_analysis_scene import ARMS, Scene as RTScene
        self.ARMS = ARMS
        self.rt = RTScene(run_dir)
        task = json.loads((Path(__file__).resolve().parent / "task.json").read_text())
        self.primary_rule = task.get("primary_arm", "right")
        self.side_object = task.get("side_object")
        self.primary = "right" if self.primary_rule == "by_side" else self.primary_rule
        self._cache, self._cur_key, self._live, self._frame = {}, None, None, None
        if not _IN_WORKER:
            self._prefill()

    # ---- parallel prefill. With the cache below each episode still costs one ~22 s scene build, done one after
    # another. Here every episode named in sources.json (demos + recorded runs) is built ONCE, in parallel
    # worker processes, which record the per-frame snapshot of each of its recorded states. The result is kept beside the
    # run (scene_cache.pkl, keyed by the sources and their file sizes/mtimes), so every later stage of the same report
    # (attribution, steps, risks, facts) reads it instead of building scenes. A state no worker saw falls back to the
    # serial path below, so outputs are identical to the serial tool.
    def _prefill(self):
        workers = int(os.environ.get("FX_FAILURE_ANALYSIS_SCENE_WORKERS", "6"))
        if workers < 1 or not self.sources.get("demos"):
            return
        import hashlib
        import pickle
        import h5py
        files = [self.sources["demos"]] + [p for ps in self.sources.get("runs", {}).values() for p in ps]
        sig = hashlib.sha256(json.dumps([(f, os.path.getsize(f), int(os.path.getmtime(f))) for f in files]).encode()
                             + Path(__file__).read_bytes()).hexdigest()[:16]
        path = self.run_dir / "scene_cache.pkl"
        import fcntl
        lock = open(self.run_dir / "scene_cache.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)              # one prefill per report: concurrent stages wait, then load it
        try:
            self._prefill_locked(workers, sig, path, files)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()

    def _prefill_locked(self, workers, sig, path, files):
        import pickle
        import h5py
        if path.exists():
            try:
                got = pickle.loads(path.read_bytes())
                if got.get("sig") == sig:
                    self._cache.update(got["cache"])
                    return
            except Exception:                         # an unreadable cache is rebuilt
                pass
        eps = []
        with h5py.File(self.sources["demos"], "r") as f:
            g = f["data"] if "data" in f else f
            eps += [("demo", int(g[k].attrs["seed"])) for k in g if "states" in g[k]]
        for p in files[1:]:
            with h5py.File(p, "r") as f:
                g = f["data"] if "data" in f else f
                eps += [("policy", int(g[k].attrs["seed"])) for k in g if "states" in g[k]]
        jobs = [(str(self.run_dir), kind, seed) for kind, seed in dict.fromkeys(eps)]
        import multiprocessing as mp
        import time
        t0 = time.time()
        ctx = mp.get_context("spawn")
        gpus = [g for g in os.environ.get("FX_FAILURE_ANALYSIS_SCENE_GPUS", "").split(",") if g]
        slot = ctx.Value("i", 0)
        with ctx.Pool(min(workers, max(1, len(jobs))), initializer=_worker_init, initargs=(gpus, slot)) as pool:
            for key, c in pool.imap_unordered(_episode_cache, jobs):
                if c is not None:
                    self._cache[key] = c
        print(f"scene prefill: {len(jobs)} episodes with {workers} workers in {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps({"sig": sig, "cache": self._cache}, protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp, path)

    # ---- per-episode cache. Rebuilding a RoboTwin scene costs ~20 s, and one attribution
    # re-opens every demo up to three times (contact envelopes, placement envelopes, robot contact) and every
    # policy run once more: ~14.5 h for one task with ~300 demos. Everything this surface returns is a function of the
    # episode (kind, seed) and the recorded state, so it is cached per episode and per state; the scene is rebuilt only
    # on a miss (a state never seen, or a frame whose contacts were never asked). Results are identical to rebuilding.
    def _open(self, kind, seed):
        key = (kind, int(seed))
        c = self._cache.get(key)
        if c is None:
            self._build(kind, seed)
            self._live, self._live_frame = key, None
            c = self._cache[key] = {"meta": self._meta(), "frames": {}}
        else:
            self._restore(c["meta"])
        self._cur_key, self._frame = key, None

    def _meta(self):
        return {"model": self.model, "primary": self.primary, "lf": self.left_finger_geoms,
                "rf": self.right_finger_geoms, "jl": self.joint_lower, "ju": self.joint_upper,
                "parts": self._live_robot_parts()}

    def _restore(self, m):
        self.model, self.primary = m["model"], m["primary"]
        self.left_finger_geoms, self.right_finger_geoms = m["lf"], m["rf"]
        self.arm_qpos, self.finger_qpos = list(range(6)), [6, 7]
        self.joint_lower, self.joint_upper = m["jl"], m["ju"]
        n = self.model.ngeom
        self.data = SimpleNamespace(xpos=np.zeros((n, 3)), xmat=np.tile(np.eye(3).ravel(), (n, 1)),
                                    site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).ravel()[None].copy(), qpos=np.zeros(8))
        self.data.geom_xpos, self.data.geom_xmat = self.data.xpos, self.data.xmat

    def _ensure_live(self):
        """the simulator holds the current episode (rebuilt after the cache served other episodes)"""
        if self._live != self._cur_key:
            meta, data = self._cache[self._cur_key]["meta"], self.data
            self._build(*self._cur_key)
            if self.model._names != meta["model"]._names:
                raise RuntimeError(f"scene {self._cur_key} rebuilt with other entities than before")
            self._restore(meta)                       # keep the cached model object (ids stay valid for readers)
            self.data = data                          # and the episode's data arrays (readers may hold them)
            self._live, self._live_frame = self._cur_key, None

    def set_state(self, state):
        state = np.asarray(state)
        h = _state_key(state)
        frames = self._cache[self._cur_key]["frames"]
        fr = frames.get(h)
        if fr is None:
            self._ensure_live()
            self._live_set_state(state)
            d = self.data
            fr = frames[h] = {"xpos": d.xpos.copy(), "xmat": d.xmat.copy(), "site_xpos": d.site_xpos.copy(),
                              "site_xmat": d.site_xmat.copy(), "qpos": d.qpos.copy(), "state": state.copy(),
                              "grip": self.rt.gripper_opening_mm(self.primary), "contacts": None}
            self._live_frame = fr
            # contacts now too (~0.3 ms; every other read of this frame is already taken): a later reader asking for
            # them must not force a ~20 s rebuild of the scene
            fr["contacts"] = self._live_contacts()
        else:
            d = self.data
            d.xpos[:], d.xmat[:], d.site_xpos[:], d.site_xmat[:], d.qpos[:] = (
                fr["xpos"], fr["xmat"], fr["site_xpos"], fr["site_xmat"], fr["qpos"])
        self._frame = fr

    def contacts(self):
        fr = self._frame
        if fr["contacts"] is None:
            self._ensure_live()
            if self._live_frame is not fr:            # the simulator must be at this frame's state, not yet stepped
                self._live_set_state(fr["state"])
                self._live_frame = fr
            fr["contacts"] = self._live_contacts()
        return list(fr["contacts"])

    def gripper_opening_mm(self):
        return self._frame["grip"]

    def robot_parts(self):
        return dict(self._cache[self._cur_key]["meta"]["parts"])

    # ---- the simulator itself (one live episode)
    def _build(self, kind, seed):
        self.rt.open(kind, seed)
        env = self.rt.env
        import sapien
        from envs.utils.actor_utils import Actor
        ents, names, parent = [], ["world"], [0]
        ident = {}
        key = lambda e: int(e.per_scene_id)   # stable entity key (python wrappers are recreated on every access)
        objs = []                                             # (name, Actor or Entity) of the task's objects
        for attr, v in vars(env).items():
            if isinstance(v, Actor) or isinstance(v, sapien.Entity):
                objs.append((attr, v))
            elif isinstance(v, (list, tuple)) and v and all(isinstance(x, Actor) for x in v):
                objs += [(f"{attr}_{i}", x) for i, x in enumerate(v)]
        for attr, v in objs:                                  # task actors, under their attribute names
            e = v if isinstance(v, sapien.Entity) else (getattr(v, "actor", None) or getattr(v, "entity", None) or v)
            if hasattr(e, "per_scene_id"):
                if key(e) not in ident:
                    ident[key(e)] = len(names); ents.append(("actor", e)); names.append(attr); parent.append(0)
            elif hasattr(e, "get_links"):                     # an articulation: root link = the object
                root_id = None
                for j, link in enumerate(e.get_links()):
                    le = link.entity
                    if key(le) in ident:
                        continue
                    ident[key(le)] = len(names)
                    ents.append(("link", link)); parent.append(root_id or 0)
                    names.append(attr if j == 0 else f"{attr}_{link.get_name()}")
                    root_id = root_id or ident[key(le)]
        if self.primary_rule == "by_side":
            x = dict(objs).get(self.side_object)
            if x is not None:
                pose = x.get_pose() if hasattr(x, "get_pose") else x.actor.get_pose()
                self.primary = "left" if float(pose.p[0]) < 0 else "right"
        for arm, robot in self.rt.robot_entities.items():      # robot links, chained to their parent link
            link_ids = {}
            for link in robot.get_links():
                e = link.entity
                if key(e) in ident:
                    continue
                pl = link.get_parent()
                ident[key(e)] = len(names); link_ids[link.get_name()] = len(names)
                ents.append(("link", link)); names.append(link.get_name())
                parent.append(link_ids.get(pl.get_name(), 0) if pl is not None else 0)
        for e in env.scene.get_entities():                     # everything else that can touch (table, walls, ...)
            if key(e) not in ident and any("Rigid" in type(c).__name__ for c in e.get_components()):
                ident[key(e)] = len(names); ents.append(("entity", e)); names.append(e.get_name()); parent.append(0)
        n = len(names)
        root = list(range(n))
        for i in range(n):
            r = i
            while parent[r] != 0:
                r = parent[r]
            root[i] = r
        self._ents, self._ident = ents, ident
        self.model = _Model(ngeom=n, nbody=n, nsite=1, geom_bodyid=np.arange(n), body_parentid=np.asarray(parent),
                            body_rootid=np.asarray(root), _names={BODY: names, GEOM: names, SITE: ["gripper0_grip_site"]})
        self.data = SimpleNamespace(xpos=np.zeros((n, 3)), xmat=np.tile(np.eye(3).ravel(), (n, 1)),
                                    site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).ravel()[None].copy(), qpos=np.zeros(8))
        self.data.geom_xpos, self.data.geom_xmat = self.data.xpos, self.data.xmat
        A = self.ARMS
        fing = lambda k: {names.index(A[arm]["fingers"][k]) for arm in A if A[arm]["fingers"][k] in names}
        self.left_finger_geoms, self.right_finger_geoms = fing(0), fing(1)
        self.arm_qpos, self.finger_qpos = list(range(6)), [6, 7]
        self.joint_lower, self.joint_upper = self.rt.joint_lower[self.primary], self.rt.joint_upper[self.primary]

    def _live_set_state(self, state):
        self.rt.set_state(state)
        self._stepped = False
        d = self.data
        for i, (kind, e) in enumerate(self._ents, start=1):
            p = e.get_pose() if kind != "link" else e.get_entity_pose() if hasattr(e, "get_entity_pose") else e.get_pose()
            d.xpos[i] = p.p
            d.xmat[i] = quat_mat(p.q).ravel()
        hp = self.rt.hand_pose(self.primary)
        d.site_xpos[0] = hp[:3]
        d.site_xmat[0] = quat_mat(hp[3:7]).ravel()
        ent = self.rt.robot_entities[self.primary]
        jn = [j.get_name() for j in ent.get_active_joints()]
        q = ent.get_qpos()
        A = self.ARMS[self.primary]
        d.qpos[:] = [q[jn.index(n)] for n in list(A["arm_joints"]) + list(A["finger_joints"])]

    # ---- MuJoCo-shaped reads
    def name(self, obj, i):
        names = self.model._names.get(obj, [])
        return names[i] if 0 <= i < len(names) else ""

    def names(self, obj, n):
        return [self.name(obj, i) for i in range(n)]

    def _live_contacts(self):
        # SAPIEN reports contacts from its last simulation step: take one (poses were read before it; the next
        # set_state overwrites whatever the step moved)
        if not getattr(self, "_stepped", False):
            self.rt.env.scene.step()
            self._stepped = True
        out = []
        for c in self.rt.env.scene.get_contacts():
            if any(p.separation < 1e-3 for p in c.points):
                a, b = (self._ident.get(int(x.entity.per_scene_id)) for x in c.bodies)
                if a is not None and b is not None:
                    out.append((a, b))
        return out

    def grip_site(self):
        return 0

    def _live_robot_parts(self):
        names = self.model._names[GEOM]
        return {names.index(k): v for k, v in self.rt.robot_parts().items() if k in names}
