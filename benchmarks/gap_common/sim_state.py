"""Read-only MuJoCo state for the GaP connectors: body and site poses, geoms, boxes, contacts.

Every function takes a benchmark Env (`make_env`) and works on its MjModel and MjData. An Env that does not wrap a
robosuite environment defines `handles()`, which returns the two."""
from __future__ import annotations

import itertools

import mujoco
import numpy as np

from benchmarks.gap_common.geometry import pose

CORNERS = np.array(list(itertools.product((-1, 1), repeat=3)), float)


def handles(env):
    """(MjModel, MjData) of a benchmark Env."""
    if hasattr(env, "handles"):
        return env.handles()
    sim = env.env.sim
    return sim.model._model, sim.data._data


def body_pose(env, name):
    m, d = handles(env)
    i = m.body(name).id
    return pose(d.xpos[i].copy(), d.xmat[i].copy())


def site_pose(env, site):
    """Pose of a site, by name or id."""
    m, d = handles(env)
    i = m.site(site).id if isinstance(site, str) else int(site)
    return pose(d.site_xpos[i].copy(), d.site_xmat[i].copy())


def body_name(env, i) -> str:
    return handles(env)[0].body(int(i)).name


def subtree(env, name) -> set:
    """Ids of a body and every body below it."""
    m, _ = handles(env)
    out = {m.body(name).id}
    for b in range(min(out) + 1, m.nbody):   # a child's id is larger than its parent's
        if int(m.body_parentid[b]) in out:
            out.add(b)
    return out


def body_geom_ids(env, name) -> set:
    """Geom ids of a body and every body below it."""
    m, _ = handles(env)
    return set(np.flatnonzero(np.isin(m.geom_bodyid, list(subtree(env, name)))).tolist())


def collision_points(env, name) -> np.ndarray:
    """World corners of the boxes around a body's collision geoms (its own and those below it), [N, 3]."""
    m, d = handles(env)
    pts = [d.geom_xpos[g] + (m.geom_aabb[g][:3] + m.geom_aabb[g][3:] * CORNERS) @ d.geom_xmat[g].reshape(3, 3).T
           for g in sorted(body_geom_ids(env, name)) if m.geom_contype[g] or m.geom_conaffinity[g]]
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def touching(env, ids_a, ids_b) -> bool:
    """True if any geom of ids_a is in contact with any geom of ids_b."""
    _, d = handles(env)
    return any((int(a) in ids_a and int(b) in ids_b) or (int(b) in ids_a and int(a) in ids_b)
               for a, b in d.contact.geom[: d.ncon])


def contacts(env, ids) -> list:
    """Active contacts between the geoms `ids` and every other geom:
    [(body, other body, world position, distance m, normal force N)]."""
    m, d = handles(env)
    out, f = [], np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        a, b = int(c.geom1), int(c.geom2)
        if (a in ids) == (b in ids):
            continue
        if b in ids:
            a, b = b, a
        mujoco.mj_contactForce(m, d, i, f)
        out.append((body_name(env, m.geom_bodyid[a]), body_name(env, m.geom_bodyid[b]), c.pos.copy(),
                    float(c.dist), float(abs(f[0]))))
    return out
