"""Collision geometry and contacts of SAPIEN 3 entities, for the privileged scene providers of the SAPIEN backends
(RoboTwin 2.0, ManiSkill3). Read-only."""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)


def shape_points(shape: Any) -> np.ndarray | None:
    """Points spanning one PhysX collision shape, in the shape's own frame."""
    import sapien
    px = sapien.physx
    if isinstance(shape, px.PhysxCollisionShapeBox):
        return _CORNERS * np.asarray(shape.half_size, dtype=np.float64)
    if isinstance(shape, (px.PhysxCollisionShapeConvexMesh, px.PhysxCollisionShapeTriangleMesh)):
        return np.asarray(shape.vertices, dtype=np.float64) * np.asarray(shape.scale, dtype=np.float64)
    if isinstance(shape, px.PhysxCollisionShapeSphere):
        return _CORNERS * float(shape.radius)
    if isinstance(shape, px.PhysxCollisionShapeCapsule):          # axis = shape x
        r, h = float(shape.radius), float(shape.half_length)
        return _CORNERS * np.array([h + r, r, r])
    if isinstance(shape, px.PhysxCollisionShapeCylinder):         # axis = shape x
        r, h = float(shape.radius), float(shape.half_length)
        return _CORNERS * np.array([h, r, r])
    return None


def body_components(entity: Any) -> list[Any]:
    return [c for c in entity.get_components() if hasattr(c, "get_collision_shapes")]


def world_points(bodies: Iterable[tuple[Any, np.ndarray]]) -> np.ndarray | None:
    """World points of every collision shape of the given (body component, 4x4 body pose) pairs."""
    pts = []
    for body, T in bodies:
        for shape in body.get_collision_shapes():
            local = shape_points(shape)
            if local is None or not len(local):
                continue
            M = T @ shape.get_local_pose().to_transformation_matrix()
            pts.append(local @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(pts) if pts else None


def contact_entities(px_scene: Any, min_impulse: float = 1e-9) -> list[tuple[Any, Any]]:
    """(entity, entity) pairs in contact in the last simulation step (any point with a non-zero impulse)."""
    out = []
    for contact in px_scene.get_contacts():
        if any(np.linalg.norm(np.asarray(p.impulse)) > min_impulse for p in contact.points):
            out.append((contact.bodies[0].entity, contact.bodies[1].entity))
    return out
