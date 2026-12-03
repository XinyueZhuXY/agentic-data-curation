"""SimScale PutPotOnCooktop: one fixed asset pair, no domain randomization, seeded scenes.

Import after the Isaac app is launched (``launch_app``). Used by eval.py, collect.py and the GaP harness backend.

- yamlab.utils.task_creation.create_task_environment(mode="evaluation") = SimScale's evaluation env: place must hold 30
  steps, episode_length_s 180 (5400 control steps at 30 Hz), sim dt 1/120, decimation 4, cameras top / left_wrist /
  right_wrist at 320x240, observation modalities rgb + proprioception, no domain randomization, robot joint reset
  offsets 0, the task YAML's object randomization.
- enable_gripper_grasp_clamp=True: the grasp aid SimScale's MimicGen data were generated with.
- ASSET = ("Pot/pot_033", "Cooktop/cooktop_033").
- Scenes: the task's own reset event (isaaclab mdp.reset_root_state_uniform with the pose_range the env computes from
  the YAML region_size and the asset sizes: x, y, yaw uniform for pot and cooktop) with the uniform draws taken from
  numpy default_rng(seed) instead of torch's global RNG, so one integer seed = one scene, for any num_envs.
  ``scene_draws(seed)`` gives the draws; the reset events read them from a per-env table (``set_scenes``).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

TASK = "PutPotOnCooktop-v0"
ASSET = {"pot": "Pot/pot_033", "cooktop": "Cooktop/cooktop_033"}
CAMERAS = ("top", "left_wrist", "right_wrist")          # yam.yaml camera names
LEROBOT_KEYS = {"top": "top_rgb", "left_wrist": "left_rgb", "right_wrist": "right_rgb"}   # SimScale dataset keys
POLICY_CAMS = {"top": "top", "left_wrist": "left", "right_wrist": "right"}            # LeRobot keys (_rgb stripped)
WIDTH, HEIGHT = 320, 240
CONTROL_HZ = 30
EPISODE_STEPS = 5400                                     # 180 s (repo default episode_length_s)
OBJECTS = ("pot", "cooktop")                             # draw order inside one seed
# SimScale's dataset folder of the task (HF yamlab/yamlab_datasets, tasks_data/PutPotOnCooktop; holds objects/)
DATA_ROOT = Path(os.environ.get("YAMLAB_DATA") or
                 os.path.join(os.environ.get("DATA_ROOT", "."), "yamlab_datasets/tasks_data/PutPotOnCooktop"))


def launch_app(headless: bool = True, device: str = "cuda:0"):
    import argparse
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(["--enable_cameras"] + (["--headless"] if headless else []) + ["--device", device])
    return AppLauncher(args).app


def scene_draws(seed: int) -> dict[str, np.ndarray]:
    """Unit uniform draws u in [0,1)^3 (x, y, yaw) per object, from seed; mapped to the env's pose_range at reset."""
    rng = np.random.default_rng(int(seed))
    return {name: rng.random(3) for name in OBJECTS}


def make_env(num_envs: int = 1, device: str = "cuda:0", clamp: bool = True, extra_modalities: tuple = ()):
    import yamlab.envs.tasks  # noqa: F401  (registers the gym ids)
    from yamlab.configs import get_objects_randomization, get_task_kwargs
    from yamlab.utils.task_creation import create_task_environment
    if "depth" in extra_modalities:
        _enable_depth_render()
    assets = {k: str(DATA_ROOT / "objects" / v) for k, v in ASSET.items()}
    env = create_task_environment(
        task_name=TASK, assets_instance_paths=assets, objects_randomization=get_objects_randomization(TASK),
        init_joint_pos_randomization=0.0, mode="evaluation",
        observation_modalities=["rgb", "proprioception", *extra_modalities], num_envs=num_envs, device=device,
        camera_width=WIDTH, camera_height=HEIGHT, image_downsample_factor=1, enable_domain_randomization=False,
        enable_gripper_grasp_clamp=clamp, **get_task_kwargs(TASK, "evaluation"))
    install_scene_table(env)
    return env


def _enable_depth_render() -> None:
    """SimScale's 'depth' modality adds distance_to_image_plane observation terms but its TiledCameras render only rgb
    (yam_bimanual_scene.py data_types=["rgb"]): add the depth data type to the cameras of the cfg the env is built
    from (GaP graphs only; the policy never sees depth)."""
    import yamlab.envs.tasks.put_pot_on_cooktop_manager as m
    cls = m.PutPotOnCooktopManager
    if getattr(cls.__init__, "_depth_added", False):
        return
    orig = cls.__init__

    def init(self, cfg, *a, **k):
        for cam in CAMERAS:
            dt = getattr(cfg.scene, f"{cam}_camera").data_types
            if "distance_to_image_plane" not in dt:
                dt.append("distance_to_image_plane")
        orig(self, cfg, *a, **k)
    init._depth_added = True
    cls.__init__ = init


def _seeded_reset_root_state(env, env_ids, pose_range, velocity_range, asset_cfg, scene_object):
    """isaaclab.envs.mdp.reset_root_state_uniform with the uniform draws taken from env._scene_draws (set_scenes)."""
    import torch
    from isaaclab.utils import math as math_utils
    asset = env.scene[asset_cfg.name]
    root_states = asset.data.default_root_state[env_ids].clone()
    keys = ["x", "y", "z", "roll", "pitch", "yaw"]
    ranges = torch.tensor([pose_range.get(k, (0.0, 0.0)) for k in keys], device=asset.device)
    u = torch.zeros((len(env_ids), 6), device=asset.device)
    table = env._scene_draws[scene_object]                    # (num_envs, 3) torch, columns x, y, yaw
    ids = env_ids if isinstance(env_ids, torch.Tensor) else torch.as_tensor(env_ids)
    sel = table[ids.to(table.device)].to(asset.device)
    u[:, 0], u[:, 1], u[:, 5] = sel[:, 0], sel[:, 1], sel[:, 2]
    u[:, 2:5] = 0.5                                       # z / roll / pitch ranges are (0, 0): any draw gives 0
    samples = ranges[:, 0] + (ranges[:, 1] - ranges[:, 0]) * u
    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + samples[:, 0:3]
    orient = math_utils.quat_mul(root_states[:, 3:7],
                                 math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5]))
    asset.write_root_pose_to_sim(torch.cat([positions, orient], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_states[:, 7:13] * 0.0, env_ids=env_ids)


def install_scene_table(env) -> None:
    """Swap the pot/cooktop reset events for the seeded version (same pose_range, same math). Checks that the
    only reset-mode events are the scene-default reset, the zero-offset arm joint resets and these two."""
    import torch
    from isaaclab.envs import mdp
    em = env.event_manager
    names = em.active_terms.get("reset", [])
    expected = {"reset_all", "reset_robot_arms_left", "reset_robot_arms_right",
                "reset_pot_position", "reset_cooktop_position"}
    if set(names) != expected:
        raise RuntimeError(f"unexpected reset events {names}")
    for other in em.active_terms:
        if other not in ("reset",) and em.active_terms[other]:
            raise RuntimeError(f"unexpected {other} events {em.active_terms[other]}")
    for arm in ("reset_robot_arms_left", "reset_robot_arms_right"):
        p = em.get_term_cfg(arm).params
        assert tuple(p["position_range"]) == (0.0, 0.0) and tuple(p["velocity_range"]) == (0.0, 0.0), p
    env._scene_draws = {o: torch.full((env.num_envs, 3), 0.5) for o in OBJECTS}
    env._scene_pose_range = {}
    for o in OBJECTS:
        cfg = em.get_term_cfg(f"reset_{o}_position")
        assert cfg.func is mdp.reset_root_state_uniform, cfg.func
        pr = dict(cfg.params["pose_range"])
        assert all(tuple(pr.get(k, (0.0, 0.0))) == (0.0, 0.0) for k in ("z", "roll", "pitch")), pr
        env._scene_pose_range[o] = pr
        cfg.func = _seeded_reset_root_state
        cfg.params = dict(cfg.params, scene_object=o)
        em.set_term_cfg(f"reset_{o}_position", cfg)


def refresh_cameras(env) -> dict:
    """After env.reset() the TiledCameras still hold the previous frame (they update inside env.step only), so the
    first observation would show the scene before the reset.
    Render and force-update every camera, then recompute the observation (no physics step)."""
    for _ in range(2):
        env.sim.render()
    for cam in CAMERAS:
        env.scene[f"{cam}_camera"].update(dt=0.0, force_recompute=True)
    return env.observation_manager.compute(update_history=True)


def set_scenes(env, seeds) -> None:
    """Scene of env i at its next reset = scene_draws(seeds[i])."""
    import torch
    assert len(seeds) == env.num_envs
    for o in OBJECTS:
        env._scene_draws[o] = torch.tensor(np.stack([scene_draws(s)[o] for s in seeds]), dtype=torch.float32)


def scene_pose(env, seed: int) -> dict:
    """Object x, y offsets (m) and yaw offset (rad) from the default pose for a seed (for logs)."""
    out = {}
    for o, u in scene_draws(seed).items():
        pr = env._scene_pose_range[o]
        out[o] = [float(pr[k][0] + (pr[k][1] - pr[k][0]) * v) for k, v in zip(("x", "y", "yaw"), u)]
    return out


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def policy_obs(obs: dict) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Batched policy inputs exactly as the LeRobot data store them: {camera key: (N,240,320,3) uint8},
    state (N,14) float32 = [left joints 6, left finger, right joints 6, right finger]."""
    p = obs["policy"]
    images = {}
    for cam in CAMERAS:
        img = _np(p[f"{cam}_camera_rgb"])
        if img.dtype != np.uint8:      # as the repo's LeRobot recorder converts (recorders.py _build_frame)
            img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
        images[POLICY_CAMS[cam]] = img[..., :3]
    state = np.concatenate([_np(p["left_arm_joint_pos"]), _np(p["left_gripper_state"]).reshape(-1, 1),
                            _np(p["right_arm_joint_pos"]), _np(p["right_gripper_state"]).reshape(-1, 1)], axis=1)
    return images, state.astype(np.float32)
