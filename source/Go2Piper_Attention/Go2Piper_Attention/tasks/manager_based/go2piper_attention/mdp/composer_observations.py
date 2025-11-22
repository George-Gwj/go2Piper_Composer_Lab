# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to create observation terms.

The functions can be passed to the :class:`isaaclab.managers.ObservationTermCfg` object to enable
the observation introduced by the function.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING
import numpy as np
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.managers.manager_term_cfg import ObservationTermCfg
from isaaclab.sensors import Camera, Imu, RayCaster, RayCasterCamera, TiledCamera
from isaaclab.utils.math import quat_apply_inverse, yaw_quat, quat_mul,quat_conjugate

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

PLAY = False

from Go2Piper_Attention.tasks.manager_based.go2piper_attention.mdp.generate_esdf import BridgeESDFGenerator

# 初始化 ESDF 生成器（桥体位置固定，不需要 scene）
esdf_generator = BridgeESDFGenerator(
    scene=None,  # 桥体位置固定，不需要从 scene 获取
    resolution=0.05,
    grid_bounds=(-2.5, 2.5, -2.5, 2.5, 0, 1.0),
    device='cuda' if torch.cuda.is_available() else 'cpu'  # 自动选择设备
)

# 生成 ESDF 地图
esdf_generator.update_esdf()

# ================================================================================================================================

# 初始化 ESDF 生成器（桥体位置固定，不需要 scene）
esdf_generator = BridgeESDFGenerator(
    scene=None,  # 桥体位置固定，不需要从 scene 获取
    resolution=0.05,
    grid_bounds=(-2.5, 2.5, -2.5, 2.5, 0, 1.0),
    device='cuda' if torch.cuda.is_available() else 'cpu'  # 自动选择设备
)

# 生成 ESDF 地图
esdf_generator.update_esdf()

# ================================================================================================================================

def obs_distance(
    env: ManagerBasedRLEnv, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Optimized ESDF observation for collision avoidance.
    
    This version uses batched ESDF queries and avoids unnecessary GPU-CPU transfers.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    
    # Configuration
    LINK_PROBES = {
        "base": ["base_probe_1", "base_probe_2", "base_probe_3", "base_probe_4", "base_probe_5"],
        "link1": ["link1_probe_1", "link1_probe_2"],
        "link2": ["link2_probe_1", "link2_probe_2", "link2_probe_3", "link2_probe_4"],
        "link3": ["link3_probe_1", "link3_probe_2", "link3_probe_3", "link3_probe_4"],
        "link4": ["link4_probe_1"],
        "link5": ["link5_probe_1"],
        "link6": ["link6_probe_1", "link6_probe_2", "link6_probe_3", "link6_probe_4", 
                 "link6_probe_5", "link6_probe_6", "link6_probe_7", "link6_probe_8", "link6_probe_9"]
    }
    
    # Get all probe positions at once
    all_probe_names = []
    for probes in LINK_PROBES.values():
        all_probe_names.extend(probes)
    
    # find_bodies returns (indices, names) tuple, we need to extract indices
    all_probe_indices, _ = asset.find_bodies(all_probe_names)
    all_probe_states = asset.data.body_state_w[:, all_probe_indices, 0:3]  # (num_envs, total_probes, 3)
    
    # IMPORTANT: Subtract env_origins to convert to ESDF coordinate frame
    # ESDF is built in global frame, but body_state_w includes env offsets
    env_origins = env.scene.env_origins[:, :3].unsqueeze(1)  # (num_envs, 1, 3)
    all_probe_states = all_probe_states - env_origins  # Convert to ESDF frame
    
    # Batch process all points - 直接在 GPU 上处理，避免 CPU 转换
    num_envs, total_probes, _ = all_probe_states.shape
    all_points = all_probe_states.reshape(-1, 3)  # (num_envs * total_probes, 3)
    
    # 使用批量查询函数，完全在 GPU 上执行
    all_distances = esdf_generator.get_distance_at_points(all_points)  # (num_envs * total_probes,)
    
    # 重塑为每个环境的探头距离
    distances_reshaped = all_distances.reshape(num_envs, total_probes)  # (num_envs, total_probes)
    
    # Compute min distances per link per environment
    min_distances = []
    start_idx = 0
    for link_name in ["base", "link1", "link2", "link3", "link4", "link5", "link6"]:
        num_probes = len(LINK_PROBES[link_name])
        end_idx = start_idx + num_probes
        link_distances = distances_reshaped[:, start_idx:end_idx]
        min_distances.append(torch.min(link_distances, dim=1)[0])
        start_idx = end_idx
    
    return torch.stack(min_distances, dim=1)  # (num_envs, 6)


def base_command(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Base command for the robot."""
    return env.command_manager.get_command(command_name)[:,:3]

def joint_command(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Joint command for the robot.
    The joint command is the command for the joints of the robot.
    """
    return env.command_manager.get_command(command_name)[:,3:]