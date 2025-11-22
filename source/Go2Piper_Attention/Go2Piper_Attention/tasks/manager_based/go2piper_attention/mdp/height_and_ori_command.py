# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module containing command generators for Height_and_Ori tracking."""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.math import combine_frame_transforms, compute_pose_error, quat_from_euler_xyz, quat_unique, quat_apply_inverse, quat_mul, quat_error_magnitude, quat_conjugate, axis_angle_from_quat
from Go2Piper_Lab.tasks.manager_based.go2piper_lab.config.agents.rsl_rl_ppo_cfg import Go2PiperRslRlOnPolicyRunnerCfg, Go2PiperFlatPPORunnerCfg

if TYPE_CHECKING:
    from Go2Piper_Lab.env.manager_env import ManagerBasedRLEnv
    from cfg.command_cfg import UniformHeight_and_OriCommandCfg


class UniformHeight_and_OriCommand(CommandTerm):
    """Command generator for generating Height_and_Ori commands uniformly.

    The command generator generates Height_and_Oris by sampling positions uniformly within specified
    regions in cartesian space. For orientation, it samples uniformly the euler angles
    (roll-pitch-yaw) and converts them into quaternion representation (w, x, y, z).

    The position and orientation commands are generated in the base frame of the robot, and not the
    simulation world frame. This means that users need to handle the transformation from the
    base frame to the simulation world frame themselves.

    .. caution::

        Sampling orientations uniformly is not strictly the same as sampling euler angles uniformly.
        This is because rotations are defined by 3D non-Euclidean space, and the mapping
        from euler angles to rotations is not one-to-one.

    """

    cfg: UniformHeight_and_OriCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: UniformHeight_and_OriCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)
        
        # extract the robot and body index for which the command is generated
        self.robot: Articulation = env.scene[cfg.asset_name]

        self.body_idx = self.robot.find_bodies(cfg.body_name)[0][0]

        # create buffers
        # -- commands: (h, qw, qx, qy, qz) in root frame
        # -- note: h is in world frame 
        self.pose_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self.pose_quat[:,0] = 1.0
        self.height_command = torch.zeros(self.num_envs, 1, device=self.device)

        # -- metrics

        self.metrics["base_height_error"] = torch.zeros(self.num_envs, device=self.device)

        self.env = env
        self.count = 0.0

        if self.cfg.is_Go2ARM_Flat == True:
            cfg_runner = Go2PiperFlatPPORunnerCfg()
            self.num_env_step = cfg_runner.num_steps_per_env
        else:
            # TODO : Rough
            cfg_runner = Go2PiperFlatPPORunnerCfg()
            self.num_env_step = cfg_runner.num_steps_per_env


    def __str__(self) -> str:
        msg = "UniformHeight_and_OriCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired Height_and_Ori command. Shape is (num_envs, 7).

        The first three elements correspond to the position, followed by the quaternion orientation in (w, x, y, z).
        """

        return self.height_command # TODO:

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        base_height = self.robot.data.body_pos_w[:, self.body_idx][:, 2:3] + 0.12
        base_height_error =  torch.abs(self.height_command - base_height)
        self.metrics["base_height_error"] = torch.norm(base_height_error, dim=-1)


    def _resample_command(self, env_ids: Sequence[int]):
        r = torch.empty(len(env_ids), device=self.device)
        if self.cfg.is_Go2ARM == True:
            count = torch.tensor(self.env.common_step_counter / self.num_env_step / self.cfg.curriculum_coeff)
            self.height_command[env_ids, 0] = (r.uniform_(*self.cfg.ranges_init.pos_z))  * torch.clamp((1 - count), 0, 1) + \
                                              (r.uniform_(*self.cfg.ranges_final.pos_z)) * torch.clamp((count), 0, 1)
            
        elif self.cfg.is_Go2ARM_Play == True:
            self.height_command[env_ids, 0] = r.uniform_(*self.cfg.ranges.pos_z)


    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first tome
        if debug_vis:
            if not hasattr(self, "goal_Height_and_Ori_visualizer"):
                # -- goal Height_and_Ori
                self.goal_Height_and_Ori_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
                # -- current body Height_and_Ori
                self.current_Height_and_Ori_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
            # set their visibility to true
            self.goal_Height_and_Ori_visualizer.set_visibility(True)
            self.current_Height_and_Ori_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_Height_and_Ori_visualizer"):
                self.goal_Height_and_Ori_visualizer.set_visibility(False)
                self.current_Height_and_Ori_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        if not self.robot.is_initialized:
            return
        # update the markers
        # -- goal Height_and_Ori
        base_pos = self.robot.data.body_state_w[:, self.body_idx][:, :3]
        # print("base_pos",base_pos)
        base_pos[:,2] += 0.12
        # print("base_pos+12",base_pos)
        # print("height_command",self.height_command)
        # print("base_pos",base_pos)
        base_ori = self.robot.data.body_state_w[:, self.body_idx][:, 3:7]
        # print("base_ori",base_ori.shape)
        # print("height_command",self.height_command.shape)

        self.goal_Height_and_Ori_visualizer.visualize(torch.cat([base_pos[:, :2], self.height_command],dim=1), base_ori)
        # -- current body Height_and_Ori

        self.current_Height_and_Ori_visualizer.visualize(base_pos, base_ori)


