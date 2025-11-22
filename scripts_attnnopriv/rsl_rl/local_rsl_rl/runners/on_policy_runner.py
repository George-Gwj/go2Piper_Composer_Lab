# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
leg attn, arm no attn
"""
from __future__ import annotations

import os
import statistics
import time
import torch
import warnings
from collections import deque

import rsl_rl
import local_rsl_rl
from local_rsl_rl.algorithms import PPO
from local_rsl_rl.env import VecEnv
from local_rsl_rl.modules import (
    ActorCritic_Composer,
)

from local_rsl_rl.utils import store_code_state


class OnPolicyRunner:
    """On-policy runner for training and evaluation of actor-critic methods."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["composer_algorithm"]
        self.policy_cfg = train_cfg["composer_policy"]
        self.device = device
        self.env = env

        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        # query observations from environment for algorithm construction
        composer_obs, composer_critic_obs, leg_obs, arm_obs = self.env.get_observations()
        composer_obs, composer_critic_obs, leg_obs, arm_obs = composer_obs.to(self.device), composer_critic_obs.to(self.device), leg_obs.to(self.device), arm_obs.to(self.device)

        # create the algorithm
        num_composer_obs = composer_obs.shape[1]
        num_composer_critic_obs = composer_critic_obs.shape[1]
        self.alg = self._construct_algorithm(num_composer_obs, num_composer_critic_obs)

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0

        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

        # load the leg and arm policies
        self.leg_policy_path = "/home/george/code/Go2Piper_Attention_1/scripts_attnnopriv/rsl_rl/local_rsl_rl/modules/policy/leg_policy_1.pt"
        self.leg_policy = torch.jit.load(self.leg_policy_path)
        self.leg_policy.eval()
        self.leg_policy.to(env.device)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        self._prepare_logging_writer()

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # start learning
        composer_obs, composer_critic_obs, leg_obs, arm_obs = self.env.get_observations()
        composer_obs, composer_critic_obs, leg_obs, arm_obs = composer_obs.to(self.device), composer_critic_obs.to(self.device), leg_obs.to(self.device), arm_obs.to(self.device)
        self.train_mode()  # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        leg_actions = torch.zeros(self.env.num_envs, 12 , device=self.device)
        arm_actions = torch.zeros(self.env.num_envs, 6 , device=self.device)

        # 修改：删除RND相关的缓冲区，因为我们移除了RND
        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        actions = torch.zeros(self.env.num_envs, 18, device=self.device)
        leg_command_obs_hist = torch.zeros(self.env.num_envs, 10, 3, device=self.device)
        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    
                    # Sample actions - 使用actor观测
                    composer_actions = self.alg.act(composer_obs, composer_critic_obs)  # 这里是composer网络的输出[alpha1,alpha2]
                    
                    # 从composer_obs的最后18维中提取命令
                    # 最后18维的顺序：base_command_ee(3) + joint_command_ee(6) + base_command_avoid(3) + joint_command_avoid(6) = 18维
                    # 这些是当前时刻的值（每个观测项的最后几个维度）
                    commands_obs = composer_obs[:, -18:] # 提取观测量的最后18维
                    base_command_ee = commands_obs[:, 0:3]      # 前3维：base_command_ee
                    joint_command_ee = commands_obs[:, 3:9]     # 接下来6维：joint_command_ee
                    base_command_avoid = commands_obs[:, 9:12]  # 接下来3维：base_command_avoid
                    joint_command_avoid = commands_obs[:, 12:18] # 最后6维：joint_command_avoid
                    # actions1 从 ee_command 和 leg_policy 和 arm_policy 计算
                    base_command_composer = composer_actions[:,0:1] * base_command_ee + composer_actions[:,1:2] * base_command_avoid

                    # Move the historical info forward, drop the oldest
                    new_hist = torch.zeros_like(leg_command_obs_hist)
                    new_hist[:, :-1, :] = leg_command_obs_hist[:, 1:, :]  # 滑动数据
                    new_hist[:, -1, :] = base_command_composer[:, :3]     # 添加新数据
                    leg_command_obs_hist = new_hist

                    leg_obs = leg_obs.clone()  # (optional) in case in-place
                    leg_obs = leg_obs.view(self.env.num_envs, 10, 46)
                    leg_obs[:, :, 39:42] = leg_command_obs_hist
                    leg_obs = leg_obs.view(self.env.num_envs, 460)

                    leg_actions = self.leg_policy(leg_obs)
                    actions = torch.cat([leg_actions, arm_actions], dim = -1)

                        # Step the environment
                    leg_obs, arm_obs, composer_obs, composer_critic_obs, composer_rewards, dones, extras = self.env.step(actions)
                        # Move to device
                    leg_obs, arm_obs, composer_obs, composer_critic_obs, composer_rewards, dones = (leg_obs.to(self.device), arm_obs.to(self.device), composer_obs.to(self.device), composer_critic_obs.to(self.device), composer_rewards.to(self.device), dones.to(self.device))
                        # process the step
                    self.alg.process_env_step(composer_rewards, dones, extras)  # 注意：这里移除了obs参数
                    
                    # 修改：删除RND相关的日志记录
                    # book keeping
                    if self.log_dir is not None:
                        if "episode" in extras:
                            ep_infos.append(extras["episode"])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])
                        # Update rewards
                        cur_reward_sum += composer_rewards
                            # Update episode length
                        cur_episode_length += 1
                            # Clear data for completed episodes
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # 修改：为非对称Actor-Critic计算回报
                last_critic_obs = composer_critic_obs
                self.alg.compute_returns(last_critic_obs)

            # update policy
            loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if hasattr(self, 'logger_type') and self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        # Compute the collection size
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # -- Episode info
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # -- Losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])

        # -- Policy
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])

        # -- Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # -- Training
        if len(locs["rewbuffer"]) > 0:
            # 修改：删除RND相关的日志记录
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if hasattr(self, 'logger_type') and self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # -- Rewards
            log_string += f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime(
                "%H:%M:%S",
                time.gmtime(
                    self.tot_time / (locs['it'] - locs['start_iter'] + 1)
                    * (locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])
                )
            )}\n"""
        )
        print(log_string)

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        # 修改：删除RND相关的保存
        torch.save(saved_dict, path)

        # upload model to external logging service
        if hasattr(self, 'logger_type') and self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        # -- Load model
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        # 修改：删除RND相关的加载
        # -- load optimizer if used
        if load_optimizer and resumed_training:
            # -- algorithm optimizer
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        return self.alg.policy.act_inference

    def train_mode(self):
        # -- PPO
        self.alg.policy.train()
        # 修改：删除RND相关的模式设置

    def eval_mode(self):
        # -- PPO
        self.alg.policy.eval()
        # 修改：删除RND相关的模式设置

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)

    """
    Helper functions.
    """

    def _configure_multi_gpu(self):
        """Configure multi-gpu training."""
        # check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # if not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # rank of the main process
            "local_rank": self.gpu_local_rank,  # rank of the current process
            "world_size": self.gpu_world_size,  # total number of processes
        }

        # check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # initialize torch distributed
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        # set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)

    def _construct_algorithm(self, num_composer_obs, num_composer_critic_obs) -> PPO:
        """Construct the actor-critic algorithm."""
        # 修改：删除RND和Symmetry配置解析
        # resolve deprecated normalization config
        if self.cfg.get("empirical_normalization") is not None:
            warnings.warn(
                "The `empirical_normalization` parameter is deprecated. Please set `actor_obs_normalization` and "
                "`critic_obs_normalization` as part of the `policy` configuration instead.",
                DeprecationWarning,
            )
            if self.policy_cfg.get("actor_obs_normalization") is None:
                self.policy_cfg["actor_obs_normalization"] = self.cfg["empirical_normalization"]
            if self.policy_cfg.get("critic_obs_normalization") is None:
                self.policy_cfg["critic_obs_normalization"] = self.cfg["empirical_normalization"]

        # initialize the actor-critic
        actor_critic_class = eval(self.policy_cfg.pop("class_name"))
        actor_critic: ActorCritic_Composer = actor_critic_class(
            num_composer_obs, num_composer_critic_obs, self.env.num_actions, **self.policy_cfg
        ).to(self.device)

        # initialize the algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        alg: PPO = alg_class(actor_critic, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg)

        # 修改：为非对称Actor-Critic初始化存储
        actor_obs_shape = [num_composer_obs]
        critic_obs_shape = [num_composer_critic_obs]
        actions_shape = [self.env.num_actions]
        
        alg.init_storage(
            "rl",
            self.env.num_envs,
            self.num_steps_per_env,
            actor_obs_shape,   # Actor观测形状
            critic_obs_shape,  # Critic观测形状
            actions_shape,
        )

        return alg

    def _prepare_logging_writer(self):
        """Prepares the logging writers."""
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

    # 新增：为非对称Actor-Critic添加辅助方法
    def _get_actor_observations(self, obs):
        """从完整观测中提取Actor使用的观测"""
        if hasattr(self.alg.policy, 'get_actor_obs'):
            return self.alg.policy.get_actor_obs(obs)
        else:
            # 如果没有专门的方法，返回完整观测（向后兼容）
            return obs

    def _get_critic_observations(self, obs):
        """从完整观测中提取Critic使用的观测"""
        if hasattr(self.alg.policy, 'get_critic_obs'):
            return self.alg.policy.get_critic_obs(obs)
        else:
            # 如果没有专门的方法，返回完整观测（向后兼容）
            return obs

    def _get_actor_obs_shape(self, obs):
        """获取Actor观测的形状"""
        actor_obs = self._get_actor_observations(obs)
        if isinstance(actor_obs, dict):
            return {key: value.shape for key, value in actor_obs.items()}
        else:
            return actor_obs.shape

    def _get_critic_obs_shape(self, obs):
        """获取Critic观测的形状"""
        critic_obs = self._get_critic_observations(obs)
        if isinstance(critic_obs, dict):
            return {key: value.shape for key, value in critic_obs.items()}
        else:
            return critic_obs.shape


# class OnPolicyRunner:
#     """On-policy runner for training and evaluation."""

#     def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
#         self.cfg = train_cfg
#         self.leg_alg_cfg = train_cfg["leg_algorithm"]
#         self.leg_policy_cfg = train_cfg["leg_policy"]

#         self.arm_alg_cfg = train_cfg["arm_algorithm"]
#         self.arm_policy_cfg = train_cfg["arm_policy"]
#         self.options = train_cfg["options"]
#         self.device = device
#         self.env = env

#         leg_obs, arm_obs, leg_critic_obs, arm_critic_obs = self.env.get_observations()
#         leg_feature, arm_feature, critic_leg_feature, critic_arm_feature = self.env.get_obs_feature()
#         leg_num_obs = leg_obs.shape[1]
#         arm_num_obs = arm_obs.shape[1]

#         leg_num_critic_obs = leg_critic_obs.shape[1]
#         arm_num_critic_obs = arm_critic_obs.shape[1]

#         leg_num_actions = self.env.num_leg_actions
#         arm_num_actions = self.env.num_arm_actions


#         # store training configuration
#         self.num_steps_per_env = self.cfg["num_steps_per_env"]
#         self.save_interval = self.cfg["save_interval"]
#         self.empirical_normalization = self.cfg["empirical_normalization"]

#         # evaluate the policy class
#         # initialize algorithm

#         if self.options == "leg":
#             leg_policy_class = eval(self.leg_policy_cfg.pop("class_name"))
#             leg_policy: ActorCritic = leg_policy_class(
#                 leg_num_obs, arm_num_obs, leg_num_critic_obs, leg_feature, arm_feature, leg_num_actions,**self.leg_policy_cfg
#             ).to(self.device)

#             leg_alg_class = eval(self.leg_alg_cfg.pop("class_name"))
#             self.leg_alg: PPO  = leg_alg_class(
#                 leg_policy, device=self.device, **self.leg_alg_cfg)

#             if self.empirical_normalization:
#                 self.leg_obs_normalizer = EmpiricalNormalization(shape=[leg_num_obs], until=1.0e8).to(self.device)
#                 self.leg_privileged_obs_normalizer = EmpiricalNormalization(shape=[leg_num_critic_obs], until=1.0e8).to(
#                     self.device)
#                 self.arm_obs_normalizer = EmpiricalNormalization(shape=[arm_num_obs], until=1.0e8).to(self.device)
#                 self.arm_privileged_obs_normalizer = EmpiricalNormalization(shape=[arm_num_critic_obs], until=1.0e8).to(
#                     self.device
#                 )
#             else:
#                 self.leg_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
#                 self.leg_privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
#                 self.arm_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
#                 self.arm_privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization

#             # init storage and model
#             self.leg_alg.init_storage(
#                 self.env.num_envs,
#                 self.num_steps_per_env,
#                 [leg_num_obs],
#                 [arm_num_obs],
#                 [leg_num_critic_obs],
#                 [self.env.num_leg_actions],
#             )

#         elif self.options =="arm":    
#             arm_policy_class = eval(self.arm_policy_cfg.pop("class_name"))
#             arm_policy: ActorCritic = arm_policy_class(
#                 arm_num_obs, leg_num_obs, arm_num_critic_obs, arm_feature, leg_feature, arm_num_actions, **self.arm_policy_cfg
#             ).to(self.device)     

#             arm_alg_class = eval(self.arm_alg_cfg.pop("class_name"))
#             self.arm_alg: PPO  = arm_alg_class(
#                 arm_policy, device=self.device, **self.arm_alg_cfg)

#             if self.empirical_normalization:
#                 self.leg_obs_normalizer = EmpiricalNormalization(shape=[leg_num_obs], until=1.0e8).to(self.device)
#                 self.leg_privileged_obs_normalizer = EmpiricalNormalization(shape=[leg_num_critic_obs], until=1.0e8).to(
#                     self.device)
#                 self.arm_obs_normalizer = EmpiricalNormalization(shape=[arm_num_obs], until=1.0e8).to(self.device)
#                 self.arm_privileged_obs_normalizer = EmpiricalNormalization(shape=[arm_num_critic_obs], until=1.0e8).to(
#                     self.device
#                 )
#             else:
#                 self.leg_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
#                 self.leg_privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
#                 self.arm_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
#                 self.arm_privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization


#             self.arm_alg.init_storage(
#                 self.env.num_envs,
#                 self.num_steps_per_env,
#                 [arm_num_obs],
#                 [leg_num_obs],
#                 [arm_num_critic_obs],
#                 [self.env.num_arm_actions],
#             )


#         elif self.options == "all":

#             leg_policy_class = eval(self.leg_policy_cfg.pop("class_name"))
#             leg_policy: ActorCritic = leg_policy_class(
#                 leg_num_obs, leg_num_critic_obs, leg_feature, arm_feature, critic_leg_feature, critic_arm_feature, leg_num_actions,  **self.leg_policy_cfg
#             ).to(self.device)

#             arm_policy_class = eval(self.arm_policy_cfg.pop("class_name"))
#             arm_policy: ActorCritic = arm_policy_class(
#                 arm_num_obs, arm_num_critic_obs, arm_feature, leg_feature, critic_arm_feature, critic_leg_feature, arm_num_actions,  **self.arm_policy_cfg
#             ).to(self.device)

#             leg_alg_class = eval(self.leg_alg_cfg.pop("class_name"))
#             print("leg_alg_cfg", self.leg_alg_cfg)
#             self.leg_alg: PPO  = leg_alg_class(
#                 leg_policy, device=self.device, **self.leg_alg_cfg)

#             arm_alg_class = eval(self.arm_alg_cfg.pop("class_name"))
#             self.arm_alg: PPO  = arm_alg_class(
#                 arm_policy, device=self.device, **self.arm_alg_cfg)

#             if self.empirical_normalization:
#                 self.leg_obs_normalizer = EmpiricalNormalization(shape=[leg_num_obs], until=1.0e8).to(self.device)
#                 self.leg_privileged_obs_normalizer = EmpiricalNormalization(shape=[leg_num_critic_obs], until=1.0e8).to(
#                     self.device)
#                 self.arm_obs_normalizer = EmpiricalNormalization(shape=[arm_num_obs], until=1.0e8).to(self.device)
#                 self.arm_privileged_obs_normalizer = EmpiricalNormalization(shape=[arm_num_critic_obs], until=1.0e8).to(
#                     self.device
#                 )

#             else:
#                 self.leg_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
#                 self.leg_privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
#                 self.arm_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
#                 self.arm_privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization

#             # init storage and model
#             self.leg_alg.init_storage(
#                 self.env.num_envs,
#                 self.num_steps_per_env,
#                 [leg_num_obs],
#                 [arm_num_obs],
#                 [leg_num_critic_obs],
#                 [arm_num_critic_obs],
#                 [self.env.num_leg_actions],
#             )

#             self.arm_alg.init_storage(
#                 self.env.num_envs,
#                 self.num_steps_per_env,
#                 [arm_num_obs],
#                 [leg_num_obs],
#                 [arm_num_critic_obs],
#                 [leg_num_critic_obs],
#                 [self.env.num_arm_actions],
#             )

#         else:
#             raise ValueError(f"Wrong options: {self.options}.")

#         # Decide whether to disable logging
#         # We only log from the process with rank 0 (main process)

#         self.is_distributed = False
#         self.disable_logs = self.is_distributed 
#         # Logging
#         self.log_dir = log_dir
#         self.writer = None
#         self.tot_timesteps = 0
#         self.tot_time = 0
#         self.current_learning_iteration = 0
#         self.git_status_repos = [local_rsl_rl.__file__]

#     def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
#         # initialize writer
#         if self.log_dir is not None and self.writer is None and not self.disable_logs:
#             # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
#             self.logger_type = self.cfg.get("logger", "tensorboard")
#             self.logger_type = self.logger_type.lower()

#             if self.logger_type == "neptune":
#                 from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

#                 self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
#                 self.writer.log_config(self.env.cfg, self.cfg, self.leg_alg_cfg, self.leg_policy_cfg)
#             elif self.logger_type == "wandb":
#                 from rsl_rl.utils.wandb_utils import WandbSummaryWriter

#                 self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
#                 self.writer.log_config(self.env.cfg, self.cfg, self.leg_alg_cfg, self.leg_policy_cfg)
#             elif self.logger_type == "tensorboard":
#                 from torch.utils.tensorboard import SummaryWriter

#                 self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
#             else:
#                 raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

#         # randomize initial episode lengths (for exploration)
#         if init_at_random_ep_len:
#             self.env.episode_length_buf = torch.randint_like(
#                 self.env.episode_length_buf, high=int(self.env.max_episode_length)
#             )

#         # start learning
#         leg_obs, arm_obs, leg_critic_obs, arm_critic_obs= self.env.get_observations()

#         leg_obs, arm_obs, leg_critic_obs, arm_critic_obs = leg_obs.to(self.device), arm_obs.to(self.device), leg_critic_obs.to(self.device), arm_critic_obs.to(self.device)
#         self.train_mode()  # switch to train mode (for dropout for example)

#         ep_infos = []
#         # Book keeping
#         leg_rewbuffer = deque(maxlen=100)
#         leg_lenbuffer = deque(maxlen=100)
#         leg_cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
#         leg_cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

#         # Book keeping
#         arm_rewbuffer = deque(maxlen=100)
#         arm_lenbuffer = deque(maxlen=100)
#         arm_cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
#         arm_cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

#         leg_actions = torch.zeros(self.env.num_envs, 12 , device=self.device)
#         arm_actions = torch.zeros(self.env.num_envs, 6 , device=self.device)

#         # Start training
#         start_iter = self.current_learning_iteration
#         tot_iter = start_iter + num_learning_iterations
#         for it in range(start_iter, tot_iter):
#             start = time.time()
           
#             # Rollout
#             with torch.inference_mode():
#                 for _ in range(self.num_steps_per_env):
                    
#                     if self.options == "leg":
#                         leg_actions = self.leg_alg.act(leg_obs, arm_obs, leg_critic_obs )
#                         actions = torch.cat([leg_actions, arm_actions], dim = -1)

#                         # Step the environment
#                         leg_obs, arm_obs, leg_critic_obs, _, rewards, _, dones, infos = self.env.step(actions.to(self.env.device))
                        
#                         # Move to device
#                         leg_obs, arm_obs, leg_critic_obs, = leg_obs.to(self.device), arm_obs.to(self.device), leg_critic_obs.to(self.device)
#                         rewards,  dones =  rewards.to(self.device), dones.to(self.device)
                        
#                         # perform normalization
#                         leg_obs, leg_critic_obs= self.leg_obs_normalizer(leg_obs),  self.leg_privileged_obs_normalizer(leg_critic_obs)
                    
#                         # process the step
#                         self.leg_alg.process_env_step(rewards,  dones, infos)

#                     elif self.options == "arm":

#                         arm_actions = self.arm_alg.act(arm_obs,leg_obs, arm_critic_obs)
#                         # arm_actions *= 0.0

#                         actions = torch.cat([leg_actions, arm_actions], dim = -1)
#                         # Step the environment
#                         leg_obs, arm_obs, _, arm_critic_obs, _, arm_rewards, dones, infos = self.env.step(actions.to(self.env.device))

#                         # Move to device
#                         arm_obs, leg_obs, arm_critic_obs = arm_obs.to(self.device), leg_obs.to(self.device), arm_critic_obs.to(self.device)
#                         arm_rewards, dones = arm_rewards.to(self.device), dones.to(self.device)

#                         # perform normalization 
#                         arm_obs, arm_critic_obs = self.arm_obs_normalizer(arm_obs), self.arm_privileged_obs_normalizer(arm_critic_obs) 

#                         # process the step
#                         self.arm_alg.process_env_step(arm_rewards, dones, infos)

#                     elif self.options == "all":
   
#                         leg_actions = self.leg_alg.act(leg_obs, arm_obs, leg_critic_obs, arm_critic_obs )
#                         arm_actions = self.arm_alg.act(arm_obs, leg_obs, arm_critic_obs, leg_critic_obs )
                        
#                         # arm_actions *= 0.0
#                         actions = torch.cat([leg_actions, arm_actions], dim = -1)

#                         # Step the environment
#                         leg_obs, arm_obs, leg_critic_obs, arm_critic_obs, rewards, arm_rewards, dones, infos = self.env.step(actions.to(self.env.device))
#                         # rewards = torch.clamp(rewards, min=-10.0)
#                         # arm_rewards = torch.clamp(arm_rewards, min=-10.0)
#                         # Move to device
#                         leg_obs, arm_obs, leg_critic_obs, arm_critic_obs = leg_obs.to(self.device), arm_obs.to(self.device), leg_critic_obs.to(self.device), arm_critic_obs.to(self.device)
#                         rewards, arm_rewards, dones =  rewards.to(self.device), arm_rewards.to(self.device), dones.to(self.device)
                        
#                         # perform normalization
#                         leg_obs, arm_obs, leg_critic_obs, arm_critic_obs = self.leg_obs_normalizer(leg_obs), self.arm_obs_normalizer(arm_obs), self.leg_privileged_obs_normalizer(leg_critic_obs), self.arm_privileged_obs_normalizer(arm_critic_obs) 
                    
#                         # process the step
#                         self.leg_alg.process_env_step(rewards,  dones, infos)
#                         self.arm_alg.process_env_step(arm_rewards, dones, infos)

#                     # book keeping
#                     if self.log_dir is not None:
#                         if "episode" in infos:
#                             ep_infos.append(infos["episode"])

#                         elif "log" in infos:
#                             ep_infos.append(infos["log"])
#                         # Update rewards
#                         if self.options == "leg":
#                             leg_cur_reward_sum += rewards

#                             # Update episode length
#                             leg_cur_episode_length += 1
#                             # Clear data for completed episodes
#                             # -- common
#                             new_ids = (dones > 0).nonzero(as_tuple=False)

#                             leg_rewbuffer.extend(leg_cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
#                             leg_lenbuffer.extend(leg_cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
#                             leg_cur_reward_sum[new_ids] = 0
#                             leg_cur_episode_length[new_ids] = 0

#                         elif self.options == "arm":
#                             arm_cur_reward_sum += arm_rewards

#                             # Update episode length
#                             arm_cur_episode_length += 1
#                             # Clear data for completed episodes
#                             # -- common
#                             new_ids = (dones > 0).nonzero(as_tuple=False)

#                             arm_rewbuffer.extend(arm_cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
#                             arm_lenbuffer.extend(arm_cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
#                             arm_cur_reward_sum[new_ids] = 0
#                             arm_cur_episode_length[new_ids] = 0

#                         elif self.options == "all":

#                             leg_cur_reward_sum += rewards
#                             arm_cur_reward_sum += arm_rewards

#                             # Update episode length
#                             leg_cur_episode_length += 1
#                             arm_cur_episode_length += 1
#                             # Clear data for completed episodes
#                             # -- common
#                             new_ids = (dones > 0).nonzero(as_tuple=False)

#                             leg_rewbuffer.extend(leg_cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
#                             leg_lenbuffer.extend(leg_cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
#                             leg_cur_reward_sum[new_ids] = 0
#                             leg_cur_episode_length[new_ids] = 0

#                             arm_rewbuffer.extend(arm_cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
#                             arm_lenbuffer.extend(arm_cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
#                             arm_cur_reward_sum[new_ids] = 0
#                             arm_cur_episode_length[new_ids] = 0

#                 stop = time.time()
#                 collection_time = stop - start
#                 start = stop

#                 # compute returns
#                 if self.options == "leg":
#                     self.leg_alg.compute_returns(leg_critic_obs)

#                 elif self.options == "arm":
#                     self.arm_alg.compute_returns(arm_critic_obs)

#                 elif self.options == "all":
#                     self.leg_alg.compute_returns(leg_critic_obs, arm_critic_obs)
#                     self.arm_alg.compute_returns(arm_critic_obs, leg_critic_obs)

#             # update policy
#             if self.options == "leg":
#                 leg_loss_dict = self.leg_alg.update()
#             elif self.options == "arm":
#                 arm_loss_dict = self.arm_alg.update()
#             elif self.options == "all":
#                 leg_loss_dict = self.leg_alg.update()
#                 arm_loss_dict = self.arm_alg.update()

#             stop = time.time()
#             learn_time = stop - start
#             self.current_learning_iteration = it
#             # log info
#             if self.log_dir is not None and not self.disable_logs:
#                 # Log information
#                 self.log(locals())
#                 # Save model
#                 if it % self.save_interval == 0:
#                     if self.options == "leg":
#                         self.leg_save(os.path.join(self.log_dir, f"Leg_{it}.pt"))
#                     elif self.options == "arm":
#                         self.arm_save(os.path.join(self.log_dir, f"Arm_{it}.pt"))
#                     elif self.options == "all":
#                         self.leg_save(os.path.join(self.log_dir, f"Leg_{it}.pt"))
#                         self.arm_save(os.path.join(self.log_dir, f"Arm_{it}.pt"))

#             # Clear episode infos
#             ep_infos.clear()

#             # Save code state
#             if it == start_iter and not self.disable_logs:
#                 # obtain all the diff files
#                 git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
#                 # if possible store them to wandb
#                 if self.logger_type in ["wandb", "neptune"] and git_file_paths:
#                     for path in git_file_paths:
#                         self.writer.save_file(path)

#         # Save the final model after training
#         if self.log_dir is not None and not self.disable_logs:
#             if self.options == "leg":
#                 self.leg_save(os.path.join(self.log_dir, f"Leg_{self.current_learning_iteration}.pt"))
#             elif self.options == "arm":
#                 self.arm_save(os.path.join(self.log_dir, f"Arm_{self.current_learning_iteration}.pt"))
#             elif self.options == "all":
#                 self.leg_save(os.path.join(self.log_dir, f"Leg_{self.current_learning_iteration}.pt"))
#                 self.arm_save(os.path.join(self.log_dir, f"Arm_{self.current_learning_iteration}.pt"))

#     def log(self, locs: dict, width: int = 80, pad: int = 35):
#         # Compute the collection size
#         collection_size = self.num_steps_per_env * self.env.num_envs 
#         # Update total time-steps and time
#         self.tot_timesteps += collection_size
#         self.tot_time += locs["collection_time"] + locs["learn_time"]
#         iteration_time = locs["collection_time"] + locs["learn_time"]

#         # -- Episode info
#         ep_string = ""
#         if locs["ep_infos"]:
#             for key in locs["ep_infos"][0]:
#                 infotensor = torch.tensor([], device=self.device)
#                 for ep_info in locs["ep_infos"]:
#                     # handle scalar and zero dimensional tensor infos
#                     if key not in ep_info:
#                         continue
#                     if not isinstance(ep_info[key], torch.Tensor):
#                         ep_info[key] = torch.Tensor([ep_info[key]])
#                     if len(ep_info[key].shape) == 0:
#                         ep_info[key] = ep_info[key].unsqueeze(0)
#                     infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
#                 value = torch.mean(infotensor)
#                 # log to logger and terminal
#                 if "/" in key:
#                     self.writer.add_scalar(key, value, locs["it"])
#                     ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
#                 else:
#                     self.writer.add_scalar("Episode/" + key, value, locs["it"])
#                     ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

#         if self.options == "leg":

#             leg_mean_std = self.leg_alg.policy.action_std.mean()

#             fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

#             # -- Losses
#             for key, value in locs["leg_loss_dict"].items():
#                 self.writer.add_scalar(f"Loss/{key}", value, locs["it"])


#             self.writer.add_scalar("Loss/leg_learning_rate", self.leg_alg.learning_rate, locs["it"])

#             # -- Policy
#             self.writer.add_scalar("Policy/leg_mean_noise_std", leg_mean_std.item(), locs["it"])

#             # -- Performance
#             self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
#             self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
#             self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

#             # -- Training
#             if len(locs["leg_rewbuffer"]) > 0:
#                 # separate logging for intrinsic and extrinsic rewards

#                 # everything else
#                 self.writer.add_scalar("Train/leg/mean_reward", statistics.mean(locs["leg_rewbuffer"]), locs["it"])
#                 self.writer.add_scalar("Train/leg/mean_episode_length", statistics.mean(locs["leg_lenbuffer"]), locs["it"])
#                 if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
#                     self.writer.add_scalar("Train/leg/mean_reward/time", statistics.mean(locs["leg_rewbuffer"]), self.tot_time)
#                     self.writer.add_scalar(
#                         "Train/leg/mean_episode_length/time", statistics.mean(locs["leg_lenbuffer"]), self.tot_time
#                     )

#             str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

#             if len(locs["leg_rewbuffer"]) > 0:
#                 log_string = (
#                     f"""{'#' * width}\n"""
#                     f"""{str.center(width, ' ')}\n\n"""
#                     f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
#                         'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
#                     f"""{'leg Mean action noise std:':>{pad}} {leg_mean_std.item():.2f}\n"""
#                 )
#                 # -- Losses
#                 for key, value in locs["leg_loss_dict"].items():
#                     log_string += f"""{f'Leg Mean {key} loss:':>{pad}} {value:.4f}\n"""
#                 # -- Rewards

                
#                 log_string += f"""{'leg Mean reward:':>{pad}} {statistics.mean(locs['leg_rewbuffer']):.2f}\n"""
#                 # -- episode info
#                 log_string += f"""{'leg Mean episode length:':>{pad}} {statistics.mean(locs['leg_lenbuffer']):.2f}\n"""
#             else:
#                 log_string = (
#                     f"""{'#' * width}\n"""
#                     f"""{str.center(width, ' ')}\n\n"""
#                     f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
#                         'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
#                     f"""{'leg Mean action noise std:':>{pad}} {leg_mean_std.item():.2f}\n"""
#                 )
#                 for key, value in locs["leg_loss_dict"].items():
#                     log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

#             log_string += ep_string
#             log_string += (
#                 f"""{'-' * width}\n"""
#                 f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
#                 f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
#                 f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
#                 f"""{'ETA:':>{pad}} {time.strftime(
#                     "%H:%M:%S",
#                     time.gmtime(
#                         self.tot_time / (locs['it'] - locs['start_iter'] + 1)
#                         * (locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])
#                     )
#                 )}\n"""
#             )
#             print(log_string)


#         elif self.options == "arm":

#             arm_mean_std = self.arm_alg.policy.action_std.mean()

#             fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

#             # -- Losses

#             for key, value in locs["arm_loss_dict"].items():
#                 self.writer.add_scalar(f"Loss/{key}", value, locs["it"])

#             self.writer.add_scalar("Loss/arm_learning_rate", self.arm_alg.learning_rate, locs["it"])

#             # -- Policy
#             self.writer.add_scalar("Policy/arm_mean_noise_std", arm_mean_std.item(), locs["it"])


#             # -- Performance
#             self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
#             self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
#             self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

#             # -- Training

#             if len(locs["arm_rewbuffer"]) > 0:
#                 # separate logging for intrinsic and extrinsic rewards

#                 # everything else
#                 self.writer.add_scalar("Train/arm/mean_reward", statistics.mean(locs["arm_rewbuffer"]), locs["it"])
#                 self.writer.add_scalar("Train/arm/mean_episode_length", statistics.mean(locs["arm_lenbuffer"]), locs["it"])
#                 if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
#                     self.writer.add_scalar("Train/arm/mean_reward/time", statistics.mean(locs["arm_rewbuffer"]), self.tot_time)
#                     self.writer.add_scalar(
#                         "Train/arm/mean_episode_length/time", statistics.mean(locs["arm_lenbuffer"]), self.tot_time
#                     )


#             str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "


#             if len(locs["arm_rewbuffer"]) > 0:
#                 log_string = (
#                     f"""{'#' * width}\n"""
#                     f"""{str.center(width, ' ')}\n\n"""
#                     f"""{'arm Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
#                         'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
#                     f"""{'arm Mean action noise std:':>{pad}} {arm_mean_std.item():.2f}\n"""
#                 )
#                 # -- Losses
#                 for key, value in locs["arm_loss_dict"].items():
#                     log_string += f"""{f'arm Mean {key} loss:':>{pad}} {value:.4f}\n"""
#                 # -- Rewards

#                 log_string += f"""{'arm Mean reward:':>{pad}} {statistics.mean(locs['arm_rewbuffer']):.2f}\n"""
#                 # -- episode info
#                 log_string += f"""{'arm Mean episode length:':>{pad}} {statistics.mean(locs['arm_lenbuffer']):.2f}\n"""
#             else:
#                 log_string = (
#                     # f"""{'#' * width}\n"""
#                     # f"""{str.center(width, ' ')}\n\n"""
#                     # f"""{'arm Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
#                     #     'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
#                     f"""{'arm Mean action noise std:':>{pad}} {arm_mean_std.item():.2f}\n"""
#                 )
#                 for key, value in locs["arm_loss_dict"].items():
#                     log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""


#             log_string += ep_string
#             log_string += (
#                 f"""{'-' * width}\n"""
#                 f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
#                 f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
#                 f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
#                 f"""{'ETA:':>{pad}} {time.strftime(
#                     "%H:%M:%S",
#                     time.gmtime(
#                         self.tot_time / (locs['it'] - locs['start_iter'] + 1)
#                         * (locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])
#                     )
#                 )}\n"""
#             )
#             print(log_string)


#         elif self.options == "all":

#             leg_mean_std = self.leg_alg.policy.action_std.mean()
#             arm_mean_std = self.arm_alg.policy.action_std.mean()

#             fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

#             # -- Losses
#             for key, value in locs["leg_loss_dict"].items():
#                 self.writer.add_scalar(f"Loss/Leg_{key}", value, locs["it"])
#             for key, value in locs["arm_loss_dict"].items():
#                 self.writer.add_scalar(f"Loss/Arm_{key}", value, locs["it"])

#             self.writer.add_scalar("Loss/leg_learning_rate", self.leg_alg.learning_rate, locs["it"])
#             self.writer.add_scalar("Loss/arm_learning_rate", self.arm_alg.learning_rate, locs["it"])

#             # -- Policy
#             self.writer.add_scalar("Policy/leg_mean_noise_std", leg_mean_std.item(), locs["it"])
#             self.writer.add_scalar("Policy/arm_mean_noise_std", arm_mean_std.item(), locs["it"])


#             # -- Performance
#             self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
#             self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
#             self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

#             # -- Training
#             if len(locs["leg_rewbuffer"]) > 0:
#                 # separate logging for intrinsic and extrinsic rewards

#                 # everything else
#                 self.writer.add_scalar("Train/leg/mean_reward", statistics.mean(locs["leg_rewbuffer"]), locs["it"])
#                 self.writer.add_scalar("Train/leg/mean_episode_length", statistics.mean(locs["leg_lenbuffer"]), locs["it"])
#                 if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
#                     self.writer.add_scalar("Train/leg/mean_reward/time", statistics.mean(locs["leg_rewbuffer"]), self.tot_time)
#                     self.writer.add_scalar(
#                         "Train/leg/mean_episode_length/time", statistics.mean(locs["leg_lenbuffer"]), self.tot_time
#                     )

#             if len(locs["arm_rewbuffer"]) > 0:
#                 # separate logging for intrinsic and extrinsic rewards

#                 # everything else
#                 self.writer.add_scalar("Train/arm/mean_reward", statistics.mean(locs["arm_rewbuffer"]), locs["it"])
#                 self.writer.add_scalar("Train/arm/mean_episode_length", statistics.mean(locs["arm_lenbuffer"]), locs["it"])
#                 if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
#                     self.writer.add_scalar("Train/arm/mean_reward/time", statistics.mean(locs["arm_rewbuffer"]), self.tot_time)
#                     self.writer.add_scalar(
#                         "Train/arm/mean_episode_length/time", statistics.mean(locs["arm_lenbuffer"]), self.tot_time
#                     )


#             str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "



#             if len(locs["leg_rewbuffer"]) > 0:
#                 log_string = (
#                     f"""{'#' * width}\n"""
#                     f"""{str.center(width, ' ')}\n\n"""
#                     f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
#                         'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
#                     f"""{'leg Mean action noise std:':>{pad}} {leg_mean_std.item():.2f}\n"""
#                 )
#                 # -- Losses
#                 for key, value in locs["leg_loss_dict"].items():
#                     log_string += f"""{f'Leg Mean {key} loss:':>{pad}} {value:.4f}\n"""
#                 # -- Rewards

                
#                 log_string += f"""{'leg Mean reward:':>{pad}} {statistics.mean(locs['leg_rewbuffer']):.2f}\n"""
#                 # -- episode info
#                 log_string += f"""{'leg Mean episode length:':>{pad}} {statistics.mean(locs['leg_lenbuffer']):.2f}\n"""


#                 if len(locs["arm_rewbuffer"]) > 0:
#                     log_string += (
#                         f"""{'arm Mean action noise std:':>{pad}} {arm_mean_std.item():.2f}\n"""
#                     )
#                     # -- Losses
#                     for key, value in locs["arm_loss_dict"].items():
#                         log_string += f"""{f'arm Mean {key} loss:':>{pad}} {value:.4f}\n"""
#                     # -- Rewards

#                     log_string += f"""{'arm Mean reward:':>{pad}} {statistics.mean(locs['arm_rewbuffer']):.2f}\n"""
#                     # -- episode info
#                     log_string += f"""{'arm Mean episode length:':>{pad}} {statistics.mean(locs['arm_lenbuffer']):.2f}\n"""
#                 else:
#                     log_string += (
#                         f"""{'arm Mean action noise std:':>{pad}} {arm_mean_std.item():.2f}\n"""
#                     )
#                     for key, value in locs["arm_loss_dict"].items():
#                         log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

#             else:
#                 log_string = (
#                     f"""{'#' * width}\n"""
#                     f"""{str.center(width, ' ')}\n\n"""
#                     f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
#                         'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
#                     f"""{'leg Mean action noise std:':>{pad}} {leg_mean_std.item():.2f}\n"""
#                 )
#                 for key, value in locs["leg_loss_dict"].items():
#                     log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""


#                 if len(locs["arm_rewbuffer"]) > 0:
#                     log_string += (
#                         f"""{'arm Mean action noise std:':>{pad}} {arm_mean_std.item():.2f}\n"""
#                     )
#                     # -- Losses
#                     for key, value in locs["arm_loss_dict"].items():
#                         log_string += f"""{f'arm Mean {key} loss:':>{pad}} {value:.4f}\n"""
#                     # -- Rewards

#                     log_string += f"""{'arm Mean reward:':>{pad}} {statistics.mean(locs['arm_rewbuffer']):.2f}\n"""
#                     # -- episode info
#                     log_string += f"""{'arm Mean episode length:':>{pad}} {statistics.mean(locs['arm_lenbuffer']):.2f}\n"""
#                 else:
#                     log_string += (

#                         f"""{'arm Mean action noise std:':>{pad}} {arm_mean_std.item():.2f}\n"""
#                     )
#                     for key, value in locs["arm_loss_dict"].items():
#                         log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

#             log_string += ep_string
#             log_string += (
#                 f"""{'-' * width}\n"""
#                 f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
#                 f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
#                 f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
#                 f"""{'ETA:':>{pad}} {time.strftime(
#                     "%H:%M:%S",
#                     time.gmtime(
#                         self.tot_time / (locs['it'] - locs['start_iter'] + 1)
#                         * (locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])
#                     )
#                 )}\n"""
#             )
#             print(log_string)

#     def load_pretrained_mlp_weights(self, leg_mlp_path: str, arm_mlp_path: str = None):
#         """专门加载预训练MLP权重的方法"""
#         print("加载预训练MLP权重...")
        
#         # 加载腿部MLP权重
#         # print("leg_mlp_path",leg_mlp_path)
#         leg_weights = torch.load(leg_mlp_path)
#         current_state_dict = self.leg_alg.policy.state_dict()
#         # print("current_state_dict",current_state_dict)
#         # 提取并更新MLP权重
#         mlp_weights = {}
#         for key, value in leg_weights["model_state_dict"].items():
#             print("key",key)
#             # print("value", value.shape)
#             if "actor.actor_leg_mlp" in key:
#                 mlp_weights[key] = value
#                 print("success")
#         # print("mlp_weight",mlp_weights)
#         current_state_dict.update(mlp_weights)
#         self.leg_alg.policy.load_state_dict(current_state_dict)
#         print("腿部预训练MLP权重加载完成")
        
#         # 如果有臂部权重，也加载
#         if arm_mlp_path and hasattr(self, 'arm_alg'):
#             arm_weights = torch.load(arm_mlp_path)
#             arm_current_state_dict = self.arm_alg.policy.state_dict()
            
#             arm_mlp_weights = {}
#             for key, value in arm_weights["model_state_dict"].items():
#                 if "actor.actor_arm_mlp" in key:
#                     arm_mlp_weights[key] = value
            
#             arm_current_state_dict.update(arm_mlp_weights)
#             self.arm_alg.policy.load_state_dict(arm_current_state_dict)
#             print("臂部预训练MLP权重加载完成")


#     def leg_save(self, path: str, infos=None):
#         # -- Save model
#         saved_dict = {
#             "model_state_dict": self.leg_alg.policy.state_dict(),
#             "optimizer_state_dict": self.leg_alg.optimizer.state_dict(),
#             "iter": self.current_learning_iteration,
#             "infos": infos,
#         }
#         # -- Save observation normalizer if used
#         if self.empirical_normalization:
#             saved_dict["obs_norm_state_dict"] = self.leg_obs_normalizer.state_dict()
#             saved_dict["attn_obs_norm_state_dict"] = self.arm_obs_normalizer.state_dict()
#             saved_dict["privileged_obs_norm_state_dict"] = self.leg_privileged_obs_normalizer.state_dict()
#         # save model
#         torch.save(saved_dict, path)
#         # upload model to external logging service
#         if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
#             self.writer.save_model(path, self.current_learning_iteration)

#     def leg_load(self, path: str, load_optimizer: bool = True):
#         loaded_dict = torch.load(path, weights_only=False)
#         # -- Load model
#         resumed_training = self.leg_alg.policy.load_state_dict(loaded_dict["model_state_dict"])
#         # -- Load observation normalizer if used
#         if self.empirical_normalization:
#             if resumed_training:
#                 # if a previous training is resumed, the actor/student normalizer is loaded for the actor/student
#                 # and the critic/teacher normalizer is loaded for the critic/teacher
#                 self.leg_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
#                 self.arm_obs_normalizer.load_state_dict(loaded_dict["attn_obs_norm_state_dict"])
#                 self.leg_privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
#             else:
#                 # if the training is not resumed but a model is loaded, this run must be distillation training following
#                 # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
#                 # is not loaded, as the observation space could differ from the previous rl training.
#                 self.leg_privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
#         # -- load optimizer if used
#         if load_optimizer and resumed_training:
#             # -- algorithm optimizer
#             self.leg_alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
#         # -- load current learning iteration
#         if resumed_training:
#             self.current_learning_iteration = loaded_dict["iter"]
#         return loaded_dict["infos"]




#     def arm_save(self, path: str, infos=None):
#         # -- Save model
#         saved_dict = {
#             "model_state_dict": self.arm_alg.policy.state_dict(),
#             "optimizer_state_dict": self.arm_alg.optimizer.state_dict(),
#             "iter": self.current_learning_iteration,
#             "infos": infos,
#         }

#         # -- Save observation normalizer if used
#         if self.empirical_normalization:
#             saved_dict["obs_norm_state_dict"] = self.arm_obs_normalizer.state_dict()
#             saved_dict["attn_obs_norm_state_dict"] = self.leg_obs_normalizer.state_dict()

#             saved_dict["privileged_obs_norm_state_dict"] = self.arm_privileged_obs_normalizer.state_dict()

#         # save model
#         torch.save(saved_dict, path)

#         # upload model to external logging service
#         if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
#             self.writer.save_model(path, self.current_learning_iteration)

#     def arm_load(self, path: str, load_optimizer: bool = True):
#         loaded_dict = torch.load(path, weights_only=False)
#         # -- Load model
#         resumed_training = self.arm_alg.policy.load_state_dict(loaded_dict["model_state_dict"])

#         # -- Load observation normalizer if used
#         if self.empirical_normalization:
#             if resumed_training:
#                 # if a previous training is resumed, the actor/student normalizer is loaded for the actor/student
#                 # and the critic/teacher normalizer is loaded for the critic/teacher
#                 self.arm_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
#                 self.leg_obs_normalizer.load_state_dict(loaded_dict["attn_obs_norm_state_dict"])

#                 self.arm_privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
#             else:
#                 # if the training is not resumed but a model is loaded, this run must be distillation training following
#                 # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
#                 # is not loaded, as the observation space could differ from the previous rl training.
#                 self.arm_privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                
#         # -- load optimizer if used
#         if load_optimizer and resumed_training:
#             # -- algorithm optimizer
#             self.arm_alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])

#         # -- load current learning iteration
#         if resumed_training:
#             self.current_learning_iteration = loaded_dict["iter"]
#         return loaded_dict["infos"]



#     def leg_get_inference_policy(self,  device=None):
#         self.eval_mode()  # switch to evaluation mode (dropout for example)
#         if device is not None:
#             self.leg_alg.policy.to(device)

#         leg_policy = self.leg_alg.policy.act_inference

#         if self.cfg["empirical_normalization"]:
#             if device is not None:
#                 self.leg_obs_normalizer.to(device)
#                 self.arm_obs_normalizer.to(device)
#             leg_policy = lambda x, y: self.leg_alg.policy.act_inference(self.leg_obs_normalizer(x), self.arm_obs_normalizer(y))  # noqa: E731

#         return leg_policy

#     def arm_get_inference_policy(self,  device=None):
#         self.eval_mode()  # switch to evaluation mode (dropout for example)
#         if device is not None:
#             self.arm_alg.policy.to(device)
#         arm_policy = self.arm_alg.policy.act_inference

#         if self.cfg["empirical_normalization"]:
#             if device is not None:
#                 self.arm_obs_normalizer.to(device)
#                 self.leg_obs_normalizer.to(device)

#             arm_policy = lambda x, y: self.arm_alg.policy.act_inference(self.arm_obs_normalizer(x), self.leg_obs_normalizer(y))  # noqa: E731

#         return arm_policy

#     def train_mode(self):
#         if self.options == "leg":
#             self.leg_alg.policy.actor.train()
#         elif self.options == "arm":
#             self.arm_alg.policy.actor.train()
#         elif self.options == "all":
#             self.leg_alg.policy.actor.train()
#             self.arm_alg.policy.actor.train()


#     def eval_mode(self):
#         if self.options == "leg":
#             self.leg_alg.policy.eval()
#         elif self.options == "arm":
#             self.arm_alg.policy.eval()
#         elif self.options == "all":
#             self.leg_alg.policy.eval()
#             self.arm_alg.policy.eval()

#     def add_git_repo_to_log(self, repo_file_path):
#         self.git_status_repos.append(repo_file_path)

