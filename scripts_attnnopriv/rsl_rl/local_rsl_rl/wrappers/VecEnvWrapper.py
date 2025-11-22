# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym
import torch
from rsl_rl.env import VecEnv
from Go2Piper_Attention.env.manager_env import ManagerRLEnv 
from isaaclab.envs import DirectRLEnv
import numpy as np

class RslRlVecEnvWrapper(VecEnv):
    """Wraps around Isaac Lab environment for RSL-RL library

    To use asymmetric actor-critic, the environment instance must have the attributes :attr:`num_privileged_obs` (int).
    This is used by the learning agent to allocate buffers in the trajectory memory. Additionally, the returned
    observations should have the key "critic" which corresponds to the privileged observations. Since this is
    optional for some environments, the wrapper checks if these attributes exist. If they don't then the wrapper
    defaults to zero as number of privileged observations.

    .. caution::

        This class must be the last wrapper in the wrapper chain. This is because the wrapper does not follow
        the :class:`gym.Wrapper` interface. Any subsequent wrappers will need to be modified to work with this
        wrapper.

    Reference:
        https://github.com/leggedrobotics/rsl_rl/blob/master/rsl_rl/env/vec_env.py
    """

    def __init__(self, env: ManagerRLEnv | DirectRLEnv, clip_actions: float | None = None):
        """Initializes the wrapper.

        Note:
            The wrapper calls :meth:`reset` at the start since the RSL-RL runner does not call reset.

        Args:
            env: The environment to wrap around.
            clip_actions: The clipping value for actions. If ``None``, then no clipping is done.

        Raises:
            ValueError: When the environment is not an instance of :class:`ManagerRLEnv` or :class:`DirectRLEnv`.
        """
        # check that input is valid
        if not isinstance(env.unwrapped, ManagerRLEnv) and not isinstance(env.unwrapped, DirectRLEnv):
            raise ValueError(
                "The environment must be inherited from ManagerRLEnv or DirectRLEnv. Environment type:"
                f" {type(env)}"
            )
        # initialize the wrapper
        self.env = env
        self.clip_actions = clip_actions

        # store information required by wrapper
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length

        self.num_actions = 2 # composer actions
        # # obtain dimensions of the environment
        # if hasattr(self.unwrapped, "action_manager"):
        #     self.num_actions = self.unwrapped.action_manager.total_action_dim
        #     self.num_leg_actions = self.unwrapped.action_manager.action_term_dim[0]
        #     self.num_arm_actions = self.unwrapped.action_manager.action_term_dim[1]

        # else:
        #     self.num_actions = gym.spaces.flatdim(self.unwrapped.single_action_space)
        
        if hasattr(self.unwrapped, "observation_manager"):
            self.num_history = 10
            self.leg_num_obs = self.unwrapped.observation_manager.group_obs_dim["leg_policy"][0]
            self.arm_num_obs = self.unwrapped.observation_manager.group_obs_dim["arm_policy"][0]
            self.leg_total, self.leg_obs_new = self.prepare_obs(self.leg_num_obs, self.num_history, "leg_policy")
            self.composer_num_obs = self.unwrapped.observation_manager.group_obs_dim["composer_policy"][0]
            # self.composer_total, self.composer_obs_new = self.prepare_obs(self.composer_num_obs, self.num_history, "composer_policy")

        else:
            self.num_obs = gym.spaces.flatdim(self.unwrapped.single_observation_space["policy"])
        
        # -- privileged observations
        if (
            hasattr(self.unwrapped, "observation_manager")
            and ".*critic" in self.unwrapped.observation_manager.group_obs_dim
        ):
            self.leg_num_privileged_obs = self.unwrapped.observation_manager.group_obs_dim["leg_critic"][0]
            self.arm_num_privileged_obs = self.unwrapped.observation_manager.group_obs_dim["arm_critic"][0]
            self.composer_num_privileged_obs = self.unwrapped.observation_manager.group_obs_dim["composer_critic"][0]
                
        elif hasattr(self.unwrapped, "num_states") and "critic" in self.unwrapped.single_observation_space:
            self.num_privileged_obs = gym.spaces.flatdim(self.unwrapped.single_observation_space["critic"])
        else:
            self.num_privileged_obs = 0

        # modify the action space to the clip range
        self._modify_action_space()
        # reset at the start since the RSL-RL runner does not call reset
        self.env.reset()


    def __str__(self):
        """Returns the wrapper name and the :attr:`env` representation string."""
        return f"<{type(self).__name__}{self.env}>"

    def __repr__(self):
        """Returns the string representation of the wrapper."""
        return str(self)

    """
    Properties -- Gym.Wrapper
    """

    @property
    def cfg(self) -> object:
        """Returns the configuration class instance of the environment."""
        return self.unwrapped.cfg

    @property
    def render_mode(self) -> str | None:
        """Returns the :attr:`Env` :attr:`render_mode`."""
        return self.env.render_mode

    @property
    def observation_space(self) -> gym.Space:
        """Returns the :attr:`Env` :attr:`observation_space`."""
        return self.env.observation_space

    @property
    def action_space(self) -> gym.Space:
        """Returns the :attr:`Env` :attr:`action_space`."""
        return self.env.action_space

    @classmethod
    def class_name(cls) -> str:
        """Returns the class name of the wrapper."""
        return cls.__name__

    @property
    def unwrapped(self) -> ManagerRLEnv | DirectRLEnv:
        """Returns the base environment of the wrapper.

        This will be the bare :class:`gymnasium.Env` environment, underneath all layers of wrappers.
        """
        return self.env.unwrapped

    """
    Properties
    """

    # def get_observations(self) -> tuple[torch.Tensor, dict]:
    #     """Returns the current observations of the environment."""
    #     if hasattr(self.unwrapped, "observation_manager"):
    #         obs_dict = self.unwrapped.observation_manager.compute()
    #         # print("obs_dict", obs_dict)
    #         leg_obs = obs_dict["leg_policy"]
    #         arm_obs = obs_dict["arm_policy"]
    #         leg_critic_obs = obs_dict["leg_critic"]
    #         arm_critic_obs = obs_dict["arm_critic"]
    #     else:
    #         obs_dict = self.unwrapped._get_observations()

    #     # leg_obs, self.leg_obs_new = self.change_obs_order(leg_obs, self.num_history, self.leg_total, self.leg_obs_new)
    #     # arm_obs, self.arm_obs_new = self.change_obs_order(arm_obs, self.num_history, self.arm_total, self.arm_obs_new)


    #     # return obs_dict["policy"], {"observations": obs_dict}
    #     return leg_obs, arm_obs, leg_critic_obs, arm_critic_obs
    def get_observations(self) -> tuple[torch.Tensor, dict]:
        """Returns the current observations of the environment."""
        if hasattr(self.unwrapped, "observation_manager"):
            obs_dict = self.unwrapped.observation_manager.compute()
            # print("obs_dict", obs_dict)
            leg_obs = obs_dict["leg_policy"]
            arm_obs = obs_dict["arm_policy"]
            # leg_critic_obs = obs_dict["leg_critic"]
            # arm_critic_obs = obs_dict["arm_critic"]
            composer_obs = obs_dict["composer_policy"]
            composer_critic_obs = obs_dict["composer_critic"]
            
        else:
            obs_dict = self.unwrapped._get_observations()

        leg_obs, self.leg_obs_new = self.change_obs_order(leg_obs, self.num_history, self.leg_total, self.leg_obs_new)
        # composer_obs, self.composer_obs_new = self.change_obs_order(composer_obs, self.num_history, self.composer_total, self.composer_obs_new)


        # return obs_dict["policy"], {"observations": obs_dict}
        return composer_obs, composer_critic_obs, leg_obs, arm_obs
    
    def get_obs_feature(self):
        """Returns the current obs feature of the environment."""
        if hasattr(self.unwrapped, "observation_manager"):
            leg_feature_name, leg_feature_num = self.get_obs_list_length("leg_policy")
            arm_feature_name, arm_feature_num = self.get_obs_list_length("arm_policy")

            critic_leg_feature_name, critic_leg_feature_num = self.get_obs_list_length("leg_critic")
            critic_arm_feature_name, critic_arm_feature_num = self.get_obs_list_length("arm_critic")
        else:
            obs_dict = self.unwrapped._get_observations() # TODO


        leg_feature_num = [int(x) for x in leg_feature_num]
        arm_feature_num = [int(x) for x in arm_feature_num]

        critic_leg_feature_num = [int(x) for x in critic_leg_feature_num]
        critic_arm_feature_num = [int(x) for x in critic_arm_feature_num]

        # # hist
        # leg_feature_num = [int(x/self.num_history) for x in leg_feature_num]
        # arm_feature_num = [int(x/self.num_history) for x in arm_feature_num]

        return leg_feature_num, arm_feature_num, critic_leg_feature_num, critic_arm_feature_num
    

    @property
    def episode_length_buf(self) -> torch.Tensor:
        """The episode length buffer."""
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        """Set the episode length buffer.

        Note:
            This is needed to perform random initialization of episode lengths in RSL-RL.
        """
        self.unwrapped.episode_length_buf = value

    """
    Operations - MDP
    """

    def seed(self, seed: int = -1) -> int:  # noqa: D102
        return self.unwrapped.seed(seed)

    def reset(self) -> tuple[torch.Tensor, dict]:  # noqa: D102
        # reset the environment
        obs_dict, _ = self.env.reset()
        # return observations
        return obs_dict["policy"], {"observations": obs_dict}

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        # clip actions
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        # record step information
        #TODO:
        obs_dict, rew, rew_arm, rew_composer,  terminated, truncated, extras = self.env.step(actions)
        # compute dones for compatibility with RSL-RL
        dones = (terminated | truncated).to(dtype=torch.long)

        leg_obs = obs_dict["leg_policy"]
        arm_obs = obs_dict["arm_policy"]
        composer_obs = obs_dict["composer_policy"]

        leg_critic_obs = obs_dict["leg_critic"]
        arm_critic_obs = obs_dict["arm_critic"]
        composer_critic_obs = obs_dict["composer_critic"]

        extras["observations"] = obs_dict
        # move time out information to the extras dict
        # this is only needed for infinite horizon tasks
        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = truncated

        # return the step information
        # return leg_obs, arm_obs, leg_critic_obs, arm_critic_obs, rew, rew_arm, dones, extras 

        leg_obs, self.leg_obs_new = self.change_obs_order(leg_obs, self.num_history, self.leg_total, self.leg_obs_new)
        # arm_obs, self.arm_obs_new = self.change_obs_order(arm_obs, self.num_history, self.arm_total, self.arm_obs_new)
        # composer_obs, self.composer_obs_new = self.change_obs_order(composer_obs, self.num_history, self.composer_total, self.composer_obs_new)


        return leg_obs, arm_obs, composer_obs, composer_critic_obs, rew_composer, dones, extras 

    def close(self):  # noqa: D102
        return self.env.close()

    """
    Helper functions
    """

    def _modify_action_space(self):
        """Modifies the action space to the clip range."""
        if self.clip_actions is None:
            return

        # modify the action space to the clip range
        # note: this is only possible for the box action space. we need to change it in the future for other action spaces.
        self.env.unwrapped.single_action_space = gym.spaces.Box(
            low=-self.clip_actions, high=self.clip_actions, shape=(self.num_actions,)
        )
        self.env.unwrapped.action_space = gym.vector.utils.batch_space(
            self.env.unwrapped.single_action_space, self.num_envs
        )


    def get_obs_list_length(self, obs_term:str):
        """
        return the length of the observation list
        Example:
        ['policy-base_ori', 'policy-base_ang_vel', 'policy-joint_pos', 
        'policy-joint_vel', 'policy-actions', 'policy-feet_contact', 
        'policy-velocity_commands', 'policy-Go2_pose_command', 
        'policy-base_lin_vel', 'policy-projected_gravity', 'policy-mass_base', 'policy-env_friction'] 
        20, 30, 180, 180, 180, 40, 30, 30, 30, 30, 10, 10]
        """

        lst = self.unwrapped.observation_manager.get_active_iterable_terms(0)
        keys = [item[0] for item in lst]
        lengths = [len(item[1]) for item in lst]

        output_keys   = [k for k in keys   if k.startswith(obs_term)]
        output_lens   = [l for k, l in zip(keys, lengths) if k.startswith(obs_term)]

        return output_keys, output_lens 
    
    #TODO:
    def prepare_obs(self, num_obs, num_hist, obs_term:str):
        """
        Modify the order of observations containing historical information for easier network reading. Try to avoid modifications if possible!

        Args:
            total(num_hist, num_prop): Indices of the modified observation order
            obs_new(num_envs, num_prop * num_hist): Modified observation order indices corresponding to the observations
        
        Notes:
            Try to avoid modifications if possible!

        Example:
            In step, the original observation follows right-to-left order, after modification it becomes left-to-right

            For example, the original observation is:
                obs = ang_vel(3) * 10(num_hist) + joint_pos(18) * 10(num_hist) + joint_vel(18) * 10(num_hist)
            After step, the observation (obs) becomes structured as follows:
                obs_old = ang_vel_timestep_10 -> ang_vel_timestep_1, joint_pos_timestep_10 -> joint_pos_timestep_1, joint_vel_timestep_10 -> joint_vel_timestep_1
            We need to modify the observation order to:
                obs_new = ang_vel_timestep_1, joint_pos_timestep_1, joint_vel_timestep_1 -> ang_vel_timestep_10, joint_pos_timestep_10, joint_vel_timestep_10
        """
        num_obs = int(num_obs/num_hist)
        total = np.zeros((num_hist, num_obs)) 
        obs_new = torch.zeros(self.num_envs, num_obs * num_hist).to(self.device)

        lst, length = self.get_obs_list_length(obs_term)

        result_dict = {}
        for i in range(len(lst)):
            c = np.array(list(range( sum(length[: i + 1 ]) - int(length[i] / num_hist), sum(length[: i + 1]) )))
            result_dict[lst[i]] = c

        key_list = list(result_dict.keys())
        a1_list = []
        for i in range(num_hist):
            for j in range(len(lst)):
                a1 = np.concatenate([
                    result_dict[key_list[j]] - (i) * result_dict[key_list[j]].shape[0]])
                a1_list.append(a1)
                if j == len(lst) - 1:
                    a1_list = np.concatenate(a1_list)
                    total[i, :] = a1_list
                    a1_list = []
        return total, obs_new
    

    #TODO:
    def change_obs_order(self, obs, num_hist, total, obs_new):
        """
        Modify the order of observations containing historical information for easier network reading. Try to avoid modifications if possible!

        Args:
            obs(num_envs, num_prop * num_hist): The input to the actor and critic network
            obs_new(num_envs, num_prop * num_hist): Modified observation order indices corresponding to the observations
            total(num_hist, num_prop): Indices of the modified observation order

        Returns:
            obs(num_envs, num_prop * num_hist): The input to the actor and critic network

        Notes:
            Try to avoid modifications if possible!

        Example:
            In step, the original observation follows right-to-left order, after modification it becomes left-to-right

            For example, the original observation is:
                obs = ang_vel(3) * 10(num_hist) + joint_pos(18) * 10(num_hist) + joint_vel(18) * 10(num_hist)
            After step, the observation (obs) becomes structured as follows:
                obs_old = ang_vel_timestep_10 -> ang_vel_timestep_1, joint_pos_timestep_10 -> joint_pos_timestep_1, joint_vel_timestep_10 -> joint_vel_timestep_1
            We need to modify the observation order to:
                obs_new = ang_vel_timestep_1, joint_pos_timestep_1, joint_vel_timestep_1 -> ang_vel_timestep_10, joint_pos_timestep_10, joint_vel_timestep_10
        """ 
        
        num_obs = obs.shape[1]
        num_obs = int(int(num_obs)/num_hist)
        for i in range(num_hist):
            obs_1 = obs[:, total[i, :]]
            obs_new = torch.cat([obs_new, obs_1], dim=-1)
        obs = torch.cat([obs_new[:, num_obs * num_hist:], 
                            obs[:, num_obs * num_hist:]], dim=-1)                    
        obs_new = torch.zeros(self.num_envs, num_obs * num_hist).to(self.device)
        return obs, obs_new
    


