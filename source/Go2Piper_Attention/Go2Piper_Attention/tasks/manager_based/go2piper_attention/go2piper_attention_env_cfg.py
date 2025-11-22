
import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
import isaaclab.terrains as terrain_gen


import Go2Piper_Attention.tasks.manager_based.go2piper_attention.mdp as mdp
from Go2Piper_Attention.tasks.manager_based.go2piper_attention.mdp import leg_observations as leg_obs
from Go2Piper_Attention.tasks.manager_based.go2piper_attention.mdp import arm_observations as arm_obs
from Go2Piper_Attention.tasks.manager_based.go2piper_attention.mdp import composer_observations as composer_obs
from isaaclab.assets import (
    Articulation,
    ArticulationCfg,
    AssetBaseCfg,
    RigidObject,
    RigidObjectCfg,
    RigidObjectCollection,
    RigidObjectCollectionCfg,
)

##
# Pre-defined configs
##
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # isort: skip


##
# Scene definition
##

GO2ARM_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.4),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.6, noise_range=(-0.05, 0.05), noise_step=0.01, border_width=0.25
        ),
    },
)


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=GO2ARM_TERRAINS_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = MISSING
    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    # 首先创建 Bridge 父级 prim
    bridge_parent = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Bridge",
        spawn=sim_utils.UsdFileCfg(usd_path=None),  # 创建空 prim
    )

    # 桥体部件 - 直接在类属性中定义
    bridge_top = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bridge/Top",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 1.5, 0.1),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.5, 0.3, 0.1),
                metallic=0.2,
                roughness=0.8
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.7),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    bridge_leg1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bridge/Leg1",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.2, 0.6),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.5, 0.3, 0.1),
                metallic=0.2,
                roughness=0.8
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, -0.65, 0.4),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    bridge_leg2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bridge/Leg2",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.2, 0.6),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.5, 0.3, 0.1),
                metallic=0.2,
                roughness=0.8
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.65, 0.4),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    # # 圆柱体对象
    # cylinder_object = RigidObjectCfg(
    #     prim_path="{ENV_REGEX_NS}/Bridge/Cylinder",
    #     spawn=sim_utils.CylinderCfg(
    #         radius=0.1,
    #         height=0.55,
    #         rigid_props=sim_utils.RigidBodyPropertiesCfg(
    #             kinematic_enabled=False,
    #             disable_gravity=False
    #         ),
    #         mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
    #         collision_props=sim_utils.CollisionPropertiesCfg(),
    #         visual_material=sim_utils.PreviewSurfaceCfg(
    #             diffuse_color=(0.2, 0.6, 0.8),
    #             metallic=0.3,
    #             roughness=0.7
    #         ),
    #     ),
    #     init_state=RigidObjectCfg.InitialStateCfg(
    #         pos=(2.2, 0.0, 0.275),
    #         rot=(1.0, 0.0, 0.0, 0.0),
    #     ),
    # )

    # # 小正方体对象
    # small_cube = RigidObjectCfg(
    #     prim_path="{ENV_REGEX_NS}/SmallCube",
    #     spawn=sim_utils.CuboidCfg(
    #         size=(0.1, 0.1, 0.1),  # 小正方体，边长0.05米
    #         rigid_props=sim_utils.RigidBodyPropertiesCfg(
    #             kinematic_enabled=False,
    #             disable_gravity=False
    #         ),
    #         mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
    #         collision_props=sim_utils.CollisionPropertiesCfg(),
    #         visual_material=sim_utils.PreviewSurfaceCfg(
    #             diffuse_color=(0.8, 0.2, 0.2),  # 红色
    #             metallic=0.3,
    #             roughness=0.6
    #         ),
    #     ),
    #     init_state=RigidObjectCfg.InitialStateCfg(
    #         pos=(-0.2, 0.0, 0.7),  # 在指定位置
    #         rot=(1.0, 0.0, 0.0, 0.0),
    #     ),
    # )

    # # rigid object
    # object: RigidObjectCfg = RigidObjectCfg(
    #     prim_path="/World/envs/env_.*/Object",
    #     spawn=sim_utils.MultiAssetSpawnerCfg(
    #         assets_cfg=[
    #             sim_utils.CuboidCfg(
    #                 size=(0.2, 0.15, 0.35),
    #                 visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), metallic=0.2),
    #             ),
    #         ],
    #         random_choice=True,
    #         rigid_props=sim_utils.RigidBodyPropertiesCfg(
    #             solver_position_iteration_count=4, solver_velocity_iteration_count=0
    #         ),
    #         mass_props=sim_utils.MassPropertiesCfg(mass=350.0),
    #         collision_props=sim_utils.CollisionPropertiesCfg(),
    #     ),
    #     init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.2)),
    # )

                    

@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.05),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-3.0, 3.0),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01)},
        },
    )

    # add_ee_mass = EventTerm(
    #     func=mdp.randomize_rigid_body_mass,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names="end_effector"),
    #         "mass_distribution_params": (-0.1, 0.5),
    #         "operation": "add",
    #     },
    # )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )


    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    

    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
    )


##
# MDP settings
##

@configclass
class CommandsCfg:
    """Command specifications for the MDP."""
    ## Go2ARM
    ee_trajectory: mdp.command_cfg.CsvTrajectoryCommandCfg_EE = mdp.command_cfg.CsvTrajectoryCommandCfg_EE(
        command_name="ee_trajectory",  # 明确的命令名称
        csv_path="/home/george/code/Go2Piper_Attention_1/source/Go2Piper_Attention/Go2Piper_Attention/assets/ee.csv",
        command_dim=11,
        csv_header=0,
        csv_dt=0.01,
        sim_dt=0.005,
    )

    avoid_trajectory: mdp.command_cfg.CsvTrajectoryCommandCfg_Avoid = mdp.command_cfg.CsvTrajectoryCommandCfg_Avoid(
        command_name="avoid_trajectory",  # 明确的命令名称
        csv_path="/home/george/code/Go2Piper_Attention_1/source/Go2Piper_Attention/Go2Piper_Attention/assets/avoid.csv",
        command_dim=11,
        csv_header=0,
        csv_dt=0.01,
        sim_dt=0.005,
    )
    ee_pose = mdp.command_cfg.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="end_effector",
        resampling_time_range=(3.0, 5.0),
        debug_vis=True,
        is_Go2ARM=True,
        curriculum_coeff = 1000,          
        ranges_final =mdp.command_cfg.UniformPoseCommandCfg.Ranges(
            pos_x=(0.4, 0.6),
            pos_y=(-0.35, 0.35),
            pos_z=(0.1, 0.55), # world frame not base frame

            roll=(-0.0, 0.0),
            pitch=(-0.0, -0.0),  # depends on end-effector axis
            yaw=(-0.0, -0.0),
        ),
        ranges = mdp.command_cfg.UniformPoseCommandCfg.Ranges(
            pos_x=(0.4, 0.6),
            pos_y=(-0.35, 0.35),
            pos_z=(0.1, 0.55), # world frame not base frame

            roll=(-0.0, 0.0),
            pitch=(-0.0, -0.0),  # depends on end-effector axis
            yaw=(-0.0, -0.0),
        ),
        ranges_init=mdp.command_cfg.UniformPoseCommandCfg.Ranges(
            pos_x=(0.45, 0.5), 
            pos_y=(-0.05, 0.05),
            pos_z=(0.35, 0.4), # world frame not base frame

            roll=(-0.0, 0.0),
            pitch=(-0.0, 0.0),  # depends on end-effector axis
            yaw=(-0.0, 0.0),
        ),
    )

    base_velocity = mdp.command_cfg.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        debug_vis=True,
        is_Go2ARM=True,
        curriculum_coeff= 1000,         
        ranges=mdp.command_cfg.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.2, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-0.5, 0.5),heading=(-0.0, 0.0)
        ),
        ranges_final=mdp.command_cfg.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.1, 0.8), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-0.5, 0.5),heading=(-0.0, 0.0)
        ),
        ranges_init=mdp.command_cfg.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.1, 0.35), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.1, 0.1),heading=(-0.0, 0.0)
        ),
    )

    base_height = mdp.command_cfg.UniformHeight_and_OriCommandCfg(
        asset_name="robot",
        body_name="base",
        resampling_time_range=(6.0,8.0),
        debug_vis=True,
        is_Go2ARM=True,
        curriculum_coeff = 1000,          
        ranges = mdp.command_cfg.UniformHeight_and_OriCommandCfg.Ranges(
            pos_x=(0.0, 0.0),
            pos_y=(0.0, 0.0),
            pos_z=(0.2, 0.28), # world frame not base frame
            roll=(-0.0, 0.0),
            pitch=(0.0, 0.0),  # depends on end-effector axis
            yaw=(0.0, 0.0),
        ),
        ranges_init=mdp.command_cfg.UniformHeight_and_OriCommandCfg.Ranges(
            pos_x=(0.0, 0.0),
            pos_y=(0.0, 0.0),
            pos_z=(0.40, 0.40), # world frame not base frame
            roll=(-0.0, 0.0),
            pitch=(0.0, 0.0),  # depends on end-effector axis
            yaw=(0.0, 0.0),
        ),
        ranges_final =mdp.command_cfg.UniformHeight_and_OriCommandCfg.Ranges(
            pos_x=(0.0, 0.0),
            pos_y=(0.0, 0.0),
            pos_z=(0.3, 0.45), # world frame not base frame
            roll=(-0.0, 0.0),
            pitch=(0.0, 0.0),  # depends on end-effector axis
            yaw=(0.0, 0.0),
        ),
    )

@configclass
class ActionsCfg:
    """Action specifications for the MDP."""
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", 
                                           joint_names=[
                                                    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
                                                    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
                                                    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
                                                    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
                                                    ],
                                        scale=0.25,
                                         use_default_offset=True,
                                         preserve_order=True,
    )   
    arm_pose = mdp.JointPositionActionCfg(asset_name="robot",
                                          joint_names=[
                                              "joint1", "joint2", "joint3", 
                                              "joint4", "joint5", "joint6"],
                                            # scale=0.5,
                                            scale=1.0,
                                            use_default_offset=True,
                                            preserve_order=True,)

@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""     

    @configclass
    class Leg_PolicyCfg(ObsGroup):
        """Observations for policy group."""
        # observation terms (order preserved)
        base_ang_vel = ObsTerm(func=leg_obs.base_ang_vel, history_length=10,noise=Unoise(n_min=-0.2, n_max=0.2))  # dim = 3
        joint_pos = ObsTerm(func=leg_obs.joint_pos_rel, history_length=10,noise=Unoise(n_min=-0.05, n_max=0.05)) # dim = 12
        joint_vel = ObsTerm(func=leg_obs.joint_vel_rel,  history_length=10,noise=Unoise(n_min=-1.5, n_max=1.5)) # dim = 12
        actions = ObsTerm(func=leg_obs.last_action, history_length=10,params={"action_name": "joint_pos"}) # dim = 12
        velocity_commands = ObsTerm(func=leg_obs.generated_commands,history_length=10,
                                    params={"command_name": "base_velocity"}) # dim = 3
        projected_gravity = ObsTerm(func=leg_obs.projected_gravity,history_length=10,noise=Unoise(n_min=-0.05, n_max=0.05))        # dim = 3
        
        base_height_commands = ObsTerm(func=leg_obs.generated_commands,history_length=10,
                                    params={"command_name": "base_height"}) # dim = 3

        # pos_commands = ObsTerm(func=leg_obs.generated_armposcommands, history_length=10,
        #                             params={"command_name": "ee_pose"}) # dim = 3


        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True


    @configclass
    class Leg_CriticCfg(ObsGroup):
        """Observations for policy group."""
        # observation terms (order preserved)
        base_ang_vel = ObsTerm(func=leg_obs.base_ang_vel)   # dim = 3
        joint_pos = ObsTerm(func=leg_obs.joint_pos_rel ) # dim = 18
        joint_vel = ObsTerm(func=leg_obs.joint_vel_rel  ) # dim = 18
        actions = ObsTerm(func=leg_obs.last_action, params={"action_name": "joint_pos"}) # dim = 12
        velocity_commands = ObsTerm(func=leg_obs.generated_commands, 
                                    params={"command_name": "base_velocity"}) # dim = 3
        projected_gravity = ObsTerm(
            func=leg_obs.projected_gravity         
        )        # dim = 3
        # mass_base = ObsTerm(func=leg_obs.get_mass_base)# dim = 1
        mass_base = ObsTerm(func=leg_obs.get_mass_base)# dim = 1
        joint_torques = ObsTerm(func=leg_obs.get_joints_torques) # dim = 12
        base_lin_vel = ObsTerm(func=leg_obs.base_lin_vel)  # dim = 3
        feet_contact = ObsTerm(func=leg_obs.feet_contact,
                               params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")}) # dim = 4 bool
        base_height_commands = ObsTerm(func=leg_obs.generated_commands,
                                    params={"command_name": "base_height"}) # dim = 1
        base_height = ObsTerm(func=leg_obs.base_pos_z_with_arm) # dim = 1

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True   

    @configclass
    class Arm_PolicyCfg(ObsGroup):
        """Observations for policy group."""
        # observation terms (order preserved)
        # base_ang_vel = ObsTerm(func=arm_obs.base_ang_vel, history_length=10,noise=Unoise(n_min=-0.2, n_max=0.2))  # dim = 3
        joint_pos = ObsTerm(func=arm_obs.joint_pos_rel,history_length=10,noise=Unoise(n_min=-0.05, n_max=0.05)) # dim = 6
        joint_vel = ObsTerm(func=arm_obs.joint_vel_rel,  history_length=10,noise=Unoise(n_min=-1.5, n_max=1.5)) # dim = 6
        actions = ObsTerm(func=arm_obs.last_action, history_length=10,params={"action_name": "arm_pose"}) # dim = 6
        pos_commands = ObsTerm(func=arm_obs.generated_commands, history_length=10,
                                    params={"command_name": "ee_pose"}) # dim = 3
        # projected_gravity = ObsTerm(
        #     func=arm_obs.projected_gravity,history_length=10,
        #     noise=Unoise(n_min=-0.1, n_max=0.1),
        # )        # dim = 3

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class Arm_CriticCfg(ObsGroup):
        """Observations for policy group."""
        # observation terms (order preserved)
        base_ang_vel = ObsTerm(func=arm_obs.base_ang_vel)   # dim = 3
        joint_pos = ObsTerm(func=arm_obs.joint_pos_rel ) # dim = 6
        joint_vel = ObsTerm(func=arm_obs.joint_vel_rel  ) # dim = 6
        actions = ObsTerm(func=arm_obs.last_action, params={"action_name": "arm_pose"}) # dim = 6
        pos_commands = ObsTerm(func=arm_obs.generated_commands, 
                                    params={"command_name": "ee_pose"}) # dim = 3
        projected_gravity = ObsTerm(
            func=arm_obs.projected_gravity         
        )        # dim = 3
        gripper_pose = ObsTerm(func=arm_obs.end_effector_pos_ori_b,
                               params={"asset_cfg": SceneEntityCfg("robot", body_names="end_effector")}) 

        joint_torques = ObsTerm(func=arm_obs.get_joints_torques) # dim = 18

        # more priv_obs:
        # priv_xxx = xxx
        
        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True   
        
        
    @configclass
    class Composer_PolicyCfg(ObsGroup):
        """Observations for policy group."""
        # observation terms (order preserved)
        leg_base_ang_vel = ObsTerm(func=leg_obs.base_ang_vel, history_length=10,noise=Unoise(n_min=-0.2, n_max=0.2))  # dim = 3
        leg_joint_pos = ObsTerm(func=leg_obs.joint_pos_rel, history_length=10,noise=Unoise(n_min=-0.05, n_max=0.05)) # dim = 12
        leg_joint_vel = ObsTerm(func=leg_obs.joint_vel_rel,  history_length=10,noise=Unoise(n_min=-1.5, n_max=1.5)) # dim = 12
        leg_actions = ObsTerm(func=leg_obs.last_action, history_length=10,params={"action_name": "joint_pos"}) # dim = 12   
        leg_velocity_commands = ObsTerm(func=leg_obs.generated_commands,history_length=10,
                                    params={"command_name": "base_velocity"}) # dim = 3
        leg_projected_gravity = ObsTerm(func=leg_obs.projected_gravity,history_length=10,noise=Unoise(n_min=-0.05, n_max=0.05))        # dim = 3
        
        base_height_commands = ObsTerm(func=leg_obs.generated_commands,history_length=10,
                                    params={"command_name": "base_height"}) # dim = 3       # dim = 3

        arm_joint_pos = ObsTerm(func=arm_obs.joint_pos_rel,history_length=10,noise=Unoise(n_min=-0.05, n_max=0.05)) # dim = 6
        arm_joint_vel = ObsTerm(func=arm_obs.joint_vel_rel,  history_length=10,noise=Unoise(n_min=-1.5, n_max=1.5)) # dim = 6

        obs_distance = ObsTerm(func=composer_obs.obs_distance, history_length=10) # dim = 7
            # pos_commands = ObsTerm(func=leg_obs.generated_armposcommands, history_length=10,
        #                             params={"command_name": "ee_pose"}) # dim = 3

        base_command_ee = ObsTerm(func=composer_obs.base_command, history_length=10, params={"command_name": "ee_trajectory"}) # dim = 3
        joint_command_ee = ObsTerm(func=composer_obs.joint_command, history_length=10, params={"command_name": "ee_trajectory"}) # dim = 6

        base_command_avoid = ObsTerm(func=composer_obs.base_command, history_length=10, params={"command_name": "avoid_trajectory"}) # dim = 3
        joint_command_avoid = ObsTerm(func=composer_obs.joint_command, history_length=10, params={"command_name": "avoid_trajectory"}) # dim = 6


        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class Composer_CriticCfg(ObsGroup):
        """Observations for policy group."""
        # observation terms (order preserved)
        # leg
        leg_base_ang_vel = ObsTerm(func=leg_obs.base_ang_vel)   # dim = 3
        leg_joint_pos = ObsTerm(func=leg_obs.joint_pos_rel ) # dim = 18
        leg_joint_vel = ObsTerm(func=leg_obs.joint_vel_rel  ) # dim = 18
        leg_actions = ObsTerm(func=leg_obs.last_action, params={"action_name": "joint_pos"}) # dim = 12
        leg_velocity_commands = ObsTerm(func=leg_obs.generated_commands, 
                                    params={"command_name": "base_velocity"}) # dim = 3
        leg_projected_gravity = ObsTerm(
            func=leg_obs.projected_gravity         
        )        # dim = 3
        # mass_base = ObsTerm(func=leg_obs.get_mass_base)# dim = 1
        mass_base = ObsTerm(func=leg_obs.get_mass_base)# dim = 1
        leg_joint_torques = ObsTerm(func=leg_obs.get_joints_torques) # dim = 12
        base_lin_vel = ObsTerm(func=leg_obs.base_lin_vel)  # dim = 3
        feet_contact = ObsTerm(func=leg_obs.feet_contact,
                               params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")}) # dim = 4 bool
        base_height_commands = ObsTerm(func=leg_obs.generated_commands,
                                    params={"command_name": "base_height"}) # dim = 1
        base_height = ObsTerm(func=leg_obs.base_pos_z_with_arm) # dim = 1


        # arm
        arm_joint_pos = ObsTerm(func=arm_obs.joint_pos_rel ) # dim = 6
        arm_joint_vel = ObsTerm(func=arm_obs.joint_vel_rel  ) # dim = 6                         params={"command_name": "ee_pose"}) # dim = 3

        arm_joint_torques = ObsTerm(func=arm_obs.get_joints_torques) # dim = 18

        obs_distance = ObsTerm(func=composer_obs.obs_distance, history_length=10) # dim = 7
        base_command_ee = ObsTerm(func=composer_obs.base_command, history_length=10, params={"command_name": "ee_trajectory"}) # dim = 3
        joint_command_ee = ObsTerm(func=composer_obs.joint_command, history_length=10, params={"command_name": "ee_trajectory"}) # dim = 6
        
        base_command_avoid = ObsTerm(func=composer_obs.base_command, history_length=10, params={"command_name": "avoid_trajectory"}) # dim = 3
        joint_command_avoid = ObsTerm(func=composer_obs.joint_command, history_length=10, params={"command_name": "avoid_trajectory"}) # dim = 6


        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    leg_policy: Leg_PolicyCfg = Leg_PolicyCfg()
    leg_critic: Leg_CriticCfg = Leg_CriticCfg()

    arm_policy: Arm_PolicyCfg = Arm_PolicyCfg()
    arm_critic: Arm_CriticCfg = Arm_CriticCfg()

    composer_policy: Composer_PolicyCfg = Composer_PolicyCfg()
    composer_critic: Composer_CriticCfg = Composer_CriticCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- ARM 
    # The name must have a prefix of "end_effector_".
    end_effector_position_tracking_exp = RewTerm(
        func=mdp.position_command_error_exp,
        weight=2.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="end_effector"),
                "command_name": "ee_pose",
                "std": 0.1},
    )

    end_effector_position_tracking_l2 = RewTerm(
        func=mdp.position_command_error_l2,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="end_effector"),
                "command_name": "ee_pose"},
    )

    end_effector_position_tracking_fine_grained = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="end_effector"),
            "std": 0.1,  
            "command_name": "ee_pose",
        },
    )

    end_effector_orientation_tracking = RewTerm(
        func=mdp.orientation_command_error,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="end_effector"), 
                "command_name": "ee_pose"},
    )

    end_effector_action_rate = RewTerm(func=mdp.action_rate_l2_arm, weight=-0.005)

    end_effector_action_smoothness = RewTerm(func=mdp.arm_action_smoothness_penalty, weight=-0.02)

    end_effector_joint_vel = RewTerm(
        func=mdp.joint_vel_l2_arm,
        weight=-0.0005,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    end_effector_lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.5)
    end_effector_ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.02) # -0.05
    end_effector_flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)

    # arm_contact = RewTerm(
    #     func=mdp.undesired_contacts,
    #     weight=-2.0,
    #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["link.*","end_effector"]), "threshold": 0.5},
    # )

    # base_contact = RewTerm(
    #     func=mdp.undesired_contacts,
    #     weight=-1.0,
    #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 0.5},
    # )

    # more rewards
    # end_effector_xxx = xxx


    # -- LEG
    tracking_lin_vel_x_l1 = RewTerm(
        func=mdp.track_lin_vel_xy_exp, 
        weight=1.5, 
        params={
                "command_name": "base_velocity", 
                "std":0.2}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, 
        weight=1.5,
         params={ 
                 "command_name": "base_velocity", 
                 "std": math.sqrt(0.2)}
    )

    track_ori_exp = RewTerm(
        func=mdp.base_ori_tracking, 
        weight=0.5,
         params={ 
                 "command_name": "ee_pose", 
                 "std": 0.2}
    )

    track_base_height_exp = RewTerm(
        func=mdp.base_height_tracking, 
        weight=0.5,
         params={ 
                 "desired_height": 0.3, 
                 "std": 0.02}
    )

    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.5)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.02) # -0.05
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2_Go2, weight=-2.0e-5) # - 0.0002
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2_Go2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2_Go2, weight=-0.01)

    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight= 0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight= -0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )

    F_feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight= 0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="F.*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )
    R_feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight= 2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="R.*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )

    feet_height = RewTerm(
        func=mdp.feet_height,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "tanh_mult": 2.0,
            "target_height": 0.08,
            "command_name": "base_velocity",
        },
    )

    feet_long_air = RewTerm(
        func=mdp.feet_long_air_penalty,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "max_air_time": 0.5,
        },
    )
    

    feet_height_body = RewTerm(
        func=mdp.feet_height_body,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "tanh_mult": 2.0,
            "target_height": -0.2,
            "command_name": "base_velocity",
        },
    )
    

    feet_height = RewTerm(
        func=mdp.feet_height,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "tanh_mult": 2.0,
            "target_height": 0.08,
            "command_name": "base_velocity",
        },
    )
    
    foot_contact = RewTerm(
        func=mdp.standing_feet_contact_force,
        weight= 0.003,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "force_threshold": 10.0,
            "command_threshold": 0.1,
        },
    )

    joint_mirror = RewTerm(
        func=mdp.joint_mirror,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mirror_joints": [["FR.*", "RL.*"], ["FL.*", "RR.*"]],
        },
    )

    gait_reward = RewTerm(
        func=mdp.GaitReward,
        weight=0.1,
        # params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
        params={
            "std": 0.1,
            "command_name": "base_velocity",
            "max_err": 0.5,
            "velocity_threshold": 0.1,
            "command_threshold": 0.1,            
            "synced_feet_pair_names": [["FR.*", "RL.*"], ["FL.*", "RR.*"]],
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },    
    )

    hip_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.4,
        # params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint"])},
    )

    joint_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.04,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_thigh_joint", ".*_calf_joint"])},
    )

    F_joint_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.04,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["F.*_thigh_joint", "F.*_calf_joint"])},
    )


    R_joint_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.04,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["R.*_thigh_joint", "R.*_calf_joint"])},
    )


    action_smoothness = RewTerm(
        func=mdp.leg_action_smoothness_penalty,
        weight=-0.02,
    )
    
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)

    # height_reward = RewTerm(func=mdp.base_height_l2, weight=-2.0, params={"target_height": 0.31, "std":0.03})

    # height_exp_reward = RewTerm(func=mdp.base_height_exp, weight=-2.0, params={"target_height": 0.31, "std":0.03})

   
   
    # thigh_contact = RewTerm(
    #     func=mdp.undesired_contacts,
    #     weight=-2.0,
    #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_thigh"), "threshold": 0.5},
    # )

    # calf_contact = RewTerm(
    #     func=mdp.undesired_contacts,
    #     weight=-2.0,
    #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf"), "threshold": 0.5},
    # )

    # arm_contact = RewTerm(
    #     func=mdp.undesired_contacts,
    #     weight=-1.0,
    #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="link.*"), "threshold": 0.5},
    # )

    # base_contact = RewTerm(
    #     func=mdp.undesired_contacts,
    #     weight=-1.0,
    #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 0.5},
    # )

    #composer reward - collision avoidance
    # Positive weight: farther from obstacle = higher reward
    composer_colli_base_reward = RewTerm(
        func=mdp.base_colli_reward,
        weight=1.0,  # Positive: reward for staying away from obstacles
        params={"std": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )
    composer_colli_link1_reward = RewTerm(
        func=mdp.link1_colli_reward,
        weight=1.0,
        params={"std": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )
    composer_colli_link2_reward = RewTerm(
        func=mdp.link2_colli_reward,
        weight=1.0,
        params={"std": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )
    composer_colli_link3_reward = RewTerm(
        func=mdp.link3_colli_reward,
        weight=1.0,
        params={"std": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )
    # height_reward = RewTerm(func=mdp.base_height_l2, weight=-2.0, params={"target_height": 0.31, "std":0.03})
    composer_colli_link4_reward = RewTerm(
        func=mdp.link4_colli_reward,
        weight=1.0,
        params={"std": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )
    composer_colli_link5_reward = RewTerm(
        func=mdp.link5_colli_reward,
        weight=1.0,
        params={"std": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )

    composer_colli_link6_reward = RewTerm(
        func=mdp.link6_colli_reward,
        weight=1.0,
        params={"std": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )

    composer_ee_pos_error_exp = RewTerm(
        func=mdp.ee_pos_error_exp,
        weight=0.1,
        params={"std": 0.01, "asset_cfg": SceneEntityCfg("robot", body_names="end_effector"), 
                "ee_pos_target": (-0.3, 0.0, 0.7)},
    )

    composer_ee_pos_error_tanh = RewTerm(
        func=mdp.ee_pos_error_tanh,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="end_effector"),
            "std": 0.1,  
            "ee_pos_target": (-0.3, 0.0, 0.7),
        },
    )

    composer_ee_ori_error_exp = RewTerm(
        func=mdp.ee_ori_error_exp,
        weight=-1.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="end_effector"), 
            "std": 0.1,
            "ee_ori_target": (1.0, 0.0, 0.0, 0.0),
        },
    )

    composer_two_stage_ee_target = RewTerm(
        func=mdp.TwoStageEETargetReward,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="end_effector"),
            "reach_threshold": 0.05,  # 5cm threshold to consider target reached
            "std": 0.5,  # Increased from 0.1 to 0.5 for more reasonable reward gradient
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 0.5},
    )

    thigh_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_thigh"), "threshold":0.5},
    )
    
    calf_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf"), "threshold": 0.5},
    )

    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})

    # arm_contact = DoneTerm(
    #     func=mdp.illegal_contact,
    #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["link.*","end_effector"]), "threshold": 0.5},
    # )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    # terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    # flat_ori_modify = CurrTerm(func=mdp.modify_reward_weight,
    #                            params={"term_name": "flat_orientation_l2",
    #                                    "num_steps": 3500,
    #                                    "weight": -0.75})
    # joint_deviation_modify = CurrTerm(func=mdp.modify_reward_weight,
    #                            params={"term_name": "joint_deviation",
    #                                    "num_steps": 3500,
    #                                    "weight": -0.03})
    # hip_deviation_modify = CurrTerm(func=mdp.modify_reward_weight,
    #                            params={"term_name": "hip_deviation",
    #                                    "num_steps": 3500,
    #                                    "weight": -0.2})

    # track_ori_exp_modify = CurrTerm(func=mdp.modify_reward_weight,
    #                            params={"term_name": "track_ori_exp",
    #                                    "num_steps": 2500,
    #                                    "weight": 1.25 })

    # flat_orientation_modify = CurrTerm(func=mdp.modify_reward_weight,
    #                            params={"term_name": "flat_orientation_l2",
    #                                    "num_steps": 2500,
    #                                    "weight": -0.5})
    

##
# Environment configuration
##

@configclass
class LocomotionVelocityEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=5.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 25.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False

