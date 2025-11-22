from dataclasses import MISSING

from isaaclab.managers import CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
# from .. import pose_command , velocity_command
from ..pose_command import UniformPoseCommand
from ..velocity_command import UniformVelocityCommand
from ..height_and_ori_command import UniformHeight_and_OriCommand
from ..composer_command import CsvTrajectoryCommand_EE, CsvTrajectoryCommand_Avoid


from isaaclab.envs.mdp.commands import UniformPoseCommandCfg as UniformPoseCommandBaseCfg
from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg as UniformVelocityCommandBaseCfg




@configclass
class UniformPoseCommandCfg(UniformPoseCommandBaseCfg):

    class_type: type = UniformPoseCommand

    is_Go2ARM: bool = False
    """ is_Go2ARM flag.
    check pose_command.py for more details
    """

    curriculum_coeff: int = MISSING
    """   
    The number of iterations for the pose command to linearly increase from range_init to range_final. 
    valid when is_Go2ARM = True
    check pose_command.py for more details
    """

    is_Go2ARM_Play: bool = False 
    """ is_Go2ARM_Play flag.
    check pose_command.py for more details
    """

    is_Go2ARM_Flat: bool = True #TODO
    """ 
    check pose_command.py for more details
    """

    ranges_init: UniformPoseCommandBaseCfg.Ranges = None
    """The initial range"""

    ranges_final: UniformPoseCommandBaseCfg.Ranges = None
    """The maximum range"""
    max_level: float = 10.0
    "curriculum level"


@configclass
class UniformVelocityCommandCfg(UniformVelocityCommandBaseCfg):
    """Configuration for the uniform velocity command generator."""

    class_type: type = UniformVelocityCommand

    is_Go2ARM: bool = False
    """ is_Go2ARM flag.
    check velocity_command.py for more details
    """

    curriculum_coeff: int = MISSING
    """   
    The number of iterations for the velocity command to linearly increase from range_init to range_final. 
    valid when is_Go2ARM = True
    check velocity_command.py for more details
    """    
    is_Go2ARM_Flat: bool = True #TODO
    """ 
    check velocity_command.py for more details
    """

    ranges_init: UniformVelocityCommandBaseCfg.Ranges = None
    """The initial range
    check velocity_command.py for more details"""
    
    ranges_final: UniformVelocityCommandBaseCfg.Ranges = None
    """The maximum range
    check velocity_command.py for more details"""


@configclass
class CsvTrajectoryCommandCfg_EE(CommandTermCfg):
    """Configuration for the CSV trajectory command generator."""
    class_type: type = CsvTrajectoryCommand_EE

    resampling_time_range: tuple[float, float] = (1e6, 1e6)
    """Time before commands are changed [s]. Set to a large value for CSV trajectories since they are read from file."""

    command_name: str = "ee"

    csv_path: str = "/home/george/code/Go2Piper_Attention_1/source/Go2Piper_Attention/Go2Piper_Attention/assets/ee.csv"
    """The path to the CSV file"""

    csv_header: int = 0
    """The header of the CSV file"""

    csv_dt: float = 0.01
    """The time step of the CSV file"""
    sim_dt: float = 0.005
    """The time step of the simulation"""

    command_dim: int = 11
    """The dimension of the command"""
    
    # Robot asset configuration
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="base")
    """Configuration for the robot asset."""
    
    # PD controller gains for velocity computation (for first 3 dimensions)
    kp: float = 0.5
    """Proportional gain for position error."""
    
    kd: float = 0.0
    """Derivative gain for velocity error."""

    

@configclass
class CsvTrajectoryCommandCfg_Avoid(CommandTermCfg):
    """Configuration for the CSV trajectory command generator."""
    class_type: type = CsvTrajectoryCommand_Avoid

    resampling_time_range: tuple[float, float] = (1e6, 1e6)
    """Time before commands are changed [s]. Set to a large value for CSV trajectories since they are read from file."""

    command_name: str = "avoid"
    
    csv_path: str = "/home/george/code/Go2Piper_Attention_1/source/Go2Piper_Attention/Go2Piper_Attention/assets/avoid.csv"
    """The path to the CSV file"""

    csv_header: int = 0
    """The header of the CSV file"""

    csv_dt: float = 0.01
    """The time step of the CSV file"""
    sim_dt: float = 0.005
    """The time step of the simulation"""

    command_dim: int = 11
    """The dimension of the command"""
    
    # Robot asset configuration
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="base")
    """Configuration for the robot asset."""
    
    # PD controller gains for velocity computation (for first 3 dimensions)
    kp: float = 0.5
    """Proportional gain for position error."""
    
    kd: float = 0.0
    """Derivative gain for velocity error."""


@configclass
class UniformHeight_and_OriCommandCfg(UniformPoseCommandBaseCfg):

    class_type: type = UniformHeight_and_OriCommand

    is_Go2ARM: bool = False
    """ is_Go2ARM flag.
    check pose_command.py for more details
    """

    curriculum_coeff: int = MISSING
    """   
    The number of iterations for the pose command to linearly increase from range_init to range_final. 
    valid when is_Go2ARM = True
    check pose_command.py for more details
    """

    is_Go2ARM_Play: bool = False 
    """ is_Go2ARM_Play flag.
    check pose_command.py for more details
    """

    is_Go2ARM_Flat: bool = True #TODO
    """ 
    check pose_command.py for more details
    """

    ranges_init: UniformPoseCommandBaseCfg.Ranges = None
    """The initial range"""

    ranges_final: UniformPoseCommandBaseCfg.Ranges = None
    """The maximum range"""
    max_level: float = 10.0
    "curriculum level"