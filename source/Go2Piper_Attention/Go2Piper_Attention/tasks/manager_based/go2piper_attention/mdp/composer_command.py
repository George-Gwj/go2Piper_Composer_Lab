import pandas as pd
import torch
from typing import ClassVar
from collections.abc import Sequence
from Go2Piper_Attention.env.manager_env import ManagerBasedRLEnv
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.assets import Articulation, RigidObject
from isaaclab.utils.math import quat_apply_inverse

@configclass
class CsvTrajectoryCommandCfg_EE(CommandTermCfg):
    """
    Configuration for a command term that reads from a CSV trajectory file.
    """
    resampling_time_range: tuple[float, float] = (1e6, 1e6)
    """Time before commands are changed [s]. Set to a large value for CSV trajectories since they are read from file."""
    
    # The name of the command, e.g., "base_velocity"
    command_name: str = "ee"
    
    # Path to the CSV file.
    csv_path: str = "/home/george/code/Go2Piper_Attention_1/source/Go2Piper_Attention/Go2Piper_Attention/assets/ee.csv"
    
    # The dimension of the command (e.g., 3 for lin_vel_x, lin_vel_y, ang_vel_z)
    command_dim: int = 11

    # (Optional) If your CSV has a header, set to 'infer' or 0, else None
    csv_header: int | str | None = 0
    
    # CSV time step (0.01s in your case)
    csv_dt: float = 0.01
    
    # Simulation time step (0.005s in your case)
    sim_dt: float = 0.005
    
    # Command update period (0.02s in your case)
    command_update_period: float = 0.02
    
    # Robot asset configuration
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot",body_names="base")
    """Configuration for the robot asset."""
    
    # PD controller gains for velocity computation (for first 3 dimensions)
    kp: float = 5.0
    """Proportional gain for position error."""
    
    kd: float = 0.1
    """Derivative gain for velocity error."""


class CsvTrajectoryCommand_EE(CommandTerm):
    cfg: CsvTrajectoryCommandCfg_EE

    def __init__(self, cfg: CsvTrajectoryCommandCfg_EE, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        # 获取机器人资产
        self.robot: RigidObject = env.scene[cfg.asset_cfg.name]
        self.env = env
        # 加载CSV数据
        # CSV格式：前3维是目标位置，第4-5维是速度前馈，后6维是关节期望位置
        try:
            data = pd.read_csv(cfg.csv_path, header=cfg.csv_header).values
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find the CSV file at: {cfg.csv_path}")
        
        self.command_data = torch.tensor(data, dtype=torch.float32, device=self.device)
        self.csv_length = self.command_data.shape[0]
        
        # 验证维度
        if self.command_data.shape[1] != self.cfg.command_dim:
            raise ValueError(f"CSV command dimension ({self.command_data.shape[1]}) does not match "
                           f"config command_dim ({self.cfg.command_dim}).")
        
        # 计算步长比例
        # command更新周期：0.02s，CSV行间隔：0.01s
        # 每0.02s应该跳过1行CSV（读取第0、2、4...行）
        self.csv_rows_per_update = 2  # 2 (每次更新跳过1行)
        
        # 创建命令缓冲区
        # 注意：command_buffer是9维（前3维速度命令 + 后6维关节位置）
        # 而CSV是11维（前3维位置 + 第4-5维速度前馈 + 后6维关节位置）
        self._command_buffer = torch.zeros((self.num_envs, 9), 
                                         device=self.device, dtype=torch.float32)
        
        # 每个环境的计时器和行索引
        self.env_timers = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.row_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        
        # 存储上一时刻的位置误差，用于计算速度误差（仅前3维）
        self.prev_pos_error = torch.zeros((self.num_envs, 3), 
                                         device=self.device, dtype=torch.float32)
        
        # 初始化命令缓冲区：前3维初始化为0（速度），后6维从CSV读取（关节位置）
        self._command_buffer[:, 3:] = self.command_data[0, 5:]  # 从第6维开始是关节位置

    @property
    def command(self) -> torch.Tensor:
        """返回命令缓冲区 - 这是基类要求的接口"""
        return self._command_buffer

    def _update_metrics(self):
        """更新指标 - 您可以在这里添加跟踪误差等指标"""
        # 示例：计算命令跟踪误差
        # 这里需要根据您的具体需求实现
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        """重新采样命令 - 当环境重置或重新采样时间到时调用"""
        # 重置指定环境的计时器和行索引
        self.env_timers[env_ids] = 0
        self.row_indices[env_ids] = 0
        
        # 重置位置误差历史
        self.prev_pos_error[env_ids] = 0
        
        # 初始化命令缓冲区：前3维初始化为0（速度），后6维从CSV读取（关节位置）
        self._command_buffer[env_ids, :3] = 0
        self._command_buffer[env_ids, 3:] = self.command_data[0, 5:]  # 从第6维开始是关节位置

    def _update_command(self):
        """更新命令 - 每个仿真步都会调用"""
        # 1. 更新所有环境的计时器
        self.env_timers += 1
        
        # 2. 计算新的行索引
        # command每0.02s更新一次，CSV每0.01s一行，所以每0.02s跳过1行（读取第0、2、4...行）
        new_row_indices = self.env_timers  * self.csv_rows_per_update
        
        # 3. 限制索引范围，超出CSV长度时保持最后一行
        new_row_indices = torch.clamp(new_row_indices, max=self.csv_length - 1)
        
        # 4. 更新行索引
        self.row_indices = new_row_indices
        
        # 5. 从CSV读取数据
        csv_data = self.command_data[self.row_indices]  # (num_envs, 11)
        target_pos = csv_data[:, :3]  # 前3维：target_x_pos, target_y_pos, target_yaw
        target_vel_ff = csv_data[:, 3:5]  # 第4-5维：target_vx, target_vy（前馈速度，base坐标系）
        joint_target_pos = csv_data[:, 5:]  # 后6维：关节期望位置（直接使用）
        
        # 6. 获取当前base位置和姿态（2D）
        # CSV中的目标位置格式：[x_w, y_w, yaw_w]（世界坐标系）
        root_pos_w = self.robot.data.root_pos_w  # (num_envs, 3)
        root_quat_w = self.robot.data.root_state_w[:, 3:7]  # (num_envs, 4)
        
        # 提取当前base的2D位置和yaw角
        current_pos_2d_w = root_pos_w[:, :2]  # (num_envs, 2) - x, y在世界坐标系
        # 计算当前yaw角
        w, x, y, z = root_quat_w.unbind(dim=-1)
        current_yaw_w = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y ** 2 + z ** 2))  # (num_envs,)
        
        # CSV中的目标位置：[x_w, y_w, yaw_w]
        target_pos_2d_w = target_pos[:, :2]  # (num_envs, 2) - 目标x, y在世界坐标系
        target_yaw_w = target_pos[:, 2]  # (num_envs,) - 目标yaw在世界坐标系
        
        # 7. 计算位置误差（在世界坐标系中，2D）
        pos_error_2d_w = target_pos_2d_w - current_pos_2d_w  # (num_envs, 2)
        
        # 8. 将位置误差从世界坐标系转换到base坐标系（2D旋转）
        # 从世界坐标系到base坐标系：旋转-yaw角
        # 旋转矩阵：R = [[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]]
        cos_yaw = torch.cos(current_yaw_w)  # (num_envs,)
        sin_yaw = torch.sin(current_yaw_w)  # (num_envs,)
        # 将世界坐标系中的误差转换到base坐标系
        pos_error_2d_b = torch.stack([
            cos_yaw * pos_error_2d_w[:, 0] - sin_yaw * pos_error_2d_w[:, 1],
            sin_yaw * pos_error_2d_w[:, 0] + cos_yaw * pos_error_2d_w[:, 1]
        ], dim=1)  # (num_envs, 2)
        
        # 9. 计算yaw角误差（直接在世界坐标系中，因为wz是绕z轴的角速度）
        yaw_error = target_yaw_w - current_yaw_w  # (num_envs,)
        # 将角度误差归一化到[-pi, pi]
        yaw_error = torch.atan2(torch.sin(yaw_error), torch.cos(yaw_error))
        
        # 10. 组合位置误差和角度误差
        pos_error = torch.cat([
            pos_error_2d_b,  # (num_envs, 2) - vx, vy的误差（base坐标系）
            yaw_error.unsqueeze(1)  # (num_envs, 1) - wz的误差
        ], dim=1)  # (num_envs, 3)
        
        # 11. 计算速度误差（位置误差的变化率）
        vel_error = (pos_error - self.prev_pos_error) / self.cfg.sim_dt  # (num_envs, 3)
        
        # 12. 使用PD控制器计算速度命令（vx, vy, wz）
        velocity_command_pd = self.cfg.kp * pos_error + self.cfg.kd * vel_error  # (num_envs, 3)
        # 将前馈速度加入vx和vy分量
        velocity_command = velocity_command_pd.clone()
        velocity_command[:, 0] = velocity_command_pd[:, 0] + target_vel_ff[:, 0]  # vx = PD输出 + 前馈vx
        velocity_command[:, 1] = velocity_command_pd[:, 1] + target_vel_ff[:, 1]  # vy = PD输出 + 前馈vy
        # wz保持PD控制器的输出
        
        # 13. 限制速度命令范围
        # vx: [0.0, 0.6], vy: [-0.3, 0.3], wz: [-0.4, 0.4]
        velocity_command[:, 0] = torch.clamp(velocity_command[:, 0], min=0.0, max=0.6)  # vx
        velocity_command[:, 1] = torch.clamp(velocity_command[:, 1], min=-0.3, max=0.3)  # vy
        velocity_command[:, 2] = torch.clamp(velocity_command[:, 2], min=-0.4, max=0.4)  # wz
        
        # 14. 更新命令缓冲区
        # 前3维：速度命令（vx, vy, wz）- 通过PD控制器计算并限制范围
        self._command_buffer[:, :3] = velocity_command
        # 后6维：关节期望位置（直接从CSV读取）
        self._command_buffer[:, 3:] = joint_target_pos
        
        # 15. 保存当前误差用于下次计算
        self.prev_pos_error = pos_error.clone()

    def _set_debug_vis_impl(self, debug_vis: bool):
        """实现调试可视化 - 可选"""
        # 如果您需要可视化命令，可以在这里实现
        pass

    def _debug_vis_callback(self, event):
        """调试可视化回调 - 可选"""
        # 如果您需要可视化命令，可以在这里实现
        pass



@configclass
class CsvTrajectoryCommandCfg_Avoid(CommandTermCfg):
    """
    Configuration for a command term that reads from a CSV trajectory file.
    """
    resampling_time_range: tuple[float, float] = (1e6, 1e6)
    """Time before commands are changed [s]. Set to a large value for CSV trajectories since they are read from file."""
    
    # The name of the command, e.g., "base_velocity"
    command_name: str = "avoid"
    
    # Path to the CSV file.
    csv_path: str = "/home/george/code/Go2Piper_Attention_1/source/Go2Piper_Attention/Go2Piper_Attention/assets/avoid.csv"
    
    # The dimension of the command (e.g., 3 for lin_vel_x, lin_vel_y, ang_vel_z)
    command_dim: int = 11

    # (Optional) If your CSV has a header, set to 'infer' or 0, else None
    csv_header: int | str | None = 0
    
    # CSV time step (0.01s in your case)
    csv_dt: float = 0.01
    
    # Simulation time step (0.005s in your case)
    sim_dt: float = 0.005
    
    # Command update period (0.02s in your case)
    command_update_period: float = 0.02
    
    # Robot asset configuration
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot",body_names="base")
    """Configuration for the robot asset."""
    
    # PD controller gains for velocity computation (for first 3 dimensions)
    kp: float = 5.0
    """Proportional gain for position error."""
    
    kd: float = 0.1
    """Derivative gain for velocity error."""


class CsvTrajectoryCommand_Avoid(CommandTerm):
    cfg: CsvTrajectoryCommandCfg_Avoid

    def __init__(self, cfg: CsvTrajectoryCommandCfg_Avoid, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        # 获取机器人资产
        self.robot: RigidObject = env.scene[cfg.asset_cfg.name]
        self.env = env
        # 加载CSV数据
        # CSV格式：前3维是目标位置（用于计算速度），后6维是关节期望位置
        try:
            data = pd.read_csv(cfg.csv_path, header=cfg.csv_header).values
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find the CSV file at: {cfg.csv_path}")
        
        self.command_data = torch.tensor(data, dtype=torch.float32, device=self.device)
        self.csv_length = self.command_data.shape[0]
        
        # 验证维度
        if self.command_data.shape[1] != self.cfg.command_dim:
            raise ValueError(f"CSV command dimension ({self.command_data.shape[1]}) does not match "
                           f"config command_dim ({self.cfg.command_dim}).")
        
        # 计算步长比例
        # command更新周期：0.02s，CSV行间隔：0.01s
        # 每0.02s应该跳过1行CSV（读取第0、2、4...行）
        self.csv_rows_per_update = 2  # 2 (每次更新跳过1行)
        
        # 创建命令缓冲区
        # 注意：command_buffer是9维（前3维速度命令 + 后6维关节位置）
        # 而CSV是11维（前3维位置 + 第4-5维速度前馈 + 后6维关节位置）
        self._command_buffer = torch.zeros((self.num_envs, 9), 
                                         device=self.device, dtype=torch.float32)
        
        # 每个环境的计时器和行索引
        self.env_timers = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.row_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        
        # 存储上一时刻的位置误差，用于计算速度误差（仅前3维）
        self.prev_pos_error = torch.zeros((self.num_envs, 3), 
                                         device=self.device, dtype=torch.float32)
        
        # 存储上一时刻的速度命令，用于平滑滤波
        self.prev_velocity_command = torch.zeros((self.num_envs, 3), 
                                                 device=self.device, dtype=torch.float32)
        
        # 初始化命令缓冲区：前3维初始化为0（速度），后6维从CSV读取（关节位置）
        self._command_buffer[:, 3:] = self.command_data[0, 5:]  # 从第6维开始是关节位置

    @property
    def command(self) -> torch.Tensor:
        """返回命令缓冲区 - 这是基类要求的接口"""
        return self._command_buffer

    def _update_metrics(self):
        """更新指标 - 您可以在这里添加跟踪误差等指标"""
        # 示例：计算命令跟踪误差
        # 这里需要根据您的具体需求实现
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        """重新采样命令 - 当环境重置或重新采样时间到时调用"""
        # 重置指定环境的计时器和行索引
        self.env_timers[env_ids] = 0
        self.row_indices[env_ids] = 0
        
        # 重置位置误差历史
        self.prev_pos_error[env_ids] = 0
        
        # 重置速度命令历史
        self.prev_velocity_command[env_ids] = 0
        
        # 初始化命令缓冲区：前3维初始化为0（速度），后6维从CSV读取（关节位置）
        self._command_buffer[env_ids, :3] = 0
        self._command_buffer[env_ids, 3:] = self.command_data[0, 5:]  # 从第6维开始是关节位置

    def _update_command(self):
        """更新命令 - 每个仿真步都会调用"""
        # 1. 更新所有环境的计时器
        self.env_timers += 1
        
        # 2. 计算新的行索引
        # command每0.02s更新一次，CSV每0.01s一行，所以每0.02s跳过1行（读取第0、2、4...行）
        new_row_indices = self.env_timers * self.csv_rows_per_update
        
        # 3. 限制索引范围，超出CSV长度时保持最后一行
        new_row_indices = torch.clamp(new_row_indices, max=self.csv_length - 1)
        
        # 4. 更新行索引
        self.row_indices = new_row_indices
        
        # 5. 从CSV读取数据
        csv_data = self.command_data[self.row_indices]  # (num_envs, 11)
        target_pos = csv_data[:, :3]  # 前3维：target_x_pos, target_y_pos, target_yaw
        target_vel_ff = csv_data[:, 3:5]  # 第4-5维：target_vx, target_vy（前馈速度，base坐标系）
        joint_target_pos = csv_data[:, 5:]  # 后6维：关节期望位置（直接使用）
        
        # 6. 获取当前base位置和姿态（2D）
        # CSV中的目标位置格式：[x_w, y_w, yaw_w]（世界坐标系）
        root_pos_w = self.robot.data.root_pos_w  - self.env.scene.env_origins# (num_envs, 3)
        root_quat_w = self.robot.data.root_state_w[:, 3:7]  # (num_envs, 4)
        
        # 提取当前base的2D位置和yaw角
        current_pos_2d_w = root_pos_w[:, :2]  # (num_envs, 2) - x, y在世界坐标系
        # 计算当前yaw角
        w, x, y, z = root_quat_w.unbind(dim=-1)
        current_yaw_w = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y ** 2 + z ** 2))  # (num_envs,)
        
        # CSV中的目标位置：[x_w, y_w, yaw_w]
        target_pos_2d_w = target_pos[:, :2]  # (num_envs, 2) - 目标x, y在世界坐标系
        target_yaw_w = target_pos[:, 2]  # (num_envs,) - 目标yaw在世界坐标系
        
        # 7. 计算位置误差（在世界坐标系中，2D）
        pos_error_2d_w = target_pos_2d_w - current_pos_2d_w  # (num_envs, 2)
        
        # 8. 将位置误差从世界坐标系转换到base坐标系（2D旋转）
        # 从世界坐标系到base坐标系：旋转-yaw角
        # 旋转矩阵：R = [[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]]
        cos_yaw = torch.cos(current_yaw_w)  # (num_envs,)
        sin_yaw = torch.sin(current_yaw_w)  # (num_envs,)
        # 将世界坐标系中的误差转换到base坐标系
        pos_error_2d_b = torch.stack([
            cos_yaw * pos_error_2d_w[:, 0] - sin_yaw * pos_error_2d_w[:, 1],
            sin_yaw * pos_error_2d_w[:, 0] + cos_yaw * pos_error_2d_w[:, 1]
        ], dim=1)  # (num_envs, 2)
        
        # 9. 计算yaw角误差（直接在世界坐标系中，因为wz是绕z轴的角速度）
        yaw_error = target_yaw_w - current_yaw_w  # (num_envs,)
        # 将角度误差归一化到[-pi, pi]
        yaw_error = torch.atan2(torch.sin(yaw_error), torch.cos(yaw_error))
        
        # 10. 组合位置误差和角度误差
        pos_error = torch.cat([
            pos_error_2d_b,  # (num_envs, 2) - vx, vy的误差（base坐标系）
            yaw_error.unsqueeze(1)  # (num_envs, 1) - wz的误差
        ], dim=1)  # (num_envs, 3)
        
        # 11. 计算速度误差（位置误差的变化率）
        vel_error = (pos_error - self.prev_pos_error) / self.cfg.sim_dt  # (num_envs, 3)
        
        # 12. 使用PD控制器计算速度命令（vx, vy, wz）
        velocity_command_pd = self.cfg.kp * pos_error + self.cfg.kd * vel_error  # (num_envs, 3)
        
        # 12.1 根据位置误差动态调整前馈速度，避免超调（使用平滑的sigmoid函数）
        # 计算位置误差的绝对值（在base坐标系中）
        pos_error_magnitude = torch.norm(pos_error[:, :2], dim=1)  # (num_envs,) - 2D位置误差的模长
        
        # 定义衰减参数：使用sigmoid函数实现平滑过渡
        # 当位置误差较大时，前馈速度权重接近1.0
        # 当位置误差较小时，前馈速度权重接近0.0
        error_threshold = 0.10  # 衰减中心点（误差为0.10m时，衰减因子为0.5）
        error_steepness = 20.0  # sigmoid的陡峭程度（越大越陡，过渡越快）
        
        # 使用sigmoid函数计算平滑的衰减因子
        # sigmoid(x) = 1 / (1 + exp(-k*(x - x0)))
        # 这里我们希望：误差大时因子接近1，误差小时因子接近0
        # 所以使用：factor = sigmoid(steepness * (error - threshold))
        normalized_error = error_steepness * (pos_error_magnitude - error_threshold)
        decay_factor = torch.sigmoid(normalized_error)  # (num_envs,)
        
        # 对于x方向，如果已经超过目标位置（误差为负），使用更激进的衰减
        # pos_error[:, 0] 是x方向误差（base坐标系，向前为正）
        # 如果误差为负，说明已经超过目标，需要反向减速
        x_error = pos_error[:, 0]  # (num_envs,)
        
        # 对x方向使用更激进的衰减：当x_error < 0时，使用额外的衰减因子
        # 使用平滑的sigmoid过渡，而不是突然变为0
        x_overrun_factor = torch.sigmoid(30.0 * x_error)  # 当x_error < 0时，这个因子会快速衰减到接近0
        x_decay_factor = decay_factor * x_overrun_factor  # (num_envs,)
        
        # 将前馈速度加入vx和vy分量，并应用衰减因子
        velocity_command = velocity_command_pd.clone()
        velocity_command[:, 0] = velocity_command_pd[:, 0] + target_vel_ff[:, 0] * x_decay_factor  # vx = PD输出 + 衰减的前馈vx
        velocity_command[:, 1] = velocity_command_pd[:, 1] + target_vel_ff[:, 1] * decay_factor  # vy = PD输出 + 衰减的前馈vy
        # wz保持PD控制器的输出
        
        # 12.2 对速度命令进行低通滤波，使速度变化更平滑
        # 使用一阶低通滤波器：y[n] = alpha * x[n] + (1 - alpha) * y[n-1]
        # alpha越大，响应越快但可能不够平滑；alpha越小，越平滑但响应越慢
        filter_alpha = 0.7  # 滤波系数（0.7表示70%新值，30%旧值）
        velocity_command = filter_alpha * velocity_command + (1.0 - filter_alpha) * self.prev_velocity_command
        
        # 13. 限制速度命令范围
        # vx: [0.0, 0.6], vy: [-0.3, 0.3], wz: [-0.4, 0.4]
        velocity_command[:, 0] = torch.clamp(velocity_command[:, 0], min=0.0, max=0.6)  # vx
        velocity_command[:, 1] = torch.clamp(velocity_command[:, 1], min=-0.3, max=0.3)  # vy
        velocity_command[:, 2] = torch.clamp(velocity_command[:, 2], min=-0.4, max=0.4)  # wz

        # 分别判断各分量是否小于0.05（降低阈值，使用更平滑的过渡），并分别置0
        # 使用更小的阈值，避免突然停止
        velocity_command[:, 0] = torch.where(
            torch.abs(velocity_command[:, 0]) < 0.05, 
            torch.tensor(0.0, device=velocity_command.device, dtype=velocity_command.dtype), 
            velocity_command[:, 0]
        )
        velocity_command[:, 1] = torch.where(
            torch.abs(velocity_command[:, 1]) < 0.05, 
            torch.tensor(0.0, device=velocity_command.device, dtype=velocity_command.dtype), 
            velocity_command[:, 1]
        )
        velocity_command[:, 2] = torch.where(
            torch.abs(velocity_command[:, 2]) < 0.05, 
            torch.tensor(0.0, device=velocity_command.device, dtype=velocity_command.dtype), 
            velocity_command[:, 2]
        )
        
        # 获取环境原点
        env_origins = self.env.scene.env_origins  # (num_envs, 3)

        print("###################")
        print("target_pos_2d_w", target_pos_2d_w)
        print("current_pos_2d_w", current_pos_2d_w)
        print("velocity_command", velocity_command)
        print("pos_error_magnitude", pos_error_magnitude)
        print("x_decay_factor", x_decay_factor)

        # 14. 更新命令缓冲区
        # 前3维：速度命令（vx, vy, wz）- 通过PD控制器计算并限制范围
        self._command_buffer[:, :3] = velocity_command
        # 后6维：关节期望位置（直接从CSV读取）
        self._command_buffer[:, 3:] = joint_target_pos
        
        # 15. 保存当前误差和速度命令用于下次计算
        self.prev_pos_error = pos_error.clone()
        self.prev_velocity_command = velocity_command.clone()

    def _set_debug_vis_impl(self, debug_vis: bool):
        """实现调试可视化 - 可选"""
        # 如果您需要可视化命令，可以在这里实现
        pass

    def _debug_vis_callback(self, event):
        """调试可视化回调 - 可选"""
        # 如果您需要可视化命令，可以在这里实现
        pass