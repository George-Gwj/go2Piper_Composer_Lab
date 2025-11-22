import torch
import numpy as np

class BridgeESDFGenerator:
    """桥体 ESDF 地图生成器 - 适配 Isaac Lab 2.3 / Isaac Sim 4.5"""
    
    def __init__(self, scene=None, resolution=0.05, grid_bounds=(-2.5, 2.5, -2.5, 2.5, 0, 1.0), device=None):
        """
        初始化 ESDF 生成器
        
        Args:
            scene: 场景对象（可选）
            resolution: 网格分辨率（米）
            grid_bounds: 网格边界 (x_min, x_max, y_min, y_max, z_min, z_max)
            device: 设备 ('cuda' 或 'cpu')，如果为 None 则自动选择（优先使用 GPU）
        """
        self.scene = scene
        self.resolution = resolution
        self.grid_bounds = grid_bounds
        # 如果未指定设备，自动选择：优先使用 GPU
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        
        # 计算网格维度
        self.x_min, self.x_max, self.y_min, self.y_max, self.z_min, self.z_max = grid_bounds
        self.x_size = self.x_max - self.x_min
        self.y_size = self.y_max - self.y_min
        self.z_size = self.z_max - self.z_min
        
        self.x_dim = int(self.x_size / resolution)
        self.y_dim = int(self.y_size / resolution)
        self.z_dim = int(self.z_size / resolution)
        
        # 将边界值转换为 torch tensor（支持 GPU）
        self.x_min_t = torch.tensor(self.x_min, device=device, dtype=torch.float32)
        self.x_max_t = torch.tensor(self.x_max, device=device, dtype=torch.float32)
        self.y_min_t = torch.tensor(self.y_min, device=device, dtype=torch.float32)
        self.y_max_t = torch.tensor(self.y_max, device=device, dtype=torch.float32)
        self.z_min_t = torch.tensor(self.z_min, device=device, dtype=torch.float32)
        self.z_max_t = torch.tensor(self.z_max, device=device, dtype=torch.float32)
        self.resolution_t = torch.tensor(resolution, device=device, dtype=torch.float32)
        
        print(f"ESDF Grid Dimensions: {self.x_dim} x {self.y_dim} x {self.z_dim}")
        print(f"Total grid points: {self.x_dim * self.y_dim * self.z_dim}")
        print(f"Device: {device}")
        
        # 创建网格坐标
        self._create_grid_coordinates()
        
        # ESDF 网格
        self.esdf_grid = None
        self.occupancy_grid = None
        
    def _create_grid_coordinates(self):
        """创建网格坐标系统"""
        # 创建网格点坐标（在指定设备上）
        x_coords = torch.linspace(self.x_min, self.x_max, self.x_dim, device=self.device)
        y_coords = torch.linspace(self.y_min, self.y_max, self.y_dim, device=self.device)
        z_coords = torch.linspace(self.z_min, self.z_max, self.z_dim, device=self.device)
        
        # 创建网格点张量
        xx, yy, zz = torch.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
        self.grid_points = torch.stack([xx, yy, zz], dim=-1)  # (x_dim, y_dim, z_dim, 3)
        
        # 展平的网格点，用于距离计算
        self.grid_points_flat = self.grid_points.reshape(-1, 3)
        
    def update_esdf(self):
        """更新 ESDF 地图（基于当前桥体位置）"""
        # 生成占据网格
        self.occupancy_grid = self._generate_occupancy_grid()
        
        # 计算 ESDF
        self.esdf_grid = self._compute_esdf()
        
        return self.esdf_grid
    
    def _generate_occupancy_grid(self):
        """生成占据网格（True=占据，False=自由）"""
        occupancy = torch.zeros((self.x_dim, self.y_dim, self.z_dim), dtype=torch.bool, device=self.device)
        
        # 桥体部件配置
        bridge_components = [
            {
                'name': 'bridge_top',
                'size': torch.tensor([0.6, 1.5, 0.2], device=self.device),
                'pos': torch.tensor([0.0, 0.0, 0.9], device=self.device)
            },
            {
                'name': 'bridge_leg1', 
                'size': torch.tensor([0.6, 0.2, 0.8], device=self.device),
                'pos': torch.tensor([0.0, -0.65, 0.4], device=self.device)
            },
            {
                'name': 'bridge_leg2',
                'size': torch.tensor([0.6, 0.2, 0.8], device=self.device),
                'pos': torch.tensor([0.0, 0.65, 0.4], device=self.device)
            }
        ]
        
        for component in bridge_components:
            obj_pos = component['pos']
            obj_size = component['size']
            
            # 计算物体的边界框
            obj_min = obj_pos - obj_size / 2
            obj_max = obj_pos + obj_size / 2
            
            # 找到在物体边界内的网格点
            in_range_x = (self.grid_points[:, :, :, 0] >= obj_min[0]) & (self.grid_points[:, :, :, 0] <= obj_max[0])
            in_range_y = (self.grid_points[:, :, :, 1] >= obj_min[1]) & (self.grid_points[:, :, :, 1] <= obj_max[1])
            in_range_z = (self.grid_points[:, :, :, 2] >= obj_min[2]) & (self.grid_points[:, :, :, 2] <= obj_max[2])
            
            # 标记占据的网格点
            occupancy |= (in_range_x & in_range_y & in_range_z)
        
        occupied_count = torch.sum(occupancy).item()
        print(f"Occupied voxels: {occupied_count} ({occupied_count/occupancy.numel()*100:.2f}%)")
        return occupancy
    
    def _compute_esdf(self):
        """计算欧几里得符号距离场"""
        if torch.sum(self.occupancy_grid) == 0:
            return torch.full((self.x_dim, self.y_dim, self.z_dim), float('inf'), device=self.device)
        
        # 获取所有占据点的位置
        occupied_indices = torch.where(self.occupancy_grid)
        occupied_points = self.grid_points[occupied_indices]  # (N_occupied, 3)
        
        # 为每个网格点计算到最近占据点的距离
        distances = torch.cdist(self.grid_points_flat, occupied_points, p=2)  # (N_grid, N_occupied)
        min_distances = torch.min(distances, dim=1)[0]  # (N_grid,)
        
        # 对于占据点本身，距离为 0
        occupied_flat_indices = (
            occupied_indices[0] * self.y_dim * self.z_dim + 
            occupied_indices[1] * self.z_dim + 
            occupied_indices[2]
        )
        min_distances[occupied_flat_indices] = 0.0
        
        # 重塑为 3D 网格
        return min_distances.reshape(self.x_dim, self.y_dim, self.z_dim)
    
    def get_distance_at_point(self, point, as_tensor=False):
        """获取指定点的 ESDF 距离"""
        if self.esdf_grid is None:
            if as_tensor or isinstance(point, torch.Tensor):
                return torch.tensor(float('inf'), device=self.device, dtype=torch.float32)
            return float('inf')
        
        # 确保 point 是 torch tensor
        if not isinstance(point, torch.Tensor):
            point = torch.tensor(point, device=self.device, dtype=torch.float32)
        elif point.device != self.device:
            point = point.to(self.device)
        
        grid_idx = self._world_to_grid_index(point)
        distance = self.esdf_grid[grid_idx[0], grid_idx[1], grid_idx[2]]
        
        return distance if as_tensor else distance.item()
    
    def _world_to_grid_index(self, world_point):
        """将世界坐标转换为网格索引"""
        x_idx = torch.round((world_point[0] - self.x_min_t) / self.resolution_t).long()
        y_idx = torch.round((world_point[1] - self.y_min_t) / self.resolution_t).long()
        z_idx = torch.round((world_point[2] - self.z_min_t) / self.resolution_t).long()
        
        # 限制索引在有效范围内
        x_idx = torch.clamp(x_idx, 0, self.x_dim - 1)
        y_idx = torch.clamp(y_idx, 0, self.y_dim - 1)
        z_idx = torch.clamp(z_idx, 0, self.z_dim - 1)
        
        return torch.stack([x_idx, y_idx, z_idx])
    
    def get_distance_at_points(self, points):
        """批量获取多个点的 ESDF 距离"""
        if self.esdf_grid is None:
            return torch.full((points.shape[0],), float('inf'), device=points.device, dtype=torch.float32)
        
        # 确保 points 在正确的设备上
        if points.device != self.device:
            points = points.to(self.device)
        
        # 批量转换为网格索引
        x_indices = torch.round((points[:, 0] - self.x_min_t) / self.resolution_t).long()
        y_indices = torch.round((points[:, 1] - self.y_min_t) / self.resolution_t).long()
        z_indices = torch.round((points[:, 2] - self.z_min_t) / self.resolution_t).long()
        
        # 限制索引范围
        x_indices = torch.clamp(x_indices, 0, self.x_dim - 1)
        y_indices = torch.clamp(y_indices, 0, self.y_dim - 1)
        z_indices = torch.clamp(z_indices, 0, self.z_dim - 1)
        
        # 批量查询
        return self.esdf_grid[x_indices, y_indices, z_indices]
    
    
    def get_grid_coordinates(self):
        """获取网格坐标"""
        return self.grid_points
    
    def visualize_esdf_slice(self, z_height=0.5):
        """可视化特定高度的 ESDF 切片"""
        import matplotlib.pyplot as plt
        
        if self.esdf_grid is None:
            print("ESDF grid not computed yet. Call update_esdf() first.")
            return
        
        # 找到最接近指定高度的 z 索引
        z_idx = int((z_height - self.z_min) / self.resolution)
        z_idx = max(0, min(z_idx, self.z_dim - 1))
        
        slice_data = self.esdf_grid[:, :, z_idx].numpy()
        
        plt.figure(figsize=(10, 8))
        im = plt.imshow(slice_data.T, 
                       extent=[self.x_min, self.x_max, self.y_min, self.y_max],
                       origin='lower', 
                       cmap='RdYlBu_r',
                       vmin=0, vmax=1.0)  # 限制颜色范围到 1.0 米以内
        
        plt.colorbar(im, label='Distance to Bridge (m)')
        plt.title(f'ESDF Slice at z={z_height:.2f}m (Resolution: {self.resolution}m)')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        
        # 标记桥体位置
        plt.plot(0.0, 0.0, 'ks', markersize=8, label='Bridge Center')
        plt.legend()
        
        plt.tight_layout()
        plt.show()
    
    def save_esdf(self, filepath):
        """保存 ESDF 网格到文件"""
        if self.esdf_grid is not None:
            data = {
                'esdf_grid': self.esdf_grid.numpy(),
                'grid_bounds': self.grid_bounds,
                'resolution': self.resolution,
                'grid_dimensions': (self.x_dim, self.y_dim, self.z_dim)
            }
            np.savez(filepath, **data)
            print(f"ESDF saved to {filepath}")
    
    def load_esdf(self, filepath):
        """从文件加载 ESDF 网格"""
        data = np.load(filepath)
        self.esdf_grid = torch.tensor(data['esdf_grid'], device=self.device)
        self.grid_bounds = tuple(data['grid_bounds'])
        self.resolution = float(data['resolution'])
        print(f"ESDF loaded from {filepath}")
    
    def to(self, device):
        """将 ESDF 生成器移动到指定设备"""
        self.device = device
        # 移动边界值 tensor
        self.x_min_t = self.x_min_t.to(device)
        self.x_max_t = self.x_max_t.to(device)
        self.y_min_t = self.y_min_t.to(device)
        self.y_max_t = self.y_max_t.to(device)
        self.z_min_t = self.z_min_t.to(device)
        self.z_max_t = self.z_max_t.to(device)
        self.resolution_t = self.resolution_t.to(device)
        # 移动网格点
        if hasattr(self, 'grid_points'):
            self.grid_points = self.grid_points.to(device)
            self.grid_points_flat = self.grid_points_flat.to(device)
        # 移动 ESDF 网格
        if self.esdf_grid is not None:
            self.esdf_grid = self.esdf_grid.to(device)
        if self.occupancy_grid is not None:
            self.occupancy_grid = self.occupancy_grid.to(device)
        return self