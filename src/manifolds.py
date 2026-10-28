import math
import torch

import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F


class Hyperboloid(nn.Module):
    def __init__(self, k=1.0):
        """
        Hyperboloid Manifold Model independent of geoopt.
        Constraint: -x0^2 + x1^2 + ... + xn^2 = -k
        """
        super().__init__()
        self.k = k            
        self.min_norm = 1e-15
        # 定义 eps，根据数据类型选择精度
        self.eps = {torch.bfloat16: 1e-7, torch.float32: 1e-7, torch.float64: 1e-15}

    def expmap0(self, u, *, project=True, dim=-1):
        """
        Exponential map at the origin (north pole) with numerical stability.
        Args:
            u: Spatial part of tangent vector at origin of shape [..., n]
               (Assuming the 0-th coordinate of tangent vector is implicitly 0)
            project: (Not used for logic, kept for API compatibility)
            dim: Dimension of the coordinates
        Returns:
            Point on manifold of shape [..., n+1]
        """
        k = self.k
        sqrt_k = torch.sqrt(k)
        # ---------------------------------------------------------
        # 修改点 1: u 本身就是空间分量，不需要切片 (narrow)
        # 输入维度: n -> u_spatial 维度: n
        # ---------------------------------------------------------
        u_spatial = u 
        # Compute norm of spatial part
        u_norm = torch.norm(u_spatial, dim=dim, keepdim=True)
        u_norm = torch.clamp(u_norm, min=self.min_norm)
        # Compute scaling factor with clamping for numerical stability
        scaled_norm = u_norm / sqrt_k
        scaled_norm = torch.clamp(scaled_norm, max=math.asinh(2 ** 15))
        # Time coordinate: sqrt(k) * cosh(||u||/sqrt(k))
        # 结果维度: 1
        time_coord = sqrt_k * torch.cosh(scaled_norm)
        # Spatial coordinates: sqrt(k) * sinh(||u||/sqrt(k)) * u / ||u||
        # 结果维度: n
        spatial_coords = sqrt_k * torch.sinh(scaled_norm) * u_spatial / u_norm
        # Concatenate time and spatial coordinates
        # 结果维度: n+1
        result = torch.cat([time_coord, spatial_coords], dim=dim)
        return result

    def logmap0(self, x, *, dim=-1):
        """
        Logarithmic map at the origin (north pole) with numerical stability.
        Args:
            x: Point on manifold of shape [..., n+1]
            dim: Dimension of the coordinates
        Returns:
            Spatial part of tangent vector at origin of shape [..., n]
        """
        k = self.k
        sqrt_k = torch.sqrt(k)
        # Extract time and spatial coordinates
        # x_time 维度: 1
        x_time = x.narrow(dim, 0, 1)  
        # x_spatial 维度: n
        x_spatial = x.narrow(dim, 1, x.size(dim) - 1) 
        # Compute norm of spatial part
        x_spatial_norm = torch.norm(x_spatial, dim=dim, keepdim=True)
        x_spatial_norm = torch.clamp(x_spatial_norm, min=self.min_norm)
        # Compute distance to origin: sqrt(k) * acosh(x₀/sqrt(k))
        acosh_arg = x_time / sqrt_k
        acosh_arg = torch.clamp(acosh_arg, min=1.0 + self.eps[x.dtype])
        dist = sqrt_k * torch.acosh(acosh_arg)
        # Compute tangent vector spatial part
        # Spatial part: dist * x_spatial / ||x_spatial||
        # 结果维度: n
        tangent_spatial = dist * x_spatial / x_spatial_norm
        return tangent_spatial

    def dist_iso(self, x, y, keepdim=False):
        """
        x: [batch, n+1]  (Lorentz coordinates)
        y: [batch, n+1]  (Target direction provider)
        c : 曲率，对于geoopt中的lorentz model的k，c=1/k
        """
        c=1.0/self.k
        # 1. 提取空间分量
        x_spatial = x[..., 1:]
        y_spatial = y[..., 1:]
        # 2. 计算空间分量的模长 squared (即 ||u||^2)
        x_spatial_norm_sq = x_spatial.pow(2).sum(dim=-1, keepdim=True)
        # 3. 计算空间分量的 Cosine Similarity
        # 注意：这里只计算空间部分的角度
        cos_theta = F.cosine_similarity(x_spatial, y_spatial, dim=-1).unsqueeze(-1)
        cos_theta = cos_theta.clamp(-1.0 + self.eps[x.dtype], 1.0 - self.eps[x.dtype])
        # 4. 计算核心项: 1 + c * ||u||^2 * (1 - cos_theta)
        # 这里的 term 即为 sinh^2(sqrt(c)*d0) * (1-cos)
        delta = c * x_spatial_norm_sq * (1 - cos_theta)
        # 5. Arccosh
        sqrt_c = c ** 0.5
        dist = (1 / sqrt_c) * torch.acosh((1 + delta).clamp_min(1.0 + 1e-7))
        if not keepdim:
            dist = dist.squeeze(-1)
        return dist
    
    def mydist2(self, x, y, *, dim=-1, keepdim=False):
        """
        Squared Lorentzian distance with EXPLICIT broadcasting logic.
        d^2 = -2k - 2<x, y>_L
        <x, y>_L = -x0*y0 + x1*y1 + ... + xn*yn
        """
        prod = x * y
        # 时间分量乘积 (index 0)
        time_prod = prod[..., 0]
        # 空间分量乘积求和 (index 1 to end)
        spatial_prod = prod[..., 1:].sum(dim=-1)
        # 闵可夫斯基内积
        inner_prod = -time_prod + spatial_prod
        # 距离公式
        d2 = -2 * self.k - 2 * inner_prod
        d2 = torch.clamp(d2, min=1e-15)
        # 这里的输出应该是 [Batch, Chunk]
        return d2

    def mydist2_small(self, x, y, *, dim=-1, keepdim=False, eps: float = 1e-15):
        """
        Squared Lorentzian distance.
        d^2 = -2k - 2 <x, y>_L
        <x, y>_L = -x0*y0 + sum_{i=1..d} xi*yi
        Supports:
        - x: [N, D], y: [M, D]           -> returns [N, M]
        - x: [N, 1, D], y: [1, M, D]     -> returns [N, M]
        - x/y already broadcasted [N, M, D] -> returns [N, M]
        - also supports trailing dims, but pairwise path is for 2D inputs.
        Note: D here is (d+1) including time component at index 0.
        """
        x = x.float()
        y = y.to(device=x.device, dtype=torch.float32)
        k = self.k.to(device=x.device, dtype=torch.float32) if torch.is_tensor(self.k) else float(self.k)

        autocast_device = x.device.type
        autocast_context = torch.amp.autocast(device_type=autocast_device, enabled=False)
        # Fast path: pairwise (no [N,M,D] construction)
        with autocast_context:
            if x.dim() == 2 and y.dim() == 2:
                if x.size(-1) != y.size(-1):
                    raise ValueError(f"Shape mismatch: x {tuple(x.shape)} vs y {tuple(y.shape)}")
                # Split time and space
                x0 = x[:, 0:1]          # [N,1]
                y0 = y[:, 0:1]          # [M,1]
                xs = x[:, 1:]           # [N,d]
                ys = y[:, 1:]           # [M,d]
                # spatial inner: xs @ ys^T -> [N,M]
                spatial = xs @ ys.t()
                # time inner: -(x0 @ y0^T) -> [N,M] with the Lorentz sign
                time = -(x0 @ y0.t())
                inner = time + spatial  # [N,M] = <x,y>_L
                d2 = -2.0 * k - 2.0 * inner
                d2 = torch.clamp(d2, min=eps)
                if keepdim:
                    # emulate keepdim on the "pairwise dim": add a singleton at the end
                    return d2.unsqueeze(-1)
                return d2
            # Fallback: broadcasted / legacy path (works for [N,M,D] etc.)
            prod = x * y
            time_prod = prod[..., 0]
            spatial_prod = prod[..., 1:].sum(dim=-1)
            inner_prod = -time_prod + spatial_prod
            d2 = -2.0 * k - 2.0 * inner_prod
            d2 = torch.clamp(d2, min=eps)
            if keepdim:
                return d2.unsqueeze(-1)
            return d2
    
    def inner(self, x, y, *, dim=-1, keepdim=False):
        """
        计算闵可夫斯基内积 (Lorentz inner product)
        <x, y>_L = -x0*y0 + x1*y1 + ... + xn*yn
        """
        # 支持自动广播 x * y
        prod = x * y
        
        # 提取时间分量 (第0维) 和 空间分量 (第1维及之后)
        # 使用 narrow 可以保持维度，方便后续处理
        time_prod = prod.narrow(dim, 0, 1)
        spatial_prod = prod.narrow(dim, 1, prod.size(dim) - 1)
        
        # 求和空间分量
        spatial_sum = spatial_prod.sum(dim=dim, keepdim=True)
        
        # 组合: -time + spatial
        res = -time_prod + spatial_sum
        
        if not keepdim:
            res = res.squeeze(dim)
        return res

    def dist(self, x, y, *, dim=-1, keepdim=False):
        """
        计算两点间的测地线距离 (Geodesic distance).
        公式: d(x, y) = sqrt(k) * arccosh( -<x, y>_L / k )
        """
        k = self.k
        sqrt_k = torch.sqrt(k)
        
        # 1. 计算闵可夫斯基内积
        # 结果维度: [..., 1] (如果 keepdim=True)
        inner_prod = self.inner(x, y, dim=dim, keepdim=True)
        
        # 2. 计算 arccosh 的参数
        # 注意: <x, y>_L 总是 <= -k，所以 -inner_prod / k 总是 >= 1
        # 我们添加 clamp 防止数值误差导致参数略小于 1 (导致 NaN)
        cos_dist = -inner_prod / k
        cos_dist = torch.clamp(cos_dist, min=1.0 + self.eps[x.dtype])
        
        # 3. 计算距离
        # arccosh 之后乘以曲率半径 sqrt(k)
        dist_val = sqrt_k * torch.acosh(cos_dist)
        
        if not keepdim:
            dist_val = dist_val.squeeze(dim)
            
        return dist_val

    def dist0(self, x, *, dim=-1, keepdim=False):
        """
        计算点 x 到原点 (North Pole) 的测地线距离.
        原点 o = (sqrt(k), 0, ..., 0)
        公式简化后: d(x, o) = sqrt(k) * arccosh( x0 / sqrt(k) )
        """
        k = self.k
        sqrt_k = torch.sqrt(k)
        
        # 1. 提取时间分量 x0
        # x 的形状是 [..., D+1], x0 是第一个坐标
        x0 = x.narrow(dim, 0, 1)
        
        # 2. 计算参数 x0 / sqrt(k)
        # 理论上 x0 >= sqrt(k)，所以 ratio >= 1
        ratio = x0 / sqrt_k
        ratio = torch.clamp(ratio, min=1.0 + self.eps[x.dtype])
        
        # 3. 计算距离
        dist_val = sqrt_k * torch.acosh(ratio)
        
        if not keepdim:
            dist_val = dist_val.squeeze(dim)
            
        return dist_val
