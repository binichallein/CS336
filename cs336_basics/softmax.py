import torch
import torch.nn as nn


class Softmax(nn.Module):
    def __init__(self):
        super().__init__()


    def forward(self, x, dim: int) -> torch.Tensor:
        # 在指定维度上找最大值（用于数值稳定性）
        x_max = x.max(dim=dim, keepdim=True).values
        # 计算 exp(x - max)
        x_exp = torch.exp(x - x_max)
        # 在指定维度上求和
        x_exp_sum = x_exp.sum(dim=dim, keepdim=True)
        # 归一化
        return x_exp / x_exp_sum