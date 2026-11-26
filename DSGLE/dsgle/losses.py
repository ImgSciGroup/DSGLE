"""Charbonnier reconstruction and Sobel edge losses."""

import torch
import torch.nn.functional as F


def charbonnier_loss(pred, target, epsilon=1e-6):
    """Charbonnier损失：平滑L1损失，对离群值鲁棒。"""
    return torch.mean(torch.sqrt((pred - target)**2 + epsilon**2))


def edge_loss(pred, target):
    """边缘损失：使用Sobel算子约束预测与目标的边缘一致性。"""
    orig_dtype = pred.dtype

    pred_float = pred.float()
    target_float = target.float()

    B, C, H, W = pred_float.shape

    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=torch.float32,
                           device=pred.device)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=torch.float32,
                           device=pred.device)

    sobel_x = sobel_x.view(1, 1, 3, 3).repeat(C, 1, 1, 1)
    sobel_y = sobel_y.view(1, 1, 3, 3).repeat(C, 1, 1, 1)

    pred_grad_x = torch.nn.functional.conv2d(pred_float, sobel_x, padding=1, groups=C)
    pred_grad_y = torch.nn.functional.conv2d(pred_float, sobel_y, padding=1, groups=C)
    target_grad_x = torch.nn.functional.conv2d(target_float, sobel_x, padding=1, groups=C)
    target_grad_y = torch.nn.functional.conv2d(target_float, sobel_y, padding=1, groups=C)

    pred_edge = torch.sqrt(pred_grad_x**2 + pred_grad_y**2 + 1e-6)
    target_edge = torch.sqrt(target_grad_x**2 + target_grad_y**2 + 1e-6)

    loss = F.l1_loss(pred_edge, target_edge)
    return loss.to(orig_dtype)
