import torch
from utils.utils import cubic_interpolate_3d
import torch.nn.functional as F

def flow_loss_func(flow_preds, flow_gt, valid,
                   gamma=0.9,
                   **kwargs,
                   ):
    n_predictions = len(flow_preds)
    flow_loss = 0.0

    # exlude invalid pixels and extremely large diplacements
    mag = torch.sum(flow_gt ** 2, dim=1).sqrt()  # [B, D, H, W]
    valid = (valid >= 0.5)

    for i in range(n_predictions):
        i_weight = gamma ** (n_predictions - i - 1)

        i_loss = (flow_preds[i] - flow_gt).abs()
        flow_loss += i_weight * (i_loss).mean()

    epe = torch.sum((flow_preds[-1] - flow_gt) ** 2, dim=1).sqrt()

    if valid.max() < 0.5:
        pass

    epe = epe.view(-1)[valid.view(-1)]

    metrics = {
        'AEE': epe.mean().item(),
        '1px': (epe > 1).float().mean().item(),
        '3px': (epe > 3).float().mean().item(),
        '5px': (epe > 5).float().mean().item(),
    }

    return flow_loss, metrics

def flow_loss_func_unsupervised(flow_preds, img0, img1, gamma=0.9, removal_radius = 4, q = 0.1, h = 0.9, lg = 2/3, lm = 1/3):

    # Parameter initialization
    B, C, D, H, W = img0.shape
    removal_radius = removal_radius
    weight_scaling = sum([gamma ** (len(flow_preds)-i-1) for i in range(len(flow_preds))])
    
    valid_slice = (
        slice(None),
        slice(None),
        slice(removal_radius-1, D-removal_radius+1),
        slice(removal_radius-1, H-removal_radius+1),
        slice(removal_radius-1, W-removal_radius+1)
    )

    gray_loss = torch.tensor(0.0, device=img0.device)
    MrDGC = torch.tensor(0.0, device=img0.device)
    
    for scale_idx in range(len(flow_preds)):

        scale_weight = (gamma ** (len(flow_preds)-scale_idx-1)) / weight_scaling

        warped_img = warp(img1, flow_preds[scale_idx])

        pixel_diff = (img0[valid_slice] - warped_img[valid_slice]).abs() / 255.0

        gray_loss += scale_weight * (pixel_diff).mean() 

    MrDGC_loss = h * MrDGC(flow_preds[-1], flow_preds[2]) + q * MrDGC(flow_preds[-1], flow_preds[0])

    # Total loss
    total_loss = lg * gray_loss + lm * MrDGC_loss

    metrics = {
        'Gray': gray_loss.item(),
        'MrDGC': MrDGC_loss.item(),
        'Total': total_loss.item()
    }

    return total_loss, metrics

def gradient_abs_mean(tensor):

    grad_x = torch.gradient(tensor, dim=1, edge_order=2)[0]
    grad_y = torch.gradient(tensor, dim=2, edge_order=2)[0]
    grad_z = torch.gradient(tensor, dim=3, edge_order=2)[0]
            
    grid = torch.stack([grad_x, grad_y, grad_z], dim=1)
    return grid

def smooth_L1(flow):

    u = flow[:, 0, :, :, :]
    v = flow[:, 1, :, :, :]
    w = flow[:, 2, :, :, :]
        
    reg_u = gradient_abs_mean(u)
    reg_v = gradient_abs_mean(v)
    reg_w = gradient_abs_mean(w)
        
    return reg_u, reg_v, reg_w

def MrDGC(flow1, flow2):

    K = 20

    gu_1, gv_1, gw_1 = smooth_L1(flow1)
    gu_2, gv_2, gw_2 = smooth_L1(flow2)

    C0 = 1e-6

    diff_u = torch.sum(((gu_1 - gu_2).abs()), dim = 1)
    diff_v = torch.sum(((gv_1 - gv_2).abs()), dim = 1)
    diff_w = torch.sum(((gw_1 - gw_2).abs()), dim = 1)

    diff_u = (diff_u / K).mean()
    diff_v = (diff_v / K).mean()
    diff_w = (diff_w / K).mean()

    return (diff_u + diff_v + diff_w) / 3

def warp(input, flow):

    flow_u = flow[:, 0, :, :, :]
    flow_v = flow[:, 1, :, :, :]
    flow_w = flow[:, 2, :, :, :]

    _, _, d, h, w = input.size()
    grid_d, grid_h, grid_w = torch.meshgrid(torch.linspace(0, d-1, d), torch.linspace(0, h-1, h), torch.linspace(0, w-1, w), indexing='ij')

    xi = (flow_v + grid_w.to(flow.device)) / (h - 1) * 2 - 1
    yi = (flow_u + grid_h.to(flow.device)) / (w - 1) * 2 - 1
    zi = (flow_w + grid_d.to(flow.device)) / (d - 1) * 2 - 1
    grid = torch.stack((zi, yi, xi), dim=-1)

    output = cubic_interpolate_3d(input, grid)

    return output