import torch
import torch.nn.functional as F


import torch

def coords_grid(b, d, h, w, homogeneous=False, device=None):
    z, y, x = torch.meshgrid(
        torch.arange(d), torch.arange(h), torch.arange(w), indexing='ij')  # [D, H, W]

    stacks = [x, y, z]

    if homogeneous:
        ones = torch.ones_like(x)  # [D, H, W]
        stacks.append(ones)

    grid = torch.stack(stacks, dim=0).float()  # [3, D, H, W] 

    grid = grid[None].repeat(b, 1, 1, 1, 1)  # [B, 3, D, H, W] 

    if device is not None:
        grid = grid.to(device)

    return grid


def generate_window_grid(d_min, d_max, h_min, h_max, w_min, w_max, len_d, len_h, len_w, device=None):
    assert device is not None

    z, y, x = torch.meshgrid([torch.linspace(d_min, d_max, len_d, device=device),
                              torch.linspace(h_min, h_max, len_h, device=device),
                              torch.linspace(w_min, w_max, len_w, device=device)],
                             indexing='ij'
                             )
    grid = torch.stack((x, y, z), -1).float()  # [D, H, W, 3]

    return grid


def normalize_coords(coords, d, h, w):
    # coords: [B, D, H, W, 3]
    c = torch.Tensor([(w - 1) / 2., (h - 1) / 2.,(d - 1) / 2.]).float().to(coords.device)
    return (coords - c) / c  # [-1, 1]


def bilinear_sample(img, sample_coords, mode='bilinear', padding_mode='zeros', return_mask=False):
    # img: [B, C, D, H, W]
    # sample_coords: [B, 3, D, H, W] in image scale
    if sample_coords.size(1) != 3:  # [B, D, H, W, 3]
        sample_coords = sample_coords.permute(0, 4, 1, 2, 3)

    b, _, d, h, w = sample_coords.shape

    # Normalize to [-1, 1]
    x_grid = 2 * sample_coords[:, 0] / (w - 1) - 1
    y_grid = 2 * sample_coords[:, 1] / (h - 1) - 1
    z_grid = 2 * sample_coords[:, 2] / (d - 1) - 1

    grid = torch.stack([x_grid, y_grid, z_grid], dim=-1)  # [B, D, H, W, 3]

    img = F.grid_sample(img, grid, mode=mode, padding_mode=padding_mode, align_corners=True)

    if return_mask:
        mask = (x_grid >= -1) & (y_grid >= -1) & (x_grid <= 1) & (y_grid <= 1)&(z_grid >= -1) & (z_grid <= 1)# [B, H, W]

        return img, mask

    return img


def flow_warp(feature, flow, mask=False, padding_mode='zeros'):
    b, c, d, h, w = feature.size()
    assert flow.size(1) == 3
    # [B, 3, D, H, W]
    grid = coords_grid(b, d, h, w).to(flow.device) + flow  # [B, 3, D, H, W]

    return bilinear_sample(feature, grid, padding_mode=padding_mode,
                           return_mask=mask)
    