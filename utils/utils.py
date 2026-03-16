import torch
import torch.nn.functional as F
from torch import Tensor
from typing import List
from functools import partial
import torch.nn as nn



class InputPadder:
    """ Pads images such that dimensions are divisible by 8 """

    def __init__(self, dims, mode='sintel', padding_factor=8):
        self.d, self.ht, self.wd = dims[-3:]
        pad_d = (((self.d // padding_factor) + 1) * padding_factor - self.d) % padding_factor
        pad_ht = (((self.ht // padding_factor) + 1) * padding_factor - self.ht) % padding_factor
        pad_wd = (((self.wd // padding_factor) + 1) * padding_factor - self.wd) % padding_factor
        if mode == 'sintel':
            self._pad = [pad_wd // 2, pad_wd - pad_wd // 2, pad_ht // 2, pad_ht - pad_ht // 2, pad_d // 2, pad_d - pad_d // 2]
        else:
            self._pad = [pad_wd // 2, pad_wd - pad_wd // 2, 0, pad_ht, pad_d // 2, pad_d - pad_d // 2]

    def pad(self, *inputs):
        return [F.pad(x, self._pad, mode='replicate') for x in inputs]

    def unpad(self, x):
        d, ht, wd = x.shape[-3:]
        c = [self._pad[4], d - self._pad[5], self._pad[2], ht - self._pad[3], self._pad[0], wd - self._pad[1]]
        return x[..., c[0]:c[1], c[2]:c[3], c[4]:c[5]]


def coords_grid(batch, dt, ht, wd, normalize=False):
    if normalize:  # [-1, 1]
        coords = torch.meshgrid(2 * torch.arange(dt) / (dt - 1) - 1,
                                2 * torch.arange(ht) / (ht - 1) - 1,
                                2 * torch.arange(wd) / (wd - 1) - 1,
                                indexing='ij')
    else:
        coords = torch.meshgrid(torch.arange(dt), torch.arange(ht), torch.arange(wd), indexing='ij')
    coords = torch.stack(coords[::-1], dim=0).float()
    return coords[None].repeat(batch, 1, 1, 1, 1)  # [B, 3, D, H, W]



def compute_out_of_boundary_mask(flow):
    # flow: [B, 3, D, H, W]
    assert flow.dim() == 5 and flow.size(1) == 3
    b, _, d, h, w = flow.shape
    init_coords = coords_grid(b, d, h, w).to(flow.device)
    corres = init_coords + flow  # [B, 3, D, H, W]
    
    max_d = d - 1
    max_w = w - 1
    max_h = h - 1

    valid_mask = (corres[:, 0] >= 0) & (corres[:, 0] <= max_d) & (corres[:, 1] >= 0) & (corres[:, 1] <= max_w) & (corres[:, 1] >= 0) & (corres[:, 1] <= max_h)

    # in case very large flow
    flow_mask = (flow[:, 0].abs() <= max_d) & (flow[:, 1].abs() <= max_w) & (flow[:, 3].abs() <= max_h)

    valid_mask = valid_mask & flow_mask

    return valid_mask  # [B, H, W]


def count_parameters(model):
    num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return num


def gaussian_filter(input_tensor: torch.Tensor, kernel_size: int, sigma: float):
    '''
    input_tensor: (B, C, D, H, W) -> torch.Tensor
    output_tensor: (B, C, D, H, W) -> torch.Tensor
    '''
    assert kernel_size % 2 == 1, "Kernel size must be odd."
    ax = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
    xx, yy, zz = torch.meshgrid(ax, ax, ax, indexing='ij')
    kernel = torch.exp(-(xx**2 + yy**2 + zz**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    kernel = kernel.unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
    kernel = kernel.to(input_tensor.device)
    padding = kernel.shape[-1] // 2 

    output_tensor = F.conv3d(input_tensor, kernel, padding=padding)
    return output_tensor

def cubic_interpolate_3d(input, grid, align_corners=True):
    """
    Performs 3D cubic interpolation on the input tensor at the specified grid locations.
    Args:
        input (torch.Tensor): Input tensor of shape (N, C, D_in, H_in, W_in).
        grid (torch.Tensor): Grid tensor of shape (N, D_out, H_out, W_out, 3) with normalized coordinates in the range [-1, 1].
        align_corners (bool): Whether to align the corners when normalizing coordinates.
    Returns:
        torch.Tensor: Interpolated output tensor of shape (N, C, D_out, H_out, W_out).
    """
    N, C, D_in, H_in, W_in = input.shape
    _, D_out, H_out, W_out, _ = grid.shape

    if align_corners:
        x = (grid[..., 0] + 1) / 2 * (D_in - 1)
        y = (grid[..., 1] + 1) / 2 * (H_in - 1)
        z = (grid[..., 2] + 1) / 2 * (W_in - 1)
    else:
        x = (grid[..., 0] + 1) * D_in / 2 - 0.5
        y = (grid[..., 1] + 1) * H_in / 2 - 0.5
        z = (grid[..., 2] + 1) * W_in / 2 - 0.5

    i = torch.floor(x).long()
    j = torch.floor(y).long()
    k = torch.floor(z).long()
    dx = x - i.float()
    dy = y - j.float()
    dz = z - k.float()

    offsets = torch.tensor([-1, 0, 1, 2], device=input.device)
    i = (i.unsqueeze(-1) + offsets).clamp(0, D_in-1)
    j = (j.unsqueeze(-1) + offsets).clamp(0, H_in-1)
    k = (k.unsqueeze(-1) + offsets).clamp(0, W_in-1)

    def cubic_kernel(s, a=-0.5):
        abs_s = torch.abs(s)
        mask1 = (abs_s <= 1).float()
        mask2 = ((abs_s > 1) & (abs_s < 2)).float()
        return mask1 * ((a+2)*abs_s**3 - (a+3)*abs_s**2 + 1) + mask2 * (a*abs_s**3 - 5*a*abs_s**2 + 8*a*abs_s - 4*a)

    s_d = dx.unsqueeze(-1) + torch.tensor([1., 0., -1., -2.], device=input.device)
    w_d = cubic_kernel(s_d)
    s_h = dy.unsqueeze(-1) + torch.tensor([1., 0., -1., -2.], device=input.device)
    w_h = cubic_kernel(s_h)
    s_w = dz.unsqueeze(-1) + torch.tensor([1., 0., -1., -2.], device=input.device)
    w_w = cubic_kernel(s_w)

    weights = torch.einsum('...i,...j,...k->...ijk', w_d, w_h, w_w)

    i = i.view(N, D_out, H_out, W_out, 4, 1, 1).expand(-1, -1, -1, -1, -1, 4, 4)
    j = j.view(N, D_out, H_out, W_out, 1, 4, 1).expand(-1, -1, -1, -1, 4, -1, 4)
    k = k.view(N, D_out, H_out, W_out, 1, 1, 4).expand(-1, -1, -1, -1, 4, 4, -1)

    input_values = input.permute(0, 2, 3, 4, 1)[torch.arange(N)[:, None, None, None, None, None, None],i, j, k, :]

    output = torch.einsum('...ijkc,...ijk->...c', input_values, weights)
    return output.permute(0, 4, 1, 2, 3)