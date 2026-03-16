import torch
import torch.nn.functional as F

from .geometry import coords_grid, generate_window_grid, normalize_coords


def global_correlation_softmax(feature0, feature1,
                               ):
    # global correlation
    b, c, d, h, w = feature0.shape
    feature0 = feature0.view(b, c, -1).permute(0, 2, 1)  # [B, D*H*W, C]
    feature1 = feature1.view(b, c, -1)  # [B, C, D*H*W]

    correlation = torch.matmul(feature0, feature1).view(b, d, h, w, d, h, w) / (c ** 0.5)  # [B, D, H, W, D, H, W]

    # flow from softmax
    init_grid = coords_grid(b, d, h, w).to(correlation.device)  # [B, 3, D, H, W]
    grid = init_grid.view(b, 3, -1).permute(0, 2, 1)  # [B, D*H*W, 3]

    correlation = correlation.view(b, h * w * d, h * w * d)  # [B, D*H*W, D*H*W]

    prob = F.softmax(correlation, dim=-1)  # [B, H*W*D, H*W*D]
    correspondence = torch.matmul(prob, grid).view(b, d, h, w, 3).permute(0, 4, 1, 2, 3)  # [B, 3, D, H, W]

    flow = correspondence - init_grid

    return flow, prob


def local_correlation_softmax(feature0, feature1, local_radius,
                              padding_mode='zeros',
                              ):
    b, c, d, h, w = feature0.size()

    coords_init = coords_grid(b, d, h, w).to(feature0.device)  # [B, 3, D, H, W]
    coords = coords_init.view(b, 3, -1).permute(0, 2, 1)  # [B, H*W*D, 3]
    
    local_radius_h = local_radius
    local_radius_w = local_radius
    local_radius_d = local_radius // 4

    local_d = 2 * local_radius_d + 1
    local_h = 2 * local_radius_h + 1
    local_w = 2 * local_radius_w + 1

    window_grid = generate_window_grid(-local_radius_d, local_radius_d,
                                       -local_radius_h, local_radius_h,
                                       -local_radius_w, local_radius_w,
                                       local_d, local_h, local_w, device=feature0.device)  # [2R+1, 2R+1, 2R+1, 3]

    window_grid = window_grid.reshape(-1, 3).repeat(b, 1, 1, 1)  # [B, 1, (2R+1)^3, 3]
    sample_coords = coords.unsqueeze(-2) + window_grid  # [B, D*H*W, (2R+1)^3, 3]
    sample_coords_softmax = sample_coords

    # exclude coords that are out of image space
    valid_x = (sample_coords[:, :, :, 0] >= 0) & (sample_coords[:, :, :, 0] < w)  # [B, D*H*W, (2R+1)^3]
    valid_y = (sample_coords[:, :, :, 1] >= 0) & (sample_coords[:, :, :, 1] < h)  # [B, D*H*W, (2R+1)^3]
    valid_z = (sample_coords[:, :, :, 2] >= 0) & (sample_coords[:, :, :, 2] < d)  # [B, D*H*W, (2R+1)^3]

    valid = (valid_x & valid_y & valid_z) # [B, D*H*W, (2R+1)^3], used to mask out invalid values when softmax

    # normalize coordinates to [-1, 1]
    sample_coords_norm = normalize_coords(sample_coords, d, h, w)  # [-1, 1]
    sample_coords_norm = sample_coords_norm.unsqueeze(-2)  # [B, D*H*W, (2R+1)^3, 1, 3]
    window_feature = F.grid_sample(feature1, sample_coords_norm,
                                   padding_mode=padding_mode, align_corners=True
                                   ).permute(0, 2, 1, 3, 4).squeeze(-1)  # [B, D*H*W, C, (2R+1)^3]
    feature0_view = feature0.permute(0, 2, 3, 4, 1).view(b, d * h * w, 1, c)  # [B, D*H*W, 1, C]
    corr = torch.matmul(feature0_view, window_feature).view(b, d * h * w, -1) / (c ** 0.5)  # [B, D*H*W, (2R+1)^3]
    # mask invalid locations
    corr[~valid] = -1e9

    prob = F.softmax(corr, -1)  # [B, D*H*W, (2R+1)^3]
    correspondence = torch.matmul(prob.unsqueeze(-2), sample_coords_softmax.squeeze(-2)).squeeze(-2).view(
        b, d, h, w, 3).permute(0, 4, 1, 2, 3)  # [B, 3, D, H, W]

    flow = correspondence - coords_init
    match_prob = prob

    return flow, match_prob
