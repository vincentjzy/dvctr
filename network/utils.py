import torch

from .position import PositionEmbeddingSine
from torch import Tensor
from typing import List
from functools import partial
import torch.nn.functional as F

def split_feature(feature,
                  num_splits=2,
                  channel_last=False,
                  ):
    if channel_last:
        b, d, h, w, c = feature.size()
        assert h % num_splits == 0 and w % num_splits == 0 and d % num_splits == 0

        b_new = b * num_splits * num_splits * num_splits
        h_new = h // num_splits
        w_new = w // num_splits
        d_new = d // num_splits

        feature = feature.view(b, num_splits, d // num_splits, num_splits, h // num_splits, num_splits, w // num_splits,
                               c
                               ).permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(b_new, d_new, h_new, w_new,
                                                                         c)  # [B*K*K, D/K, H/K, W/K, C]
    else:  # [B, C, D, H, W]
        b, c, d, h, w = feature.size()

        assert h % num_splits == 0 and w % num_splits == 0 and d % num_splits == 0

        b_new = b * num_splits * num_splits * num_splits
        h_new = h // num_splits
        w_new = w // num_splits
        d_new = d // num_splits

        feature = feature.view(b, c, num_splits, d // num_splits, num_splits, h // num_splits, num_splits,
                               w // num_splits
                               ).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b_new, c, d_new, h_new,
                                                                         w_new)  # [B*K*K, C, D/K, H/K, W/K]

    return feature

def merge_splits(splits,
                 num_splits=2,
                 channel_last=False,
                 ):
    if channel_last:  # [B*K*K, H/K, W/K, C]
        b, d, h, w, c = splits.size()
        new_b = b // num_splits // num_splits // num_splits

        splits = splits.view(new_b, num_splits, num_splits, num_splits, d, h, w, c)
        merge = splits.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(
            new_b, num_splits * d, num_splits * h, num_splits * w, c)  # [B, D, H, W, C]
    else:  # [B*K*K*K, C, D/K, H/K, W/K]
        b, c, d, h, w = splits.size()
        new_b = b // num_splits // num_splits // num_splits

        splits = splits.view(new_b, num_splits, num_splits, num_splits, c, d, h, w)
        merge = splits.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous().view(
            new_b, c, num_splits*d, num_splits * h, num_splits * w)  # [B, C, D, H, W]

    return merge

def normalize_img(img0, img1):
    # Grayscale image
    img0 = img0 / 255
    img1 = img1 / 255

    return img0, img1


def feature_add_position(feature0, feature1, attn_splits, feature_channels):

    pos_enc = PositionEmbeddingSine(num_pos_feats=feature_channels // 3)

    if attn_splits > 1:  # add position in splited window
        feature0_splits = split_feature(feature0, num_splits=attn_splits)
        feature1_splits = split_feature(feature1, num_splits=attn_splits)

        position = pos_enc(feature0_splits)

        feature0_splits = feature0_splits + position
        feature1_splits = feature1_splits + position

        feature0 = merge_splits(feature0_splits, num_splits=attn_splits)
        feature1 = merge_splits(feature1_splits, num_splits=attn_splits)
    else:
        position = pos_enc(feature0)

        feature0 = feature0 + position
        feature1 = feature1 + position

    return feature0, feature1

# https://github.com/pytorch/pytorch/blob/0.4.1/torch/nn/functional.py#L3133
# use for unfold3D, which is 3D version of unfold
# pythorch unfold3D is not implemented yet
def unfold3D(
            input: Tensor,
            kernel_size: List[int],
            dilation: List[int],
            padding: List[int],
            stride: List[int],
            ) -> Tensor:
        if len(kernel_size) != 3:
            raise ValueError("im2col(): only 3D kernel supported")
        if len(dilation) != 3:
            raise ValueError ("im2col(): only 3D dilation supported")
        if len(padding) != 3:
            raise ValueError ("im2col(): only 3D padding supported")
        if len(stride) != 3:
            raise ValueError ("im2col(): only 3D stride supported")

        def check_positive(param, param_name, strict=True):
            cond = all(p > 0 for p in param) if strict else all(p >= 0 for p in param)
            
            if  not cond:
                raise ValueError(f"{param_name} should be greater {'than' if strict else 'or equal to'} zero, but got {param}")
        

        check_positive(kernel_size, "kernel_size")
        check_positive(dilation, "dilation")
        check_positive(dilation, "padding", strict=False)
        check_positive(stride, "stride")

        shape = input.shape
        ndim = len(shape)
        if not (ndim in (5, 4) and all(d != 0 for d in shape[-3:])):
            raise ValueError(
                "Expected 4D or 5D (batch mode) tensor for input with possible 0 batch size "
                f"and non-zero dimensions, but got: {tuple(shape)}")
        output_size = tuple(
            1 + (out + 2 * pad - dil * (ker - 1) - 1) // st
            for out, pad, dil, ker, st in zip(
                shape[-3:], padding, dilation, kernel_size, stride
            )
        )

        if not all(c > 0 for c in output_size):
            raise ValueError(
                f"Given an input with spatial size {tuple(shape[-2:])}, "
                f"kernel_size={kernel_size}, dilation={dilation}, "
                f"padding={padding}, stride={stride}, "
                "the calculated shape of the array of sliding blocks "
                f"is {output_size}, but its components must be at least one."
            )
        batched_input = ndim == 5
        if not batched_input:
            input = input.unsqueeze(0)

        batch_dim, channel_dim, input_d, input_h, input_w = input.shape

        stride_d, stride_h, stride_w = stride
        padding_d, padding_h, padding_w = padding
        dilation_d, dilation_h, dilation_w = dilation
        kernel_d, kernel_h, kernel_w = kernel_size

        blocks_depth_indices = _im2col_col2im_indices_along_dim(
            input_d, kernel_d, dilation_d, padding_d, stride_d, input.device
        )
        blocks_row_indices = _im2col_col2im_indices_along_dim(
            input_h, kernel_h, dilation_h, padding_h, stride_h, input.device
        )
        blocks_col_indices = _im2col_col2im_indices_along_dim(
            input_w, kernel_w, dilation_w, padding_w, stride_w, input.device
        )

        # Note that F.pad takes (padding_left, padding_right, padding_top, padding_bottom)
        # ugh
        padded_input = F.pad(input, (padding_d, padding_d, padding_w, padding_w, padding_h, padding_h))

        blocks_depth_indices = blocks_depth_indices.unsqueeze(0).unsqueeze(0).unsqueeze(0).unsqueeze(0)  # Shape: [num_blocks_d, 1, 1, 1]
        blocks_row_indices = blocks_row_indices.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)     # Shape: [1, num_blocks_h, 1, 1]
        blocks_col_indices = blocks_col_indices.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) 
        output = padded_input[:, :, 
                            blocks_depth_indices, 
                            blocks_row_indices, 
                            blocks_col_indices]
        output = output.permute(0, 1, 6, 4, 2, 7, 5, 3)
        num_blocks_depth = blocks_depth_indices.size(5)
        num_blocks_row = blocks_row_indices.size(3)
        num_blocks_col = blocks_col_indices.size(1)
        output = output.reshape(
            batch_dim, channel_dim * kernel_h * kernel_w * kernel_d, num_blocks_row * num_blocks_col * num_blocks_depth
        )
        if not batched_input:
            output = output.squeeze(0)

        return output

def _im2col_col2im_indices_along_dim(
        input_d, kernel_d, dilation_d, padding_d, stride_d, device
        ):
        """Utility function to implement im2col and col2im"""
        blocks_d = input_d + padding_d * 2 - dilation_d * (kernel_d - 1)

        arange_kw = partial(torch.arange, dtype=torch.int64, device=device)

        # Stride kernel over input and find starting indices along dim d
        blocks_d_indices = arange_kw(0, blocks_d, stride_d).unsqueeze(0)
        # Apply dilation on kernel and find its indices along dim d
        kernel_grid = arange_kw(0, kernel_d * dilation_d, dilation_d).unsqueeze(-1)
        # Broadcast and add kernel starting positions (indices) with
        # kernel_grid along dim d, to get block indices along dim d
        return blocks_d_indices + kernel_grid