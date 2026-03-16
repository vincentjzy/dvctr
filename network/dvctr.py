import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .backbone import ResNetEncoder
from .transformer import TransformerEncoder
from .matching import global_correlation_softmax, local_correlation_softmax
from .geometry import flow_warp
from .utils import normalize_img, feature_add_position, unfold3D

class DVCTr(nn.Module):
    def __init__(self,
                 num_scales=1,
                 upsample_factor=8,
                 feature_channels=128,
                 attention_type='swin',
                 num_transformer_layers=6,
                 ffn_dim_expansion=4,
                 num_head=1,
                 **kwargs,
                 ):
        super(DVCTr, self).__init__()

        self.num_scales = num_scales
        self.feature_channels = feature_channels
        self.upsample_factor = upsample_factor
        self.attention_type = attention_type
        self.num_transformer_layers = num_transformer_layers

        # ResNet Encoder
        self.backbone = ResNetEncoder(output_dim=feature_channels, num_output_scales=num_scales)

        # Transformer Encoder
        self.transformer = TransformerEncoder(num_layers=num_transformer_layers,
                                              d_model=feature_channels,
                                              nhead=num_head,
                                              attention_type=attention_type,
                                              ffn_dim_expansion=ffn_dim_expansion,
                                              )

        # convex upsampling: concat feature0 and flow as input
        self.upsampler = nn.Sequential(nn.Conv3d(3 + feature_channels, 256, 3, 1, 1),
                                       nn.ReLU(inplace=True),
                                       nn.Conv3d(256, upsample_factor ** 3 * 27, 1, 1, 0))

    def extract_feature(self, img0, img1):
        concat = torch.cat((img0, img1), dim=0)  # [2B, C, H, W]
        features = self.backbone(concat)  # list of [2B, C, H, W], resolution from high to low
        # reverse: resolution from low to high
        features = features[::-1]

        feature0, feature1 = [], []

        for i in range(len(features)):
            feature = features[i]
            chunks = torch.chunk(feature, 2, 0)
            feature0.append(chunks[0])
            feature1.append(chunks[1])

        return feature0, feature1


    def upsample_flow(self, flow, feature, bilinear=False, upsample_factor=8):
        if bilinear:
            up_flow = F.interpolate(flow, scale_factor=[upsample_factor, upsample_factor, upsample_factor],
                                    mode='trilinear', align_corners=True) * upsample_factor
        else:
            # convex upsampling
            concat = torch.cat((flow, feature), dim=1)

            mask = self.upsampler(concat)
            
            b, flow_channel, d, h, w = flow.shape
            mask = mask.view(b, 1, 27, self.upsample_factor, self.upsample_factor, self.upsample_factor, d, h, w)  # [B, 1, 27, 1, K, K, D, H, W]
            mask = torch.softmax(mask, dim=2)
            up_flow = unfold3D(self.upsample_factor * flow, kernel_size=[3, 3, 3], stride=[1, 1, 1], padding=[1, 1, 1], dilation=[1, 1, 1])  # [B, 3, 27, 1, 1, 1, D, H, W]
            up_flow = up_flow.view(b, flow_channel, 27, 1, 1, 1, d, h, w)  # [B, 3, 27, 1, 1, 1, D, H, W]

            up_flow = torch.sum(mask * up_flow, dim=2)  # [B, 3, K, K, K, D, H, W]
            up_flow = up_flow.permute(0, 1, 5, 2, 6, 3, 7, 4)  # [B, 3, K, D, K, H, K, W]
            up_flow = up_flow.reshape(b, flow_channel, 
                                      self.upsample_factor * d,
                                      self.upsample_factor * h,
                                      self.upsample_factor * w)  # [B, 3, K*D, K*H, K*W]
        return up_flow

    def forward(self, img0, img1,
                attn_splits_list=None,
                corr_radius_list=None,
                prop_radius_list=None,
                **kwargs,
                ):

        results_dict = {}
        flow_preds = []

        img0, img1 = normalize_img(img0, img1)  # [B, 1, D, H, W]

        # extract feature by ResNet Encoder, resolution from low to high
        feature0_list, feature1_list = self.extract_feature(img0, img1)
        flow = None
        
        assert len(attn_splits_list) == len(corr_radius_list) == len(prop_radius_list) == self.num_scales
        for scale_idx in range(self.num_scales):
            feature0, feature1 = feature0_list[scale_idx], feature1_list[scale_idx]

            upsample_factor = self.upsample_factor * (2 ** (self.num_scales - 1 - scale_idx))
            if scale_idx > 0:
                flow = F.interpolate(flow, scale_factor=[2, 2, 2], mode='trilinear', align_corners=True) * 2
            if flow is not None:
                flow = flow.detach()
                feature1 = flow_warp(feature1, flow)  # [B, C, D, H, W]

            attn_splits = attn_splits_list[scale_idx]
            corr_radius = corr_radius_list[scale_idx]
            prop_radius = prop_radius_list[scale_idx]

            # add position to features
            feature0, feature1 = feature_add_position(feature0, feature1, attn_splits, self.feature_channels)

            # enhence feature by Transformer Encoder
            feature0, feature1 = self.transformer(feature0, feature1, attn_num_splits=attn_splits)

            # correlation and softmax
            if corr_radius == -1:  # global matching
                flow_pred = global_correlation_softmax(feature0, feature1)[0]
            else:  # local matching
                flow_pred = local_correlation_softmax(feature0, feature1, corr_radius)[0]

            # flow or residual flow
            flow = flow + flow_pred if flow is not None else flow_pred
            
            # upsample to the original resolution for supervison
            if self.training:  # only need to upsample intermediate flow predictions at training time
                flow_bilinear = self.upsample_flow(flow, None, bilinear=True, upsample_factor=upsample_factor)
                flow_preds.append(flow_bilinear)

            # bilinear upsampling at training time, except the last one use convex upsampling
            if self.training and scale_idx < self.num_scales - 1:
                flow_up = self.upsample_flow(flow, feature0, bilinear=True, upsample_factor=upsample_factor)
                flow_preds.append(flow_up)
            if scale_idx == self.num_scales - 1:
                flow_up = self.upsample_flow(flow, feature0)
                flow_preds.append(flow_up)
     
        results_dict.update({'flow_preds': flow_preds})
        
        return results_dict
    
    

