import torch
import numpy as np
import cv2
from utils.utils import InputPadder
from utils.datasets import read_bin, write_bin
import time

@torch.no_grad()
def tfm(model,
           attn_splits_list=False,
           corr_radius_list=False,
           prop_radius_list=False,
           ):
    model.eval()

    _, ref = read_bin("./test/TFMRef.bin")
    _, tar = read_bin("./test/TFMTar.bin")
    ref = torch.Tensor(ref).cuda()
    tar = torch.Tensor(tar).cuda()
    ref = ref.unsqueeze(dim=0).unsqueeze(dim=0)
    tar = tar.unsqueeze(dim=0).unsqueeze(dim=0)
    
    for i in range(1):
        # Warm up
        torch.cuda.synchronize()
        start = time.perf_counter()

        results_dict = model(ref, tar,
                            attn_splits_list=attn_splits_list,
                            corr_radius_list=corr_radius_list,
                            prop_radius_list=prop_radius_list,
                            )
        end = time.perf_counter()
        torch.cuda.synchronize()
        elapsed = end - start
            
        depth, height, width = ref.shape[-3:]
        num_poi = height * width * depth
        poi_speed = num_poi / elapsed if elapsed > 0 else float('inf')
        # print(poi_speed)

        

    flow_pr = results_dict['flow_preds'][-1].cpu().squeeze(dim=0)
    dispx = flow_pr[0, :, :, :].numpy()
    dispy = flow_pr[1, :, :, :].numpy()
    dispz = flow_pr[2, :, :, :].numpy()

    write_bin('./test/TFMu.bin', dispx)
    write_bin('./test/TFMv.bin', dispy)
    write_bin('./test/TFMw.bin', dispz)

    del results_dict
    torch.cuda.empty_cache()


@torch.no_grad()
def rotation(model,
             attn_splits_list=False,
             corr_radius_list=False,
             prop_radius_list=False,
             ):
    model.eval()

    _, ref = read_bin("./test/RotationRef.bin")# Ref1
    _, tar = read_bin("./test/RotationTar.bin")# Tar1
    ref = torch.Tensor(ref).cuda()
    tar = torch.Tensor(tar).cuda()
    ref = ref.unsqueeze(dim=0).unsqueeze(dim=0)
    tar = tar.unsqueeze(dim=0).unsqueeze(dim=0)

    results_dict = model(ref, tar,
                         attn_splits_list=attn_splits_list,
                         corr_radius_list=corr_radius_list,
                         prop_radius_list=prop_radius_list,
                         )

    flow_pr = results_dict['flow_preds'][-1].cpu().squeeze(dim=0)

    dispx = flow_pr[0, :, :, :].numpy()
    dispy = flow_pr[1, :, :, :].numpy()
    dispz = flow_pr[2, :, :, :].numpy()

    write_bin('./test/Rotationu.bin', dispx)
    write_bin('./test/Rotationv.bin', dispy)
    write_bin('./test/Rotationw.bin', dispz)


    del results_dict
    torch.cuda.empty_cache()

@torch.no_grad()
def simulate(model,
             attn_splits_list=False,
             corr_radius_list=False,
             prop_radius_list=False,
             ):
    model.eval()

    _, ref = read_bin("./test/SimulationRef.bin")
    _, tar = read_bin("./test/SimulationTar.bin")
    ref = torch.Tensor(ref).cuda()
    tar = torch.Tensor(tar).cuda()
    ref = ref.unsqueeze(dim=0).unsqueeze(dim=0)
    tar = tar.unsqueeze(dim=0).unsqueeze(dim=0)

    results_dict = model(ref, tar,
                         attn_splits_list=attn_splits_list,
                         corr_radius_list=corr_radius_list,
                         prop_radius_list=prop_radius_list,
                         )

    flow_pr = results_dict['flow_preds'][-1].cpu().squeeze(dim=0)

    dispx = flow_pr[0, :, :, :].numpy()
    dispy = flow_pr[1, :, :, :].numpy()
    dispz = flow_pr[2, :, :, :].numpy()

    write_bin('./test/Simu.bin', dispx)
    write_bin('./test/Simv.bin', dispy)
    write_bin('./test/Simw.bin', dispz)

    del results_dict
    torch.cuda.empty_cache()