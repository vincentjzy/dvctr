CUDA_VISIBLE_DEVICES=0 python main.py \
--exp \
--resume checkpoints/UnsupervisedDVCTr.pth \
--exp_type tfm rotation simulate \
--num_transformer_layers 10 \
--upsample_factor 2 \
--num_scales 2 \
--attn_splits_list 2 8 \
--corr_radius_list -1 4