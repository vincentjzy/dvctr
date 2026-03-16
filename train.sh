export OMP_NUM_THREADS=1
NUM_GPUS=4
CHECKPOINT_DIR=checkpoints/new&& \
mkdir -p ${CHECKPOINT_DIR} && \
nohup python -W ignore::FutureWarning -m torch.distributed.launch --nproc_per_node=${NUM_GPUS} --master_port=9989 main.py \
--launcher pytorch \
--supervised \
--checkpoint_dir ${CHECKPOINT_DIR} \
--stage speckle \
--batch_size 4 \
--val_dataset speckle \
--lg 2/3 \
--h 0.9 \
--lr 2e-4 \
--num_transformer_layers 10 \
--upsample_factor 2 \
--num_scales 2 \
--attn_splits_list 2 8 \
--corr_radius_list -1 4 \
--val_freq 5000 \
--save_ckpt_freq 5000 \
--num_steps 100000 \