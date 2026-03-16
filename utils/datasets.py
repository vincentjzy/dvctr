import numpy as np
import torch
import torch.utils.data as data
import os
import struct

def write_bin(filename, mat):
    depth, height, width = mat.shape
    
    list = mat.transpose(0, 2, 1).flatten()
    
    with open(filename, 'wb') as f:
        f.write(np.array([height, width, depth], dtype=np.int32).tobytes())
        f.write(list.astype(np.float32).tobytes())


def read_bin(filename):
    with open(filename, 'rb') as file:
        dims = np.fromfile(file, dtype=np.int32, count=3)
        height = int(dims[0])
        width = int(dims[1])
        depth = int(dims[2])

        list = np.fromfile(file, dtype=np.float32)

        mat = list.reshape(height, width, depth)
        mat = mat.reshape(depth, height, width).transpose(0, 2, 1)
            
        return dims, mat


class SpeckleDataset(data.Dataset):

    def __init__(self, root_dir, total):
        super(SpeckleDataset, self).__init__()

        self.root_dir = root_dir
        self.size = total

    def __len__(self):
        return self.size

    def __getitem__(self, idx):

        [d, h, w], ref = read_bin(os.path.join(self.root_dir, 'ref_%04d.bin' % idx))
        [d_t, h_t, w_t], tar = read_bin(os.path.join(self.root_dir, 'tar_%04d.bin' % idx))
        assert d == d_t  and h == h_t and w == w_t, 'dimension mismatch'

        deform = np.zeros((3, d.astype(int), w.astype(int), h.astype(int))).transpose(0, 2, 3, 1)

        _, deform[0] = read_bin(os.path.join(self.root_dir, 'u_%04d.bin' % idx))
        _, deform[1] = read_bin(os.path.join(self.root_dir, 'v_%04d.bin' % idx))
        _, deform[2] = read_bin(os.path.join(self.root_dir, 'w_%04d.bin' % idx))


        ref = ref[np.newaxis, ...].astype(np.float32)
        tar = tar[np.newaxis, ...].astype(np.float32)
        return torch.Tensor(ref), torch.Tensor(tar), torch.Tensor(deform), torch.ones((d.astype(int), w.astype(int), h.astype(int))).permute(1, 0, 2)


def build_train_dataset(args):
    """ Create the data loader for the corresponding training set """
    if args.stage == 'speckle':
        train_dataset = SpeckleDataset('./dataset/train', 3200)

    else:
        raise ValueError(f'stage {args.stage} is not supported')

    return train_dataset

