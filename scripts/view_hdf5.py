import h5py
# 替换为你实际的一个 hdf5 文件路径
f = h5py.File("/home/xucx/data/data_third_v2/episode0/data.hdf5", "r")

def print_structure(name, obj):
    if isinstance(obj, h5py.Dataset):
        print(name)

f.visititems(print_structure)