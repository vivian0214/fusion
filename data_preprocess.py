"""
将数据处理成256*256*C，C：15-20
"""

# chikusei
from myfunction.common_functions import read_spectral_hdr_nondat,myrandom_iter,crop_blocks,save_variables,list_files,copy_file
import numpy as np

def cut_chikusei():
    save_name=r'data\more\chikusei\chikusei'
    hdr = r'D:\project\python\fusion-data-new\Hyperspec_Chikusei_ENVI\Chikusei_ENVI\HyperspecVNIR_Chikusei_20140729.hdr'
    dat = r'D:\project\python\fusion-data-new\Hyperspec_Chikusei_ENVI\Chikusei_ENVI\HyperspecVNIR_Chikusei_20140729.bsq'
    chikusei_data = read_spectral_hdr_nondat(hdr, dat)
    # print(chikusei_data.shape)
    h,w,c=chikusei_data.shape

    # 生成组合
    blocks = crop_blocks(h,w, block_size=256)
    chosen_channel=myrandom_iter(c,groupnum=12,repeat_flag=True)

    # 保存
    num=0
    for block in blocks:
        [h_start,h_end,w_start,w_end]=block
        hr=chikusei_data.read_subregion((h_start,h_end),(w_start,w_end))
        for channel in chosen_channel:
            save_variables(save_name+str(num)+'.npz',hr=hr[:,:,channel])
            num=num+1

def test_chiku():
    path=r'D:\project\python\fusion\data\more\chikusei\chikusei868.npz'
    data=np.load(path)
    hr=data['hr']
    print(hr.shape)

# test_chiku()
import random

def make_data_721():
    datapath=r'D:\project\python\fusion\data\more'
    test_path=r'D:\project\python\fusion\data\test'
    train_path=r'D:\project\python\fusion\data\train'
    val_path=r'D:\project\python\fusion\data\val'
    data_list=list_files(datapath,exclude_ext='dir',recursive=True)

    random.shuffle(data_list)

    # 计算分割点
    split_point1 = int(len(data_list) * 0.1)
    split_point2 = int(len(data_list) * 0.3)

    # 获取对应元素
    test_data_list = data_list[:split_point1]
    val_data_list = data_list[split_point1:split_point2]
    train_data_list = data_list[split_point2:]

    for path in test_data_list:
        copy_file(path,test_path)
    for path in val_data_list:
        copy_file(path,val_path)
    for path in train_data_list:
        copy_file(path,train_path)

make_data_721()
