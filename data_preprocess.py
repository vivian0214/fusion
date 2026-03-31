"""
将数据处理成256*256*C，C：15-20
"""

# chikusei
from myfunction.common_functions import read_spectral_hdr_nondat,myrandom_iter,crop_blocks,save_variables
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

test_chiku()
