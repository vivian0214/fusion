# 早期数据预处理脚本，用于将原始数据转换为图像块。
"""
将数据处理成256*256*C，C：15-20
"""

# chikusei
import numpy as np
import sys
from pathlib import Path
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from myfunction.common_functions import read_spectral_hdr_nondat,myrandom_iter,crop_blocks,save_variables,list_files,copy_file

def cut_chikusei():
    save_name=str(PROJECT_ROOT / 'data' / 'more' / 'chikusei' / 'chikusei')
    hdr = r'D:\project\python\fusion-data-new\Hyperspec_Chikusei_ENVI\Chikusei_ENVI\HyperspecVNIR_Chikusei_20140729.hdr'
    dat = r'D:\project\python\fusion-data-new\Hyperspec_Chikusei_ENVI\Chikusei_ENVI\HyperspecVNIR_Chikusei_20140729.bsq'
    chikusei_data = read_spectral_hdr_nondat(hdr, dat)
    # print(chikusei_data.shape)
    h,w,c=chikusei_data.shape # type: ignore

    # 生成组合
    blocks = crop_blocks(h,w, block_size=256)
    chosen_channel=myrandom_iter(c,groupnum=12,repeat_flag=True)

    # 保存
    num=0
    for block in blocks:
        [h_start,h_end,w_start,w_end]=block
        hr=chikusei_data.read_subregion((h_start,h_end),(w_start,w_end)) # type: ignore
        for channel in chosen_channel:
            save_variables(save_name+str(num)+'.npz',hr=hr[:,:,channel])
            num=num+1

def test_chiku():
    path=PROJECT_ROOT / 'data' / 'test' / 'chikusei114.npz'
    data=np.load(path)
    hr=data['hr']
    print(hr.shape)

# test_chiku()

def make_data_721():
    import random
    datapath=PROJECT_ROOT / 'data' / 'more'
    test_path=PROJECT_ROOT / 'data' / 'test'
    train_path=PROJECT_ROOT / 'data' / 'train'
    val_path=PROJECT_ROOT / 'data' / 'val'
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

# make_data_721()

def visual_data(data_dir,load_func,save_dir):
    from myfunction.common_functions import list_files,save_png,define_path
    def save_histogram(data, output_name):
        output_path = Path(output_name)
        if output_path.suffix != ".png":
            output_path = output_path.with_suffix(".png")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        values = np.asarray(data).ravel()
        values = values[np.isfinite(values)]
        if values.size == 0:
            values = np.array([0.0])

        plt.figure(figsize=(6, 4), dpi=120)
        plt.hist(values, bins=128, color="steelblue", edgecolor="black", alpha=0.85)
        plt.title("Histogram")
        plt.xlabel("Value")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

    define_path(save_dir)
    dataset=list_files(data_dir,exclude_ext='dir',recursive=True)
    for path in dataset:
        img=load_func(path,need_channel=9)
        name=path.stem
        save_png(img[0,:,:],output_name=save_dir+'/'+name)
        save_histogram(img[0,:,:], output_name=save_dir+'/'+name+'_hist')

# from myfunction.model_functions import _load_image
# visual_data(data_dir=r'data\test',load_func=_load_image,save_dir=r'data\visual\test')

def draw_wald(data_list,save_dir, bands=None, block=True):
    from myfunction.common_functions import define_path,draw_spectral_img
    from myfunction.model_functions import _load_image
    define_path(save_dir)
    viewers = []
    if bands is None:
        bands = [0, 1, 2]
    for path in data_list:
        path=Path(path)
        hr=_load_image(path=path,need_channel=-1)
        hr = np.transpose(hr, (1,2,0)) # [C, H, W] -> [H, W, C]
        viewer=draw_spectral_img(hr, mode='rgb', title=path.stem,bands=bands)
        viewers.append(viewer)

    if block:
        import wx
        app = wx.GetApp()
        if app is not None:
            app.MainLoop()
    return viewers

if __name__=='__main__':
    data_list=[PROJECT_ROOT / 'data' / 'test' / '14split_04.mat']
            #    r'D:\project\python\fusion\data\test\1split_07.mat',
            #    r'D:\project\python\fusion\data\test\2split_06.mat',
            #    r'D:\project\python\fusion\data\test\3split_05.mat',
            #    r'D:\project\python\fusion\data\test\4split_04.mat',
            #    r'D:\project\python\fusion\data\test\6split_05.mat',
            #    r'D:\project\python\fusion\data\test\7split_05.mat',
            #    r'D:\project\python\fusion\data\test\8split_05.mat',
            #    r'D:\project\python\fusion\data\test\9split_04.mat',
            #    r'D:\project\python\fusion\data\test\13split_02.mat',
            #    r'D:\project\python\fusion\data\test\14split_04.mat'
            # r'D:\project\python\fusion\data\test\chikusei10.npz'
    save_dir=PROJECT_ROOT / 'results' / 'preprocess'
    draw_wald(data_list,save_dir)
