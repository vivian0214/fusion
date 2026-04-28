# 提供通用文件操作、ENVI/MAT读取、数据切分等工具函数。
import numpy as np
from pathlib import Path
import warnings
import shutil
import spectral
import json
from PIL import Image
import matplotlib.pyplot as plt

from typing import List,Union

########  CONST  ##############
A_LARGE_VALUE=float('inf')

########   IO functions #######
def save_png_multy_channels(result, output_dir="png_output"):
    """保存为PNG，确保正确的显示"""
    # os.makedirs(output_dir, exist_ok=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    channels=result.shape[-1]
    if channels>=100:
        raise ValueError('需要修改png命名规则')

    for ch in range(channels):
        # 提取单个通道
        channel_data = np.squeeze([result[:,:, ch]])
        save_name=output_dir/f"channel_{ch + 1:02d}"
        save_png(channel_data, save_name)

    print(f"图像已输出为png")

def save_png(result, output_name:Union[str,Path]):
    """
    百分比映射保存图像
    :param result: 需要输出的图像
    :param output_name: 保存路径，需要图像名，自动增加.png后缀
    """
    # os.makedirs(output_dir, exist_ok=True)
    output_name = Path(output_name)
    # if output_name.is_dir():
    #     output_name = output_name
    if output_name.suffix!='.png':
        output_name = output_name.with_suffix('.png')
    output_dir = output_name.parent
    output_dir.mkdir(parents=True, exist_ok=True)


    # 方法1：使用百分位拉伸，避免异常值影响
    p_low = np.percentile(result, 2)  # 2%分位数
    p_high = np.percentile(result, 98)  # 98%分位数

    # 防止p_low和p_high相等
    if p_high <= p_low:
        p_low = result.min()
        p_high = result.max()

    # 线性拉伸到0-255
    if p_high > p_low:
        # 裁剪到[p_low, p_high]范围
        clipped = np.clip(result, p_low, p_high)
        # 归一化到0-255
        normalized = ((clipped - p_low) / (p_high - p_low) * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(result, dtype=np.uint8)

    # 保存
    img = Image.fromarray(normalized)
    img.save(output_name)
    print(f"图像已输出为png")

def save_png_filter_zeros(result, output_name:Union[str,Path]):
    """保存为PNG，确保正确的显示"""

    # 过滤0值
    mask = result != 0
    ans=np.zeros_like(result, dtype=np.uint8)
    if mask.any():
        result = result[mask]

    output_name = Path(output_name)
    if output_name.suffix!='.png':
        output_name = output_name.with_suffix('.png')
    output_dir = output_name.parent
    output_dir.mkdir(parents=True, exist_ok=True)


    # 方法1：使用百分位拉伸，避免异常值影响
    p_low = np.percentile(result, 2)  # 2%分位数
    p_high = np.percentile(result, 98)  # 98%分位数

    # 防止p_low和p_high相等
    if p_high <= p_low:
        p_low = result.min()
        p_high = result.max()

    # 裁剪到[p_low, p_high]范围
    clipped = np.clip(result, p_low, p_high)
    # 归一化到0-255
    normalized = ((clipped - p_low) / (p_high - p_low) * 255).astype(np.uint8)

    ans[mask] = normalized

    # 保存
    img = Image.fromarray(ans)
    img.save(output_name)
    print(f"图像已输出为png")

def save_json(json_path, data):
    with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

def load_json(json_path)->list:
    with open(json_path, 'r', encoding='utf-8') as f:
        layout_data = json.load(f)
        return layout_data

def read_spectral_hdr_dat(hdr_name):
    """
    读取标准envi，.hdr与.dat
    :param hdr_name:
    :return:
    """
    dataset=spectral.open_image(hdr_name)
    # bands=dataset.bands
    return dataset

def read_spectral_hdr_nondat(hdr_name,data_name):
    """
    读取非标准envi，.hdr与其他后缀数据
    :param hdr_name:
    :param data_name:
    :return:
    """
    dataset=spectral.io.envi.open(hdr_name,data_name)
    # bands=dataset.metadata.get('wavelength')
    # spectral_data=dataset.load()
    # ans={
    #     'wavelength':bands,
    #     'spectral_data':spectral_data
    # }
    return dataset


save_variables=np.savez
'''def save_variables(filename,**kwargs):
    """保存多个变量到.npz文件

    参数:
        filename: 要保存的文件名（建议使用.npz扩展名）
        **kwargs: 要保存的变量，使用键值对形式（例如：a=arr1, b=arr2）
    """
    np.savez(filename, **kwargs)
'''

load_variables=np.load
'''def load_variables(filename):
    """从.npz文件读取多个变量
    
    当报错：ValueError: Object arrays cannot be loaded when allow_pickle=False
    添加 allow_pickle=True
    即：data = np.load('your_file.npz', allow_pickle=True)
    
    参数:
        filename: 要读取的文件名

    返回:
        包含所有变量的字典，使用原始变量名作为键
    """
    data = np.load(filename)

    return data'''

##########  path and files  #####################

from pathlib import Path

def find_latest_file(target_dir, extension='.ckpt'):
    """
    使用 pathlib 根据文件修改时间返回最新的ckpt文件路径
    :param target_dir: 检查点保存目录（字符串或Path对象）
    :param extension: 文件扩展名，如 '.ckpt', '.pt', '.pth'
    :return: 最新文件的 Path 对象，若无文件则返回 None
    """
    path = Path(target_dir)
    # 获取所有匹配扩展名的文件
    files = list(path.glob(f'*{extension}'))
    if not files:
        return None
    # 按修改时间排序，取最新的
    latest = max(files, key=lambda f: f.stat().st_mtime)
    return latest


def move_file(src, dst_dir):
    """
    智能移动文件/文件夹，自动处理重名

    Args:
        src: 源文件或文件夹路径
        dst_dir: 目标目录
    """
    src = Path(src)
    dst_dir = Path(dst_dir)

    # 确保目标目录存在
    dst_dir.mkdir(parents=True, exist_ok=True)

    # 获取目标完整路径
    dst = dst_dir / src.name

    # 如果目标不存在，直接移动
    if not dst.exists():
        shutil.move(str(src), str(dst))
        print(f"移动成功: {src} -> {dst}")
        return dst

    # 处理重名
    stem = src.stem  # 文件名（不含扩展名）
    suffix = src.suffix  # 扩展名

    counter = 1
    while True:
        new_name = f"{stem}_{counter}{suffix}"
        dst = dst_dir / new_name
        if not dst.exists():
            break
        counter += 1

    shutil.move(str(src), str(dst))
    print(f"文件已重命名并移动: {dst}")
    return dst


def copy_file(src_path, dst_path,rename=None):
    """
        复制文件并可选重命名

        参数:
            src_path: 源文件路径
            dst_path: 目标目录或文件路径
            rename: 新文件名，如为None则保留原名

        返回:
            bool: 成功返回True，失败返回False
        """
    try:
        # 将路径转换为Path对象
        src = Path(src_path)
        dst = Path(dst_path)

        # 检查源文件是否存在
        if not src.exists():
            print(f"错误: 源文件 '{src}' 不存在")
            return False

        # 检查源文件是否为文件
        if not src.is_file():
            print(f"错误: '{src}' 不是文件")
            return False

        # 确定目标文件名
        if rename is not None:
            target_filename = rename
        else:
            target_filename = src.name

        # 如果dst是目录，则在目录下创建文件
        # 如果dst是文件路径，则直接使用该路径
        if dst.exists() and dst.is_dir():
            target_path = dst / target_filename
        else:
            # 如果dst不存在，尝试创建
            dst.mkdir(parents=True, exist_ok=True)
            # 如果dst以目录分隔符结尾，将其视为目录
            if str(dst).endswith('/') or str(dst).endswith('\\'):
                dst.mkdir(parents=True, exist_ok=True)
                target_path = dst / target_filename
            else:
                target_path = dst

        # 复制文件

        if not target_path.exists():
            shutil.copy2(src, target_path)  # 使用copy2保留元数据
            return True

        # 处理重名
        stem = src.stem  # 文件名（不含扩展名）
        suffix = src.suffix  # 扩展名
        dst_dir = target_path.parent

        counter = 1
        while True:
            new_name = f"{stem}_{counter}{suffix}"
            dst = dst_dir / new_name
            if not dst.exists():
                break
            counter += 1

        shutil.copy2(str(src), str(dst))

        print(f"成功: 已复制 '{src}' 到 '{dst}'")
        return True

    except PermissionError as e:
        print(f"权限错误: {e}")
        return False
    except FileNotFoundError as e:
        print(f"文件未找到错误: {e}")
        return False
    except OSError as e:
        print(f"系统错误: {e}")
        return False
    except Exception as e:
        print(f"未知错误: {e}")
        return False

def define_path(filepath:str|Path):
    """
    检查path，没有则创建
    path无‘/’结尾
    :param filepath:
    :return:
    """
    res_path = Path(filepath)
    res_path.mkdir(parents=True, exist_ok=True)
    # if filepath[-1]=='/'or filepath[-1]=='\\':
    #     filepath = filepath[:-1]
    # #    raise IOError('path must end without "/" or "\\"')
    # if not os.path.exists(filepath):
    #         os.makedirs(filepath)


def list_files(folder_path, sort_by='name', reverse=False, include_ext=None,
               exclude_ext=None, recursive=False)-> List[Path]:
    """
    列出文件夹中的文件，支持多种排序和过滤选项，默认排除子文件夹，需要子文件夹需在include_extensions中指明'dir'

    :param folder_path: 文件夹路径
    :param sort_by: 排序方式，'name''mtime''size''None''ctime'
    :param reverse: 是否反向排序
    :param include_ext: 'dir'/‘DIR'表示只要子文件夹，包含的文件扩展名列表，自动规范化，可以接受大写、无点，eg:'.fsp'
    :param exclude_ext: 排除的文件扩展名列表，自动规范化，可以接受大写、无点，eg:'.fsp'
    :param recursive: 是否递归搜索子文件夹，默认为False
    :return: <list>path对象
    """
    # 创建path对象
    dir_path = Path(folder_path).resolve()

    if not dir_path.exists():
        raise ValueError(f"文件夹 '{folder_path}' 不存在！")

    if not dir_path.is_dir():
        raise ValueError(f"'{folder_path}' 不是文件夹！")

    # if include_ext is not List:
    #     include_ext = [include_ext]

    # 规范化扩展名列表
    if isinstance(include_ext, str):
        include_ext = [include_ext]
    if isinstance(exclude_ext, str):
        exclude_ext = [exclude_ext]
    if include_ext:
        include_ext = {ext.lower() if ext.startswith('.') else f'.{ext.lower()}' for ext in include_ext}
    if exclude_ext:
        exclude_ext = {ext.lower() if ext.startswith('.') else f'.{ext.lower()}' for ext in exclude_ext}

    # 是否递归
    if recursive:
        files = list(dir_path.rglob('*'))
    else:
        files = list(dir_path.glob('*'))

    # 按输入过滤所需文件
    ans_files = []
    for file_path in files:
        ext = file_path.suffix.lower()
        if ext == '':
            ext='.dir'
        if include_ext and ext not in include_ext:
            continue
        if exclude_ext and ext in exclude_ext:
            continue
        ans_files.append(file_path)

    # 排序
    if sort_by == "name":
        ans_files.sort(key=lambda x: x.name, reverse=reverse)
    elif sort_by == "size":
        ans_files.sort(key=lambda x: x.stat().st_size, reverse=reverse)
    elif sort_by == "ctime":
        ans_files.sort(key=lambda x: x.stat().st_ctime, reverse=reverse)
    else:
        warnings.warn("sort_by参数是 'name', 'size', 'ctime' 或 None, 当前参数非法，安'name'排序",UserWarning)

    return ans_files

def read_mat2dict(matpath):
    if Path(matpath).is_file() is False:
        raise ValueError(f"mat not found '{matpath}'")
    import scipy.io as scio
        # 文件filename
    return scio.loadmat(matpath)



##########  visualize  #####################
class _ScalarCompatibleColorScale:
    """Adapter for spectral 0.24 ColorScale with numpy 2.x apply_along_axis."""

    def __init__(self, scale):
        self._scale = scale

    def set_range(self, vmin, vmax):
        return self._scale.set_range(vmin, vmax)

    def __call__(self, val):
        val = np.asarray(val).reshape(-1)[0]
        return self._scale(float(val))

    def __getattr__(self, name):
        return getattr(self._scale, name)


def _make_cube_top_image(data, bands):
    rgb = np.take(data, bands, axis=2).astype(np.float32)
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
    out = np.zeros_like(rgb, dtype=np.uint8)

    for i in range(3):
        channel = rgb[:, :, i]
        low, high = np.percentile(channel, [2, 98])
        if high <= low:
            low, high = channel.min(), channel.max()
        if high > low:
            channel = np.clip(channel, low, high)
            out[:, :, i] = ((channel - low) / (high - low) * 255).astype(np.uint8)

    return Image.fromarray(out)


def draw_spectral_img(data, band_index=0, bands=None, mode="gray", wx_gl_depth_size=16,
    title=None, **kwargs):
    """
    显示高光谱立方体。

    Parameters
    ----------
    data : ndarray
        高光谱数据，格式为 (w, h, c)。

    band_index : int
        灰度模式下使用的通道索引，从 0 开始。

    bands : list[int] or tuple[int, int, int] or None
        RGB 模式下使用的三个通道索引，例如 [29, 19, 9]。

    mode : str
        "gray" 表示灰度封面。
        "rgb" 表示伪彩色封面。

    wx_gl_depth_size : int
        OpenGL 深度缓存设置。

    title : str or None
        窗口标题。

    **kwargs
        传递给 spectral.view_cube() 的其他参数。
    """

    data = np.asarray(data)
    if data.ndim != 3:
        raise ValueError(
            f"data 必须是三维数组，格式应为 (w, h, c)，但当前 shape 是 {data.shape}"
        )

    data = np.nan_to_num(data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    num_bands = data.shape[2]

    def check_band(idx):
        if not isinstance(idx, int):
            raise TypeError("通道索引必须是整数")
        if idx < 0 or idx >= num_bands:
            raise ValueError(
                f"通道索引 {idx} 超出范围。当前数据共有 {num_bands} 个通道，"
                f"合法范围是 0 到 {num_bands - 1}"
            )

    if mode == "gray":
        check_band(band_index)
        display_bands = [band_index, band_index, band_index]

    elif mode == "rgb":
        if bands is None:
            bands = [29, 19, 9]

        if len(bands) != 3:
            raise ValueError("RGB 模式下 bands 必须包含 3 个通道索引")

        for idx in bands:
            check_band(idx)

        display_bands = list(bands)

    else:
        raise ValueError("mode 只能是 'gray' 或 'rgb'")

    spectral.settings.WX_GL_DEPTH_SIZE = wx_gl_depth_size
    if "scale" not in kwargs:
        from spectral.graphics.colorscale import create_default_color_scale
        kwargs["scale"] = _ScalarCompatibleColorScale(create_default_color_scale(256))
    if mode == "rgb" and "top" not in kwargs:
        kwargs["top"] = _make_cube_top_image(data, display_bands)

    viewer = spectral.view_cube(
        data,
        bands=display_bands,
        title=title,
        **kwargs
    )

    return viewer


def show_with_plt(data):
    if np.sum(data) == 0:
        raise ValueError('data is empty')
    # 方法1：使用百分位拉伸，避免异常值影响
    p_low = np.percentile(data, 2)  # 2%分位数
    p_high = np.percentile(data, 98)  # 98%分位数

    # 防止p_low和p_high相等
    if p_high <= p_low:
        p_low = data.min()
        p_high = data.max()

    # 线性拉伸到0-255
    # 裁剪到[p_low, p_high]范围
    clipped = np.clip(data, p_low, p_high)
    # 归一化到0-255
    normalized = ((clipped - p_low) / (p_high - p_low) * 255).astype(np.uint8)

    plt.matshow(normalized, cmap='gray')
    plt.colorbar(label='强度值')
    plt.title('灰度图像')
    plt.xlabel('X轴')
    plt.ylabel('Y轴')
    plt.show()


def show_with_plt_filter_zeros(data,title='灰度图像'):
    if np.sum(data) == 0:
        raise ValueError('data is empty')
    # 过滤0值
    mask = data != 0
    ans=np.zeros_like(data, dtype=np.uint8)
    if mask.any():
        data = data[mask]
    # 方法1：使用百分位拉伸，避免异常值影响
    p_low = np.percentile(data, 2)  # 2%分位数
    p_high = np.percentile(data, 98)  # 98%分位数

    # 防止p_low和p_high相等
    if p_high <= p_low:
        p_low = data.min()
        p_high = data.max()

    # 线性拉伸到0-255
    # 裁剪到[p_low, p_high]范围
    clipped = np.clip(data, p_low, p_high)
    # 归一化到0-255
    normalized = ((clipped - p_low) / (p_high - p_low) * 255).astype(np.uint8)
    ans[mask] = normalized


    plt.matshow(ans, cmap='gray')
    plt.colorbar(label='强度值')
    plt.title(title)
    plt.xlabel('X轴')
    plt.ylabel('Y轴')
    plt.show()

##########  other  #####################
def find_index(arr, value):
    arr = np.abs(arr-value)
    return np.unravel_index(np.argmin(arr), arr.shape)


def filter_arrays_by_threshold(values, indexes, n, func):
    """
    高效过滤值大于n的元素及其下标

    参数:
    values -- 原始值数组
    indexes -- 原始下标数组（与values一一对应）
    n -- 阈值
    func -- func(value,n)，True时选中

    返回:
    new_values -- 值大于n的子数组
    new_indices -- 对应值的下标子数组
    """
    # 同时过滤值和下标，使用列表推导式
    new_values = []
    new_indices = []
    for val, idx in zip(values, indexes):
        if func(val, n):
            new_values.append(val)
            new_indices.append(idx)

    return new_values, new_indices


def myrandom_iter(list_len: int, groupnum: int, repeat_flag: bool = False,contain_rest:bool=False) -> np.ndarray:
    """
    将列表下标随机分组，返回二维数组，每行为一组下标。

    参数:
        list_len: 原始列表的长度
        groupnum: 每组包含的元素个数
        repeat_flag: 是否允许重复采样以凑齐最后一组
                    False: 丢弃多余元素（最后一组可能小于groupnum）
                    True:  从已有元素中随机采样（可重复）凑齐groupnum个元素

    返回:
        np.ndarray: 形状为 (组数, groupnum) 的二维数组，每行是一组下标
                    若 repeat_flag=False 且多余元素被丢弃，最后一组可能不足 groupnum，
                    此时返回的数组形状为 (组数, ) 的object数组，每个元素为list。
                    为保持统一，当所有组都满时返回规则的二维数组。
    """
    if list_len <= 0 or groupnum <= 0:
        return np.array([], dtype=np.int64)

    # 生成所有下标
    indices = list(range(list_len))
    # 随机打乱
    np.random.shuffle(indices)

    # 计算完整组的数量
    full_groups = list_len // groupnum
    remainder = list_len % groupnum

    result_groups = []

    # 处理完整的组
    for i in range(full_groups):
        start = i * groupnum
        group = indices[start:start + groupnum]
        group.sort()
        result_groups.append(group)

    # 处理剩余元素
    if remainder > 0:
        remaining = indices[full_groups * groupnum:]

        if repeat_flag:
            # 需要凑齐一组：从所有元素中随机采样（可重复），补足到groupnum个
            # 注意：这里采样包括所有原元素，但不改变原始顺序约束（因为下标本身已随机）
            needed = groupnum - remainder
            # 从所有下标中随机选择 needed 个（可重复）
            extra_indices = np.random.choice(indices, size=needed, replace=True).tolist()
            # 剩余元素 + 额外采样元素组成最后一组
            last_group = remaining + extra_indices
            last_group.sort()
            result_groups.append(last_group)
        else:
            # 丢弃模式：剩余元素作为最后一组（不足groupnum）
            if remaining and contain_rest:
                result_groups.append(remaining)

    # 转换为numpy数组，处理可能的不规则形状
    if all(len(g) == groupnum for g in result_groups):
        # 所有组长度一致，返回规则的二维数组
        return np.array(result_groups, dtype=np.int64)
    else:
        # 存在长度不一致的组，返回object数组
        return np.array(result_groups, dtype=object)

def crop_blocks(H,W, block_size=256,last_flag=True):
    """
    从图像中提取不重叠的 block_size x block_size 图块。
    参数:
        data: numpy数组，形状 (H, W, C)
        block_size: int，正方形块边长
        last_flag: True时保留最后一块，False舍弃多余部分
    返回:
        blocks: numpy数组，形状 (num_blocks, block_size, block_size, C)
            block:[h_start,h_end,w_start,w_end]
    """
    h_blocks = H // block_size
    w_blocks = W // block_size
    blocks = []
    for i in range(h_blocks):
        row_start = i * block_size
        row_end = row_start + block_size
        for j in range(w_blocks):
            col_start = j * block_size
            col_end = col_start + block_size
            if row_end > H or col_end > W:
                if last_flag is False:
                    continue
                else:
                    row_end = H if row_end > H else row_end
                    col_end = W if col_end > W else col_end
                    row_start=row_end-block_size
                    col_start=col_end-block_size
            blocks.append([row_start, row_end, col_start, col_end])

    return np.array(blocks)

########  wraps    ########

import time
from functools import wraps


def retry(max_attempts=3, delay=0, backoff=0, exceptions=(Exception,)):
    """
    重试装饰器，将需要重试的
    :param max_attempts: 最大尝试次数
    :param delay: 初始延迟时间（秒）
    :param backoff: 延迟时间倍数
    :param exceptions: 需要重试的异常类型

    示例：
    @retry(max_attempts=3, delay=2, exceptions=(ConnectionError, IOError))
    def read_fsp_file(filepath):
        # 你的读取代码
        result = read_data(filepath)
        return result
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            attempts = 0
            current_delay = delay
            last_exception = None

            while attempts < max_attempts:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    attempts += 1
                    last_exception = e

                    if attempts == max_attempts:
                        raise  # 达到最大尝试次数，抛出异常

                    print(f"尝试 {attempts}/{max_attempts} 失败: {e}")
                    print(f"等待 {current_delay} 秒后重试...")
                    time.sleep(current_delay)
                    current_delay *= backoff  # 指数退避

            raise last_exception # type: ignore

        return wrapper

    return decorator

####### plt settings  ########
import matplotlib.font_manager as fm
from matplotlib import rcParams

# 方案1A：使用系统自带的中文字体（通用方法）
def setup_chinese_font():
    """设置中文字体支持"""
    # 方法1：尝试设置多种中文字体
    chinese_fonts = [
        'SimHei',  # 黑体
        'Microsoft YaHei',  # 微软雅黑
        'FangSong',  # 仿宋
        'KaiTi',  # 楷体
        'STSong',  # 华文宋体
        'STKaiti',  # 华文楷体
        'SimSun',  # 宋体
        'Arial Unicode MS',  # Mac/Linux
        'DejaVu Sans',  # Linux
        'WenQuanYi Micro Hei'  # Linux文泉驿微米黑
    ]

    # 检查系统可用的字体
    available_fonts = [f.name for f in fm.fontManager.ttflist]

    for font_name in chinese_fonts:
        if font_name in available_fonts:
            rcParams['font.sans-serif'] = [font_name]
            rcParams['axes.unicode_minus'] = False  # 正常显示负号
            print(f"已设置中文字体: {font_name}")
            return True

    print("警告: 未找到合适的中文字体，使用默认字体")
    return False


def wavenumber_to_wavelength(wavenumber, unit='um', wavenumber_unit='cm'):
    """
    将波数转换为波长，支持标量和向量输入

    参数:
    wavenumber: 波数值或数组（标量、列表、numpy数组等）
    unit: 输出波长单位，可选 'cm'、'm'、'nm'、'μm'
    wavenumber_unit: 输入波数单位，可选 'cm' (cm⁻¹) 或 'm' (m⁻¹)

    返回:
    波长（指定单位），与输入保持相同维度

    示例:
    wavenumber_to_wavelength([1000, 2000, 3000], 'μm')
    array([10.,  5.,  3.33333333])
    wavenumber_to_wavelength(1000, 'μm')
    10.0
    """
    # 定义单位转换因子字典
    wavelength_conversion = {
        'cm': 1,  # 厘米
        'm': 100,  # 米
        'nm': 1e7,  # 纳米
        'um': 1e4  # 微米
    }

    # 检查输入单位是否支持
    if unit not in wavelength_conversion:
        raise ValueError(f"不支持的波长单位: {unit}。请选择 {list(wavelength_conversion.keys())}")

    if wavenumber_unit not in ['cm', 'm']:
        raise ValueError("波数单位必须是 'cm' (cm⁻¹) 或 'm' (m⁻¹)")

    # 将输入转换为numpy数组以便进行向量化运算
    wavenumber_array = np.asarray(wavenumber, dtype=float)

    # 检查输入是否有效
    if np.any(wavenumber_array <= 0):
        raise ValueError("所有波数值必须为正数")

    # 将波数统一转换为cm⁻¹
    if wavenumber_unit == 'm':
        wavenumber_array = wavenumber_array / 100  # m⁻¹ 转换为 cm⁻¹

    # 计算波长（厘米）
    wavelength_cm = 1.0 / wavenumber_array

    # 转换到指定单位
    wavelength = wavelength_cm * wavelength_conversion[unit]

    # 如果输入是标量，返回标量；否则返回数组
    if np.isscalar(wavenumber):
        return wavelength.item() if hasattr(wavelength, 'item') else wavelength
    return wavelength


# 示例用法
if __name__ == "__main__":
    list1=list_files(r'D:\project\python\stitch\data',recursive=True,include_ext='dir')
    print(list1)
    # values = [10, 25, 5, 30, 15, 40]
    # indices = [0, 1, 2, 3, 4, 5]
    # n = 20
    #
    # new_values, new_indices = filter_arrays_by_threshold(values, indices, n)
    #
    # print("新的值数组:", new_values)  # 输出: [25, 30, 40]
    # print("新的下标数组:", new_indices)  # 输出: [1, 3, 5]


