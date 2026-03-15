# 1. slices
import os
import nibabel as nib
import numpy as np
import imageio


def slice_nii_to_png(src_path, save_root):
    # 1. 检查保存根目录是否存在
    if not os.path.exists(save_root):
        os.makedirs(save_root)

    # 2. 遍历文件夹下所有 nii.gz
    for file_name in os.listdir(src_path):
        if file_name.endswith('.nii.gz'):
            file_path = os.path.join(src_path, file_name)

            # 读取数据
            img = nib.load(file_path)
            data = img.get_fdata()

            # 创建该文件的对应保存子文件夹
            case_name = file_name.replace('.nii.gz', '')
            case_save_path = os.path.join(save_root, case_name)
            os.makedirs(case_save_path, exist_ok=True)

            # 3. 沿 Z 轴切片 (假设维度是 [H, W, Z] 或 [W, H, Z])
            num_slices = data.shape[2]

            for i in range(num_slices):
                slice_data = data[:, :, i]

                # 4. 关键：归一化到 0-255 以便保存为图片
                # 注意：针对 MRI 建议先做简单的截断（针对异常值），这里展示基础写法
                # if np.max(slice_data) != np.min(slice_data):
                #     slice_norm = (slice_data - np.min(slice_data)) / (np.max(slice_data) - np.min(slice_data)) * 255
                # else:
                #     slice_norm = slice_data

                slice_norm = slice_data.astype(np.uint8)

                # 5. 保存切片
                save_name = f"{case_name}_slice{i:03d}.png"
                imageio.imwrite(os.path.join(case_save_path, save_name), slice_norm)

            print(f"Finished: {case_name}, Total slices: {num_slices}")


def slice_to_npy(src_path, save_root):
    if not os.path.exists(save_root):
        os.makedirs(save_root)

    for file_name in os.listdir(src_path):
        if file_name.endswith('.nii.gz'):
            data = nib.load(os.path.join(src_path, file_name)).get_fdata()
            case_name = file_name.replace('.nii.gz', '')
            case_save_path = os.path.join(save_root, case_name)
            os.makedirs(case_save_path, exist_ok=True)

            for i in range(data.shape[2]):
                slice_data = data[:, :, i]
                # 直接保存原始切片，不进行任何数值缩放
                np.save(os.path.join(case_save_path, f"{case_name}_{i:03d}.npy"), slice_data)
            print(f"Saved {case_name} as .npy slices.")

# 使用示例
# src_dir = '../data/CT_MRI_DATA/Train/gt/EAP'  # 替换成你存放 nii.gz 的路径
# dst_dir = '../data/CT_MRI_DATA/Train/gt/EAP/slices'  # 替换成你准备存放切片的路径
# slice_to_npy(src_dir, dst_dir)
# src_dir = '../data/CT_MRI_DATA/Train/gt/P0'  # 替换成你存放 nii.gz 的路径
# dst_dir = '../data/CT_MRI_DATA/Train/gt/P0/slices'  # 替换成你准备存放切片的路径
# slice_to_npy(src_dir, dst_dir)
# src_dir = '../data/CT_MRI_DATA/Train/gt/P1'  # 替换成你存放 nii.gz 的路径
# dst_dir = '../data/CT_MRI_DATA/Train/gt/P1/slices'  # 替换成你准备存放切片的路径
# slice_to_npy(src_dir, dst_dir)
# src_dir = '../data/CT_MRI_DATA/Train/gt/PreArtery'  # 替换成你存放 nii.gz 的路径
# dst_dir = '../data/CT_MRI_DATA/Train/gt/PreArtery/slices'  # 替换成你准备存放切片的路径
# slice_to_npy(src_dir, dst_dir)
# src_dir = '../data/CT_MRI_DATA/Train/gt/PV'  # 替换成你存放 nii.gz 的路径
# dst_dir = '../data/CT_MRI_DATA/Train/gt/PV/slices'  # 替换成你准备存放切片的路径
# slice_to_npy(src_dir, dst_dir)
src_dir = '../data/CT_MRI_DATA/Source/image'  # 替换成你存放 nii.gz 的路径
dst_dir = '../data/CT_MRI_DATA/Source/image/slices'  # 替换成你准备存放切片的路径
slice_to_npy(src_dir, dst_dir)
# 4. 生成text，形成csv文件
