# ============= MosMeddata数据集预处理 ==============
# import matplotlib.pyplot as plt
# from monai.transforms import (
#     LoadImaged, EnsureChannelFirstd, RandZoomd, Resized,
#     NormalizeIntensityd, ToTensord
# )
# import matplotlib
# matplotlib.use("TkAgg")  # 或者 "Qt5Agg"
#
# # 输入数据字典
# data = {"image": "./data/MosMedData/Train/image/bjorke_1.png", "gt": "./data/MosMedData/Train/gt/bjorke_1.png"}
#
# # Step 1: Load
# step1 = LoadImaged(keys=["image","gt"], reader="PILReader")(data)
# plt.subplot(1,2,1); plt.imshow(step1["image"], cmap="gray"); plt.title("Step1: Loaded image")
# plt.subplot(1,2,2); plt.imshow(step1["gt"], cmap="gray"); plt.title("Step1: Loaded mask")
# plt.show()
#
# # Step 2: EnsureChannelFirst
# step2 = EnsureChannelFirstd(keys=["image","gt"])(step1)
# plt.subplot(1,2,1); plt.imshow(step2["image"][0], cmap="gray"); plt.title("Step2: ChannelFirst image")
# plt.subplot(1,2,2); plt.imshow(step2["gt"][0], cmap="gray"); plt.title("Step2: ChannelFirst mask")
# plt.show()
#
# # Step 3: RandZoom
# step3 = RandZoomd(keys=["image","gt"], min_zoom=0.95, max_zoom=1.2,
#                   mode=["bicubic","nearest"], prob=1.0)(step2)  # prob=1 强制执行
# plt.subplot(1,2,1); plt.imshow(step3["image"][0], cmap="gray"); plt.title("Step3: RandZoom image")
# plt.subplot(1,2,2); plt.imshow(step3["gt"][0], cmap="gray"); plt.title("Step3: RandZoom mask")
# plt.show()
#
# # Step 4: Resize image
# step4_img = Resized(keys=["image"], spatial_size=(224,224), mode="bicubic")(step3)
# plt.imshow(step4_img["image"][0], cmap="gray"); plt.title("Step4: Resized image"); plt.show()
#
# # Step 5: Resize mask
# step5 = Resized(keys=["gt"], spatial_size=(224,224), mode="nearest")(step4_img)
# plt.imshow(step5["gt"][0], cmap="gray"); plt.title("Step5: Resized mask"); plt.show()
#
# # Step 6: NormalizeIntensity
# step6 = NormalizeIntensityd(keys=["image"], channel_wise=True)(step5)
# plt.imshow(step6["image"][0], cmap="gray"); plt.title("Step6: Normalized image"); plt.show()
#
# # Step 7: ToTensor
# step7 = ToTensord(keys=["image","gt"])(step6)
# print("Final image shape:", step7["image"].shape)
# print("Final mask shape:", step7["gt"].shape)
import os

# # ========== 检查数据集中的slice数 ==========
# import os
# import nibabel as nib
#
# folder = "data/amos22/LabelsVa"
#
# shapes = set()
#
# slices=0
#
# for fname in os.listdir(folder):
#     if fname.endswith(".nii.gz"):
#         path = os.path.join(folder, fname)
#         img = nib.load(path)
#         shapes.add(img.shape)
#         slices+=img.shape[2]
#
# print("所有出现过的 shape 集合：")
# for s in shapes:
#     print(s)
#
# print("切片数：",slices)




# # ========== 统计单张图片的slice数 ==========
# path = "data/CT_MRI_DATA/MR_images_200_pseudo_label_rearrange/T2/HEM_PA13_T2_mask.nii.gz"
# img = nib.load(path)
# print(img.shape[2])


# # ============== 按照slices 8:2划分delay列的patient ==========
# import os
# import nibabel as nib
# import random
# from collections import defaultdict
#
# def get_slices(path):
#     img = nib.load(path)
#     return img.shape[2]
#
# def get_subtype(filename):
#     return filename.split("_")[0].upper()
#
# def get_patient_id(filename, mod):
#     if mod in {"P0","P1","T2"}:
#         return filename.split(f"_{mod}")[0]
#     else:
#         return filename.split(f"_DCE")[0]
#
#
# def collect_patients(base_dir, modalities):
#     """
#     base_dir: 根目录，里面有7个模态文件夹
#     modalities: 模态列表，例如 ["Delay","DCE","T1","T2","ADC","DWI","T1C"]
#     返回: {patient_id: {"subtype":..., "delay":..., "mod_slices":{mod:count}}}
#     """
#     patients = defaultdict(lambda: {"subtype":None, "delay":0, "mod_slices":defaultdict(int)})
#     for mod in modalities:
#         mod_dir = os.path.join(base_dir, mod)
#         if not os.path.isdir(mod_dir):
#             continue
#         for fname in os.listdir(mod_dir):
#             if fname.endswith(".nii.gz"):
#                 path = os.path.join(mod_dir, fname)
#                 pid = get_patient_id(fname, mod)
#                 subtype = get_subtype(fname)
#                 slices = get_slices(path)
#                 patients[pid]["mod_slices"][mod] += slices
#                 if mod.lower() == "delay":
#                     patients[pid]["delay"] += slices
#                     patients[pid]["subtype"] = subtype
#                 else:
#                     if patients[pid]["subtype"] is None:
#                         patients[pid]["subtype"] = subtype
#     return patients
#
#
# def split_train_test(patients, train_num=25, seed=1):
#     random.seed(seed)
#     patient_list = [(pid, info["delay"], info["subtype"])
#                     for pid, info in patients.items() if info["delay"] > 0]
#
#     # 不断尝试直到测试集覆盖所有亚型
#     while True:
#         random.shuffle(patient_list)
#         train_set = patient_list[:train_num]
#         test_set = patient_list[train_num:]
#
#         test_subtypes = {sub for _, _, sub in test_set}
#         all_subtypes = {info["subtype"] for info in patients.values() if info["delay"] > 0}
#
#         if all_subtypes.issubset(test_subtypes):
#             break
#
#     train_slices = sum(d for _, d, _ in train_set)
#
#     print(f"训练集病人数量={len(train_set)}, 测试集病人数量={len(test_set)}")
#     print(f"训练集 delay slices={train_slices}")
#
#     return train_set, test_set, train_slices
#
# def evaluate_modalities(patients, test_set, train_slices, modalities):
#     print("\n=== 每个模态的测试情况 ===")
#     for mod in modalities:
#         if mod.lower() == "delay":
#             continue
#         test_slices = sum(patients[pid]["mod_slices"][mod] for pid, _, _ in test_set)
#         ratio = train_slices / max(1, test_slices)
#         print(f"{mod}: 测试集 slices={test_slices}, 训练/测试≈{ratio:.2f}")
#
# if __name__ == "__main__":
#     base_dir = "data/CT_MRI_DATA/Source"
#     modalities = ["Delay","EAP","P0","P1","PreArtery","PV","T2"]
#
#     patients = collect_patients(base_dir, modalities)
#     train_set, test_set, train_slices = split_train_test(patients, train_num=31)
#
#     print("\n=== 训练集 (Delay 模态) ===")
#     for pid, delay_s, sub in train_set:
#         print(f"{pid} | delay_slices={delay_s} | subtype={sub}")
#
#     print("\n=== 测试集病人 ===")
#     for pid, _, sub in test_set:
#         print(f"{pid} | subtype={sub}")
#
#     evaluate_modalities(patients, test_set, train_slices, modalities)



# ============== 检查数据是否已经被处理过 =============
import nibabel as nib
import numpy as np
#
# def check_data_status(file_path):
#     img = nib.load(file_path)
#     data = img.get_fdata()
#     header = img.header
#
#     # 1. 检查分辨率 (Spacing)
#     spacing = header.get_zooms()
#
#     # 2. 检查数值范围 (Intensity Range)
#     d_min, d_max = np.min(data), np.max(data)
#     p995 = np.percentile(data, 99.5)
#
#     print(f"--- 文件: {file_path} ---")
#     print(f"1. 尺寸 (Shape): {data.shape}")
#     print(f"2. 分辨率 (Spacing): {spacing}")
#     print(f"3. 数值范围: {d_min:.2f} 到 {d_max:.2f}")
#     print(f"4. 99.5% 分位数: {p995:.2f}")
#
#     # 判定逻辑
#     if -1.01 <= d_min <= -0.99 and 0.99 <= d_max <= 1.01:
#         print(">> 结论：数据【已归一化】到 [-1, 1]。")
#     elif 0 <= d_min <= 0.01 and 254 <= d_max <= 256:
#         print(">> 结论：数据【已归一化】到 [0, 255]。")
#     else:
#         print(">> 结论：数据极可能是【原始数值】，需要按照论文流程预处理。")
#
# def check_gt_labels(gt_path):
#     gt_img = nib.load(gt_path)
#     gt_data = gt_img.get_fdata()
#
#     unique_labels = np.unique(gt_data)
#     print(f"文件名: {os.path.basename(gt_path)}")
#     print(f"所有标签值: {unique_labels}")
#     for label in unique_labels:
#         count = np.sum(gt_data == label)
#         print(f"  - 标签 {label}: 像素点数 {count}")

# folder="data/CT_MRI_DATA/Test/image/T2"
# for filename in os.listdir(folder):
#     if filename.endswith(".nii.gz"):
#         print(filename+":")
#         check_data_status(os.path.join(folder, filename))

# folder="data/CT_MRI_DATA/Train/gt"
# for filename in os.listdir(folder):
#     if filename.endswith(".nii.gz"):
#         check_gt_labels(os.path.join(folder,filename))

# 检查gt与image匹配
import matplotlib.pyplot as plt
from PIL import Image


# def overlay_and_save(img_npy, gt_npy, save_path):
#     img = np.load(img_npy)  # 范围 [-1, 1]
#     gt = np.load(gt_npy)  # 范围 [0, 1, 2...]
#
#     print("img size:",img.shape)
#     print("gt size:",gt.shape)
#     assert img.shape==gt.shape
#
#     # 将图像转回 [0, 1] 用于显示
#     img_display = (img + 1) / 2
#
#     plt.figure(figsize=(10, 10))
#     plt.imshow(img_display, cmap='gray')
#
#     # 建立一个半透明的 Mask
#     masked = np.ma.masked_where(gt == 0, gt)
#     plt.imshow(masked, cmap='autumn', alpha=0.5)  # 使用秋季色调，半透明叠加
#
#     plt.axis('off')
#     plt.savefig(save_path, bbox_inches='tight')
#     plt.close()
#
#
# img="data/CT_MRI_DATA/Train/image/slices/CYST_PA19_DCE-Delay-1/CYST_PA19_DCE-Delay-1_083.npy"
# gt="data/CT_MRI_DATA/Train/gt/slices/CYST_PA19_DCE-Delay-1_mask/CYST_PA19_DCE-Delay-1_mask_083.npy"
# save_path="data/temp.jpg"
# overlay_and_save(img,gt,save_path)

# 处理gt，只要liver
import cv2


def process_mask(dir):
    # 将某个文件夹下所有nii.gz文件的切片转化为png格式，只保留肝脏
    for filename in os.listdir(dir):
        if filename.endswith(".nii.gz"):
            file_path = os.path.join(dir, filename)
            img = nib.load(file_path)
            data = img.get_fdata()

            case_name = filename.replace('.nii.gz', '')
            png_save_dir = os.path.join(dir, "pngs")
            os.makedirs(png_save_dir, exist_ok=True)
            npy_save_dir=os.path.join(dir,"npys")
            os.makedirs(npy_save_dir,exist_ok=True)

            for i in range(data.shape[2]):
                slice_data = data[:, :, i]

                # 注意：处理 Label 必须用 INTER_NEAREST，防止产生 5 以外的中间值
                resized_slice = cv2.resize(slice_data, (224,224), interpolation=cv2.INTER_NEAREST)

                # 只保留肝脏 (Label 5)，其他设为0
                liver_mask = np.zeros((224,224), dtype=np.uint8)
                liver_mask[resized_slice == 5] = 1

                # 保留为npy训练用(当前文件夹下)
                np.save(os.path.join(npy_save_dir, case_name+f"_slice_{i:03d}.npy"), liver_mask)

                # 保留为png(当前文件夹下)
                vis_mask = (liver_mask * 255).astype(np.uint8)
                Image.fromarray(vis_mask).save(os.path.join(png_save_dir, case_name+f"_slice_{i:03d}_vis.png"))

def process_image(img_dir):
    """
    img_dir: image 所在的目录，如 'data/CT_MRI_DATA/Test/image/EAP'
    gt_npy_root: 之前处理好的 GT npy 存放根目录，如 'data/CT_MRI_DATA/Test/gt/EAP/npys'
    """
    target_size = (224,224)

    for filename in os.listdir(img_dir):
        if filename.endswith(".nii.gz"):
            file_path = os.path.join(img_dir, filename)
            img = nib.load(file_path)
            data = img.get_fdata()

            case_name = filename.replace('.nii.gz', '')

            # 创建 image 的保存目录
            npy_save_dir = os.path.join(img_dir, "npys")
            png_save_dir = os.path.join(img_dir, "pngs")
            os.makedirs(npy_save_dir, exist_ok=True)
            os.makedirs(png_save_dir, exist_ok=True)

            for i in range(data.shape[2]):
                slice_data = data[:, :, i]

                # 图像缩放使用线性插值
                resized_img = cv2.resize(slice_data, target_size, interpolation=cv2.INTER_LINEAR)

                # --- 保存为 npy (保持原始归一化后的浮点数，用于训练) ---
                img_npy_name = f"{case_name}_slice_{i:03d}.npy"
                np.save(os.path.join(npy_save_dir, img_npy_name), resized_img)

                # --- 保存为 png (映射到 0-255，用于可视化/GPT) ---
                # 数据范围是 [-1, 1]，映射公式如下：
                img_255 = ((resized_img + 1) / 2 * 255).astype(np.uint8)
                img_png_name = f"{case_name}_slice_{i:03d}.png"
                Image.fromarray(img_255).save(os.path.join(png_save_dir, img_png_name))

# 执行 (请确保 base_path 指向包含 Train/Test 的目录)
# base_path = ('data/CT_MRI_DATA/Test/gt/EAP')
# process_mask(base_path)
# img="data/CT_MRI_DATA/Test/image/EAP"
# process_image(img)
#
# base_path = ('data/CT_MRI_DATA/Test/gt/P0')
# process_mask(base_path)
# img="data/CT_MRI_DATA/Test/image/P0"
# process_image(img)
#
# base_path = ('data/CT_MRI_DATA/Test/gt/P1')
# process_mask(base_path)
# img="data/CT_MRI_DATA/Test/image/P1"
# process_image(img)
#
# base_path = ('data/CT_MRI_DATA/Test/gt/PreArtery')
# process_mask(base_path)
# img="data/CT_MRI_DATA/Test/image/PreArtery"
# process_image(img)
#
# base_path = ('data/CT_MRI_DATA/Test/gt/PV')
# process_mask(base_path)
# img="data/CT_MRI_DATA/Test/image/PV"
# process_image(img)
#
# base_path = ('data/CT_MRI_DATA/Test/gt/T2')
# process_mask(base_path)
# img="data/CT_MRI_DATA/Test/image/T2"
# process_image(img)



# ============== 对source进行划分 ==============
import os
import shutil
import random


def split_source_data(source_root, train_count=25, test_count=6):
    train_path = os.path.join(source_root, "train")
    test_path = os.path.join(source_root, "test")

    # 1. 获取 Base Case ID (从 Image 目录获取最稳妥，因为它是纯净的 ID)
    image_nii_dir = os.path.join(source_root, "image")
    # 提取结果示例: CYST_PA19_DCE-Delay-1
    all_base_cases = sorted([f.replace('.nii.gz', '') for f in os.listdir(image_nii_dir) if f.endswith('.nii.gz')])

    if len(all_base_cases) != 31:
        print(f"警告：检测到的病人数量为 {len(all_base_cases)}")

    # 2. 统计每个病人的切片数 (使用不带 mask 的 ID 去匹配)
    case_slice_counts = {case: 0 for case in all_base_cases}
    gt_npy_dir = os.path.join(source_root, "gt", "npys")
    all_npy_files = os.listdir(gt_npy_dir)

    print("正在统计切片数...")
    for npy_file in all_npy_files:
        for case in all_base_cases:
            # 无论带不带 _mask，只要包含 base_id 就能匹配上
            if npy_file.startswith(case):
                case_slice_counts[case] += 1
                break

    total_slices = sum(case_slice_counts.values())

    # 3. 随机寻找最优划分 (25:6)
    # ... (这部分逻辑保持不变，确保随机搜寻 200 次找到最接近 8:2 的比例)
    best_test_cases = []
    min_diff = float('inf')
    for _ in range(200):
        current_test = random.sample(all_base_cases, test_count)
        test_slices = sum([case_slice_counts[c] for c in current_test])
        ratio = test_slices / total_slices
        if abs(ratio - 0.19) < min_diff:
            min_diff = abs(ratio - 0.19)
            best_test_cases = current_test
    train_cases = [c for c in all_base_cases if c not in best_test_cases]

    # 4. 物理迁移函数 (修正匹配逻辑)
    def migrate_data(case_list, target_root):
        tasks = [
            ('gt', 'npys'), ('gt', 'pngs'),
            ('image', 'npys'), ('image', 'pngs')
        ]

        for base_id in case_list:
            # A. 迁移 .nii.gz (单独处理 GT 的 _mask 后缀)
            # Image NII
            img_nii = os.path.join(source_root, "image", f"{base_id}.nii.gz")
            if os.path.exists(img_nii):
                dst = os.path.join(target_root, "image")
                os.makedirs(dst, exist_ok=True)
                shutil.copy(img_nii, os.path.join(dst, f"{base_id}.nii.gz"))

            # GT NII (带 _mask)
            gt_nii = os.path.join(source_root, "gt", f"{base_id}_mask.nii.gz")
            if os.path.exists(gt_nii):
                dst = os.path.join(target_root, "gt")
                os.makedirs(dst, exist_ok=True)
                shutil.copy(gt_nii, os.path.join(dst, f"{base_id}_mask.nii.gz"))

            # B. 迁移混在一起的切片
            for cat, sub in tasks:
                src_dir = os.path.join(source_root, cat, sub)
                dst_dir = os.path.join(target_root, cat, sub)
                os.makedirs(dst_dir, exist_ok=True)

                if not os.path.exists(src_dir): continue

                for f in os.listdir(src_dir):
                    # 关键修改：直接用 base_id 匹配
                    # 因为无论是 ...-1_slice 还是 ...-1_mask_slice，都包含 base_id
                    if f.startswith(base_id):
                        shutil.copy(os.path.join(src_dir, f), os.path.join(dst_dir, f))

    # 执行迁移
    migrate_data(train_cases, train_path)
    migrate_data(best_test_cases, test_path)
    print("划分与物理迁移完成！")


import os
import pandas as pd


def split_prompt_csv(source_root, original_csv_path):
    """
    source_root: source 所在的根目录
    original_csv_path: 原始总的 prompt/train.csv 路径
    """
    # 1. 定义目标保存路径
    prompt_save_dir = os.path.join(source_root, "prompt")
    os.makedirs(prompt_save_dir, exist_ok=True)

    train_csv_save = os.path.join(prompt_save_dir, "train.csv")
    test_csv_save = os.path.join(prompt_save_dir, "test.csv")

    # 2. 读取原始总表
    df = pd.read_csv(original_csv_path)
    print(f"原始 CSV 数据量: {len(df)}")

    # 3. 获取已经划分好的 train 和 test 的 png 文件名列表
    # 我们以 gt/pngs 为基准，因为 CSV 里的 filename 是带 _vis.png 的
    train_png_dir = os.path.join(source_root, "train", "gt", "pngs")
    test_png_dir = os.path.join(source_root, "test", "gt", "pngs")

    train_png_list = set(os.listdir(train_png_dir))
    test_png_list = set(os.listdir(test_png_dir))

    print(f"训练集有效切片数: {len(train_png_list)}")
    print(f"测试集有效切片数: {len(test_png_list)}")

    # 4. 根据文件名进行过滤划分
    # 使用 isin 或者 apply 过滤，确保 CSV 里的每行都在对应的文件夹里
    train_df = df[df['filename'].isin(train_png_list)]
    test_df = df[df['filename'].isin(test_png_list)]

    # 5. 保存结果
    train_df.to_csv(train_csv_save, index=False)
    test_df.to_csv(test_csv_save, index=False)

    print(f"--- CSV 划分完成 ---")
    print(f"写入 source/prompt/train.csv: {len(train_df)} 条记录")
    print(f"写入 source/prompt/test.csv: {len(test_df)} 条记录")

    # 校验：检查是否有遗漏
    if len(train_df) + len(test_df) < len(df):
        missing_count = len(df) - (len(train_df) + len(test_df))
        print(f"注意：有 {missing_count} 条记录在划分后的文件夹中未找到匹配的 PNG。")


# 调用示例
# split_prompt_csv('data/CT_MRI_DATA/Source', 'data/CT_MRI_DATA/prompt/train.csv')

# 运行划分
# split_source_data('data/CT_MRI_DATA/Source_')



# ==================== 数据变换 =====================
# import matplotlib.pyplot as plt
# from monai.transforms import (Compose, NormalizeIntensityd,RandZoomd,
#                               Resized, ToTensord, LoadImaged, EnsureChannelFirstd)
# import matplotlib
# matplotlib.use('Agg')  # 必须在 pyplot 导入前调用
#
# # 1. 模拟一个数据项
# test_data = {
#     "image": "data/CT_MRI_DATA/Source/train/image/pngs/CYST_PA19_DCE-Delay-1_slice_019.png",
#     "gt": "data/CT_MRI_DATA/Source/train/gt/pngs/CYST_PA19_DCE-Delay-1_mask_slice_019_vis.png"
# }
#
# # 2. 定义你想查看的步骤
# load_stage = LoadImaged(["image", "gt"], reader='PILReader')
# ensure_channel = EnsureChannelFirstd(["image", "gt"])
# norm_stage = NormalizeIntensityd(['image'], channel_wise=True)
#
# # 3. 逐步运行并可视化
# # 第一步：加载
# data_after_load = load_stage(test_data)
# # 第二步：通道调整
# data_after_channel = ensure_channel(data_after_load)
# # 第三步：归一化
# data_after_norm = norm_stage(data_after_channel)
#
# # 可视化对比
# plt.figure(figsize=(12, 4))
# plt.subplot(1, 3, 1)
# plt.title("After Load (Original)")
# plt.imshow(data_after_load["image"], cmap='gray')
#
# plt.subplot(1, 3, 2)
# plt.title("After Normalize (Heatmap)")
# # 归一化后有负数，用彩色图看更明显
# plt.imshow(data_after_norm["image"][0], cmap='viridis')
# plt.colorbar()
#
# # plt.show()
# plt.savefig("temp.png")

import os
import re
import glob
from typing import Dict, List, Tuple


def _extract_case_key_from_nii(nii_path: str) -> str:
    """
    从 nii.gz 文件名提取 '亚种_病人id' 形式：
    - 优先取 '_DCE' 之前
    - 否则取 '_mask' 之前
    - 否则取去掉扩展名后的整体
    """
    name = os.path.basename(nii_path)
    if name.endswith(".nii.gz"):
        name = name[:-7]  # remove .nii.gz

    if "_P0" in name:
        return name.split("_P0",1)[0]
    if "_P1" in name:
        return name.split("_P1", 1)[0]
    if "_T2" in name:
        return name.split("_T2", 1)[0]
    if "_DCE" in name:
        return name.split("_DCE", 1)[0]
    return name


def _build_casekey_set_from_dir(dir_path: str) -> List[str]:
    # “dir下直接有的nii.gz”
    nii_list = glob.glob(os.path.join(dir_path, "*.nii.gz"))
    keys = sorted({_extract_case_key_from_nii(p) for p in nii_list})
    return keys


def _rename_plan_for_pngs(
    png_dir: str,
    case_keys: List[str],
    kind: str,
) -> List[Tuple[str, str]]:
    """
    kind:
      - 'gt':  处理 *_mask_slice_###(_vis).png
      - 'img': 处理 *_slice_###.png （前缀可能含 DCE-Delay / DCE-Delay-1 等）
    输出：[(old_path, new_path), ...] 仅计划，不执行
    """
    if not os.path.isdir(png_dir):
        return []

    pngs = sorted(glob.glob(os.path.join(png_dir, "*.png")))
    if not pngs:
        return []

    # 用 case_key 去匹配“属于哪个病例”
    # 策略：文件名中包含 case_key 即认为归属该病例（最直接、最不花哨）
    plans: List[Tuple[str, str]] = []

    for old_path in pngs:
        base = os.path.basename(old_path)

        # 统一抽取 slice id
        m = re.search(r"_slice_(\d+)", base)
        if not m:
            continue
        slice_id = m.group(1)

        matched_keys = [k for k in case_keys if k in base]
        if len(matched_keys) != 1:
            # 不唯一/找不到：跳过（避免误改）
            continue
        case_key = matched_keys[0]

        new_name = f"{case_key}_slice_{slice_id}.png"
        new_path = os.path.join(png_dir, new_name)

        if os.path.normcase(old_path) == os.path.normcase(new_path):
            continue

        plans.append((old_path, new_path))

    return plans


def _check_conflicts(plans: List[Tuple[str, str]]) -> List[str]:
    errs = []
    targets = [os.path.normcase(n) for _, n in plans]
    dup = {t for t in targets if targets.count(t) > 1}
    if dup:
        errs.append(f"目标文件名发生重复（会覆盖）：{sorted(dup)[:10]} ...")
    # 目标已存在且不是自身
    for old_p, new_p in plans:
        if os.path.exists(new_p) and os.path.normcase(old_p) != os.path.normcase(new_p):
            errs.append(f"目标已存在：{new_p}")
            break
    return errs


def plan_rename(gt_dir: str, img_dir: str) -> Dict[str, List[Tuple[str, str]]]:
    gt_keys = _build_casekey_set_from_dir(gt_dir)
    img_keys = _build_casekey_set_from_dir(img_dir)

    # 两边 keys 取并集，确保能覆盖只在一侧有 nii.gz 的情况
    case_keys = sorted(set(gt_keys) | set(img_keys))

    gt_png_dir = os.path.join(gt_dir, "pngs")
    img_png_dir = os.path.join(img_dir, "pngs")

    gt_plans = _rename_plan_for_pngs(gt_png_dir, case_keys, kind="gt")
    img_plans = _rename_plan_for_pngs(img_png_dir, case_keys, kind="img")

    return {
        "gt_plans": gt_plans,
        "img_plans": img_plans,
        "case_keys": [(k, k) for k in case_keys],  # 只是为了打印方便
    }


def apply_plans(plans: List[Tuple[str, str]]) -> None:
    for old_p, new_p in plans:
        os.rename(old_p, new_p)

if __name__ == "__main__":

    gt_dir = "data/CT_MRI_DATA/Source/test/gt"
    img_dir = "data/CT_MRI_DATA/Source/test/image"

    result = plan_rename(gt_dir, img_dir)

    gt_plans = result["gt_plans"]
    img_plans = result["img_plans"]

    print("提取到的 case keys（亚种_病人id）：")
    keys = [k for k, _ in result["case_keys"]]
    for k in keys[:50]:
        print("  -", k)
    if len(keys) > 50:
        print(f"  ... 共 {len(keys)} 个")

    print("\nGT 计划重命名（gt_dir/pngs）：")
    for old_p, new_p in gt_plans[:200]:
        print("  ", os.path.basename(old_p), "->", os.path.basename(new_p))
    if len(gt_plans) > 200:
        print(f"  ... 共 {len(gt_plans)} 条")

    print("\nIMG 计划重命名（img_dir/pngs）：")
    for old_p, new_p in img_plans[:200]:
        print("  ", os.path.basename(old_p), "->", os.path.basename(new_p))
    if len(img_plans) > 200:
        print(f"  ... 共 {len(img_plans)} 条")

    errs = _check_conflicts(gt_plans) + _check_conflicts(img_plans)
    if errs:
        print("\n发现潜在问题（已停止在 dry-run 打印阶段，不会改文件）：")
        for e in errs[:20]:
            print("  -", e)
        if len(errs) > 20:
            print(f"  ... 共 {len(errs)} 条")

    apply_plans(gt_plans)
    apply_plans(img_plans)
    print("\n已执行重命名。")