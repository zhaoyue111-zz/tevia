import csv
from pathlib import Path

import cv2
import numpy as np
from typing import Dict, List


def binarize_mask(mask_path: Path) -> np.ndarray:
    """
    读取掩码 PNG，并转为二值图 (uint8 0/1)。
    兼容灰度或 RGB 可视化掩码：只要像素非 0 即视为前景。
    """
    img = cv2.imdecode(np.fromfile(str(mask_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"无法读取图片：{mask_path}")

    if img.ndim == 3:
        # BGR/RGBA -> 灰度
        if img.shape[2] == 4:
            img = img[:, :, :3]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    binary = (gray > 0).astype(np.uint8)
    return binary


def connected_components(binary: np.ndarray, min_area: int = 30):
    """
    返回连通域（视作感染灶）的统计信息列表。
    用 8 邻域连通；过滤掉小噪声区域。
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    comps = []
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cx, cy = centroids[label]  # x,y
        comps.append({"area": area, "cx": float(cx), "cy": float(cy)})
    return comps


def side_from_cx(cx_norm: float, buffer: float = 0.05) -> str:
    """
    根据归一化横坐标判断左右肺，并在 0.5 两侧设置缓冲带：
    - x < 0.5 - buffer -> left lung
    - x > 0.5 + buffer -> right lung
    - 其余中间区域统一归为 left lung，减少轻微抖动导致的左右切换。
    """
    mid_left = 0.5 - buffer
    mid_right = 0.5 + buffer
    if cx_norm < mid_left:
        return "left lung"
    if cx_norm > mid_right:
        return "right lung"
    # 中间缓冲区统一偏向一侧（这里选左侧），保证相近位置的切片描述更稳定
    return "left lung"


def level_from_cy(cy_norm: float) -> str:
    # 三分法：upper/middle/lower
    if cy_norm < 1 / 3:
        return "upper"
    if cy_norm < 2 / 3:
        return "middle"
    return "lower"


def build_description(h: int, w: int, comps: List[Dict]) -> str:
    n = len(comps)
    if n == 0:
        return "No pulmonary infection, zero infected areas."

    # 每个灶按质心确定侧别与上下肺
    locations = []
    sides = set()
    for c in comps:
        cxn = c["cx"] / w
        cyn = c["cy"] / h
        side = side_from_cx(cxn)
        level = level_from_cy(cyn)
        sides.add(side)
        locations.append((level, side))

    # locations 去重并排序：upper->middle->lower，left->right
    level_order = {"upper": 0, "middle": 1, "lower": 2}
    side_order = {"left lung": 0, "right lung": 1}
    locations = sorted(set(locations), key=lambda x: (level_order[x[0]], side_order[x[1]]))

    if len(sides) == 2:
        laterality = "Bilateral pulmonary infection"
    else:
        laterality = "Unilateral pulmonary infection"

    # 只输出最多两个定位点，避免太长；与示例“two infected areas”一致
    loc_text = " and ".join([f"{lvl} {sd}" for lvl, sd in locations[:2]])
    return f"{laterality}, {n} infected areas, {loc_text}."


def main():
    root = Path(__file__).parent
    mask_dir = root / "data" / "CT_MRI_DATA" / "Source" / "test" / "gt" / "pngs"
    if not mask_dir.exists():
        raise FileNotFoundError(f"找不到目录：{mask_dir}")

    out_csv = root / "data" / "CT_MRI_DATA" / "Source" / "prompt" / "test.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    mask_files = sorted(mask_dir.glob("*.png"))

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "description"])

        for p in mask_files:
            binary = binarize_mask(p)
            h, w = binary.shape
            comps = connected_components(binary, min_area=1)
            desc = build_description(h, w, comps)
            writer.writerow([p.name, desc])

    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()

