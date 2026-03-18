import os
import numpy as np
import pandas as pd
from PIL import Image

def _to_numpy_mask(mask):
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2:
        raise ValueError("mask must be [H,W] or [1,H,W]")
    if mask.dtype != np.bool_:
        mask = mask > 0
    return mask.astype(np.uint8)

def _label_components(binary):
    H, W = binary.shape
    labels = np.zeros((H, W), dtype=np.int32)
    comps = []
    cid = 0
    for y in range(H):
        for x in range(W):
            if binary[y, x] == 1 and labels[y, x] == 0:
                cid += 1
                stack = [(y, x)]
                labels[y, x] = cid
                area = 0
                ymin = y; ymax = y; xmin = x; xmax = x
                while stack:
                    cy, cx = stack.pop()
                    area += 1
                    if cy < ymin: ymin = cy
                    if cy > ymax: ymax = cy
                    if cx < xmin: xmin = cx
                    if cx > xmax: xmax = cx
                    for ny in (cy-1, cy, cy+1):
                        for nx in (cx-1, cx, cx+1):
                            if ny < 0 or ny >= H or nx < 0 or nx >= W:
                                continue
                            if binary[ny, nx] == 1 and labels[ny, nx] == 0:
                                labels[ny, nx] = cid
                                stack.append((ny, nx))
                comps.append({"id": cid, "area": area, "bbox": (ymin, xmin, ymax, xmax)})
    return labels, comps

def _dominant(comps):
    if not comps:
        return None
    return max(comps, key=lambda c: c["area"])

def _overall_horizontal_label(binary, center_thresh=(0.4, 0.6)):
    H, W = binary.shape
    xs = np.where(binary == 1)[1]
    if xs.size == 0:
        return "center"
    left = np.sum(xs < W / 2)
    right = np.sum(xs >= W / 2)
    total = left + right
    if total == 0:
        return "center"
    left_ratio = left / total
    if center_thresh[0] <= left_ratio <= center_thresh[1]:
        return "center"
    return "left" if left_ratio > center_thresh[1] else "right"

def _overall_vertical_label(binary):
    H, W = binary.shape
    ys = np.where(binary == 1)[0]
    if ys.size == 0:
        return "middle"
    u = np.sum(ys < H / 3)
    m = np.sum((ys >= H / 3) & (ys < 2 * H / 3))
    d = np.sum(ys >= 2 * H / 3)
    if u >= m and u >= d:
        return "upper"
    if d >= m and d >= u:
        return "lower"
    return "middle"

def _size_class_global(binary):
    area_ratio = binary.sum() / float(binary.shape[0] * binary.shape[1])
    if area_ratio < 0.15:
        return "<15%"
    if area_ratio <= 0.35:
        return "15%~35%"
    return ">35%"

def _holes_present_global(binary):
    ys, xs = np.where(binary == 1)
    if ys.size == 0:
        return "none"
    ymin, ymax = ys.min(), ys.max()
    xmin, xmax = xs.min(), xs.max()
    box = binary[ymin:ymax + 1, xmin:xmax + 1]
    inv = (box == 0).astype(np.uint8)
    Hb, Wb = inv.shape
    labels = np.zeros_like(inv, dtype=np.int32)
    cid = 0
    def touches_border(pixels):
        for py, px in pixels:
            if py == 0 or py == Hb - 1 or px == 0 or px == Wb - 1:
                return True
        return False
    holes = 0
    for y in range(Hb):
        for x in range(Wb):
            if inv[y, x] == 1 and labels[y, x] == 0:
                cid += 1
                stack = [(y, x)]
                labels[y, x] = cid
                pixels = []
                while stack:
                    cy, cx = stack.pop()
                    pixels.append((cy, cx))
                    for ny in (cy - 1, cy, cy + 1):
                        for nx in (cx - 1, cx, cx + 1):
                            if ny < 0 or ny >= Hb or nx < 0 or nx >= Wb:
                                continue
                            if inv[ny, nx] == 1 and labels[ny, nx] == 0:
                                labels[ny, nx] = cid
                                stack.append((ny, nx))
                if not touches_border(pixels):
                    holes += 1
    return "have" if holes > 0 else "no"

def generate_liver_prompt(mask, slice_id=None, center_thresh=(0.4, 0.6)):
    binary = _to_numpy_mask(mask)
    if binary.sum() == 0:
        return "no liver"
    _, comps = _label_components(binary)
    N = len(comps)
    if N <= 0:
        return "no liver"
    if N == 1:
        num_phrase = "one region"
    elif N == 2:
        num_phrase = "two region"
    elif N==3:
        num_phrase = "three region"
    elif N==4:
        num_phrase="four region"
    elif N==5:
        num_phrase="five region"
    else:
        num_phrase = "multi region"
        print(f"[sos] region over 3, {N}")
    hpos = _overall_horizontal_label(binary, center_thresh=center_thresh)
    vpos = _overall_vertical_label(binary)
    holes = _holes_present_global(binary)
    return f"liver;{num_phrase},{hpos};{vpos};{holes} holes"

def generate_prompts_csv(image_dir, gt_dir, out_csv, exts=(".png",".jpg",".jpeg",".bmp",".tif",".tiff")):
    files = [f for f in os.listdir(gt_dir) if os.path.splitext(f.lower())[1] in exts]
    files.sort()
    rows = []
    for fname in files:
        gt_path = os.path.join(gt_dir, fname)
        image_path = os.path.join(image_dir, fname)
        if not os.path.isfile(gt_path):
            print(f"no gt path:{gt_path}")
            continue
        if not os.path.isfile(image_path):
            print(f"no image path:{image_path}")
            continue
        mask = np.array(Image.open(gt_path).convert("L"))
        desc = generate_liver_prompt(mask, slice_id=os.path.splitext(fname)[0])
        rows.append({"filename": fname, "description": desc})
    pd.DataFrame(rows).to_csv(out_csv, index=False)

image_dir="data/CT_MRI_DATA/Source/test/image/pngs"
gt_dir="data/CT_MRI_DATA/Source/test/gt/pngs"
out_csv="data/CT_MRI_DATA/Source/prompt/test_new.csv"
generate_prompts_csv(image_dir,gt_dir,out_csv)
