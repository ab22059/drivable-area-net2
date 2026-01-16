import os
from glob import glob
import csv
import time

import numpy as np
import cv2
import torch
from PIL import Image

from model import DrivableAreaNet


IMG_SIZE = (469, 469)
NUM_CLASSES = 2
WEIGHT_PATH = "weights/drivable_area_net.pth"
TOPK_LOWEST = 5

CONDITIONS = {
    "Day":     ("dataset/test/day/images",     "dataset/test/day/masks"),
    "Evening": ("dataset/test/evening/images", "dataset/test/evening/masks"),
    "Night":   ("dataset/test/night/images",   "dataset/test/night/masks"),
    "Rain":    ("dataset/test/rain/images",    "dataset/test/rain/masks"),
}

OUT_ROOT = "outputs_4conditions_eval"


def match_mask(mask_dir, img_path):
    base = os.path.splitext(os.path.basename(img_path))[0]
    for ext in [".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG", ".bmp", ".BMP"]:
        p = os.path.join(mask_dir, base + ext)
        if os.path.exists(p):
            return p
    return None


def load_gt_mask01(mask_path, target_size_wh):
    m = Image.open(mask_path).convert("L")
    m = m.resize(target_size_wh, resample=Image.NEAREST)
    m_np = np.array(m, dtype=np.uint8)
    return (m_np > 0).astype(np.uint8)


@torch.no_grad()
def predict_mask01(model, img_pil, device):
    w, h = img_pil.size
    x = img_pil.resize(IMG_SIZE)
    x = np.array(x, dtype=np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)

    logits = model(x)
    pred = torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)
    pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
    return pred


def iou_binary(pred01, gt01):
    inter = np.logical_and(pred01 == 1, gt01 == 1).sum()
    union = np.logical_or(pred01 == 1, gt01 == 1).sum()
    return float("nan") if union == 0 else inter / union


def overlay(img_rgb, mask01, alpha=0.35):
    img_bgr = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)
    color = np.zeros_like(img_bgr, dtype=np.uint8)
    color[mask01 == 1] = (0, 255, 0)
    return cv2.addWeighted(img_bgr, 1.0, color, alpha, 0.0)


def save_triplet(out_dir, img_path, img_rgb, pred01, gt01, iou):
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(img_path))[0]

    over = overlay(img_rgb, pred01, alpha=0.35)
    cv2.imwrite(os.path.join(out_dir, f"{base}_overlay_iou_{iou:.4f}.png"), over)
    cv2.imwrite(os.path.join(out_dir, f"{base}_pred.png"), (pred01 * 255))
    cv2.imwrite(os.path.join(out_dir, f"{base}_gt.png"),   (gt01 * 255))


def export_tables(results, out_dir="tables"):
    os.makedirs(out_dir, exist_ok=True)

    # CSV
    csv_path = os.path.join(out_dir, "iou_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Environment", "NumImages", "MeanIoU"])
        for k, v in results.items():
            w.writerow([k, v["num"], f"{v['iou']:.6f}"])

    # LaTeX
    tex_path = os.path.join(out_dir, "iou_results.tex")
    with open(tex_path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\caption{IoU performance under different environmental conditions}\n")
        f.write("\\label{tab:iou_conditions}\n")
        f.write("\\begin{tabular}{lccc}\n\\hline\n")
        f.write("Environment & \\#Images & IoU (\\%) \\\\\n\\hline\n")
        for k, v in results.items():
            f.write(f"{k} & {v['num']} & {v['iou']*100:.1f} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")

    print("Saved:", csv_path)
    print("Saved:", tex_path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = DrivableAreaNet(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(WEIGHT_PATH, map_location=device))
    model.eval()

    os.makedirs(OUT_ROOT, exist_ok=True)

    overall_list = []
    results = {}

    for cond, (img_dir, mask_dir) in CONDITIONS.items():
        img_paths = sorted(glob(os.path.join(img_dir, "*")))
        if len(img_paths) == 0:
            print(f"[{cond}] No images: {img_dir}")
            continue

        per_image = []  # (iou, path, pred, gt)

        for p in img_paths:
            mpath = match_mask(mask_dir, p)
            if mpath is None:
                raise FileNotFoundError(f"[{cond}] mask not found for {p} in {mask_dir}")

            img = Image.open(p).convert("RGB")
            pred01 = predict_mask01(model, img, device)
            gt01 = load_gt_mask01(mpath, img.size)

            iou = iou_binary(pred01, gt01)
            per_image.append((iou, p, pred01, gt01))

        # mean IoU
        ious = [x[0] for x in per_image if not np.isnan(x[0])]
        mean_iou = float(np.mean(ious)) if len(ious) else float("nan")
        results[cond] = {"num": len(per_image), "iou": mean_iou}
        overall_list.extend(ious)

        # save all
        out_all = os.path.join(OUT_ROOT, cond, "all")
        for iou, p, pred01, gt01 in per_image:
            img = Image.open(p).convert("RGB")
            save_triplet(out_all, p, img, pred01, gt01, iou)

        # save worst
        per_sorted = sorted(per_image, key=lambda x: (np.inf if np.isnan(x[0]) else x[0]))
        worst = per_sorted[:min(TOPK_LOWEST, len(per_sorted))]
        out_worst = os.path.join(OUT_ROOT, cond, f"worst_{TOPK_LOWEST}")
        for iou, p, pred01, gt01 in worst:
            img = Image.open(p).convert("RGB")
            save_triplet(out_worst, p, img, pred01, gt01, iou)

        print(f"[{cond}] mean IoU={mean_iou:.4f}  saved -> {os.path.join(OUT_ROOT, cond)}")

    overall_mean = float(np.mean(overall_list)) if len(overall_list) else float("nan")
    total_num = sum(v["num"] for v in results.values())
    results["Overall"] = {"num": total_num, "iou": overall_mean}

    export_tables(results)
    print("Done.")


if __name__ == "__main__":
    main()
