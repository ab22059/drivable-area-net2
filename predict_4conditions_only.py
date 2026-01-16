import os
from glob import glob
import numpy as np
import cv2
import torch
from PIL import Image

from model import DrivableAreaNet

IMG_SIZE = (469, 469)
NUM_CLASSES = 2
WEIGHT_PATH = "weights/drivable_area_net.pth"

CONDITIONS = {
    "day":     "dataset/test/day/images",
    "evening": "dataset/test/evening/images",
    "night":   "dataset/test/night/images",
    "rain":    "dataset/test/rain/images",
}

OUT_ROOT = "outputs_4conditions_only"


@torch.no_grad()
def predict_mask01(model, img_pil, device):
    w, h = img_pil.size
    x = img_pil.resize(IMG_SIZE)
    x = np.array(x, dtype=np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)
    logits = model(x)
    pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
    return pred


def overlay(img_rgb, mask01, alpha=0.35):
    img_bgr = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)
    color = np.zeros_like(img_bgr, dtype=np.uint8)
    color[mask01 == 1] = (0, 255, 0)
    return cv2.addWeighted(img_bgr, 1.0, color, alpha, 0.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = DrivableAreaNet(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(WEIGHT_PATH, map_location=device))
    model.eval()

    for cond, img_dir in CONDITIONS.items():
        paths = sorted(glob(os.path.join(img_dir, "*")))
        if len(paths) == 0:
            print(f"[{cond}] no images: {img_dir}")
            continue

        out_dir = os.path.join(OUT_ROOT, cond)
        os.makedirs(out_dir, exist_ok=True)

        for p in paths:
            base = os.path.splitext(os.path.basename(p))[0]
            img = Image.open(p).convert("RGB")
            pred01 = predict_mask01(model, img, device)
            over = overlay(img, pred01, alpha=0.35)
            cv2.imwrite(os.path.join(out_dir, f"{base}_overlay.png"), over)
            cv2.imwrite(os.path.join(out_dir, f"{base}_mask.png"), (pred01 * 255))

        print(f"[{cond}] saved -> {out_dir}")

    print("Done.")


if __name__ == "__main__":
    main()
