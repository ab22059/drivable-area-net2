import os
from glob import glob

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from model import DrivableAreaNet


IMG_SIZE = (480, 480)   # 学習と推論で統一
NUM_CLASSES = 2         # 0:背景, 1:道路


class Drivable2ClassDataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_paths = sorted(glob(os.path.join(image_dir, "*")))
        self.mask_paths  = sorted(glob(os.path.join(mask_dir, "*")))
        assert len(self.image_paths) == len(self.mask_paths), "画像とマスクの数が違います"

        self.img_tf = transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
        ])
        self.mask_resize = transforms.Resize(IMG_SIZE, interpolation=Image.NEAREST)

        print(f"Loaded: {len(self.image_paths)} pairs")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")

        img = self.img_tf(img)

        mask = self.mask_resize(mask)
        mask_np = np.array(mask, dtype=np.uint8)

        # 0/255 -> 0/1 にする
        mask_np = (mask_np > 0).astype(np.int64)

        return img, torch.from_numpy(mask_np)


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_ds = Drivable2ClassDataset("dataset/train/images", "dataset/train/masks")
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)

    model = DrivableAreaNet(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    epochs = 100
    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0

        # epoch統計
        inter_bg = union_bg = 0
        inter_rd = union_rd = 0
        correct = total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)               # (B,H,W) 0/1

            logits = model(x)              # (B,2,H,W)
            loss = criterion(logits, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            running += loss.item() * x.size(0)

            pred = torch.argmax(logits, dim=1)  # (B,H,W)

            # Pixel Acc
            correct += (pred == y).sum().item()
            total += y.numel()

            # IoU (bg=0)
            inter_bg += torch.logical_and(pred == 0, y == 0).sum().item()
            union_bg += torch.logical_or(pred == 0, y == 0).sum().item()

            # IoU (road=1)
            inter_rd += torch.logical_and(pred == 1, y == 1).sum().item()
            union_rd += torch.logical_or(pred == 1, y == 1).sum().item()

        ep_loss = running / len(train_ds)
        ep_acc = correct / total
        ep_iou_bg = 0.0 if union_bg == 0 else inter_bg / union_bg
        ep_iou_rd = 0.0 if union_rd == 0 else inter_rd / union_rd

        print(f"[{ep:03d}/{epochs}] loss={ep_loss:.4f}  acc={ep_acc:.4f}  iou_bg={ep_iou_bg:.4f}  iou_road={ep_iou_rd:.4f}")

    os.makedirs("weights", exist_ok=True)
    torch.save(model.state_dict(), "weights/drivable_area_net.pth")
    print("Saved weights/drivable_area_net.pth")


if __name__ == "__main__":
    train()
