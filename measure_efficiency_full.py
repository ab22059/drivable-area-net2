import time
import torch
from thop import profile

from model import DrivableAreaNet

IMG_H, IMG_W = 469, 469
NUM_CLASSES = 2
BATCH_SIZE = 1
WARMUP = 30
ITERS = 100

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def measure_fps(model, device):
    x = torch.randn(BATCH_SIZE, 3, IMG_H, IMG_W, device=device)
    for _ in range(WARMUP):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(ITERS):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    return (ITERS * BATCH_SIZE) / (t1 - t0)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DrivableAreaNet(num_classes=NUM_CLASSES).to(device)
    model.eval()

    params = count_params(model) / 1e6
    dummy = torch.randn(1, 3, IMG_H, IMG_W).to(device)
    flops, _ = profile(model, inputs=(dummy,), verbose=False)
    flops_g = flops / 1e9
    fps = measure_fps(model, device)

    print(f"Params (M): {params:.3f}")
    print(f"FLOPs (G):  {flops_g:.3f}")
    print(f"FPS:        {fps:.2f}")
    print(f"Setting: input={IMG_H}x{IMG_W}, batch={BATCH_SIZE}")

if __name__ == "__main__":
    main()
