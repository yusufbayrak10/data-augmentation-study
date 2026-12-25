"""Qualitative figures: Grad-CAM and the augmentation sample grid."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .augment import ARMS, IMAGENET_MEAN, IMAGENET_STD, ConditionDataset, build_train_transform

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

DEFAULT_LAYER = {"resnet18": "layer4", "resnet50": "layer4", "smallcnn": "features.6"}


def denormalize(t: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


class _ActivationGrad:
    def __init__(self, layer):
        self.act = None
        self.grad = None
        self.h1 = layer.register_forward_hook(self._forward)
        self.h2 = layer.register_full_backward_hook(self._backward)

    def _forward(self, module, inp, out):
        self.act = out.detach()

    def _backward(self, module, grad_in, grad_out):
        self.grad = grad_out[0].detach()

    def close(self):
        self.h1.remove()
        self.h2.remove()


def gradcam_grid(
    model,
    cache,
    indices,
    out_path,
    device,
    layer: str | None = None,
    n: int = 6,
    title_prefix: str = "",
) -> Path:
    model.eval()
    model_name = getattr(model, "_short_name", None)
    layer = layer or DEFAULT_LAYER.get(model_name, "layer4")
    target = dict(model.named_modules())[layer]
    hook = _ActivationGrad(target)

    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3.1))
    if n == 1:
        axes = [axes]
    for k in range(n):
        img, label = ConditionDataset(cache, [int(indices[k])], "clean")[0]
        xb = img.unsqueeze(0).to(device)
        model.zero_grad(set_to_none=True)
        logits = model(xb)
        pred = int(logits.argmax(1).item())
        logits[0, pred].backward()
        weights = hook.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * hook.act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        ax = axes[k]
        ax.imshow(denormalize(img))
        ax.imshow(cam.cpu().numpy(), cmap="jet", alpha=0.45)
        ax.set_title(
            f"pred: {cache.classes[pred]}\ntrue: {cache.classes[label]}",
            fontsize=8,
        )
        ax.axis("off")
    hook.close()
    fig.suptitle(title_prefix, fontsize=10)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def augmentation_sample_grid(cache, index: int, out_path, seed: int = 0) -> Path:
    raw = torch.from_numpy(
        np.ascontiguousarray(cache.images[index]).transpose(2, 0, 1).copy()
    )
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.ravel()
    axes[0].imshow(raw.permute(1, 2, 0).numpy())
    axes[0].set_title("original 256x256", fontsize=9)
    axes[0].axis("off")
    torch.manual_seed(seed)
    for ax, arm in zip(axes[1:], ARMS):
        out = build_train_transform(arm, "medium")(raw)
        ax.imshow(denormalize(out))
        ax.set_title(arm, fontsize=9)
        ax.axis("off")
    for ax in axes[len(ARMS) + 1:]:
        ax.axis("off")
    fig.suptitle(
        "Label-preserving augmentations on one Oxford-IIIT Pet image", fontsize=11
    )
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    from .data import load_pet, make_splits
    from .models import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = load_pet(ROOT / "data")
    splits = make_splits(cache, val_frac=0.1, seed=42)
    outdir = RESULTS / "gradcam"
    outdir.mkdir(parents=True, exist_ok=True)

    augmentation_sample_grid(cache, int(splits.test[0]), outdir / "augmentation_samples.png")

    idx = splits.test[:6]
    for arm in ("none", "all", "all-strong"):
        for frac in (5, 100):
            rid = f"resnet18__{arm}__f{frac:03d}__s0"
            path = RESULTS / "checkpoints" / f"{rid}.pt"
            if not path.exists():
                print(f"missing {path}")
                continue
            model = build_model("resnet18", num_classes=37, pretrained=False).to(device)
            model.load_state_dict(
                torch.load(path, map_location=device, weights_only=False)["state_dict"]
            )
            model._short_name = "resnet18"
            gradcam_grid(
                model,
                cache,
                idx,
                outdir / f"gradcam_{arm}_f{frac:03d}.png",
                device,
                title_prefix=f"ResNet18 trained with {arm} augmentation, {frac}% data",
            )
            print(f"wrote gradcam_{arm}_f{frac:03d}.png")


if __name__ == "__main__":
    main()
