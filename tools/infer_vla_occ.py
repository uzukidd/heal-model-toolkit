"""Run single-frame inference with a trained VLA Occupancy checkpoint."""

import argparse
import json
from time import perf_counter

import cv2
import numpy as np
import torch

from bevfusion_float_demo import ROOT, demo_path
from train_vla_occ import summarize_iou, to_device
from vla_occ_dataset import VlaOccDataset, collate_vla_occ
from vla_occ_model import build_model


def top_labels(semantics, valid, free_id):
    heights = np.arange(semantics.shape[-1])
    top = np.where(valid & (semantics != free_id), heights, -1).max(axis=-1)
    labels = np.take_along_axis(semantics, np.maximum(top, 0)[..., None], axis=-1)[..., 0].copy()
    labels[top < 0] = free_id
    labels[~valid.any(axis=-1)] = free_id + 1
    return labels


def save_preview(output, prediction, target, mask, grid, classes):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from heal.visualize.occ import colors_map

    free_id = len(classes) - 1
    colors = np.concatenate([np.asarray(colors_map[:, :3], dtype=np.uint8), [[65, 73, 88]]])
    colors[0] = (128, 128, 128)
    names = [*classes, "unsupervised"]
    maps = [top_labels(prediction, np.ones_like(mask), free_id),
            top_labels(prediction, mask, free_id), top_labels(target, mask, free_id)]
    titles = ["Prediction · full grid", "Prediction · supervised voxels", "Ground truth · supervised voxels"]
    lower, upper = grid["lower"], grid["upper"]
    extent = [upper[1], lower[1], lower[0], upper[0]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 6))
    for ax, labels, title in zip(axes, maps, titles):
        ax.imshow(colors[labels[:, ::-1]], origin="lower", extent=extent, interpolation="nearest")
        ax.set(title=title, xlabel="Ego Y (m)", ylabel="Ego X (m)")
    present = np.unique(maps)
    handles = [Patch(facecolor=colors[i] / 255, label=f"{i:02d} {names[i]}" if i <= free_id else names[i])
               for i in present]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(output / "occupancy_bev.png", dpi=150)
    plt.close(fig)


def run(args):
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Select an available CUDA device")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    dataset = VlaOccDataset(args.lmdb_root / f"{args.split}_lmdb")
    if not 0 <= args.index < len(dataset):
        raise ValueError(f"Frame index must be between 0 and {len(dataset) - 1}")
    try:
        sample = dataset[args.index]
    finally:
        dataset.close()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    for key in ("format", "grid", "classes", "camera_order", "point_columns", "image_size_hw"):
        if metadata[key] != dataset.metadata[key]:
            raise ValueError(f"Checkpoint and input LMDB metadata disagree on {key}")
    model = build_model(args.heal_root, metadata)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    epoch = checkpoint.get("epoch")
    del checkpoint
    model = model.eval().to(device)
    batch = to_device(collate_vla_occ([sample]), device)
    with torch.inference_mode():
        torch.cuda.synchronize(device)
        start = perf_counter()
        labels = model(batch)[0][0]
        torch.cuda.synchronize(device)
        elapsed_ms = (perf_counter() - start) * 1000
    classes = metadata["classes"]
    if tuple(labels.shape) != (1, *dataset.occ_shape) or not 0 <= int(labels.min()) <= int(labels.max()) < len(classes):
        raise RuntimeError(f"Unexpected Occupancy output {labels.shape}")
    prediction = labels[0].cpu().numpy().astype(np.uint8)
    ground_truth = sample["gt_occ_info"]
    target = ground_truth["voxel_semantics"]
    mask = ground_truth["mask_camera"] | ground_truth["mask_lidar"]
    num_classes = len(classes)
    counts = np.bincount(target[mask].astype(np.int64) * num_classes + prediction[mask], minlength=num_classes**2)
    metrics = summarize_iou(torch.from_numpy(counts.reshape(num_classes, num_classes)), classes)
    grid = metadata["grid"]
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "predictions.npz", occupancy=prediction,
                        gt_occupancy=np.ascontiguousarray(target, dtype=np.uint8),
                        gt_valid_mask=np.ascontiguousarray(mask, dtype=np.uint8),
                        grid_lower=grid["lower"], grid_upper=grid["upper"], grid_resolution=grid["resolution"],
                        grid_axes=grid["axis_order"], grid_frame=grid["frame"], occupancy_classes=classes)
    summary = {"checkpoint": str(args.checkpoint), "epoch": epoch, "split": args.split,
               "index": args.index, "sample_token": sample["sample_token"], "scene": sample["meta"]["scene"],
               "grid": grid, "forward_ms": elapsed_ms, "metrics": metrics}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.visualize:
        save_preview(args.output, prediction, target, mask, grid, classes)
    print(f"{args.split}[{args.index}] {sample['sample_token']}: {prediction.shape}, occupied IoU={metrics['occupied_iou']}")
    print(f"Saved predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=demo_path, help="Trained VLA last.pt")
    parser.add_argument("--lmdb-root", required=True, type=demo_path, help="Directory with train_lmdb and val_lmdb")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--index", type=int, default=0, help="Zero-based frame index within the split")
    parser.add_argument("--output", required=True, type=demo_path, help="New result directory")
    parser.add_argument("--heal-root", type=demo_path, default=ROOT / "Heal")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--visualize", action="store_true", help="Write a BEV prediction and label comparison")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_relative_to(args.lmdb_root):
        parser.error("Choose a new output directory outside the LMDB")
    run(args)


if __name__ == "__main__":
    main()
