"""Run VLA Occupancy inference for one frame, one scene, or a whole split."""

import argparse
import json
from collections import defaultdict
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


def safe_component(value):
    value = str(value).strip()
    if not value or value in {".", ".."}:
        return "scene"
    return value.replace("/", "_").replace("\\", "_").replace("..", "_")


def selected_indices(dataset, scene=None, frame=None, index=None):
    if index is not None:
        if scene is not None or frame is not None:
            raise ValueError("--index cannot be combined with --scene or --frame")
        if not 0 <= index < len(dataset):
            raise ValueError(f"Frame index must be between 0 and {len(dataset) - 1}")
        info = dataset.sample_info(index)
        return [(index, str(info["scene"]), 0)]
    groups = defaultdict(list)
    frame_index = dataset.metadata.get("frame_index")
    if frame_index is not None:
        if len(frame_index) != len(dataset):
            raise ValueError("LMDB frame_index length does not match dataset length")
        for current, info in enumerate(frame_index):
            groups[str(info["scene_id"])].append(current)
    else:
        for current in range(len(dataset)):
            groups[str(dataset.sample_info(current)["scene"])].append(current)
    if scene is not None and scene not in groups:
        raise ValueError(f"Scene not found in {dataset.metadata['split']}: {scene}")
    scenes = [scene] if scene is not None else sorted(groups)
    selected = []
    for name in scenes:
        indices = groups[name]
        if frame is not None:
            if scene is None:
                raise ValueError("--frame requires --scene")
            if not 0 <= frame < len(indices):
                raise ValueError(f"Frame must be between 0 and {len(indices) - 1} for scene {name}")
            indices = [indices[frame]]
        for local_frame, current in enumerate(indices):
            selected.append((current, name, frame if frame is not None else local_frame))
    return selected


def infer_one(model, dataset, index, device, checkpoint_path, checkpoint_epoch, output, scene, frame, visualize):
    sample = dataset[index]
    batch = to_device(collate_vla_occ([sample]), device)
    with torch.inference_mode():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        labels = model(batch)[0][0]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (perf_counter() - start) * 1000
    metadata = dataset.metadata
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
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "predictions.npz", occupancy=prediction,
                        gt_occupancy=np.ascontiguousarray(target, dtype=np.uint8),
                        gt_valid_mask=np.ascontiguousarray(mask, dtype=np.uint8),
                        grid_lower=grid["lower"], grid_upper=grid["upper"], grid_resolution=grid["resolution"],
                        grid_axes=grid["axis_order"], grid_frame=grid["frame"], occupancy_classes=classes)
    summary = {"checkpoint": str(checkpoint_path), "epoch": checkpoint_epoch, "split": metadata["split"],
               "index": index, "frame": frame, "sample_token": sample["sample_token"], "scene": scene,
               "grid": grid, "forward_ms": elapsed_ms, "metrics": metrics}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if visualize:
        save_preview(output, prediction, target, mask, grid, classes)
    print(f"{metadata['split']} {scene}/frame_{frame}: {prediction.shape}, "
          f"occupied IoU={metrics['occupied_iou']}", flush=True)
    return summary


def run(args):
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Select an available CUDA device")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    dataset = VlaOccDataset(args.lmdb_root / f"{args.split}_lmdb")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    for key in ("format", "grid", "classes", "camera_order", "point_columns", "image_size_hw"):
        if metadata[key] != dataset.metadata[key]:
            raise ValueError(f"Checkpoint and input LMDB metadata disagree on {key}")
    model = build_model(args.heal_root, metadata)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    epoch = checkpoint.get("epoch")
    del checkpoint
    model.eval().to(device)
    selected = selected_indices(dataset, args.scene, args.frame, args.index)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"checkpoint": str(args.checkpoint), "epoch": epoch, "split": args.split,
                "results": [], "total": len(selected)}
    try:
        for index, scene, frame in selected:
            result_dir = args.output / safe_component(scene) / f"frame_{frame}"
            summary = infer_one(model, dataset, index, device, args.checkpoint, epoch, result_dir,
                                scene, frame, args.visualize)
            summary["result"] = str(result_dir.relative_to(args.output)).replace("\\", "/")
            manifest["results"].append(summary)
    finally:
        dataset.close()
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(selected)} predictions under {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=demo_path, help="Trained VLA last.pt")
    parser.add_argument("--lmdb-root", required=True, type=demo_path, help="Directory with train_lmdb and val_lmdb")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--index", type=int, help="Legacy: one zero-based global frame index")
    parser.add_argument("--scene", help="Scene name; omit to infer every scene in the split")
    parser.add_argument("--frame", type=int, help="Zero-based frame within --scene; omit for every frame in that scene")
    parser.add_argument("--output", required=True, type=demo_path, help="Result root directory")
    parser.add_argument("--heal-root", type=demo_path, default=ROOT / "Heal")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--visualize", action="store_true", help="Write a BEV prediction and label comparison for every result")
    args = parser.parse_args()
    if args.frame is not None and args.frame < 0:
        parser.error("--frame must be nonnegative")
    if args.output.is_relative_to(args.lmdb_root):
        parser.error("Choose an output directory outside the LMDB")
    run(args)


if __name__ == "__main__":
    main()
