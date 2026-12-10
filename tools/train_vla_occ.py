"""Train HEAL BEVFusion on VLA Occupancy LMDBs with one CUDA device."""

import argparse
from itertools import islice
import json
import math

import cv2
import torch
from torch.utils.data import DataLoader

from bevfusion_float_demo import ROOT, TASK, demo_path
from vla_occ_dataset import VlaOccDataset, collate_vla_occ
from vla_occ_model import build_model, load_pretrained


def supervision(batch):
    occ = batch["seq_meta"][0]["gt_occ_info"]
    return occ["voxel_semantics"], occ["mask_lidar"] | occ["mask_camera"]


def to_device(batch, device):
    batch["img"] = batch["img"].to(device)
    batch["points"] = [points.to(device) for points in batch["points"]]
    # BEVFormer consumes lidar2img on CPU via np.asarray.
    meta = batch["seq_meta"][0]
    meta["gt_occ_info"] = {key: value.to(device) for key, value in meta["gt_occ_info"].items()}
    return batch


def summarize_iou(confusion, classes):
    def ratio(intersection, union):
        return intersection / union if union else None

    counts = confusion.tolist()
    total = int(confusion.sum())
    gt_counts = confusion.sum(1).tolist()
    pred_counts = confusion.sum(0).tolist()
    ious = {name: ratio(counts[i][i], gt_counts[i] + pred_counts[i] - counts[i][i])
            for i, name in enumerate(classes)}
    occupied_ious = [ious[name] for name in classes[:-1] if ious[name] is not None]
    true_occupied = total - gt_counts[-1]
    pred_occupied = total - pred_counts[-1]
    intersection = total - gt_counts[-1] - pred_counts[-1] + counts[-1][-1]
    return {
        "occupied_iou": ratio(intersection, true_occupied + pred_occupied - intersection),
        "semantic_miou_excluding_free": sum(occupied_ious) / len(occupied_ious) if occupied_ious else None,
        "class_iou": ious,
        "class_gt_voxels": dict(zip(classes, gt_counts)),
        "supervised_voxels": total,
    }


@torch.inference_mode()
def evaluate(model, loader, device, classes, steps):
    model.eval()
    num_classes = len(classes)
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    frames = 0
    for batch in islice(loader, steps):
        batch = to_device(batch, device)
        target, mask = supervision(batch)
        prediction = model(batch)[0][0]
        if prediction.shape != target.shape:
            raise RuntimeError(f"Occupancy prediction {prediction.shape} differs from labels {target.shape}")
        ids = target[mask].long() * num_classes + prediction[mask].long()
        confusion += torch.bincount(ids, minlength=num_classes**2).view_as(confusion)
        frames += target.shape[0]
    metrics = summarize_iou(confusion.cpu(), classes)
    if not metrics["supervised_voxels"]:
        raise RuntimeError("Validation has no supervised voxels")
    return {"frames": frames, **metrics}


def train_epoch(model, loader, device, optimizer, args, *, train_all):
    model.train()
    if not train_all:
        for module in (model.lidar_net, model.camera_net, model.fuse_module):
            module.eval()
    final_weight = model.bev_decoders[0].occ_head.predicter[2].weight
    total = 0.0
    step = 0
    first = {}
    for step, batch in enumerate(islice(loader, args.train_steps), 1):
        target, mask = supervision(batch)
        count = int(mask.sum())
        if not count:
            raise RuntimeError(f"No supervised voxels in training batch {step}")
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(batch)["loss_occ"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            (p for p in model.parameters() if p.requires_grad), max_norm=35, error_if_nonfinite=True,
        )
        if step == 1:
            before = final_weight.detach().clone()
            head_grad = float(final_weight.grad.norm())
        optimizer.step()
        total += float(loss.detach())
        if step == 1:
            change = float((final_weight.detach() - before).abs().max())
            if head_grad <= 0 or change <= 0:
                raise RuntimeError("The final Occupancy layer received no effective update")
            first = {"loss_occ": total, "supervised_voxels": count, "label_shape": list(target.shape),
                     "head_grad_norm": head_grad, "head_max_update": change}
        if step == 1 or step % args.log_interval == 0:
            print(f"step {step}: loss_occ={float(loss.detach()):.6f} grad_norm={float(grad_norm):.6f}", flush=True)
    if not step:
        raise RuntimeError("No training batches ran")
    return {"steps": step, "mean_loss_occ": total / step, "first_step": first}


def loader(dataset, args, shuffle):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, collate_fn=collate_vla_occ)


def run(args):
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Select an available CUDA device")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    train = VlaOccDataset(args.lmdb_root / "train_lmdb")
    val = VlaOccDataset(args.lmdb_root / "val_lmdb")
    for key in ("grid", "classes", "camera_order", "point_columns", "image_size_hw"):
        if train.metadata[key] != val.metadata[key]:
            raise ValueError(f"Train and validation metadata disagree on {key}")
    if (train.metadata["split"] != "train" or val.metadata["split"] != "val"
            or not len(train) or not len(val)
            or set(train.metadata["scenes"]) & set(val.metadata["scenes"])):
        raise ValueError("Training and validation must be nonempty scene-disjoint splits")
    model = build_model(args.heal_root, train.metadata)
    train_all = args.from_scratch or args.unfreeze
    initialization = "random" if args.from_scratch else "pretrained"
    # Keep each module's own initialization, including intentional constants (e.g. norm layers).
    transferred = 0 if args.from_scratch else load_pretrained(model, args.checkpoint)
    if not train_all:
        model.requires_grad_(False)
        model.bev_decoders.requires_grad_(True)
    mode = "all" if train_all else "occ_head"
    run_info = {"initialization": initialization, "seed": args.seed,
                "transferred_tensors": transferred, "trainable": mode}
    model.to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    train_loader, val_loader = loader(train, args, True), loader(val, args, False)
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"{device}: train={len(train)}, val={len(val)}, grid={train.occ_shape}, "
          f"init={initialization}, loaded={transferred}, trainable={mode}", flush=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        train_metrics = train_epoch(model, train_loader, device, optimizer, args, train_all=train_all)
        val_metrics = evaluate(model, val_loader, device, train.metadata["classes"], args.val_steps)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(f"val: {val_metrics['frames']} frames, occupied IoU={val_metrics['occupied_iou']}, "
              f"semantic mIoU={val_metrics['semantic_miou_excluding_free']}", flush=True)
        payload = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                   "metadata": train.metadata, **run_info}
        temp_checkpoint = args.output / ".last.pt.tmp"
        torch.save(payload, temp_checkpoint)
        temp_checkpoint.replace(args.output / "last.pt")
        temp_metrics = args.output / ".metrics.json.tmp"
        summary = {**run_info, "history": history}
        temp_metrics.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temp_metrics.replace(args.output / "metrics.json")
    print(f"Saved model and validation metrics to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmdb-root", type=demo_path, required=True, help="Directory with train_lmdb and val_lmdb")
    parser.add_argument("--output", type=demo_path, required=True, help="New checkpoint and metric directory")
    parser.add_argument("--heal-root", type=demo_path, default=ROOT / "Heal")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--checkpoint", type=demo_path,
                                help="Pretrained multitask FP32 weights (default: bundled checkpoint)")
    initialization.add_argument("--from-scratch", action="store_true",
                                help="Skip checkpoint loading and train all modules from fresh initialization")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--train-steps", type=int, help="Limit training batches per epoch for smoke tests")
    parser.add_argument("--val-steps", type=int, help="Limit validation batches per epoch for smoke tests")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--unfreeze", action="store_true",
                        help="Fine-tune all modules with pretrained weights (implied by --from-scratch)")
    args = parser.parse_args()
    if not args.from_scratch and args.checkpoint is None:
        args.checkpoint = ROOT / TASK / "float-checkpoint-last.pth.tar"
    sizes = [args.epochs, args.batch_size, args.log_interval]
    sizes += [n for n in (args.train_steps, args.val_steps) if n is not None]
    if min(sizes) < 1 or args.workers < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Require positive epochs, batch size, limits and LR, and nonnegative workers")
    if args.output.exists() or args.output.is_relative_to(args.lmdb_root):
        parser.error("Choose a new output directory outside the LMDB")
    run(args)


if __name__ == "__main__":
    main()
