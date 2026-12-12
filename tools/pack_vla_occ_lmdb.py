"""Pack a VLA Occ3D export into train and val LMDBs for HEAL BEVFusion."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import lmdb
import msgpack
import numpy as np

from bevfusion_float_demo import demo_path
from convert_vla_frame import (
    LIDAR_CHANNELS,
    finite_array,
    indexed_sensors,
    media_path,
    pose_to_matrix,
    read_points,
    rectify_camera,
)
from vla_occ_dataset import CAMERA_ORDER, OCC_KEYS, PACK_FORMAT, POINT_COLUMNS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Heal"))
from hat_engine.data.datasets.data_packer import Packer  # noqa: E402


def read_export(root):
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    annotations = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
    if report.get("format") != "occ3d-vla-pseudo-v1":
        raise ValueError("Expected an occ3d-vla-pseudo-v1 export")
    grid = report["grid"]
    if grid["frame"] != "vla_sample_ego" or grid["axis_order"] != ["X", "Y", "Z"]:
        raise ValueError("Expected an XYZ grid in the VLA sample ego frame")
    shape, resolution = grid["shape"], float(grid["resolution"])
    lower = finite_array(grid["lower"], (3,), "grid lower bound")
    upper = finite_array(grid["upper"], (3,), "grid upper bound")
    if (len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape)
            or resolution <= 0 or not np.allclose(upper - lower, np.array(shape) * resolution)):
        raise ValueError("Grid shape, bounds and resolution disagree")
    classes = report["classes"]
    if len(classes) != 18 or len(set(classes)) != 18 or classes[17] != "free":
        raise ValueError("Expected 18 Occ3D classes with free at ID 17")
    return annotations, grid, classes


def split_frames(annotations, val_scenes, limit):
    scenes = annotations["scene_infos"]
    if val_scenes is None:
        train = set(annotations["train_split"])
        val = set(annotations["val_split"])
    else:
        val = set(val_scenes)
        train = set(scenes) - val
    if not train or not val:
        raise ValueError("Both splits need scenes. Supply --val-scenes to set a scene-level holdout.")
    if train & val or train | val != set(scenes):
        raise ValueError("Train and val must partition all scenes without overlap")

    def frames_in(split):
        rows = []
        for scene in sorted(split):
            ordered = sorted(scenes[scene].items(), key=lambda item: (int(item[1]["timestamp_ns"]), item[0]))
            rows.extend((scene, token, frame) for token, frame in ordered)
        if not rows:
            raise ValueError(f"No frames in split {sorted(split)}")
        return rows[:limit]

    train_rows, val_rows = frames_in(train), frames_in(val)
    tokens = [token for _, token, _ in (*train_rows, *val_rows)]
    if len(set(tokens)) != len(tokens):
        raise ValueError("Duplicate sample tokens across packed frames")
    return {"train": train_rows, "val": val_rows}


def pack_cameras(root, frame, image_size):
    height, width = image_size
    cameras = indexed_sensors(list(frame["camera_sensor"].values()), CAMERA_ORDER, "camera")
    images, projections = [], []
    for channel in CAMERA_ORDER:
        camera = cameras[channel]
        bgr, intrinsic = rectify_camera(root, camera)
        resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".png", resized, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise ValueError(f"Unable to encode {channel}")
        images.append(buffer.tobytes())
        projection = np.eye(4)
        projection[:3, :3] = intrinsic
        scale = np.diag([width / bgr.shape[1], height / bgr.shape[0], 1, 1])
        projections.append(scale @ projection @ np.linalg.inv(pose_to_matrix(camera["extrinsic"])))
    return images, np.asarray(projections, dtype="<f4").tobytes()


def pack_points(root, frame):
    sensors = indexed_sensors(frame["lidar_sensors"], LIDAR_CHANNELS, "LiDAR")
    reference_ns = int(frame["timestamp_ns"])
    clouds = []
    for channel in LIDAR_CHANNELS:
        sensor = sensors[channel]
        raw = read_points(root, sensor)
        transform = finite_array(sensor["lidar_to_ego"], (4, 4), f"{channel} lidar_to_ego")
        rotation = transform[:3, :3]
        if (not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
            raise ValueError(f"{channel} lidar_to_ego is not rigid")
        points = np.empty((len(raw), len(POINT_COLUMNS)), dtype="<f4")
        # Exported extrinsics already compensate motion from capture to sample ego.
        points[:, :3] = np.einsum("ij,nj->ni", rotation, raw[:, :3]) + transform[:3, 3]
        points[:, 3] = raw[:, 3]
        points[:, 4] = (reference_ns - int(sensor["timestamp_ns"])) / 1e9
        clouds.append(points)
    return b"".join(points.tobytes() for points in clouds), sum(map(len, clouds))


def pack_labels(root, frame, shape):
    with np.load(media_path(root, frame["gt_path"]), allow_pickle=False) as archive:
        labels = {}
        for src, key in zip(("semantics", "mask_lidar", "mask_camera"), OCC_KEYS):
            array = archive[src]
            if array.shape != shape:
                raise ValueError(f"{src}: expected {shape}, got {array.shape}")
            if src == "semantics":
                if array.dtype != np.uint8 or array.max() > 17:
                    raise ValueError("semantics must be uint8 with labels in [0, 17]")
            elif array.dtype not in (np.bool_, np.uint8) or array.max() > 1:
                raise ValueError(f"{src} must be a binary bool or uint8 mask")
            labels[key] = array.astype(np.uint8, copy=False).tobytes(order="C")
    return labels


class VlaOccPacker(Packer):
    def __init__(self, root, output, frames, metadata, map_size):
        self.root = root
        self.frames = frames
        self.metadata = metadata
        super().__init__(str(output), len(frames), "lmdb", num_workers=0,
                         map_size=map_size, commit_step=16, sync=True, map_async=False)

    def pack_data(self, index):
        scene, token, frame = self.frames[index]
        try:
            labels = pack_labels(self.root, frame, tuple(self.metadata["grid"]["shape"]))
            images, lidar2img = pack_cameras(self.root, frame, self.metadata["image_size_hw"])
            points, point_count = pack_points(self.root, frame)
            return msgpack.packb({
                "scene_id": scene, "sample_token": token, "timestamp_ns": int(frame["timestamp_ns"]),
                "images": images, "lidar2img": lidar2img, "point_count": point_count,
                "points": points, **labels,
            }, use_bin_type=True)
        except (KeyError, ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
            raise ValueError(f"{scene}/{token}: {exc}") from exc

    def _write_length(self, num):
        self.pack_file.write("__meta__", msgpack.packb(self.metadata, use_bin_type=True))
        super()._write_length(num)


def pack_export(root, output, val_scenes, limit, image_size, map_size):
    if output.is_relative_to(root) or output.exists():
        raise ValueError("Choose a new output directory outside the source export")
    annotations, grid, classes = read_export(root)
    splits = split_frames(annotations, val_scenes, limit)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temp:
        staged = Path(temp)
        for split, frames in splits.items():
            scenes = sorted({scene for scene, _, _ in frames})
            metadata = {
                "format": PACK_FORMAT, "split": split, "scenes": scenes,
                "frame_index": [{"scene_id": scene, "sample_token": token,
                                 "timestamp_ns": int(frame["timestamp_ns"])}
                                for scene, token, frame in frames],
                "grid": grid, "classes": classes, "camera_order": CAMERA_ORDER,
                "point_columns": POINT_COLUMNS, "image_size_hw": image_size,
                "time_lag_reference": "sample_timestamp_ns",
            }
            path = staged / f"{split}_lmdb"
            print(f"Packing {split}: {len(frames)} frames across {len(scenes)} scenes", flush=True)
            packer = VlaOccPacker(root, path, frames, metadata, map_size)
            try:
                packer()
            finally:
                packer.pack_file.close()
        if output.exists():
            raise FileExistsError(f"Output directory already exists: {output}")
        staged.rename(output)
    return {key: len(rows) for key, rows in splits.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=demo_path, help="VLA export with report.json and annotations.json")
    parser.add_argument("--output", required=True, type=demo_path, help="New directory for train_lmdb and val_lmdb")
    parser.add_argument("--val-scenes", nargs="+", metavar="SCENE", help="Override split: these scenes go to val, all others to train")
    parser.add_argument("--max-frames-per-split", type=int, help="Only pack the first N frames of each split for verification")
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), default=(512, 960))
    parser.add_argument("--map-size-gib", type=int, default=32, help="LMDB capacity per split (default: 32 GiB)")
    args = parser.parse_args()
    if min(*args.image_size, args.map_size_gib, args.max_frames_per_split or 1) <= 0 or args.max_frames_per_split == 0:
        parser.error("Sizes, capacity and frame limit must be positive")
    cv2.setNumThreads(4)
    try:
        counts = pack_export(args.dataset, args.output, args.val_scenes, args.max_frames_per_split,
                             args.image_size, args.map_size_gib * 1024**3)
    except lmdb.MapFullError:
        parser.exit(1, "LMDB capacity exceeded. Increase --map-size-gib.\n")
    except (KeyError, OSError, ValueError, lmdb.Error) as exc:
        parser.exit(1, f"Packing failed: {exc}\n")
    print(f"Saved {counts['train']} train and {counts['val']} val frames to {args.output}")


if __name__ == "__main__":
    main()
