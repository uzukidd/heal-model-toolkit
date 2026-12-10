"""Convert one Occ3D VLA frame to the HEAL BEVFusion float demo input format."""

import argparse
import json
from pathlib import Path

from bevfusion_float_demo import DEFAULT_ORDER, demo_path


# Numbering expected by the demo. DEFAULT_ORDER reorders these for the model.
CAMERA_CHANNELS = (
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
)
LIDAR_CHANNELS = ("front", "left", "right", "back")
RAW_COLUMNS = ("x", "y", "z", "intensity")


def select_frame(scenes, scene, frame_index, token):
    if scene is not None and scene not in scenes:
        raise ValueError(f"Unknown scene {scene!r}; available: {', '.join(sorted(scenes))}")
    if token is not None:
        matches = [name for name in ([scene] if scene else scenes) if token in scenes[name]]
        if len(matches) != 1:
            raise ValueError(f"Expected one match for frame token {token!r}, found {len(matches)}")
        scene = matches[0]
    else:
        if not scenes:
            raise ValueError("No scenes in annotations.json")
        scene = scene or sorted(scenes)[0]
        ordered = sorted(scenes[scene], key=lambda key: (int(scenes[scene][key]["timestamp_ns"]), key))
        if not 0 <= frame_index < len(ordered):
            raise ValueError(f"Frame index {frame_index} is out of range for {scene} ({len(ordered)} frames)")
        token = ordered[frame_index]
    return scene, token, scenes[scene][token]


def indexed_sensors(records, channels, label):
    result = {record["channel"]: record for record in records}
    if len(result) != len(records) or set(result) != set(channels):
        raise ValueError(f"Expected unique {label} channels {', '.join(channels)}; got {list(result)}")
    return result


def media_path(dataset, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a dataset-relative media path: {relative}")
    # The export intentionally symlinks to sensor media outside the dataset.
    path = dataset / path
    if not path.is_file():
        raise ValueError(f"Missing sensor file (or broken symlink): {path}")
    return path


def finite_array(values, shape, label):
    import numpy as np

    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label}: expected a finite array of shape {shape}")
    return array


def pose_to_matrix(pose):
    import numpy as np

    q = finite_array(pose["rotation"], (4,), "camera quaternion")
    norm = np.linalg.norm(q)
    if not np.isclose(norm, 1.0, atol=1e-4):
        raise ValueError("Expected a unit camera quaternion in wxyz order")
    w, x, y, z = q / norm
    matrix = np.eye(4)
    matrix[:3, :3] = (
        (1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)),
        (2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)),
        (2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)),
    )
    matrix[:3, 3] = finite_array(pose["translation"], (3,), "camera translation")
    return matrix


def read_points(dataset, sensor):
    import numpy as np

    path = media_path(dataset, sensor["path"])
    layout = sensor["layout"]
    fields = [(field["name"], field["offset"], field["datatype"], field["count"])
              for field in layout["fields"]]
    expected = [(name, i * 4, 7, 1) for i, name in enumerate(RAW_COLUMNS)]
    width, height = int(layout["width"]), int(layout["height"])
    if (sensor["format"] != "bin" or sorted(fields) != sorted(expected)
            or layout["is_bigendian"] or layout["point_step"] != 16
            or layout["row_step"] != width * 16 or min(width, height) < 1):
        raise ValueError(f"{path}: expected packed little-endian float32 x/y/z/intensity")
    points = np.fromfile(path, dtype="<f4")
    if points.size != width * height * 4 or path.stat().st_size != points.nbytes:
        raise ValueError(f"{path}: byte count disagrees with LiDAR layout")
    if not np.isfinite(points).all():
        raise ValueError(f"{path}: points contain NaN or Inf")
    return points.reshape(-1, 4)


def rectify_camera(dataset, camera):
    import cv2
    import numpy as np

    source = media_path(dataset, camera["img_path"])
    if camera["camera_model"] != "fisheye":
        raise ValueError(f"{source}: expected VLA fisheye camera model")
    size = tuple(camera["rectified_image_size"])
    raw = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None or raw.shape[1::-1] != size:
        raise ValueError(f"{source}: can't decode image at expected width/height {size}")
    source_k = finite_array(camera["intrinsic"], (3, 3), "raw camera intrinsics")
    target_k = finite_array(camera["rectified_intrinsic"], (3, 3), "rectified camera intrinsics")
    distortion = finite_array(camera["distortion"], (4,), "fisheye distortion")
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        source_k, distortion, np.eye(3), target_k, size, cv2.CV_16SC2,
    )
    return cv2.remap(raw, map1, map2, cv2.INTER_LINEAR), target_k


def projection_preview(image, points, intrinsic, camera_to_lidar, title):
    import cv2
    import numpy as np

    w = 480
    h = round(w * image.shape[0] / image.shape[1])
    preview = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    lidar_to_camera = np.linalg.inv(camera_to_lidar)
    camera_xyz = points @ lidar_to_camera[:3, :3].T + lidar_to_camera[:3, 3]
    camera_xyz = camera_xyz[(camera_xyz[:, 2] > 0.5) & (camera_xyz[:, 2] <= 60.0)]
    hom = camera_xyz @ intrinsic.T
    uv = hom[:, :2] / hom[:, 2:]
    uv *= (w / image.shape[1], h / image.shape[0])
    u, v = np.rint(uv).astype(np.int32).T
    visible = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    depth = np.full((h, w), np.inf, dtype=np.float32)
    np.minimum.at(depth, (v[visible], u[visible]), camera_xyz[visible, 2])
    valid = np.isfinite(depth)
    depth_color = np.zeros((h, w), dtype=np.uint8)
    depth_color[valid] = np.clip((60 - depth[valid]) * (255 / 60), 0, 255).astype(np.uint8)
    colors = cv2.applyColorMap(depth_color, cv2.COLORMAP_TURBO)
    blend = cv2.addWeighted(preview, 0.25, colors, 0.75, 0)
    preview[valid] = blend[valid]
    cv2.rectangle(preview, (0, 0), (w, 25), (0, 0, 0), -1)
    cv2.putText(preview, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return preview


def write_image(path, image):
    import cv2

    ok, buffer = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Can't encode {path}")
    path.write_bytes(buffer.tobytes())


def convert_frame(dataset, output, scene=None, frame_index=0, token=None, preview=False):
    import numpy as np

    if output.is_relative_to(dataset):
        raise ValueError("Output directory must be outside the source dataset")
    if output.exists():
        raise ValueError(f"Output already exists; choose a new directory: {output}")
    report = json.loads((dataset / "report.json").read_text(encoding="utf-8"))
    if report.get("format") != "occ3d-vla-pseudo-v1":
        raise ValueError("Expected an occ3d-vla-pseudo-v1 export")
    annotations = json.loads((dataset / "annotations.json").read_text(encoding="utf-8"))
    scene, token, frame = select_frame(annotations["scene_infos"], scene, frame_index, token)
    cameras = indexed_sensors(list(frame["camera_sensor"].values()), CAMERA_CHANNELS, "camera")
    lidars = indexed_sensors(frame["lidar_sensors"], LIDAR_CHANNELS, "LiDAR")

    # Exported extrinsics are already sensor-at-capture -> sample ego, including
    # the exporter's pose compensation. Do not apply ego_pose again.
    lidar_to_ego = {
        name: finite_array(sensor["lidar_to_ego"], (4, 4), f"{name} lidar_to_ego")
        for name, sensor in lidars.items()
    }
    for name, matrix in lidar_to_ego.items():
        rotation = matrix[:3, :3]
        if (not np.allclose(matrix[3], [0, 0, 0, 1])
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)):
            raise ValueError(f"{name}: lidar_to_ego is not a rigid transform")
    ego_to_front = np.linalg.inv(lidar_to_ego["front"])
    reference_ns = int(lidars["front"]["timestamp_ns"])

    clouds, scan_info = [], {}
    for channel in LIDAR_CHANNELS:
        sensor = lidars[channel]
        raw = read_points(dataset, sensor)
        points = np.empty((len(raw), 5), dtype="<f4")
        scan_to_front = ego_to_front @ lidar_to_ego[channel]
        points[:, :3] = raw[:, :3] @ scan_to_front[:3, :3].T + scan_to_front[:3, 3]
        points[:, 3] = raw[:, 3]
        timestamp_ns = int(sensor["timestamp_ns"])
        lag = (reference_ns - timestamp_ns) / 1e9
        points[:, 4] = lag
        clouds.append(points)
        scan_info[channel] = {"points": len(points), "timestamp_ns": timestamp_ns, "time_lag_s": lag}
    points = np.concatenate(clouds).astype("<f4", copy=False)

    calibration = {"camera_names": [], "camera_intrinsics": [], "camera2lidar": []}
    images, previews = {}, {}
    for index, channel in enumerate(CAMERA_CHANNELS, 1):
        name = f"camera_{index}"
        camera = cameras[channel]
        image, intrinsic = rectify_camera(dataset, camera)
        camera_to_front = ego_to_front @ pose_to_matrix(camera["extrinsic"])
        calibration["camera_names"].append(name)
        calibration["camera_intrinsics"].append(intrinsic.tolist())
        calibration["camera2lidar"].append(camera_to_front.tolist())
        images[name] = image
        if preview:
            previews[name] = projection_preview(image, points[:, :3], intrinsic, camera_to_front, channel)

    output.mkdir(parents=True, exist_ok=False)
    for name, image in images.items():
        write_image(output / f"{name}.png", image)
    points.tofile(output / "points.bin")
    if preview:
        rows = [np.concatenate([previews[key] for key in DEFAULT_ORDER[i:i+3]], axis=1) for i in (0, 3)]
        write_image(output / "lidar_projection.jpg", np.concatenate(rows, axis=0))
    summary = {
        "dataset": str(dataset), "scene": scene, "sample_token": token,
        "sample_timestamp_ns": int(frame["timestamp_ns"]),
        "reference_frame": "front_lidar", "reference_timestamp_ns": reference_ns,
        "reference_lidar_to_sample_ego": lidar_to_ego["front"].tolist(),
        "point_columns": [*RAW_COLUMNS, "time_lag"], "point_count": len(points),
        "lidar_scans": scan_info, "camera_channels": dict(zip(calibration["camera_names"], CAMERA_CHANNELS)),
    }
    for filename, payload in (("conversion.json", summary), ("calibration.json", calibration)):
        (output / filename).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=demo_path, help="Occ3D VLA export directory")
    parser.add_argument("--output", required=True, type=demo_path, help="New demo input directory")
    parser.add_argument("--scene", help="Scene ID (defaults to the first scene by name for frame index selection)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--frame-index", type=int, default=0, help="Zero-based index by timestamp within the scene")
    selection.add_argument("--frame-token", help="Select an exact sample token instead of an index")
    parser.add_argument("--preview", action="store_true", help="Save a six-view LiDAR projection preview")
    args = parser.parse_args()
    try:
        result = convert_frame(args.dataset, args.output, args.scene, args.frame_index, args.frame_token, args.preview)
    except (OSError, ValueError, KeyError, ModuleNotFoundError) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")
    print(f"Converted {result['scene']}/{result['sample_token']}: 6 cameras, {result['point_count']:,} points")
    print(f"Saved HEAL demo input to {args.output}; use --point-dim 5 --fifth-column time-lag")


if __name__ == "__main__":
    main()
