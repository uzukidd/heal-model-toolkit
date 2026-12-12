"""Read VLA Occupancy LMDB packs for HEAL BEVFusion."""

import operator
import os
from pathlib import Path

import lmdb
import msgpack
import numpy as np
import torch
from torch.utils.data import Dataset

PACK_FORMAT = "heal-vla-occ-lmdb-v1"
CAMERA_ORDER = (
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
)
POINT_COLUMNS = ("x", "y", "z", "intensity", "time_lag")
OCC_KEYS = ("voxel_semantics", "mask_lidar", "mask_camera")


def open_readonly(path):
    return lmdb.open(os.fspath(path), readonly=True, readahead=False)


def decode_array(data, dtype, shape):
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if not isinstance(data, bytes) or len(data) != expected:
        raise ValueError(f"Expected {expected} bytes for {shape} {dtype}")
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


class VlaOccDataset(Dataset):
    """Return a frame ready for HEAL collate, with images already resized and normalized.

    ``lidar2img`` is the projection from the pack's sample-ego reference frame.
    The Occupancy arrays use the native grid in ``metadata['grid']``.
    """

    def __init__(self, data_path):
        self.data_path = Path(data_path).resolve(strict=True)
        with open_readonly(self.data_path) as env, env.begin() as txn:
            length = txn.get(b"__len__")
            metadata = txn.get(b"__meta__")
            if length is None or metadata is None:
                raise ValueError(f"Missing pack metadata in {self.data_path}")
        self.metadata = msgpack.unpackb(metadata, raw=False)
        if self.metadata.get("format") != PACK_FORMAT:
            raise ValueError(f"Expected {PACK_FORMAT} in {self.data_path}")
        if (tuple(self.metadata["camera_order"]) != CAMERA_ORDER
                or tuple(self.metadata["point_columns"]) != POINT_COLUMNS):
            raise ValueError(f"Unexpected sensor layout in {self.data_path}")
        self.occ_shape = tuple(self.metadata["grid"]["shape"])
        self.image_size = tuple(self.metadata["image_size_hw"])
        self.length = int(length)
        self._env = None
        self._pid = None

    def __len__(self):
        return self.length

    def _reader(self):
        pid = os.getpid()
        if self._pid != pid:
            self.close()
            self._env = open_readonly(self.data_path)
            self._pid = pid
        return self._env

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
        self._pid = None

    def __getstate__(self):
        return {**self.__dict__, "_env": None, "_pid": None}

    def sample_info(self, index):
        """Read scene/token metadata without decoding images, points, or Occupancy labels."""
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        with self._reader().begin() as txn:
            payload = txn.get(str(index).encode("ascii"))
        if payload is None:
            raise ValueError(f"Missing record {index} in {self.data_path}")
        row = msgpack.unpackb(payload, raw=False)
        return {"scene": row["scene_id"], "sample_token": row["sample_token"],
                "timestamp_ns": row["timestamp_ns"]}

    def __getitem__(self, index):
        import cv2
        from horizon_plugin_pytorch.nn.functional import bgr_to_yuv444

        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        with self._reader().begin() as txn:
            payload = txn.get(str(index).encode("ascii"))
        if payload is None:
            raise ValueError(f"Missing record {index} in {self.data_path}")
        row = msgpack.unpackb(payload, raw=False)
        images = []
        if len(row["images"]) != len(CAMERA_ORDER):
            raise ValueError(f"{row['sample_token']}: expected six images")
        for encoded in row["images"]:
            bgr = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != (*self.image_size, 3):
                raise ValueError(f"{row['sample_token']}: invalid image or image size")
            images.append(bgr)
        bgr = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
        images = (bgr_to_yuv444(bgr, False).float() - 128.0) / 128.0
        occ = {key: decode_array(row[key], np.uint8, self.occ_shape) for key in OCC_KEYS}
        occ["mask_lidar"] = occ["mask_lidar"].astype(bool)
        occ["mask_camera"] = occ["mask_camera"].astype(bool)
        return {
            "img": list(images.unbind(0)),
            "points": decode_array(row["points"], "<f4", (row["point_count"], len(POINT_COLUMNS))),
            "lidar2img": decode_array(row["lidar2img"], "<f4", (len(CAMERA_ORDER), 4, 4)),
            "gt_occ_info": occ,
            "sample_token": row["sample_token"],
            "meta": {"scene": row["scene_id"], "timestamp_ns": row["timestamp_ns"]},
        }


def collate_vla_occ(batch):
    """Use HEAL's batch layout with boolean masks for metric indexing."""
    from heal.data.collates.nusc_collates import collate_bevfusion

    result = collate_bevfusion(batch)
    occ = result["seq_meta"][0]["gt_occ_info"]
    for key in ("mask_lidar", "mask_camera"):
        occ[key] = occ[key].bool()
    return result
