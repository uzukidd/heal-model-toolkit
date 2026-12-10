"""Project-side near-field Occupancy model for HEAL BEVFusion."""

from collections import OrderedDict
import copy
import math
import os
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bevfusion_float_demo import TASK


class MetricBevSampler(nn.Module):
    """Sample target voxel centers from the fused BEV in the same metric frame."""

    def __init__(self, bev_range, bev_size, grid):
        super().__init__()
        self.bev_size = tuple(bev_size)
        lower, upper = grid["lower"], grid["upper"]
        nx, ny, _ = grid["shape"]
        if any(not bev_range[i] <= lower[i] < upper[i] <= bev_range[i + 3] for i in range(2)):
            raise ValueError("Occupancy XY bounds must be inside the fused BEV")
        x = lower[0] + (torch.arange(nx, dtype=torch.float64) + 0.5) * (upper[0] - lower[0]) / nx
        y = lower[1] + (torch.arange(ny, dtype=torch.float64) + 0.5) * (upper[1] - lower[1]) / ny
        y, x = torch.meshgrid(y, x, indexing="ij")
        x = 2 * (x - bev_range[0]) / (bev_range[3] - bev_range[0]) - 1
        y = 2 * (y - bev_range[1]) / (bev_range[4] - bev_range[1]) - 1
        self.register_buffer("grid", torch.stack((x, y), dim=-1).float()[None], persistent=False)

    def forward(self, features):
        feature = features[0]  # Same interface as HEAL RoiResize.
        if tuple(feature.shape[-2:]) != self.bev_size:
            raise ValueError(f"Expected fused BEV {self.bev_size}, got {feature.shape[-2:]}")
        grid = self.grid.to(dtype=feature.dtype).expand(feature.shape[0], -1, -1, -1)
        return {"roi_feat0": F.grid_sample(feature, grid, align_corners=False)}


def build_model(heal_root, metadata):
    os.environ["HAT_TRAINING_STEP"] = "float"
    sys.path[:0] = [str(heal_root), str(heal_root / "configs" / TASK)]
    import heal  # noqa: F401
    from common import input_size, march, occ3d_seg_class, point_cloud_range
    from hat_engine.registry import RegistryContext, build_from_registry
    from horizon_plugin_pytorch.march import set_march
    from model import model as base_model

    grid = metadata["grid"]
    shape, resolution = grid["shape"], grid["resolution"]
    if (grid["frame"] != "vla_sample_ego" or grid["axis_order"] != ["X", "Y", "Z"]
            or len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape)
            or not math.isfinite(resolution) or resolution <= 0
            or not np.allclose(np.subtract(grid["upper"], grid["lower"]), np.multiply(shape, resolution))):
        raise ValueError("Expected an XYZ voxel grid with consistent metric bounds in vla_sample_ego")
    if metadata["classes"] != [*occ3d_seg_class, "free"]:
        raise ValueError("LMDB class IDs do not match the HEAL Occupancy head")
    if tuple(metadata["image_size_hw"]) != tuple(input_size):
        raise ValueError(f"Expected images of size {input_size} (H, W)")
    set_march(march)
    config = copy.deepcopy(base_model)
    decoder = config["bev_decoders"][1]
    if decoder["type"] != "BevformerOccDetDecoder":
        raise ValueError("Expected decoder 1 in the base configuration to be Occupancy")
    decoder["roi_resizer"] = dict(type=MetricBevSampler, bev_range=point_cloud_range,
                                 bev_size=(config["bev_h"], config["bev_w"]), grid=grid)
    decoder["occ_head"].update(Dz=shape[2], use_upsample=False)
    config["bev_decoders"] = [decoder]
    with RegistryContext():
        return build_from_registry(config)


def load_pretrained(model, checkpoint):
    """Load the whole float trunk and the shape-compatible Occupancy tensors."""
    scalar = np._core.multiarray.scalar if hasattr(np, "_core") else np.core.multiarray.scalar
    allowed = [(scalar, "numpy.core.multiarray.scalar"), np.dtype]
    allowed.extend(type(np.dtype(t)) for t in (np.float32, np.float64, np.int32, np.int64))
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload.get("model", payload))
    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "module.")
    source_prefix, target_prefix = "bev_decoders.1.", "bev_decoders.0."
    new_layer = {target_prefix + f"occ_head.predicter.2.{suffix}" for suffix in ("weight", "bias")}
    target = model.state_dict()
    transfer = OrderedDict()
    if hasattr(state, "_metadata"):
        transfer._metadata = OrderedDict()
        for key, value in state._metadata.items():
            if key == "bev_decoders.0" or key.startswith(target_prefix):
                continue
            if key == "bev_decoders.1" or key.startswith(source_prefix):
                key = "bev_decoders.0" + key[len("bev_decoders.1"):]
            transfer._metadata[key] = value
    for key, value in state.items():
        if key.startswith("bev_decoders.0."):
            continue
        if key.startswith(source_prefix):
            key = target_prefix + key.removeprefix(source_prefix)
        if key in new_layer:
            continue
        if key not in target or value.shape != target[key].shape:
            raise ValueError(f"Incompatible pretrained tensor {key}: {tuple(value.shape)}")
        transfer[key] = value
    missing = set(target) - transfer.keys()
    if missing != new_layer:
        raise ValueError(f"Unexpected missing pretrained tensors: {sorted(missing)}")
    model.load_state_dict(transfer, strict=False)
    return len(transfer)
