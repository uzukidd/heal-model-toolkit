"""Shared Occupancy preview for the toolkit's FP32 and S600 demos."""


def occupancy_bev_rgb(semantics, colors):
    """Use the highest occupied voxel in each column, or free if all are free."""
    import cv2
    import numpy as np

    free_id = len(colors) - 1
    heights = np.arange(semantics.shape[2])
    # -1 lets us distinguish a fully free column from one occupied at z=0.
    top = np.where(semantics != free_id, heights, -1).max(axis=2)
    top_class = np.take_along_axis(semantics, np.maximum(top, 0)[..., None], axis=2)[..., 0]
    top_class[top < 0] = free_id
    # Match OccViz's orientation; NuscenesMultitaskViz rotates this back for display.
    rgb = colors[top_class[::-1, ::-1]]
    return cv2.resize(rgb, (400, 400), interpolation=cv2.INTER_NEAREST)


def render_bevfusion_preview(
    camera_order, images, points, detections, occupancy, lidar2img, *, output, stage, score_threshold,
):
    """Save HEAL's multitask preview with the matching Occ3D label/color legend."""
    from common import bev_size, occ3d_seg_class
    from matplotlib.patches import Patch
    from heal.visualize.nuscenes import NuscenesMultitaskViz
    from heal.visualize.occ import colors_map

    names = (*occ3d_seg_class, "free")
    colors = colors_map[:, :3].astype("uint8", copy=True)
    if len(colors) != len(names):
        raise ValueError("The HEAL Occupancy palette and class list have different lengths")
    colors[0] = (128, 128, 128)  # HEAL gives both others and free black; keep black for free.

    class OccupancyPanel:
        def vis_occ(self, semantics):
            return occupancy_bev_rgb(semantics, colors)

    class LegendViz(NuscenesMultitaskViz):
        def _save_figure(self, fig, result_path):
            # Keep HEAL's existing panel sizes and reserve a separate footer.
            width, height = fig.get_size_inches()
            footer = 1.48
            total = height + footer
            fig.set_size_inches(width, total)
            fig.subplots_adjust(
                left=0.02, right=0.98, bottom=(height * 0.02 + footer) / total,
                top=(height * 0.96 + footer) / total, hspace=0.12, wspace=0.06,
            )
            # Occupancy is the last panel in this preview (no online-map output).
            occ_ax = fig.axes[-1]
            occ_ax.set_title("Occupancy (top-down)", fontsize=11)
            occ_ax.images[0].set_interpolation("nearest")
            handles = [
                Patch(facecolor=color / 255.0, edgecolor="0.3", linewidth=0.5,
                      label=f"{i:02d}  {name.replace('_', ' ')}")
                for i, (name, color) in enumerate(zip(names, colors))
            ]
            fig.legend(
                handles=handles, title="Occupancy classes", loc="center",
                bbox_to_anchor=(0.5, (footer / 2) / total), ncol=6,
                fontsize=11, title_fontsize=12, frameon=False,
                columnspacing=1.7, labelspacing=0.65,
            )
            fig.savefig(result_path, dpi=self.dpi, pad_inches=0)

    viz = LegendViz(occ_viz=OccupancyPanel(), bev_size=bev_size, score_thresh=score_threshold)
    viz(
        [{"name": name, "img": img} for name, img in zip(camera_order, images)],
        points, {"bev_det": [detections], "occ_det": occupancy},
        {"lidar2img": lidar2img}, save_path=str(output), stage=stage,
    )
    return output / viz.result_filename(0, stage)
