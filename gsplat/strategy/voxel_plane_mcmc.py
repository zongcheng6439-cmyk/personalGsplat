from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from torch import Tensor

from .texture_mcmc import TextureMCMCStrategy
from gsplat.utils import normalized_quat_to_rotmat


def read_voxel_plane_ply(path: str | Path):
    """Read plane anchors produced by ``build_voxel_plane_anchors.py``."""
    vertex = PlyData.read(str(path))["vertex"]
    required = ("x", "y", "z", "nx", "ny", "nz", "is_plane")
    missing = [name for name in required if name not in vertex.data.dtype.names]
    if missing:
        raise ValueError(f"plane-anchor PLY is missing properties: {missing}")

    def columns(names):
        return np.stack([np.asarray(vertex[name]) for name in names], axis=1)

    xyz = np.asarray(columns(("x", "y", "z")), dtype=np.float32)
    match_names = ("source_x", "source_y", "source_z")
    match_xyz = (
        np.asarray(columns(match_names), dtype=np.float32)
        if all(name in vertex.data.dtype.names for name in match_names)
        else xyz
    )
    normals = np.asarray(columns(("nx", "ny", "nz")), dtype=np.float32)
    is_plane = np.asarray(vertex["is_plane"], dtype=np.uint8) != 0
    if (
        len(xyz) == 0
        or not np.isfinite(xyz).all()
        or not np.isfinite(match_xyz).all()
    ):
        raise ValueError("plane-anchor PLY contains empty or invalid XYZ data")
    normal_norm = np.linalg.norm(normals, axis=1)
    invalid = is_plane & (~np.isfinite(normals).all(1) | (normal_norm < 1e-6))
    if invalid.any():
        raise ValueError(f"{int(invalid.sum())} planar anchors have invalid normals")
    normals[is_plane] /= normal_norm[is_plane, None]
    normals[~is_plane] = 0
    return xyz, match_xyz, normals, is_plane


def shortest_axis(rotation: Tensor, scales: Tensor) -> tuple[Tensor, Tensor]:
    """Return (axis index, unit axis vector) of the smallest scale.

    This is the GS normal used by every plane term (anchor normal, slab shape,
    KNN consensus, PGSR), so all of them push the same axis toward the plane.
    rotation: [N, 3, 3], scales: [N, 3] (log or linear, argmin is the same).
    Ties go to the last axis, so isotropic GSs keep the historical axis 2.
    """
    axis = 2 - scales.flip(-1).argmin(-1)
    normal = rotation.gather(2, axis[:, None, None].expand(-1, 3, 1)).squeeze(2)
    return axis, normal


@dataclass
class VoxelPlaneMCMCStrategy(TextureMCMCStrategy):
    """Texture MCMC with GeoGaussian-style planar voxel anchors.

    Initial GSs are matched once to voxel anchors. New and relocated GSs inherit
    the donor anchor. Planar initialization, add/relocate and active noise stay
    inside a finite slab around the plane; ordinary optimizer updates stay free.
    Radial projection keeps every constrained GS near its inherited anchor.
    """

    plane_anchor_ply: str | None = None
    anchor_voxel_size: float = 0.1
    limit_anchor_distance: bool = True
    anchor_max_distance: float = 0.2
    keep_one_per_anchor: bool = True
    align_initial_plane_gs: bool = True
    initial_plane_thickness: float = 1e-4
    plane_normal_tolerance: float = 0.03
    plane_knn: int = 8
    plane_debug_dir: str | None = None
    plane_debug_anchor_count: int = 100
    plane_s3_max: float = field(default=0.001, init=False, repr=False)
    # Free-space handling: GSs farther than free_space_dist from every point of
    # free_space_ply (LiDAR + SfM) sit in space the LiDAR saw through. They are
    # flagged in state["free_space_off"] for the trainer's opacity loss.
    free_space_ply: str | None = None
    free_space_dist: float = 0.15
    # Texture-adaptive refinement; 0 disables it.
    # texture_scale_max: in-plane scale cap (m) for GSs whose texture score is
    # in the top texture_quantile (state["gs_texture"] >= 1); others keep the
    # voxel-sized cap.
    texture_scale_max: float = 0.0
    # Also cap GSs whose anchor voxel lies within this many voxels (26-neighbour
    # rings) of a voxel holding a high-texture GS, so the background around
    # strokes cannot cover them with large opaque discs. 0 disables it.
    texture_dilate_voxels: int = 0
    # Cap ALL axes (m) of GSs flagged only by the dilation ring (not high-texture
    # themselves), so stroke neighbours stay small and cannot spread over strokes.
    # 0 disables it; the ring then shares the stroke caps.
    texture_dilate_scale_max: float = 0.0
    # Distance-linear cap for non-stroke GSs: all axes <= clamp(slope * d,
    # stroke_dist_scale_min, voxel cap), where d is the distance (m) to the
    # nearest stroke GS (gs_texture_core >= 1), refreshed every refine.
    # A splat of scale s reaches ~3s, so slope 1/3 keeps it off the stroke.
    # 0 disables it.
    stroke_dist_scale_slope: float = 0.0
    stroke_dist_scale_min: float = 0.01
    # Divide donor weights by (GSs in the donor's anchor voxel) ** this power,
    # so crowded voxels stop absorbing relocations. 0 disables it.
    donor_voxel_balance: float = 0.0
    # In-plane minor-axis scale cap (m) for high-texture GSs so strokes can form
    # elongated ribbons (major <= texture_scale_max, minor <= texture_minor_scale_max).
    # 0 disables per-axis distinction and caps all axes by texture_scale_max.
    texture_minor_scale_max: float = 0.0
    # Relocated/added GSs are placed along the donor's longest axis (in-plane
    # for planar GSs) instead of on top of it, and both donor and copy shrink
    # their two largest axes by this factor (3DGS split uses 1/1.6). 1 disables.
    split_tangent_scale: float = 1.0
    # Symmetrically offset donor and copy along the longest axis using pre-relocation
    # scales and shrink ONLY the longest axis, avoiding bead-like double shrinking.
    split_major_only: bool = False
    # Count only live GSs (opacity > min_opacity) in current 3D spatial voxels for
    # donor_voxel_balance, and dilate high-texture masks using current 3D positions.
    live_voxel_balance: bool = False
    # High-texture GSs (state["gs_texture"] >= 1) keep their full donor weight
    # instead of being divided by the voxel count, so strokes can pile up.
    texture_skip_voxel_balance: bool = False
    # Surface keepers with opacity <= keeper_min_opacity (or relocated away from
    # their anchor) lose relocation immunity so transparent zombie keepers are freed.
    keeper_min_opacity: float = 0.0
    # A dead surface keeper that was rendered since the last refine keeps its
    # own position, shape, colour and anchor and only takes the relocation
    # opacity reset, instead of being copied onto a donor. One GS per seen
    # anchor survives, so sparsely observed surfaces are not drained into
    # high-gradient regions. Free-space keepers still relocate normally.
    reanchor_dead_keepers: bool = False

    def initialize_state(self) -> Dict[str, Any]:
        state = super().initialize_state()
        state.update(
            anchor_xyz=None,
            anchor_normals=None,
            anchor_is_plane=None,
            anchor_ids=None,
            anchor_keeper_ids=None,
            gs_knn_ids=None,
            initial_tangent_scale=None,
            plane_gs_ids=None,
            visible_gs_ids=None,
            plane_loss_step=-1,
            free_space_keys=None,
            free_space_lo=None,
            free_space_size=None,
            free_space_strides=None,
            free_space_off=None,
            window_visible=None,
            gs_texture=None,
            gs_texture_core=None,
            gs_stroke_cap=None,
        )
        return state

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        if not self.plane_anchor_ply:
            raise ValueError("VoxelPlaneMCMCStrategy requires plane_anchor_ply")
        if self.anchor_voxel_size <= 0:
            raise ValueError("anchor_voxel_size must be positive")
        if self.limit_anchor_distance and self.anchor_max_distance <= 0:
            raise ValueError("anchor_max_distance must be positive")
        if min(self.initial_plane_thickness, self.plane_normal_tolerance) <= 0:
            raise ValueError("plane thickness and normal tolerance must be positive")
        if self.plane_s3_max <= 0:
            raise ValueError("plane_s3_max must be positive")
        if self.plane_knn < 2:
            raise ValueError("plane_knn must be at least 2")
        if self.plane_debug_anchor_count <= 0:
            raise ValueError("plane_debug_anchor_count must be positive")
        if self.free_space_dist <= 0:
            raise ValueError("free_space_dist must be positive")
        if self.texture_scale_max < 0:
            raise ValueError("texture_scale_max must be non-negative")
        if self.texture_dilate_voxels < 0:
            raise ValueError("texture_dilate_voxels must be non-negative")
        if self.donor_voxel_balance < 0:
            raise ValueError("donor_voxel_balance must be non-negative")
        if self.stroke_dist_scale_slope < 0 or self.stroke_dist_scale_min <= 0:
            raise ValueError("stroke_dist_scale_slope must be >= 0 and stroke_dist_scale_min > 0")
        if self.texture_dilate_scale_max < 0:
            raise ValueError("texture_dilate_scale_max must be non-negative")
        if self.texture_minor_scale_max < 0:
            raise ValueError("texture_minor_scale_max must be non-negative")
        if not 0 < self.split_tangent_scale <= 1:
            raise ValueError("split_tangent_scale must be in (0, 1]")
        if not 0 <= self.keeper_min_opacity < 1:
            raise ValueError("keeper_min_opacity must be in [0, 1)")
        if self.reanchor_dead_keepers and not self.keep_one_per_anchor:
            raise ValueError("reanchor_dead_keepers requires keep_one_per_anchor")

    @torch.no_grad()
    def set_surface_anchors(self, state: Dict[str, Any], means: Tensor) -> None:
        xyz, match_xyz, normals, is_plane = read_voxel_plane_ply(
            self.plane_anchor_ply
        )
        self.set_plane_anchors(
            state, means, xyz, match_xyz, normals, is_plane
        )

    @torch.no_grad()
    def set_plane_anchors(
        self,
        state: Dict[str, Any],
        means: Tensor,
        xyz: np.ndarray,
        match_xyz: np.ndarray,
        normals: np.ndarray,
        is_plane: np.ndarray,
    ) -> None:
        """Bind preloaded anchors, allowing block trainers to crop them first."""
        xyz = np.asarray(xyz, dtype=np.float32)
        match_xyz = np.asarray(match_xyz, dtype=np.float32)
        normals = np.asarray(normals, dtype=np.float32)
        is_plane = np.asarray(is_plane, dtype=bool)
        count = len(xyz)
        if count == 0:
            raise ValueError("no voxel-plane anchors were selected")
        if match_xyz.shape != (count, 3) or normals.shape != (count, 3):
            raise ValueError("voxel-plane XYZ and normals must have shape [N, 3]")
        if is_plane.shape != (count,):
            raise ValueError("voxel-plane is_plane must have shape [N]")
        if not (
            np.isfinite(xyz).all()
            and np.isfinite(match_xyz).all()
            and np.isfinite(normals).all()
        ):
            raise ValueError("voxel-plane anchors contain non-finite values")
        means_cpu = means.detach().float().cpu().numpy()
        started = time.perf_counter()
        distances, ids = cKDTree(match_xyz).query(means_cpu, k=1, workers=-1)
        invalid = ~np.isfinite(distances)
        if invalid.any():
            raise ValueError(
                f"{int(invalid.sum())} initial GSs have no finite nearest anchor"
            )
        # This is a diagnostic only: report the farthest GS from the actual
        # anchor position it was assigned to, without rejecting any distance.
        anchor_distances = np.linalg.norm(means_cpu - xyz[ids], axis=1)
        max_anchor_distance = float(anchor_distances.max())
        print(
            "Voxel-plane anchor check: "
            f"max GS-to-anchor distance={max_anchor_distance:.6f} m."
        )

        counts = np.bincount(ids, minlength=len(xyz))
        occupied = counts > 0
        removed_anchor_count = int((~occupied).sum())
        if removed_anchor_count:
            # Block cropping can retain an anchor that is not the nearest one
            # for any initial GS. Such anchors cannot own, protect or receive a
            # GS, so discard them and compact the GS-to-anchor indices.
            old_to_new = np.full(len(xyz), -1, dtype=np.int64)
            old_to_new[occupied] = np.arange(occupied.sum(), dtype=np.int64)
            ids = old_to_new[ids]
            xyz = xyz[occupied]
            normals = normals[occupied]
            is_plane = is_plane[occupied]
            counts = counts[occupied]
            if self.verbose:
                print(
                    f"Removed {removed_anchor_count:,} voxel-plane anchors "
                    "with no initial GS."
                )

        order = np.argsort(ids, kind="stable")
        first = np.r_[True, ids[order][1:] != ids[order][:-1]]
        keeper_ids = np.full(len(xyz), -1, dtype=np.int64)
        keeper_ids[ids[order[first]]] = order[first]

        gs_knn, gs_knn_distance = self._find_gs_knn(means_cpu)

        # Reuse the KNN query for planar tangent-scale initialization. Exact
        # and near-exact duplicates cannot collapse both tangent axes.
        valid = np.isfinite(gs_knn_distance) & (gs_knn_distance >= 1e-5)
        values = np.where(valid, gs_knn_distance, np.nan)
        neighbor_distance = np.full(len(means_cpu), np.nan, dtype=np.float32)
        has_valid = valid.any(axis=1)
        neighbor_distance[has_valid] = np.nanmedian(
            values[has_valid], axis=1
        ).astype(np.float32)
        tangent_scale = np.sqrt(
            np.clip(neighbor_distance**2, 1e-7, 1e-2) / 2.0
        ).astype(np.float32)

        device, dtype = means.device, means.dtype
        state.update(
            anchor_xyz=torch.as_tensor(xyz, dtype=dtype, device=device),
            anchor_normals=torch.as_tensor(normals, dtype=dtype, device=device),
            anchor_is_plane=torch.as_tensor(is_plane, device=device),
            anchor_ids=torch.as_tensor(ids, dtype=torch.long, device=device),
            anchor_keeper_ids=torch.as_tensor(
                keeper_ids, dtype=torch.long, device=device
            ),
            gs_knn_ids=torch.as_tensor(
                gs_knn, dtype=torch.int32, device=device
            ),
            initial_tangent_scale=torch.as_tensor(
                tangent_scale, dtype=dtype, device=device
            ),
            noise_active_until=torch.full(
                (len(means),), -1, dtype=torch.long, device=device
            ),
        )
        if self.verbose:
            print(
                f"Plane anchors: {len(xyz):,}, planar={int(is_plane.sum()):,} "
                f"({is_plane.mean():.1%}); matched {len(means):,} GSs in "
                f"{time.perf_counter() - started:.2f}s."
            )

    @staticmethod
    def _tracked_state(state: Dict[str, Any]) -> Dict[str, Tensor]:
        excluded = {
            "binoms",
            "surface_anchor",
            "noise_active_until",
            "anchor_xyz",
            "anchor_normals",
            "anchor_is_plane",
            "anchor_ids",
            "anchor_keeper_ids",
            "gs_knn_ids",
            "initial_tangent_scale",
            "plane_gs_ids",
            "visible_gs_ids",
            # scene-wide occupancy grid, not per-GS
            "free_space_keys",
            "free_space_lo",
            "free_space_size",
            "free_space_strides",
        }
        return {
            key: value
            for key, value in state.items()
            if key not in excluded and isinstance(value, Tensor) and value.ndim > 0
        }

    @torch.no_grad()
    def set_free_space(self, state: Dict[str, Any], means: Tensor) -> None:
        """Build the LiDAR/SfM occupancy grid and flag the initial off-surface GSs.

        A GS is off-surface when its voxel (edge free_space_dist) and its 26
        neighbours contain no point, i.e. it is farther than free_space_dist from
        every point. GSs outside the point bounding box are never flagged: LiDAR
        coverage there is unknown. 由 Runner.bind_strategy_state 调用 (train_voxel_plane_mcmc.py).
        """
        vertex = PlyData.read(self.free_space_ply)["vertex"]
        points = np.stack([vertex[c] for c in ("x", "y", "z")], 1).astype(np.float64)
        if len(points) == 0 or not np.isfinite(points).all():
            raise ValueError(f"{self.free_space_ply}: empty or non-finite points")
        lo = points.min(0)
        size = np.floor((points.max(0) - lo) / self.free_space_dist).astype(np.int64) + 1
        if int(np.prod(size.astype(object))) > 2**62:
            raise ValueError("free-space grid too large; increase free_space_dist")
        strides = np.array([size[1] * size[2], size[2], 1], dtype=np.int64)
        cells = np.floor((points - lo) / self.free_space_dist).astype(np.int64)
        keys = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    shifted = cells + (dx, dy, dz)
                    valid = np.all((shifted >= 0) & (shifted < size), 1)
                    keys.append(shifted[valid] @ strides)
        device = means.device
        state.update(
            free_space_keys=torch.as_tensor(np.unique(np.concatenate(keys)), device=device),
            free_space_lo=torch.as_tensor(lo, dtype=torch.float32, device=device),
            free_space_size=torch.as_tensor(size, device=device),
            free_space_strides=torch.as_tensor(strides, device=device),
        )
        print(
            f"Free-space grid: {len(points):,} points from {self.free_space_ply}, "
            f"voxel {self.free_space_dist} m, {len(state['free_space_keys']):,} occupied cells"
        )
        self._update_free_space(state, means)

    @torch.no_grad()
    def _update_free_space(
        self, state: Dict[str, Any], means: Tensor, opacities: Tensor | None = None
    ) -> None:
        """Flag GSs whose voxel holds no LiDAR/SfM point (refreshed on refine steps)."""
        keys = state.get("free_space_keys")
        if keys is None:
            return
        cells = torch.floor(
            (means.detach().float() - state["free_space_lo"]) / self.free_space_dist
        ).long()
        inside = torch.isfinite(cells).all(-1) & torch.all(
            (cells >= 0) & (cells < state["free_space_size"]), -1
        )
        flat = (cells * state["free_space_strides"]).sum(-1)
        index = torch.searchsorted(keys, flat).clamp_max(len(keys) - 1)
        off = inside & (keys[index] != flat)
        state["free_space_off"] = off
        if self.verbose:
            message = (
                f"Free space: {int(off.sum()):,} GSs flagged (> {self.free_space_dist} m "
                "from LiDAR/SfM points)"
            )
            if opacities is not None and off.any():
                message += f", mean opacity {torch.sigmoid(opacities.flatten()[off]).mean():.3f}"
            print(message)

    def _find_gs_knn(self, means: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return nearest GS IDs and distances, excluding each query itself."""
        n = len(means)
        neighbors = np.repeat(
            np.arange(n, dtype=np.int32)[:, None], self.plane_knn, axis=1
        )
        distances = np.full((n, self.plane_knn), np.inf, dtype=np.float32)
        if n <= 1:
            return neighbors, distances
        k = min(self.plane_knn + 1, n)
        found_distance, found_ids = cKDTree(means).query(
            means, k=k, workers=-1
        )
        if found_ids.ndim == 1:
            found_ids = found_ids[:, None]
            found_distance = found_distance[:, None]
        found_ids = found_ids.astype(np.int32, copy=False)
        found_distance = found_distance.astype(np.float32, copy=False)
        rows = np.arange(n, dtype=np.int32)[:, None]
        valid = found_ids != rows
        slots = np.cumsum(valid, axis=1) - 1
        take = valid & (slots < self.plane_knn)
        row_ids = np.broadcast_to(rows, found_ids.shape)[take]
        neighbor_slots = slots[take]
        neighbors[row_ids, neighbor_slots] = found_ids[take]
        distances[row_ids, neighbor_slots] = found_distance[take]
        return neighbors, distances

    @torch.no_grad()
    def _update_gs_knn(self, state: Dict[str, Any], means: Tensor) -> None:
        started = time.perf_counter()
        points = means.detach().float().cpu().numpy()
        neighbors, _ = self._find_gs_knn(points)
        state["gs_knn_ids"] = torch.as_tensor(
            neighbors, dtype=torch.int32, device=means.device
        )
        if self.verbose:
            print(
                f"Updated {self.plane_knn}-NN for {len(points):,} GSs in "
                f"{time.perf_counter() - started:.2f}s."
            )

    @torch.no_grad()
    def _dead_mask(self, opacity: Tensor) -> Tensor:
        dead = super()._dead_mask(opacity)
        if (
            self.keep_one_per_anchor
            and getattr(self, "_active_state", None) is not None
        ):
            state = self._active_state
            raw_keepers = state["anchor_keeper_ids"]
            valid_anchor = raw_keepers >= 0
            keepers = raw_keepers[valid_anchor]
            keep = torch.ones_like(keepers, dtype=torch.bool)
            free_space_off = state.get("free_space_off")
            if free_space_off is not None:
                # Surface keepers remain protected. Keepers in free space
                # must be eligible for relocation.
                keep &= ~free_space_off[keepers]
            if self.keeper_min_opacity > 0:
                keep &= opacity[keepers] > self.keeper_min_opacity
                anchor_ids = state.get("anchor_ids")
                if anchor_ids is not None:
                    keeper_anchors = torch.where(valid_anchor)[0]
                    keep &= anchor_ids[keepers] == keeper_anchors
            dead[keepers[keep]] = False
        return dead

    def _donor_weights(self, params, state: Dict[str, Any]) -> Tensor:
        weights = super()._donor_weights(params, state)
        if self.donor_voxel_balance > 0:
            if self.live_voxel_balance:
                opacity = torch.sigmoid(params["opacities"].flatten())
                alive = opacity > self.min_opacity
                cells = torch.floor(
                    params["means"].detach().float() / self.anchor_voxel_size
                ).long()
                _, inverse = torch.unique(cells, dim=0, return_inverse=True)
                n_vox = int(inverse.max().item()) + 1 if inverse.numel() else 0
                counts = torch.bincount(inverse[alive], minlength=n_vox)
                denom = counts[inverse].clamp_min(1)
            else:
                anchor_ids = state["anchor_ids"]
                counts = torch.bincount(
                    anchor_ids, minlength=len(state["anchor_xyz"])
                )
                denom = counts[anchor_ids].clamp_min(1)
            denom = denom.to(weights)
            gs_texture = state.get("gs_texture")
            if self.texture_skip_voxel_balance and gs_texture is not None:
                n = min(len(gs_texture), len(denom))
                denom[:n][gs_texture[:n] >= 1] = 1.0
            weights = weights / denom.pow(self.donor_voxel_balance)
        return weights

    @torch.no_grad()
    def _split_tangent(
        self,
        params,
        dst: Tensor,
        src: Tensor,
        pre_means: Tensor | None = None,
        pre_scales: Tensor | None = None,
    ) -> Tensor:
        """Offset along the donor's longest axis and shrink tangential scale(s)."""
        if self.split_tangent_scale >= 1 or dst.numel() == 0:
            return dst
        if self.split_major_only and pre_means is not None and pre_scales is not None:
            uniq_src, inv = torch.unique(src, return_inverse=True)
            u_scales = pre_scales[uniq_src].exp()
            u_rot = normalized_quat_to_rotmat(
                F.normalize(params["quats"][uniq_src], dim=-1)
            )
            u_major = u_scales.argmax(-1)
            u_dir = u_rot.gather(
                2, u_major[:, None, None].expand(-1, 3, 1)
            ).squeeze(2)
            u_sigma = u_scales.gather(1, u_major[:, None])
            signs = torch.where(
                torch.rand_like(u_sigma) < 0.5,
                -torch.ones_like(u_sigma),
                torch.ones_like(u_sigma),
            )
            params["means"][uniq_src] = (
                pre_means[uniq_src] - 0.5 * signs * u_sigma * u_dir
            )
            dup_counts = torch.bincount(inv, minlength=len(uniq_src))[inv, None]
            jitter = torch.where(
                dup_counts > 1,
                (0.35 * torch.randn_like(signs[inv])).clamp(-0.35, 0.75),
                torch.zeros_like(signs[inv]),
            )
            params["means"][dst] = (
                pre_means[src]
                + (0.5 + jitter) * signs[inv] * u_sigma[inv] * u_dir[inv]
            )
            u_shrink = torch.ones_like(u_scales)
            u_shrink.scatter_(1, u_major[:, None], self.split_tangent_scale)
            u_shrunk_log = (u_scales * u_shrink).log()
            params["scales"][uniq_src] = u_shrunk_log
            params["scales"][dst] = u_shrunk_log[inv]
            return torch.cat((dst, uniq_src))

        scales = params["scales"][src].exp()
        rotation = normalized_quat_to_rotmat(F.normalize(params["quats"][src], dim=-1))
        major = scales.argmax(-1)
        direction = rotation.gather(2, major[:, None, None].expand(-1, 3, 1)).squeeze(2)
        sigma = scales.gather(1, major[:, None])
        params["means"][dst] = params["means"][src] + direction * sigma * torch.randn_like(sigma)
        # Keep the shortest (normal) axis; shrink the other two.
        shrink = torch.full_like(scales, self.split_tangent_scale)
        shrink.scatter_(1, scales.argmin(-1, keepdim=True), 1.0)
        shrunk = (scales * shrink).log()
        params["scales"][src] = shrunk
        params["scales"][dst] = shrunk
        return dst

    @torch.no_grad()
    def _update_stroke_cap(self, state: Dict[str, Any], means: Tensor) -> None:
        """Per-GS scale cap growing linearly with distance to the nearest stroke GS.

        Stroke GSs (gs_texture_core >= 1) get inf (they keep the stroke caps).
        Called once per refine from step_post_backward.
        """
        core = state.get("gs_texture_core")
        if self.stroke_dist_scale_slope <= 0 or core is None:
            state["gs_stroke_cap"] = None
            return
        n = min(len(core), len(means))
        stroke = core[:n] >= 1
        cap = torch.full((len(means),), float("inf"), device=means.device)
        if stroke.any() and (~stroke).any():
            points = means.detach()[:n].float().cpu().numpy()
            if not np.isfinite(points).all():
                raise ValueError("non-finite GS means in stroke-distance query")
            tree = cKDTree(points[stroke.cpu().numpy()])
            others = torch.where(~stroke)[0]
            d, _ = tree.query(points[others.cpu().numpy()], k=1, workers=-1)
            d = torch.as_tensor(d, dtype=torch.float32, device=means.device)
            hi = self.anchor_voxel_size
            cap[others] = (self.stroke_dist_scale_slope * d).clamp(
                min(self.stroke_dist_scale_min, hi), hi
            )
        state["gs_stroke_cap"] = cap
        if self.verbose:
            c = cap[torch.isfinite(cap)]
            if c.numel():
                print(
                    f"Stroke-distance cap: {int(stroke.sum()):,} stroke GSs; "
                    f"non-stroke cap p10/p50/p90 = "
                    f"{c.quantile(0.1) * 100:.1f}/{c.median() * 100:.1f}/"
                    f"{c.quantile(0.9) * 100:.1f} cm"
                )

    def _ring_ids(self, state: Dict[str, Any], ids: Tensor) -> Tensor:
        """Subset of ids flagged by the dilation ring only (needs gs_texture_core)."""
        core = state.get("gs_texture_core")
        texture = state.get("gs_texture")
        if self.texture_dilate_scale_max <= 0 or core is None or texture is None:
            return ids[:0]
        ids = ids[ids < min(len(core), len(texture))]
        return ids[(texture[ids] >= 1) & (core[ids] < 1)]

    @torch.no_grad()
    def _dilate_texture(
        self, state: Dict[str, Any], means: Tensor | None = None
    ) -> None:
        """Raise gs_texture to 1 for GSs in voxels near a hot voxel."""
        hot_gs = state["gs_texture"] >= 1
        if not hot_gs.any():
            return
        r = self.texture_dilate_voxels
        if self.live_voxel_balance and means is not None:
            finite = torch.isfinite(means).all(-1)
            if not (hot_gs & finite).any():
                return
            cells = torch.floor(
                means.detach().float() / self.anchor_voxel_size
            ).long()
            hot_cells = torch.unique(cells[hot_gs & finite], dim=0)
            steps = torch.arange(-r, r + 1, device=means.device)
            dx, dy, dz = torch.meshgrid(steps, steps, steps, indexing="ij")
            offsets = torch.stack((dx, dy, dz), dim=-1).reshape(-1, 3)
            expanded = (hot_cells[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
            lo = expanded.min(0).values
            hi = expanded.max(0).values
            size = hi - lo + 1
            strides = torch.stack(
                (size[1] * size[2], size[2], torch.ones_like(size[2]))
            )
            exp_keys = torch.unique(((expanded - lo) * strides).sum(-1))
            in_box = finite & (cells >= lo).all(-1) & (cells <= hi).all(-1)
            near_gs = torch.zeros_like(hot_gs)
            if in_box.any():
                q_keys = ((cells[in_box] - lo) * strides).sum(-1)
                idx = torch.searchsorted(exp_keys, q_keys).clamp_max(
                    len(exp_keys) - 1
                )
                near_gs[in_box] = exp_keys[idx] == q_keys
            state["gs_texture"][near_gs] = state["gs_texture"][near_gs].clamp_min(
                1.0
            )
            return

        anchor_ids = state["anchor_ids"]
        hot = torch.zeros(
            len(state["anchor_xyz"]), dtype=torch.bool, device=anchor_ids.device
        )
        hot[anchor_ids[hot_gs]] = True
        cells = torch.floor(state["anchor_xyz"] / self.anchor_voxel_size).long()
        cells -= cells.min(0).values - r
        size = cells.max(0).values + r + 1
        keys = (cells[:, 0] * size[1] + cells[:, 1]) * size[2] + cells[:, 2]
        hot_keys = keys[hot]
        steps = torch.arange(-r, r + 1, device=keys.device)
        dx, dy, dz = torch.meshgrid(steps, steps, steps, indexing="ij")
        offsets = ((dx * size[1] + dy) * size[2] + dz).flatten()
        near = torch.unique((hot_keys[:, None] + offsets[None]).flatten())
        hot |= torch.isin(keys, near)
        near_gs = hot[anchor_ids]
        state["gs_texture"][near_gs] = state["gs_texture"][near_gs].clamp_min(1.0)

    @torch.no_grad()
    def _inherit_surface_anchors(
        self,
        state: Dict[str, Any],
        indices: Tensor,
        source_indices: Tensor,
        append: bool = False,
    ) -> None:
        self._last_pairs = (indices, source_indices)
        ids = state["anchor_ids"]
        inherited = ids[source_indices].clone()
        if append:
            state["anchor_ids"] = torch.cat((ids, inherited))
        else:
            ids[indices] = inherited

    @torch.no_grad()
    def _apply_active_noise(self, params, state, step: int, lr: float, noise_stop: int):
        if noise_stop >= 0 and step >= noise_stop:
            return
        active = torch.where(state["noise_active_until"] >= step)[0]
        moved = self._inject_active_noise(params, active, lr)
        self._constrain_surface_anchored_gs(params, state, moved)

    @torch.no_grad()
    def _constrain_surface_anchored_gs(
        self, params, state: Dict[str, Any], indices: Tensor
    ) -> None:
        if indices.numel() == 0:
            return
        anchor_ids = state["anchor_ids"][indices]
        centers = state["anchor_xyz"][anchor_ids]
        normals = state["anchor_normals"][anchor_ids]
        planar = state["anchor_is_plane"][anchor_ids]
        offset = params["means"][indices] - centers

        # Keep a finite slab around the LiDAR plane. An active GS that leaves
        # the slab is projected back onto its boundary; in-range offsets are
        # untouched. Projection keeps the GS close to where the optimizer put it.
        plane_offset = offset[planar]
        plane_normal = normals[planar]
        signed = (plane_offset * plane_normal).sum(-1, keepdim=True)
        half_width = self.plane_normal_tolerance
        bounded = signed.clamp(-half_width, half_width)
        offset[planar] = plane_offset + (bounded - signed) * plane_normal

        if self.limit_anchor_distance:
            distance = offset.norm(dim=-1, keepdim=True)
            bounded = distance.clamp_max(self.anchor_max_distance)
            offset *= bounded / distance.clamp_min(1e-12)
        params["means"][indices] = centers + offset

    @torch.no_grad()
    def _constrain_planar_shape(
        self, params, state: Dict[str, Any], indices: Tensor
    ) -> None:
        if indices.numel() == 0:
            return
        params["scales"][indices] = params["scales"][indices].clamp_max(
            math.log(self.anchor_voxel_size)
        )
        stroke_cap = state.get("gs_stroke_cap")
        if stroke_cap is not None:
            ids = indices[indices < len(stroke_cap)]
            ids = ids[torch.isfinite(stroke_cap[ids])]
            if ids.numel():
                params["scales"][ids] = torch.minimum(
                    params["scales"][ids], stroke_cap[ids, None].log()
                )
        gs_texture = state.get("gs_texture")
        if self.texture_scale_max > 0 and gs_texture is not None:
            # GSs added after the last snapshot have no score yet.
            known = indices[indices < len(gs_texture)]
            fine = known[gs_texture[known] >= 1]
            if fine.numel():
                log_major = math.log(
                    min(self.texture_scale_max, self.anchor_voxel_size)
                )
                if self.texture_minor_scale_max > 0:
                    log_minor = math.log(
                        min(
                            self.texture_minor_scale_max,
                            self.texture_scale_max,
                            self.anchor_voxel_size,
                        )
                    )
                    fine_s = params["scales"][fine]
                    major = fine_s.argmax(dim=-1, keepdim=True)
                    cap = torch.full_like(fine_s, log_minor)
                    cap.scatter_(1, major, log_major)
                    params["scales"][fine] = torch.minimum(fine_s, cap)
                else:
                    params["scales"][fine] = params["scales"][fine].clamp_max(
                        log_major
                    )
            ring = self._ring_ids(state, known)
            if ring.numel():
                params["scales"][ring] = params["scales"][ring].clamp_max(
                    math.log(min(self.texture_dilate_scale_max, self.anchor_voxel_size))
                )
        anchor_ids = state["anchor_ids"][indices]
        indices = indices[state["anchor_is_plane"][anchor_ids]]
        if indices.numel() == 0:
            return

        target = state["anchor_normals"][state["anchor_ids"][indices]]
        quats = F.normalize(params["quats"][indices], dim=-1)
        axis, current = shortest_axis(
            normalized_quat_to_rotmat(quats), params["scales"][indices]
        )
        target = torch.where(
            (current * target).sum(-1, keepdim=True) < 0, -target, target
        )
        dot = (current * target).sum(-1, keepdim=True).clamp(-1.0, 1.0)
        correction = F.normalize(
            torch.cat((1.0 + dot, torch.cross(current, target, dim=-1)), dim=-1),
            dim=-1,
        )
        cw, cx, cy, cz = correction.unbind(-1)
        qw, qx, qy, qz = quats.unbind(-1)
        params["quats"][indices] = F.normalize(
            torch.stack(
                (
                    cw * qw - cx * qx - cy * qy - cz * qz,
                    cw * qx + cx * qw + cy * qz - cz * qy,
                    cw * qy - cx * qz + cy * qw + cz * qx,
                    cw * qz + cx * qy - cy * qx + cz * qw,
                ),
                dim=-1,
            ),
            dim=-1,
        )
        params["scales"][indices, axis] = params["scales"][indices, axis].clamp_max(
            math.log(self.plane_s3_max)
        )

    @torch.no_grad()
    def _save_plane_gs(self, params, state: Dict[str, Any], phase: str) -> None:
        if not self.plane_debug_dir:
            return
        step = getattr(self, "_active_step", 0)
        if step % 3000 != 0:
            return 
        anchor_ids_tensor = state["anchor_ids"]
        counts = torch.bincount(
            anchor_ids_tensor, minlength=len(state["anchor_is_plane"])
        )
        plane_anchors = torch.where(state["anchor_is_plane"] & (counts > 0))[0]
        if plane_anchors.numel() == 0:
            return
        count = min(self.plane_debug_anchor_count, plane_anchors.numel())
        selected = plane_anchors[
            torch.topk(counts[plane_anchors], k=count).indices
        ]
        selected_mask = torch.zeros_like(state["anchor_is_plane"])
        selected_mask[selected] = True
        indices = torch.where(selected_mask[anchor_ids_tensor])[0]
        if indices.numel() == 0:
            return

        means = params["means"][indices].detach().float().cpu().numpy()
        quats = F.normalize(params["quats"][indices], dim=-1)
        scales = params["scales"][indices]
        normals = shortest_axis(normalized_quat_to_rotmat(quats), scales)[1]
        normals = normals.detach().float().cpu().numpy()
        quats = quats.detach().float().cpu().numpy()
        scales = scales.detach().float().cpu().numpy()
        opacity = params["opacities"][indices].flatten()
        opacity = opacity.detach().float().cpu().numpy()
        if "sh0" in params:
            sh0 = params["sh0"][indices].transpose(1, 2).flatten(1)
            shN = params["shN"][indices].transpose(1, 2).flatten(1)
        else:
            sh0 = (torch.sigmoid(params["colors"][indices]) - 0.5) / 0.28209479
            shN = sh0.new_empty((len(indices), 0))
        sh0 = sh0.detach().float().cpu().numpy()
        shN = shN.detach().float().cpu().numpy()
        selected_anchor_ids = anchor_ids_tensor[indices]
        anchor_ids = selected_anchor_ids.detach().cpu().numpy()

        properties = [
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ]
        properties += [(f"f_dc_{i}", "f4") for i in range(sh0.shape[1])]
        properties += [(f"f_rest_{i}", "f4") for i in range(shN.shape[1])]
        properties += [("opacity", "f4")]
        properties += [(f"scale_{i}", "f4") for i in range(3)]
        properties += [(f"rot_{i}", "f4") for i in range(4)]
        vertices = np.empty(
            len(indices),
            dtype=properties,
        )
        for axis, name in enumerate(("x", "y", "z")):
            vertices[name] = means[:, axis]
            vertices[f"n{name}"] = normals[:, axis]
            vertices[f"scale_{axis}"] = scales[:, axis]
        for axis in range(sh0.shape[1]):
            vertices[f"f_dc_{axis}"] = sh0[:, axis]
        for axis in range(shN.shape[1]):
            vertices[f"f_rest_{axis}"] = shN[:, axis]
        for axis in range(4):
            vertices[f"rot_{axis}"] = quats[:, axis]
        vertices["opacity"] = opacity

        output_dir = Path(self.plane_debug_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        path = output_dir / f"plane_gs_{step:06d}_{phase}.ply"
        PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(path)
        if self.verbose:
            n_anchors = np.unique(anchor_ids).size
            print(
                f"Saved {len(vertices):,} GSs from {n_anchors} plane anchors "
                f"after {phase}: {path}"
            )

    def _dead_keepers_in_view(
        self, state: Dict[str, Any], dead: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return (dead keepers rendered since the last refine, their anchor ids)."""
        keepers = state["anchor_keeper_ids"]
        valid = keepers >= 0
        gs = keepers[valid]
        window = state.get("window_visible")
        if window is None:
            return dead[:0], dead[:0]
        select = dead[gs] & window[gs]
        free_space_off = state.get("free_space_off")
        if free_space_off is not None:
            select &= ~free_space_off[gs]
        return gs[select], torch.where(valid)[0][select]

    @torch.no_grad()
    def _relocate_gs(self, params, optimizers, binoms, scene=None) -> int:
        opacity = torch.sigmoid(params["opacities"].flatten())
        dead = self._dead_mask(opacity)
        indices = torch.where(dead)[0]
        reanchor = reanchor_anchors = None
        saved = {}
        if self.reanchor_dead_keepers:
            reanchor, reanchor_anchors = self._dead_keepers_in_view(
                self._active_state, dead
            )
            saved = {
                key: value[reanchor].clone()
                for key, value in params.items()
                if key != "opacities"
            }
        need_pre = self.split_major_only and self.split_tangent_scale < 1
        pre_means = params["means"].detach().clone() if need_pre else None
        pre_scales = params["scales"].detach().clone() if need_pre else None
        count = super()._relocate_gs(params, optimizers, binoms, scene)
        if count:
            touched = self._split_tangent(
                params, *self._last_pairs, pre_means=pre_means, pre_scales=pre_scales
            )
            if reanchor is not None and reanchor.numel() > 0:
                # Back on its own anchor with its learned shape and colour;
                # only the relocation opacity reset is kept.
                for key, value in saved.items():
                    params[key][reanchor] = value
                self._active_state["anchor_ids"][reanchor] = reanchor_anchors
                if self.verbose:
                    print(f"Re-anchored {reanchor.numel():,} dead keepers.")
            self._constrain_surface_anchored_gs(
                params, self._active_state, touched
            )
            self._constrain_planar_shape(params, self._active_state, touched)
            self._save_plane_gs(params, self._active_state, "relocate")
        if reanchor is not None:
            self._active_state["window_visible"].fill_(False)
        return count

    @torch.no_grad()
    def _add_new_gs(self, params, optimizers, binoms, scene=None) -> int:
        start = len(params["means"])
        need_pre = self.split_major_only and self.split_tangent_scale < 1
        pre_means = params["means"].detach().clone() if need_pre else None
        pre_scales = params["scales"].detach().clone() if need_pre else None
        count = super()._add_new_gs(params, optimizers, binoms, scene)
        if count:
            indices = torch.arange(
                start, start + count, device=params["means"].device
            )
            touched = self._split_tangent(
                params, *self._last_pairs, pre_means=pre_means, pre_scales=pre_scales
            )
            self._constrain_surface_anchored_gs(
                params, self._active_state, touched
            )
            self._constrain_planar_shape(params, self._active_state, touched)
            self._save_plane_gs(params, self._active_state, "add")
        return count

    @torch.no_grad()
    def initialize_plane_gaussians(self, params, state: Dict[str, Any]) -> None:
        """Apply GeoGaussian initialization to reliable planar LiDAR GSs."""
        if not self.align_initial_plane_gs:
            state["initial_tangent_scale"] = None
            return
        anchor_ids = state["anchor_ids"]
        indices = torch.where(state["anchor_is_plane"][anchor_ids])[0]
        if indices.numel() == 0:
            state["initial_tangent_scale"] = None
            return

        normals = state["anchor_normals"][anchor_ids[indices]]
        # Preprocessing orients the dominant component positively, so this
        # shortest-arc quaternion is stable even for walls and the ground.
        quats = torch.stack(
            (
                1.0 + normals[:, 2],
                -normals[:, 1],
                normals[:, 0],
                torch.zeros_like(normals[:, 0]),
            ),
            dim=-1,
        )
        params["quats"][indices] = F.normalize(quats, dim=-1)
        tangent = state["initial_tangent_scale"][indices]
        # A point with no valid non-duplicate neighbor keeps the robust scale
        # produced by the ordinary GS initializer instead of using a fake
        # voxel-sized or near-zero tangent scale.
        fallback = params["scales"][indices].exp().mean(dim=-1)
        tangent = torch.where(torch.isfinite(tangent), tangent, fallback)
        params["scales"][indices] = torch.stack(
            (
                tangent.log(),
                tangent.log(),
                torch.full_like(tangent, self.initial_plane_thickness).log(),
            ),
            dim=-1,
        )
        state["initial_tangent_scale"] = None
        self._constrain_surface_anchored_gs(params, state, indices)
        if self.verbose:
            print(
                f"GeoGaussian-initialized {len(indices):,} planar GSs "
                f"(thickness={self.initial_plane_thickness:g} m)."
            )

    @torch.no_grad()
    def step_pre_backward(self, params, optimizers, state, step, info):
        del params, optimizers
        radii = info["radii"]
        visible = (
            (radii > 0).all(-1).any(0)
            if radii.ndim == 3
            else (radii > 0).any(0)
        )
        state["visible_gs_ids"] = torch.where(visible)[0]
        if self.reanchor_dead_keepers:
            window = state.get("window_visible")
            if window is None or len(window) != len(visible):
                window = torch.zeros_like(visible)
            elif window.dtype != torch.bool:
                # sample_add appends zeros with the default float dtype.
                window = window.bool()
            state["window_visible"] = window | visible
        visible_ids = state["visible_gs_ids"]
        state["plane_gs_ids"] = visible_ids[
            state["anchor_is_plane"][state["anchor_ids"][visible_ids]]
        ]
        state["plane_loss_step"] = step

    def step_post_backward(
        self, params, optimizers, state, step, info, lr, scene=None
    ):
        if (
            self.texture_scale_max > 0
            and step < self.refine_stop_iter
            and step > (0 if self.live_voxel_balance else self.refine_start_iter)
            and step % self.refine_every == 0
        ):
            # Snapshot before the parent consumes and zeroes the window stats.
            # Kept per GS and appended on add; relocated GSs refresh next window.
            n = len(params["means"])
            state["gs_texture"] = self._texture_signal(
                state, n, params["means"].detach()[:, 0]
            )
            state["gs_texture_core"] = state["gs_texture"].clone()
            self._update_stroke_cap(state, params["means"])
            if self.texture_dilate_voxels > 0:
                self._dilate_texture(state, params["means"])
        super().step_post_backward(
            params, optimizers, state, step, info, lr, scene
        )
        if (
            step < self.refine_stop_iter
            and step > self.refine_start_iter
            and step % self.refine_every == 0
        ):
            self._update_gs_knn(state, params["means"])
            self._update_free_space(state, params["means"], params["opacities"])
