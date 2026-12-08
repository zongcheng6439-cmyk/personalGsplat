"""Optional soft per-axis scale penalties for voxel-plane training.

Two gradient penalties on ``scales``, applied through the scales optimizer's
``step_pre_hook``:

* ``anchor_scale_lambda``: every axis above the per-axis cap
  ``anchor_scale_max_ratio * anchor_voxel_size`` (plus the texture and
  stroke-distance caps) gets a squared penalty on the excess;
* ``plane_scale_lambda``: the shortest axis of planar-anchor GSs above
  ``plane_s3_max`` gets the same penalty.

They exist because a soft penalty alone cannot hold the caps: its gradient is
divided by the number of oversized axes, so a few very large discs barely feel
it. ``hard_scale_cap`` in ``train_voxel_plane_mcmc.py`` solves that by clamping
the scales after every optimizer step, which leaves nothing above the cap for
these penalties to act on. Measured on run_h1n block 000_000 (H1n,
``hard_scale_cap`` on): 475 of 476 logged steps had both penalties at exactly 0.

So the penalties are registered only when ``hard_scale_cap`` is off, where they
are the only scale constraint. ``per_axis_log_max`` lives here because the hard
clamp in the trainer needs the identical cap.

Not runnable on its own. Called from
``train_voxel_plane_mcmc.Runner.bind_strategy_state`` (registers the hook when
``cfg.hard_scale_cap`` is False) and from
``train_voxel_plane_mcmc.Runner._clamp_scales_post_step`` (cap function).

Inputs: the runner's ``splats["scales"]`` (log-scales, ``[N, 3]``),
``strategy_state`` (``gs_texture``, ``gs_stroke_cap``, ``anchor_ids``,
``anchor_is_plane``) and ``cfg``.
Outputs: in-place additions to ``scales.grad``; the last values are written to
``runner._geometry_loss_values`` under ``anchor_scale``, ``plane_scale`` and
``large_scale_gs`` for the trainer's progress log.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def per_axis_log_max(
    scales: Tensor,
    max_scale: float,
    gs_texture: Tensor | None,
    texture_scale_max: float,
    texture_minor_scale_max: float,
    stroke_cap: Tensor | None,
) -> Tensor:
    """Per-axis log-scale upper bound for every GS.

    ``max_scale`` applies to all axes of all GSs; high-texture GSs
    (``gs_texture >= 1``) get ``texture_scale_max`` on their longest axis and
    ``texture_minor_scale_max`` on the others; ``stroke_cap`` (metres, one
    value per GS) caps all three axes.
    """
    log_max = torch.full_like(scales, math.log(max_scale))
    if texture_scale_max > 0 and gs_texture is not None:
        n_known = min(len(gs_texture), len(scales))
        fine = torch.where(gs_texture[:n_known] >= 1)[0]
        if fine.numel():
            log_major = math.log(min(texture_scale_max, max_scale))
            if texture_minor_scale_max > 0:
                log_minor = math.log(
                    min(texture_minor_scale_max, texture_scale_max, max_scale)
                )
                fine_s = scales[fine]
                major = fine_s.argmax(dim=-1, keepdim=True)
                cap = torch.full_like(fine_s, log_minor)
                cap.scatter_(1, major, log_major)
                log_max[fine] = cap
            else:
                log_max[fine] = log_major
    if stroke_cap is not None:
        n = min(len(stroke_cap), len(scales))
        log_max[:n] = torch.minimum(
            log_max[:n], stroke_cap[:n, None].clamp_max(max_scale).log()
        )
    return log_max


def register_soft_scale_caps(runner) -> None:
    """Register the soft scale penalties on the runner's scales optimizer.

    Only call this when ``cfg.hard_scale_cap`` is False; with the hard clamp on
    the penalties have nothing to act on.
    """

    def add_soft_scale_gradient(optimizer, args, kwargs) -> None:
        del optimizer, args, kwargs
        cfg = runner.cfg
        state = runner.strategy_state
        values = runner._geometry_loss_values
        values["plane_scale"] = float("nan")
        values["anchor_scale"] = float("nan")
        values["large_scale_gs"] = -1
        scales = runner.splats["scales"]
        if scales.grad is None:
            return
        if scales.numel() == 0:
            values["plane_scale"] = 0.0
            values["anchor_scale"] = 0.0
            values["large_scale_gs"] = 0
            return

        max_scale = cfg.anchor_scale_max_ratio * cfg.strategy.anchor_voxel_size
        # The voxel size is a global size reference, including GSs without anchors.
        log_max = per_axis_log_max(
            scales.detach(),
            max_scale,
            state.get("gs_texture"),
            cfg.strategy.texture_scale_max,
            getattr(cfg.strategy, "texture_minor_scale_max", 0.0),
            state.get("gs_stroke_cap"),
        )
        anchor_excess = F.relu(scales.detach() - log_max)
        oversized_axes = anchor_excess.gt(0)
        large_count = int(oversized_axes.any(dim=-1).sum().item())
        values["large_scale_gs"] = large_count
        if large_count:
            large_excess = anchor_excess[oversized_axes]
            values["anchor_scale"] = large_excess.square().mean().item()
            scales.grad[oversized_axes] += (
                2.0
                * cfg.anchor_scale_lambda
                * large_excess
                / large_excess.numel()
            )
        else:
            values["anchor_scale"] = 0.0

        # All GSs retain the per-axis size limit above. Only planar
        # anchors define an oriented normal (shortest) axis that should be kept thin.
        plane_ids = torch.where(state["anchor_is_plane"][state["anchor_ids"]])[0]
        values["plane_scale"] = 0.0
        if cfg.plane_scale_lambda > 0 and plane_ids.numel():
            plane_axis = scales.detach()[plane_ids].argmin(-1)
            plane_excess = F.relu(
                scales.detach()[plane_ids, plane_axis] - math.log(cfg.plane_s3_max)
            )
            values["plane_scale"] = plane_excess.square().mean().item()
            scales.grad[plane_ids, plane_axis] += (
                2.0
                * cfg.plane_scale_lambda
                * plane_excess
                / plane_ids.numel()
            )

    runner.optimizers["scales"].register_step_pre_hook(add_soft_scale_gradient)
