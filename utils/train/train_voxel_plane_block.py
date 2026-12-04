#!/usr/bin/env python3
"""Train one CityGS block with voxel-plane Texture MCMC."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import tyro

REPO_DIR = Path(__file__).resolve().parents[2]
EXAMPLE_DIR = REPO_DIR / "examples"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

import simple_trainer_texture as base  # noqa: E402
import train_voxel_plane_mcmc as plane  # noqa: E402
import block_utils as block  # noqa: E402
from gsplat.distributed import cli  # noqa: E402
from gsplat.strategy.voxel_plane_mcmc import read_voxel_plane_ply  # noqa: E402


@dataclass
class Config(plane.Config):
    test_every: int = 0
    eval_steps: list[int] = field(default_factory=list)
    coarse_dir: str = ""
    block_cameras_json: str = ""
    partitions_path: Optional[str] = None
    init_block_id: Optional[str] = None
    init_block_bbox_enlarge: float = 0.0
    init_block_bbox_margin: Optional[float] = None
    init_ply_path: Optional[str] = None

    depth_loss: bool = True
    init_opa: float = 0.5
    init_scale: float = 0.1
    opacity_reg: float = 0.01
    scale_reg: float = 0.01


class Runner(plane.Runner):
    """Voxel-plane Runner whose anchors are cropped to the current block.

    Only the anchor binding differs from the full-scene trainer, so every
    hook of plane.Runner (scale caps, normal-step damping, free space) applies.
    """

    def bind_strategy_state(self) -> None:
        cfg = self.cfg
        strategy = cfg.strategy
        partitions_path = cfg.partitions_path or str(
            Path(cfg.block_cameras_json).parent / "partitions.pt"
        )
        block_id = block._parse_block_id(cfg.block_cameras_json, cfg.init_block_id)

        def set_block_anchors(state, means):
            xyz, match_xyz, normals, is_plane = read_voxel_plane_ply(
                strategy.plane_anchor_ply
            )
            anchors = {
                "means": torch.as_tensor(match_xyz, dtype=torch.float32),
                "xyz": torch.as_tensor(xyz, dtype=torch.float32),
                "normals": torch.as_tensor(normals, dtype=torch.float32),
                "is_plane": torch.as_tensor(is_plane),
            }
            if not block.find_preselected_block_ply(partitions_path, block_id):
                anchors = block._filter_splats_for_block(
                    anchors,
                    partitions_path,
                    block_id,
                    cfg.init_block_bbox_enlarge,
                    cfg.init_block_bbox_margin,
                )
            strategy.set_plane_anchors(
                state,
                means,
                anchors["xyz"].numpy(),
                anchors["means"].numpy(),
                anchors["normals"].numpy(),
                anchors["is_plane"].numpy(),
            )

        strategy.set_surface_anchors = set_block_anchors
        try:
            super().bind_strategy_state()
        finally:
            del strategy.set_surface_anchors


def main(local_rank: int, world_rank: int, world_size: int, cfg: Config):
    block.validate(cfg, world_size)
    cfg.init_type = "ply"
    cfg.init_ply_path = block.find_latest_coarse_ply(cfg.coarse_dir)

    original_parser = base.Parser
    original_create = base.create_splats_with_optimizers
    original_runner = base.Runner

    def parser_factory(**kwargs):
        return block.create_block_parser(original_parser, cfg, **kwargs)

    def create_factory(parser, **kwargs):
        return block.create_splats_with_optimizers(
            parser,
            **kwargs,
            init_ply_path=cfg.init_ply_path,
            partitions_path=cfg.partitions_path,
            block_cameras_json=cfg.block_cameras_json,
            init_block_id=cfg.init_block_id,
            init_block_bbox_enlarge=cfg.init_block_bbox_enlarge,
            init_block_bbox_margin=cfg.init_block_bbox_margin,
        )

    base.Parser = parser_factory
    base.create_splats_with_optimizers = create_factory
    base.Runner = Runner
    try:
        return base.main(local_rank, world_rank, world_size, cfg)
    finally:
        base.Parser = original_parser
        base.create_splats_with_optimizers = original_create
        base.Runner = original_runner


if __name__ == "__main__":
    config = tyro.cli(Config)
    config.adjust_steps(config.steps_scaler)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("set CUDA_VISIBLE_DEVICES to exactly one GPU")
    cli(main, config, verbose=True)
