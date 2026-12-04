# Project layout

Whole-scene (parking lot) pipeline, run from the repository root:

```bash
bash utils/train/train_citygs_mcmc.sh DATA_DIR RESULT_DIR all
# or one stage: prepare | coarse | partition | blocks | merge
```

```text
prepare    utils/data_process/prepare_citygs_data.py     depth edges, voxel-plane anchors
coarse     examples/simple_trainer.py mcmc               2 steps per image, SH 0
partition  utils/partition/partition.py                  partitions.pt, cameras-*.json, block_init/
blocks     utils/train/train_all_partitions.py           GPU scheduler, H1n flags (H1N_ARGS)
             -> utils/train/train_voxel_plane_block.py   one block, crops anchors to the block
merge      utils/partition/merge_block_ply.py            RESULT_DIR/final_merged_model.ply
```

Single-scene / section trainer:

```text
examples/train_voxel_plane_mcmc.py      voxel-plane Texture MCMC (original | dynamic)
examples/simple_trainer_texture.py      shared texture/depth trainer base
gsplat/strategy/voxel_plane_mcmc.py     fixed-anchor strategy (docs/voxel_plane_mcmc.md)
gsplat/strategy/plane_mcmc.py           dynamic voxel ownership strategy
```

Shared helpers: `utils/train/block_utils.py` (coarse PLY lookup, block crop,
block parser validation). `third/` contains third-party dependencies only.
