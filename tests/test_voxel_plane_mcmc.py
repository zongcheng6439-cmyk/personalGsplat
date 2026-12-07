import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from gsplat.strategy.voxel_plane_mcmc import VoxelPlaneMCMCStrategy
from gsplat.utils import normalized_quat_to_rotmat


class VoxelPlaneMCMCTest(unittest.TestCase):
    def test_gs_knn_has_eight_nonself_neighbors(self):
        strategy = VoxelPlaneMCMCStrategy(plane_knn=8)
        points = np.arange(30, dtype=np.float32).reshape(10, 3)
        neighbors, _ = strategy._find_gs_knn(points)
        self.assertEqual(neighbors.shape, (10, 8))
        for index, row in enumerate(neighbors):
            self.assertNotIn(index, row)

    def test_relocated_scale_and_planar_shape_are_clamped(self):
        strategy = VoxelPlaneMCMCStrategy()
        strategy.plane_s3_max = 0.01
        half = 2.0**-0.5
        params = {
            "quats": torch.tensor(
                [[half, 0.0, half, 0.0], [half, 0.0, half, 0.0]]
            ),
            "scales": torch.full((2, 3), 0.2).log(),
        }
        state = {
            "anchor_ids": torch.tensor([0, 1]),
            "anchor_is_plane": torch.tensor([True, False]),
            "anchor_normals": torch.tensor(
                [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
            ),
        }

        strategy._constrain_planar_shape(params, state, torch.tensor([0, 1]))

        # The shortest axis must line up with the plane normal; its sign is free.
        normal = normalized_quat_to_rotmat(params["quats"][:1])[0, :, 2]
        torch.testing.assert_close(normal.abs(), torch.tensor([0.0, 0.0, 1.0]))
        self.assertTrue((params["scales"].exp() <= 0.1).all())
        self.assertLessEqual(params["scales"][0, 2].exp().item(), 0.01)
        torch.testing.assert_close(
            params["quats"][1], torch.tensor([half, 0.0, half, 0.0])
        )

    def test_plane_slab_allows_small_normal_offset(self):
        strategy = VoxelPlaneMCMCStrategy(
            limit_anchor_distance=False,
            anchor_max_distance=1.0,
            plane_normal_tolerance=0.03,
        )
        params = {"means": torch.tensor([[0.3, 0.0, 0.02], [2.5, 0.0, 0.0]])}
        state = {
            "anchor_xyz": torch.zeros(2, 3),
            "anchor_normals": torch.tensor([[0.0, 0.0, 1.0]]).repeat(2, 1),
            "anchor_is_plane": torch.tensor([True, False]),
            "anchor_ids": torch.tensor([0, 1]),
        }
        strategy._constrain_surface_anchored_gs(
            params, state, torch.tensor([0, 1])
        )
        torch.testing.assert_close(params["means"][0], torch.tensor([0.3, 0.0, 0.02]))
        torch.testing.assert_close(params["means"][1], torch.tensor([2.5, 0.0, 0.0]))

    def test_plane_slab_projects_excess_normal_offset(self):
        strategy = VoxelPlaneMCMCStrategy(
            limit_anchor_distance=False, plane_normal_tolerance=0.03
        )
        params = {"means": torch.tensor([[0.3, 0.0, 0.04], [0.3, 0.0, -0.65]])}
        state = {
            "anchor_xyz": torch.zeros(1, 3),
            "anchor_normals": torch.tensor([[0.0, 0.0, 1.0]]),
            "anchor_is_plane": torch.tensor([True]),
            "anchor_ids": torch.tensor([0, 0]),
        }
        strategy._constrain_surface_anchored_gs(params, state, torch.tensor([0, 1]))
        torch.testing.assert_close(params["means"][0], torch.tensor([0.3, 0.0, 0.03]))
        torch.testing.assert_close(params["means"][1], torch.tensor([0.3, 0.0, -0.03]))

    def test_optional_anchor_distance_uses_projection(self):
        strategy = VoxelPlaneMCMCStrategy(
            limit_anchor_distance=True, anchor_max_distance=1.0
        )
        params = {"means": torch.tensor([[2.5, 0.0, 0.0]])}
        state = {
            "anchor_xyz": torch.zeros(1, 3),
            "anchor_normals": torch.zeros(1, 3),
            "anchor_is_plane": torch.tensor([False]),
            "anchor_ids": torch.tensor([0]),
        }
        strategy._constrain_surface_anchored_gs(params, state, torch.tensor([0]))
        torch.testing.assert_close(params["means"][0], torch.tensor([1.0, 0.0, 0.0]))

    def test_planar_shape_uses_shortest_axis_as_normal(self):
        strategy = VoxelPlaneMCMCStrategy()
        strategy.plane_s3_max = 0.01
        # Identity rotation; axis 0 is the thinnest, so x must align to +z.
        params = {
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            "scales": torch.tensor([[0.02, 0.05, 0.08]]).log(),
        }
        state = {
            "anchor_ids": torch.tensor([0]),
            "anchor_is_plane": torch.tensor([True]),
            "anchor_normals": torch.tensor([[0.0, 0.0, 1.0]]),
        }
        strategy._constrain_planar_shape(params, state, torch.tensor([0]))
        rotation = normalized_quat_to_rotmat(params["quats"])[0]
        torch.testing.assert_close(rotation[:, 0], torch.tensor([0.0, 0.0, 1.0]))
        self.assertLessEqual(params["scales"][0, 0].exp().item(), 0.01 + 1e-6)
        torch.testing.assert_close(params["scales"][0, 2].exp(), torch.tensor(0.08))

    def test_initial_short_axis_aligns_with_plane_normal(self):
        strategy = VoxelPlaneMCMCStrategy(
            initial_plane_thickness=1e-4, verbose=False
        )
        params = {
            "quats": torch.zeros(1, 4),
            "scales": torch.zeros(1, 3),
            "means": torch.zeros(1, 3),
        }
        state = {
            "anchor_ids": torch.tensor([0]),
            "anchor_is_plane": torch.tensor([True]),
            "anchor_normals": torch.tensor([[0.0, 1.0, 0.0]]),
            "anchor_xyz": torch.zeros(1, 3),
            "initial_tangent_scale": torch.tensor([0.02]),
        }
        strategy.initialize_plane_gaussians(params, state)
        rotation = normalized_quat_to_rotmat(params["quats"])
        torch.testing.assert_close(rotation[0, :, 2], state["anchor_normals"][0])
        torch.testing.assert_close(
            params["scales"].exp()[0], torch.tensor([0.02, 0.02, 1e-4])
        )

    def test_added_and_relocated_gs_inherit_anchor_id(self):
        strategy = VoxelPlaneMCMCStrategy()
        state = {"anchor_ids": torch.tensor([0, 1])}
        strategy._inherit_surface_anchors(
            state, torch.tensor([0]), torch.tensor([1])
        )
        strategy._inherit_surface_anchors(
            state, torch.tensor([2]), torch.tensor([0]), append=True
        )
        self.assertEqual(state["anchor_ids"].tolist(), [1, 1, 1])

    def test_dead_mask_keeps_one_initial_gs_per_anchor(self):
        strategy = VoxelPlaneMCMCStrategy(min_opacity=0.1)
        strategy._active_state = {"anchor_keeper_ids": torch.tensor([0, 2])}
        dead = strategy._dead_mask(torch.tensor([0.01, 0.01, 0.01, 0.2]))
        self.assertEqual(dead.tolist(), [False, True, False, False])

    def test_plane_debug_ply_contains_only_planar_gs(self):
        with TemporaryDirectory() as directory:
            strategy = VoxelPlaneMCMCStrategy(
                plane_debug_dir=directory, verbose=False
            )
            params = {
                "means": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
                "scales": torch.zeros(2, 3),
                "opacities": torch.zeros(2),
                "sh0": torch.zeros(2, 1, 3),
                "shN": torch.zeros(2, 15, 3),
            }
            state = {
                "anchor_ids": torch.tensor([0, 1]),
                "anchor_is_plane": torch.tensor([True, False]),
                "anchor_xyz": torch.zeros(2, 3),
                "anchor_normals": torch.tensor(
                    [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
                ),
            }
            # Debug PLYs are only written every 3000 steps.
            strategy._active_step = 3000
            strategy._save_plane_gs(params, state, "add")
            path = Path(directory) / "plane_gs_003000_add.ply"
            self.assertTrue(path.is_file())
            from plyfile import PlyData

            vertices = PlyData.read(path)["vertex"]
            self.assertEqual(len(vertices), 1)
            self.assertEqual(float(vertices["rot_0"][0]), 1.0)
            self.assertIn("f_dc_0", vertices.data.dtype.names)
            self.assertIn("f_rest_44", vertices.data.dtype.names)

            from gsplat.exporter import load_ply_to_splats

            splats = load_ply_to_splats(str(path))
            self.assertEqual(tuple(splats["means"].shape), (1, 3))
            self.assertEqual(tuple(splats["shN"].shape), (1, 15, 3))


    def test_free_space_flags_only_gaps_inside_the_point_box(self):
        from plyfile import PlyData, PlyElement

        strategy = VoxelPlaneMCMCStrategy(free_space_dist=0.15)
        with TemporaryDirectory() as tmp:
            ply = Path(tmp) / "points.ply"
            grid = np.array([[x, y, 0.0] for x in (0.0, 1.0) for y in (0.0, 1.0)])
            data = np.zeros(len(grid), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
            data["x"], data["y"], data["z"] = grid.T
            PlyData([PlyElement.describe(data, "vertex")]).write(str(ply))
            strategy.free_space_ply = str(ply)
            means = torch.tensor(
                [[0.0, 0.0, 0.0], [0.5, 0.5, 0.05], [0.0, 0.0, 0.1], [5.0, 0.0, 0.0]]
            )
            state = strategy.initialize_state()
            strategy.set_free_space(state, means)
            # on a point / in the 1 m gap / within 0.15 m of a point / outside the box
            self.assertEqual(state["free_space_off"].tolist(), [False, True, False, False])
            tracked = strategy._tracked_state(state)
            self.assertIn("free_space_off", tracked)
            self.assertNotIn("free_space_keys", tracked)
            # a moved GS is re-evaluated on the next refresh
            means[1] = torch.tensor([1.0, 1.0, 0.0])
            strategy._update_free_space(state, means)
            self.assertFalse(bool(state["free_space_off"].any()))

    def test_anisotropic_texture_minor_scale_cap_preserves_ribbon_shape(self):
        strategy = VoxelPlaneMCMCStrategy(
            anchor_voxel_size=0.1,
            texture_scale_max=0.045,
            texture_minor_scale_max=0.012,
        )
        strategy.plane_s3_max = 0.003
        params = {
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
            "scales": torch.tensor(
                [[0.08, 0.03, 0.002], [0.08, 0.03, 0.002]]
            ).log(),
        }
        state = {
            "anchor_ids": torch.tensor([0, 0]),
            "anchor_is_plane": torch.tensor([True]),
            "anchor_normals": torch.tensor([[0.0, 0.0, 1.0]]),
            "gs_texture": torch.tensor([1.5, 0.2]),
        }
        strategy._constrain_planar_shape(params, state, torch.tensor([0, 1]))
        s0 = params["scales"][0].exp()
        s1 = params["scales"][1].exp()
        torch.testing.assert_close(s0, torch.tensor([0.045, 0.012, 0.002]))
        torch.testing.assert_close(s1, torch.tensor([0.08, 0.03, 0.002]))

    def test_keeper_min_opacity_releases_transparent_or_migrated_keepers(self):
        strategy = VoxelPlaneMCMCStrategy(
            min_opacity=0.02, keeper_min_opacity=0.005
        )
        # Anchor 0 keeper=0 (op=0.002 -> released), Anchor 1 keeper=1 (op=0.012, own anchor -> kept),
        # Anchor 2 keeper=2 (op=0.012, migrated to anchor 0 -> released).
        strategy._active_state = {
            "anchor_keeper_ids": torch.tensor([0, 1, 2]),
            "anchor_ids": torch.tensor([0, 1, 0, 2]),
        }
        dead = strategy._dead_mask(torch.tensor([0.002, 0.012, 0.012, 0.01]))
        self.assertEqual(dead.tolist(), [True, False, True, True])

    def test_dead_keepers_in_view_excludes_unseen_and_free_space(self):
        strategy = VoxelPlaneMCMCStrategy(
            min_opacity=0.02, keeper_min_opacity=0.005, reanchor_dead_keepers=True
        )
        # Keepers: anchor 0 -> GS 0 (seen), anchor 1 -> GS 2 (unseen),
        # anchor 3 -> GS 3 (seen but in free space).
        strategy._active_state = {
            "anchor_keeper_ids": torch.tensor([0, 2, -1, 3]),
            "anchor_ids": torch.tensor([0, 1, 1, 3]),
            "window_visible": torch.tensor([True, True, False, True]),
            "free_space_off": torch.tensor([False, False, False, True]),
        }
        dead = strategy._dead_mask(torch.tensor([0.001, 0.9, 0.001, 0.001]))
        gs, anchors = strategy._dead_keepers_in_view(strategy._active_state, dead)
        self.assertEqual(gs.tolist(), [0])
        self.assertEqual(anchors.tolist(), [0])

    def test_split_major_only_offsets_symmetrically_and_preserves_minor_axis(self):
        torch.manual_seed(0)
        strategy = VoxelPlaneMCMCStrategy(
            split_tangent_scale=0.625, split_major_only=True
        )
        pre_means = torch.tensor([[1.0, 2.0, 0.0], [9.0, 9.0, 9.0]])
        pre_scales = torch.tensor([[0.04, 0.006, 0.001], [0.02, 0.02, 0.02]]).log()
        params = {
            "means": pre_means.clone(),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
            # Simulate compute_relocation having shrunk all axes beforehand:
            "scales": (pre_scales.exp() * 0.7).log(),
        }
        touched = strategy._split_tangent(
            params,
            dst=torch.tensor([1]),
            src=torch.tensor([0]),
            pre_means=pre_means,
            pre_scales=pre_scales,
        )
        self.assertEqual(sorted(touched.tolist()), [0, 1])
        # Midpoint of donor and copy remains at pre_means[0]; separation is 1.0 * 0.04 along X
        midpoint = 0.5 * (params["means"][0] + params["means"][1])
        torch.testing.assert_close(midpoint, pre_means[0])
        sep = (params["means"][1] - params["means"][0]).abs()
        torch.testing.assert_close(sep, torch.tensor([0.04, 0.0, 0.0]))
        # Only major axis shrunk from pre_scales (0.04 * 0.625 = 0.025); minor (0.006) & normal (0.001) preserved!
        expected = torch.tensor([0.025, 0.006, 0.001])
        torch.testing.assert_close(params["scales"][0].exp(), expected)
        torch.testing.assert_close(params["scales"][1].exp(), expected)

    def test_live_voxel_balance_counts_only_alive_and_dilates_by_means(self):
        strategy = VoxelPlaneMCMCStrategy(
            anchor_voxel_size=0.1,
            min_opacity=0.02,
            donor_voxel_balance=1.0,
            live_voxel_balance=True,
            texture_dilate_voxels=1,
            use_opacity_score=True,
            opacity_weight=1.0,
        )
        # GS 0 & 1 sit in voxel (0,0,0), GS 1 is dead (op ~ 0.002); GS 2 drifted into voxel (1,0,0) near GS 0
        params = {
            "means": torch.tensor([[0.02, 0.02, 0.0], [0.03, 0.03, 0.0], [0.12, 0.02, 0.0], [5.0, 5.0, 0.0]]),
            "opacities": torch.logit(torch.tensor([0.5, 0.002, 0.5, 0.5])),
        }
        state = {
            "anchor_ids": torch.tensor([0, 0, 3, 3]),
            "anchor_xyz": torch.zeros(4, 3),
            "gs_texture": torch.tensor([1.5, 0.0, 0.1, 0.1]),
        }
        weights = strategy._donor_weights(params, state)
        # GS 0 shares voxel (0,0,0) only with dead GS 1, so live count is 1 -> weight not halved!
        torch.testing.assert_close(weights[0], weights[3])
        strategy._dilate_texture(state, params["means"])
        # GS 2 is in 26-neighbor voxel (1,0,0) by current means even though anchor_id=3; GS 3 at 5m stays 0.1
        self.assertGreaterEqual(state["gs_texture"][2].item(), 1.0)
        self.assertLess(state["gs_texture"][3].item(), 1.0)

    def test_texture_skip_voxel_balance_keeps_full_weight_for_hot_gs(self):
        strategy = VoxelPlaneMCMCStrategy(
            donor_voxel_balance=1.0,
            texture_skip_voxel_balance=True,
            use_opacity_score=True,
            opacity_weight=1.0,
        )
        # Four live GSs share anchor 0; GS 0 is high-texture, GS 1 is not.
        params = {"opacities": torch.logit(torch.full((4,), 0.5))}
        state = {
            "anchor_ids": torch.zeros(4, dtype=torch.long),
            "anchor_xyz": torch.zeros(1, 3),
            "gs_texture": torch.tensor([1.5, 0.2, 0.2, 0.2]),
        }
        weights = strategy._donor_weights(params, state)
        torch.testing.assert_close(weights[0], torch.tensor(0.5))
        torch.testing.assert_close(weights[1], torch.tensor(0.125))

    def test_dilation_ring_gets_small_isotropic_cap_but_strokes_keep_ribbon(self):
        strategy = VoxelPlaneMCMCStrategy(
            anchor_voxel_size=0.1,
            texture_scale_max=0.045,
            texture_minor_scale_max=0.012,
            texture_dilate_scale_max=0.01,
        )
        strategy.plane_s3_max = 0.003
        params = {
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1),
            "scales": torch.tensor([[0.08, 0.03, 0.002]]).repeat(3, 1).log(),
        }
        state = {
            "anchor_ids": torch.zeros(3, dtype=torch.long),
            "anchor_is_plane": torch.tensor([True]),
            "anchor_normals": torch.tensor([[0.0, 0.0, 1.0]]),
            # 0: stroke, 1: ring (raised to 1 by dilation), 2: background
            "gs_texture": torch.tensor([1.5, 1.0, 0.2]),
            "gs_texture_core": torch.tensor([1.5, 0.3, 0.2]),
        }
        strategy._constrain_planar_shape(params, state, torch.arange(3))
        s = params["scales"].exp()
        torch.testing.assert_close(s[0], torch.tensor([0.045, 0.012, 0.002]))
        torch.testing.assert_close(s[1], torch.tensor([0.01, 0.01, 0.002]))
        torch.testing.assert_close(s[2], torch.tensor([0.08, 0.03, 0.002]))

    def test_stroke_distance_cap_grows_linearly_and_clamps(self):
        strategy = VoxelPlaneMCMCStrategy(
            anchor_voxel_size=0.055,
            stroke_dist_scale_slope=1.0 / 3.0,
            stroke_dist_scale_min=0.01,
            verbose=False,
        )
        # GS 0 is the stroke; others sit 1.5 cm, 6 cm and 1 m away.
        means = torch.tensor(
            [[0.0, 0.0, 0.0], [0.015, 0.0, 0.0], [0.06, 0.0, 0.0], [1.0, 0.0, 0.0]]
        )
        state = {"gs_texture_core": torch.tensor([1.5, 0.1, 0.1, 0.1])}
        strategy._update_stroke_cap(state, means)
        cap = state["gs_stroke_cap"]
        self.assertTrue(torch.isinf(cap[0]))
        torch.testing.assert_close(cap[1:], torch.tensor([0.01, 0.02, 0.055]))

        params = {
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1),
            "scales": torch.full((4, 3), 0.05).log(),
        }
        state.update(
            anchor_ids=torch.zeros(4, dtype=torch.long),
            anchor_is_plane=torch.tensor([False]),
        )
        strategy._constrain_planar_shape(params, state, torch.arange(4))
        torch.testing.assert_close(
            params["scales"].exp()[:, 0], torch.tensor([0.05, 0.01, 0.02, 0.05])
        )


if __name__ == "__main__":
    unittest.main()
