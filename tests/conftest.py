"""Skip optional-hardware suites when their SDK is unavailable."""

from __future__ import annotations

import importlib.util


collect_ignore: list[str] = []

if importlib.util.find_spec("pyzed") is None:
    collect_ignore.extend(
        [
            "test_method_b_v2_real_zed.py",
            "test_method_b_v3_boundary_semantics.py",
            "test_method_b_v4_area_normalisation.py",
            "test_method_b_v5_full_board.py",
            "test_method_b_v6_blue_elevation.py",
            "test_method_b_v7_blue_height.py",
            "test_method_b_v8_contact_footprint.py",
        ]
    )

if importlib.util.find_spec("mujoco") is None:
    collect_ignore.extend(
        [
            "test_export_mujoco_v2_scene_labels.py",
            "test_method_b_noise_sensitivity.py",
            "test_method_b_temporal_confirmation.py",
            "test_mujoco_controlled_dataset.py",
            "test_rgbd_geometry_state_method.py",
        ]
    )
