"""Exercise feature ablations through the public API without model downloads."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from PIL import Image

from spacerec.api import ge
from spacerec.gridembedding import dense18_virchow2 as embedding


class SyntheticEncoder(torch.nn.Module):
    mean = (0.0, 0.0, 0.0)
    std = (1.0, 1.0, 1.0)

    def forward(self, images):
        signal = images.mean(dim=(1, 2, 3))[:, None, None]
        tokens = signal + torch.arange(256, dtype=torch.float32)[None, :, None]
        tokens = tokens.expand(-1, -1, 1280)
        tiles = signal[:, 0, :] + 1000.0 + torch.arange(2560, dtype=torch.float32)[None, :]
        return tokens, tiles


class GridEmbeddingTests(unittest.TestCase):
    def test_feature_ablation_exports(self):
        # Two overlapping neighboring patches plus an isolated patch exercise
        # Hann blending, neighbor statistics, and the isolated-patch fallback.
        patches = np.asarray([[0, 0, 16, 16], [4, 0, 20, 16], [64, 0, 80, 16]], dtype=np.int32)
        patch_summary = {"fullres_bbox": {"x_min": 0, "x_max": 80, "y_min": 0, "y_max": 16}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = np.zeros((16, 80, 3), dtype=np.uint8)
            pixels[:, :20, :] = np.arange(20, dtype=np.uint8)[None, :, None] * 10
            pixels[:, 64:, :] = 240
            image = root / "he.png"
            Image.fromarray(pixels).save(image)
            positions = root / "positions.csv"
            positions.write_text(
                "barcode,in_tissue,pxl_col_in_fullres,pxl_row_in_fullres\n"
                "spot1,1,8,8\nspot2,1,72,8\n"
            )
            scale = root / "scale.json"
            scale.write_text(json.dumps({"spot_diameter_fullres": 16}))
            results = {}
            keys = {
                (True, "none"): "virchow2_token_tile_concat3840",
                (True, "mean"): "virchow2_token_tile_neighbor_concat6400",
                (True, "delta"): "virchow2_token_tile_neighbor_delta_concat6400",
                (False, "none"): "virchow2_token_concat1280",
                (False, "mean"): "virchow2_token_neighbor_concat3840",
                (False, "delta"): "virchow2_token_neighbor_delta_concat3840",
            }
            for (local, mode), key in keys.items():
                with self.subTest(concat_local=local, mode=mode):
                    output = root / f"local_{local}_{mode}"
                    with (
                        patch.object(embedding.base, "bbox_from_patch_metadata", return_value=(patch_summary.copy(), patches)),
                        patch.object(embedding.base, "Virchow2TokenEncoder", SyntheticEncoder),
                        # Synthetic CPU features use float32, independent of CUDA autocast.
                        patch.object(embedding.torch, "autocast", return_value=nullcontext()),
                    ):
                        summary = ge(
                            dataset="brca",
                            he_image=image,
                            positions_csv=positions,
                            scalefactors_json=scale,
                            thumbnail_png=image,
                            output_dir=output,
                            patch_size=16,
                            stride=4,
                            concat_local=local,
                            concat_nbr=mode != "none",
                            neighbor_feature_mode=mode,
                            device="cpu",
                            auto_select_gpu=False,
                            batch_size=2,
                            num_workers=0,
                            enable_progress_bar=False,
                        )
                    dim = 1280 + (2560 if local else 0) + (2560 if mode != "none" else 0)
                    self.assertTrue(summary["complete"])
                    self.assertEqual(summary["feature_key"], key)
                    self.assertEqual(summary["feature_dim"], dim)
                    self.assertEqual(summary["tile_feature_dim"], 2560 if local else 0)
                    self.assertEqual(summary["concat_local"], local)
                    saved = json.loads((output / "grid_embedding_summary.json").read_text())
                    self.assertEqual(saved["feature_dim"], dim)
                    with h5py.File(output / "grid_embedding.h5") as handle:
                        self.assertEqual(handle.attrs["feature_key"], key)
                        self.assertEqual(handle.attrs["feature_dim"], dim)
                        self.assertEqual(handle.attrs["tile_feature_dim"], 2560 if local else 0)
                        self.assertEqual(handle.attrs["concat_local"], local)
                        self.assertEqual(handle[key].shape[1], dim)
                        results[local, mode] = (handle[key][:], handle["bbox_xyxy"][:])

            baseline, boxes = results[True, "none"]
            tokens = baseline[:, :1280]
            for (local, mode), (features, feature_boxes) in results.items():
                np.testing.assert_array_equal(feature_boxes, boxes)
                np.testing.assert_array_equal(features[:, :1280], tokens)
                if local:
                    np.testing.assert_array_equal(features[:, :3840], baseline)
                elif mode != "none":
                    np.testing.assert_array_equal(features[:, 1280:], results[True, mode][0][:, 3840:])

            mean = results[False, "mean"][0][:, 1280:]
            delta = results[False, "delta"][0][:, 1280:]
            np.testing.assert_allclose(delta, mean - baseline[:, 1280:], atol=1e-3)
            isolated = boxes[:, 0] >= 64
            np.testing.assert_array_equal(mean[isolated], baseline[isolated, 1280:])
            np.testing.assert_array_equal(delta[isolated], 0.0)

    def test_cli_defaults(self):
        with patch("sys.argv", ["embedding"]):
            args = embedding.parse_args()
        self.assertTrue(args.concat_local)
        self.assertEqual(args.neighbor_feature_mode, "none")
        self.assertEqual(embedding.feature_dim_for_mode("none"), 3840)
        self.assertEqual(embedding.feature_dim_for_mode("mean"), 6400)


if __name__ == "__main__":
    unittest.main()
