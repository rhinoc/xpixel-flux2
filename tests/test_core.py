"""Offline self-contained unit tests for xpixel core modules (no 4B weight download required)."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from PIL import Image

from xpixel.lattice import (
    clean_pixel_perfect_outlines_safe,
    compute_base_sigmas,
    compute_klein_4step_sigmas,
    plan_lattice_grid,
    recover_exact_lattice_medoid,
)
from xpixel.pixel_decoder import Flux2PixelDecoder
from xpixel.preprocess import clean_x_rgba_for_matte
from xpixel.prompts import all_discrete_prompts, build_pixel_prompt


class TestXPixelCore(unittest.TestCase):
    def test_dual_scale_lattice_and_prompts(self) -> None:
        valid = set(all_discrete_prompts(include_monochrome=False))
        self.assertEqual(len(valid), 30)
        for sz, expected_scale in ((16, 16), (24, 16), (32, 8), (48, 8), (64, 8), (96, 8)):
            gw, gh, sc, ow, oh = plan_lattice_grid(400, 300, target_long=sz)
            self.assertEqual(sc, expected_scale)
            self.assertEqual(ow, gw * sc)
            self.assertEqual(oh, gh * sc)
            for om in (1, 2, 3):
                for sbs in (False, True):
                    self.assertIn(build_pixel_prompt(gw, gh, sc, om, 1, sbs_rgba=sbs), valid)

    def test_halo_defringe_and_medoid_readout(self) -> None:
        arr = np.zeros((256, 256, 4), dtype=np.uint8)
        arr[40:216, 40:216] = (180, 30, 30, 255)
        arr[39:41, 40:216] = (248, 248, 248, 255)  # synthetic 1px white cutout fringe
        im = Image.fromarray(arr, "RGBA")
        x_rgb, x_alp = clean_x_rgba_for_matte(im, 512, 512, scale=8)
        self.assertEqual(x_rgb.size, (512, 512))
        self.assertEqual(x_alp.size, (512, 512))

        rec, purity = recover_exact_lattice_medoid(x_rgb, 64, 64, scale=8)
        self.assertEqual(rec.size, (64, 64))
        self.assertGreater(purity, 0.90)

        cleaned = clean_pixel_perfect_outlines_safe(rec.convert("RGBA"), transparent=True)
        self.assertEqual(cleaned.size, (64, 64))

    def test_sigmas_and_pixel_decoder_shapes(self) -> None:
        s4 = compute_klein_4step_sigmas(1024)
        self.assertEqual(len(s4), 4)
        self.assertAlmostEqual(s4[0], 1.0, places=5)
        s5 = compute_base_sigmas(1024, num_steps=5)
        self.assertEqual(len(s5), 6)
        self.assertEqual(s5[-1], 0.0)

        pd = Flux2PixelDecoder()
        z32 = torch.randn(1, 32, 16, 16)
        rgb8, alp8 = pd(z32, scale=8, z_alp_32=z32)
        self.assertEqual(tuple(rgb8.shape), (1, 3, 16, 16))
        self.assertEqual(tuple(alp8.shape), (1, 1, 16, 16))
        rgb16, alp16 = pd(z32, scale=16, z_alp_32=None)
        self.assertEqual(tuple(rgb16.shape), (1, 3, 8, 8))
        self.assertIsNone(alp16)


if __name__ == "__main__":
    unittest.main()
