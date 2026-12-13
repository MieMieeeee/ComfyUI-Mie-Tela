import unittest
from unittest.mock import patch

import torch

from _comfy_stubs import load_plugin_module


color = load_plugin_module("color_nodes")


def match(frames, **opts):
    return color.TelaColorMatch.execute(frames, **opts).args[0]


def soft(frames, **opts):
    return color.TelaH3Soft.execute(frames, **opts).args[0]


class ColorTests(unittest.TestCase):
    def test_schemas_and_defaults(self):
        for cls in (color.TelaColorMatch, color.TelaH3Soft):
            schema = cls.define_schema()
            self.assertTrue(schema.display_name.endswith("🐑"))
            self.assertEqual(schema.inputs[0]["id"], "images")
            self.assertEqual(len(schema.outputs), 1)

    def test_passthroughs(self):
        x = torch.rand(3, 6, 7, 3)
        self.assertIs(match(x, strength=0), x)
        self.assertIs(soft(x, detail_softening=0, tone_strength=0), x)
        single = x[:1]
        self.assertIs(match(single), single)

    def test_automatic_match_preserves_opening_and_reduces_gradual_drift(self):
        x = torch.linspace(.4, .51, 48)[:, None, None, None].expand(-1, 4, 8, 3)
        y = match(x, strength=1., reference_frames=4, smoothing=3)
        self.assertTrue(torch.equal(y[:4], x[:4]))
        self.assertLess((y[-1] - x[:4].mean()).abs().max(), .01)
        self.assertLess((y[1:] - y[:-1]).abs().max(), .01)

    def test_two_shots_at_chunk_boundary(self):
        a, b = torch.full((16, 4, 4, 3), .15), torch.full((16, 4, 4, 3), .85)
        clip = torch.cat((a, b))
        torch.testing.assert_close(match(clip), clip)
        self.assertLess(match(clip, detect_cuts=False)[-1].mean(), .84)
        # Adjacent cuts inside a single chunk also restart the automatic reference.
        torch.testing.assert_close(match(clip[14:18]), clip[14:18])

    def test_external_reference_global_and_bounded(self):
        x = torch.full((2, 6, 6, 3), .4)
        x[1] = .8
        ref = torch.tensor([.46, .34, 1.]).expand(1, 9, 5, 3)
        y = match(x, reference=ref, strength=1.)
        torch.testing.assert_close(y[0, 0, 0], torch.tensor([.46, .34, .52]))
        torch.testing.assert_close(y[1, 0, 0], torch.tensor([.68, .68, .92]))
        torch.testing.assert_close(match(x[:1], reference=ref, strength=1.), y[:1])

    def test_smoothing_suppresses_framewise_gain_changes(self):
        x = torch.full((9, 4, 4, 3), .5)
        x[4] = .6
        ref = x[:1]
        corrections = [match(x, reference=ref, smoothing=k) - x for k in (0, 2)]
        self.assertLess(corrections[1].abs().max(), corrections[0].abs().max() / 4)

    def test_soft_detail_preserves_constant_and_reduces_sharp_peaks(self):
        x = torch.full((2, 16, 16, 3), .4)
        x[1, 8, 8] = 1
        y = soft(x, tone_strength=0)
        torch.testing.assert_close(x[0], y[0])
        self.assertLess(y[1].max(), .9)
        self.assertGreater(y[1].max(), .8)

    def test_soft_gray_curve_and_strength(self):
        x = torch.full((1, 1, 1, 3), .5)
        a = .69 * ((.5 * 2 ** .09 / .69) ** .84)
        a += (1 - a) ** 2 * .0375
        expected = .5 * .8 + (.03 + .97 * a / (a + 1.27)) * .2
        torch.testing.assert_close(soft(x), torch.full_like(x, expected))

    def test_alpha_no_mutation_dtype_and_no_nan(self):
        x = torch.rand(5, 4, 6, 4, dtype=torch.float16).transpose(1, 2)
        original = x.clone()
        for y in [soft(x), match(x)]:
            self.assertTrue(torch.equal(original, x))
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, x.dtype)
            self.assertTrue(torch.equal(y[..., 3], x[..., 3]))
            self.assertTrue(((y >= 0) & (y <= 1)).all())

    def test_invalid_input_and_interruption(self):
        for f in (match, soft):
            with self.assertRaises(ValueError):
                f(torch.rand(0, 5, 7, 3))
            with self.assertRaises(ValueError):
                f(torch.rand(2, 5, 7, 1))
            with patch.object(color.model_management, "throw_exception_if_processing_interrupted",
                              side_effect=InterruptedError), self.assertRaises(InterruptedError):
                f(torch.rand(2, 5, 7, 3))
