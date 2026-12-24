from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from _comfy_stubs import load_plugin_module

face = load_plugin_module("face_detection")


class Detector:
    def __init__(self, counts):
        self.counts = iter(counts)

    def detect(self, images, confidence, dilation, crop_factor):
        assert list(images.shape) == [1, 32, 64, 3]
        seg = SimpleNamespace(bbox=(32, 4, 54, 28), confidence=np.array([0.9]))
        return None, [seg] * next(self.counts)


def sample(counts, **kwargs):
    frames = torch.zeros(len(counts), 32, 64, 3)
    return face.TelaFaceDetection.execute(frames, Detector(counts), **kwargs).args


class DetectionTests(TestCase):
    def test_contract(self):
        for node in (face.TelaFaceDetection, face.TelaFaceBlend):
            self.assertTrue(node.define_schema().node_id.startswith("MieTelaFace"))
        with self.assertRaisesRegex(ValueError, "BBOX_DETECTOR"):
            face.TelaFaceDetection.execute(torch.zeros(1, 32, 64, 3), object())
        for mask in (torch.zeros(1, 64, 32), torch.zeros(3, 32, 64), torch.ones(1, 32, 64, dtype=torch.uint8)):
            with self.assertRaisesRegex(ValueError, "Protect"):
                sample([1, 1], protect=mask)

    def test_single_and_coordinate_mapping(self):
        mask, ok, preview, track = sample([1])
        self.assertTrue(ok)
        self.assertEqual(mask.shape, (1, 32, 64))
        self.assertEqual(mask[0, 16, 43], 1)
        self.assertEqual(mask[0, 16, 10], 0)
        self.assertGreater(preview[0, 16, 43, 1], 0)
        self.assertEqual(track.source.count_nonzero(), 0)
        boxes = face.detect(torch.zeros(64, 128, 3), Detector([1]), 0.35, 64, 18)
        np.testing.assert_equal(boxes[0], [86, 32, 44, 48])
        for options in ({"min_face": 30}, {"confidence": 0.99}, {"max_fraction": 0.4}):
            self.assertFalse(sample([1], **options)[1])

    def test_acquisition_dropout_and_ambiguity(self):
        for counts, expected in [
            ([0, 1, 1, 0, 0, 1], "011111"),
            ([1, 1, 0, 0, 0, 1, 1], "1100000"),
            ([1, 1, 2, 1, 1], "11000"),
            ([0, 1, 0], "000"),
            ([0] * 12, "0" * 12),
        ]:
            mask, ok, preview, track = sample(counts)
            assert "".join(str(int(m.any())) for m in mask) == expected
            self.assertEqual(ok, "1" in expected)
            self.assertLessEqual(len(preview), 8)
            restored = face.TelaFaceBlend.execute(track, torch.ones_like(track.source)).args[0]
            for i, v in enumerate(expected):
                if v == "0":
                    self.assertEqual(restored[i].count_nonzero(), 0)
        self.assertFalse(face._matches([5, 10, 6, 6], [40, 10, 6, 6]))

    def test_unprotected_blend_checks_geometry_before_fast_return(self):
        _, _, _, track = sample([1, 1])
        with self.assertRaisesRegex(ValueError, "match"):
            face.TelaFaceBlend.execute(track, torch.zeros(2, 64, 32, 3))
        self.assertIs(face.TelaFaceBlend.execute(track, track.source).args[0], track.source)

    def test_soft_protection_applied_once(self):
        for fraction in (0.0, 0.25, 0.5, 0.75, 254 / 255, 1.0):
            protect = torch.full((1, 32, 64), fraction)
            mask, ok, _, track = sample([1, 1], protect=protect)
            self.assertEqual(ok, fraction < 1)
            self.assertEqual(mask[0, 16, 43], float(ok))
            images = torch.ones_like(track.source)
            result = face.TelaFaceBlend.execute(track, images).args[0]
            torch.testing.assert_close(result, images * (1 - fraction))
        with self.assertRaisesRegex(ValueError, "match"):
            face.TelaFaceBlend.execute(track, images[:1])

    def test_per_frame_protection_and_fade(self):
        protect = torch.zeros(5, 32, 64)
        protect[0, :, :32] = 1
        protect[-1] = 1
        mask, ok, _, track = sample([1] * 5, protect=protect)
        self.assertTrue(ok)
        self.assertFalse(mask[-1].any())
        out = face.TelaFaceBlend.execute(track, torch.ones_like(track.source)).args[0]
        self.assertFalse(out[0, :, :32].any())
        self.assertTrue(out[0, :, 32:].all())
        torch.testing.assert_close(out[:, 10, 42, 0], torch.tensor([1.0, 1.0, 2 / 3, 1 / 3, 0.0]))

    def test_reject_non_24_fps_components(self):
        video = SimpleNamespace(get_components=lambda: SimpleNamespace(frame_rate=30))
        with patch.object(face, "original_file", return_value=None), self.assertRaisesRegex(ValueError, "24 fps"):
            face._source(video)
