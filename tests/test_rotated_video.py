"""Phone clips with a rotation tag must reach Tela the way a player shows them."""
from fractions import Fraction
from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from _comfy_stubs import load_plugin_module

try:
    import av
except ImportError as error:
    raise unittest.SkipTest("Requires PyAV") from error

media = load_plugin_module("cli_media")
nodes = load_plugin_module("nodes")
viggle = load_plugin_module("viggle_node")
refvsr = load_plugin_module("refvsr_node")
upscaler = load_plugin_module("upscaler")
create_refmod = load_plugin_module("create_refmod")
canvas = load_plugin_module("h3_canvas")
face = load_plugin_module("face_detection")
from comfy_api.latest import InputImpl

RATE = Fraction(30000, 1001)
FRAMES = 6
# A clip stores 64x32 pixels: quarters A and B above C and D. The tag holds the entries a, b, c and d
# of the display matrix. The letters name the quarters a viewer sees, line by line.
KEPT = {"0 degrees": ((1, 0, 0, 1), "ABCD"), "180 degrees": ((-1, 0, 0, -1), "DCBA"),
        "mirrored": ((-1, 0, 0, 1), "BADC")}
TURNED = {"90 degrees": ((0, -1, 1, 0), "BDAC"), "270 degrees": ((0, 1, -1, 0), "CADB"),
          "90 degrees, mirrored": ((0, -1, -1, 0), "DBCA"), "270 degrees, mirrored": ((0, 1, 1, 0), "ACBD")}


def red(quarter, number):
    """The red of a quarter. A gets brighter in every frame, which shows lost and swapped frames."""
    return 40 * number if quarter == "A" else {"B": 85, "C": 170, "D": 255}[quarter]


def corners(pixels):
    """The red from each quarter of a picture, line by line."""
    height, width = pixels.shape[:2]
    return [int(pixels[y, x, 0]) for y in (height // 4, height * 3 // 4) for x in (width // 4, width * 3 // 4)]


def stored_frames():
    frames = np.empty((FRAMES, 32, 64, 3), np.uint8)
    for number, pixels in enumerate(frames):
        for quarter, area in zip("ABCD", (np.s_[:16, :32], np.s_[:16, 32:], np.s_[16:, :32], np.s_[16:, 32:])):
            pixels[area] = red(quarter, number), 128, 128
    return frames


def tag(path, matrix):
    """Rewrite the display matrix in the header of the first track, which holds the picture."""
    data = bytearray(path.read_bytes())
    a, b, c, d = (value << 16 for value in matrix)
    struct.pack_into(">9i", data, data.index(b"tkhd") + 44, a, b, 0, c, d, 0, 0, 0, 1 << 30)
    path.write_bytes(data)
    return path


def write_clip(path, matrix=(1, 0, 0, 1), sound=True, rate=RATE, count=FRAMES, starts=None, silence=0):
    """`starts` sets the frame times one by one, in units of 1/120 second. The sound starts after `silence` samples."""
    with av.open(str(path), "w") as clip:
        video = clip.add_stream("mpeg4", rate=rate)
        encoder = video.codec_context
        encoder.width, encoder.height, encoder.pix_fmt = 64, 32, "yuv420p"
        if starts:
            encoder.time_base = Fraction(1, 120)
        tone = clip.add_stream("aac", rate=48000) if sound else None
        for number, pixels in enumerate(stored_frames()[:count]):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            if starts:
                frame.pts, frame.time_base = starts[number], Fraction(1, 120)
            clip.mux(video.encode(frame))
        clip.mux(video.encode())
        if sound:
            wave = np.sin(np.arange(9600, dtype=np.float32) / 20) / 2
            frame = av.AudioFrame.from_ndarray(np.stack([wave, -wave]), format="fltp", layout="stereo")
            frame.sample_rate, frame.pts, frame.time_base = 48000, silence, Fraction(1, 48000)
            clip.mux(tone.encode(frame))
            clip.mux(tone.encode())
    return tag(path, matrix)


def write_jpeg_clip(path, orientation, tagged=FRAMES):
    """JPEG frames, the first of which carry their orientation as EXIF, like a photo. The clip itself has no rotation tag."""
    with av.open(str(path), "w") as clip:
        video = clip.add_stream("mjpeg", rate=24)
        encoder = video.codec_context
        encoder.width, encoder.height, encoder.pix_fmt = 64, 32, "yuvj444p"
        for number, pixels in enumerate(stored_frames()):
            exif = Image.Exif()
            exif[0x0112] = orientation if number < tagged else 1
            data = BytesIO()
            Image.fromarray(pixels).save(data, "JPEG", quality=95, subsampling=0, exif=exif)
            packet = av.Packet(data.getvalue())
            packet.stream, packet.time_base, packet.pts, packet.dts = video, Fraction(1, 24), number, number
            clip.mux(packet)
    return path


def read_stored(path):
    """Frames as they are stored, their rotation tags, the rate and the sound."""
    with av.open(str(path)) as clip:
        frames = list(clip.decode(video=0))
        rate = clip.streams.video[0].average_rate
    with av.open(str(path)) as clip:
        sound = [frame.to_ndarray() for frame in clip.decode(audio=0)] if clip.streams.audio else []
    return ([frame.to_ndarray(format="rgb24") for frame in frames], {frame.rotation for frame in frames}, rate,
            np.concatenate([part if part.shape[0] == 2 else part.reshape(-1, 2).T for part in sound], axis=1) if sound else None)


class ComfyVideo:
    """What the nodes use of ComfyUI's VideoFromFile. A turned clip reports its stored size there as well."""

    def __init__(self, path):
        self.path = Path(path)

    def get_active_trim_window(self):
        return (0, 0)

    def get_active_crop_rect(self):
        return None

    def get_stream_source(self):
        return str(self.path)

    def get_dimensions(self):
        height, width = read_stored(self.path)[0][0].shape[:2]
        return width, height

    def save_to(self, path, **_options):
        shutil.copyfile(self.path, path)


class RotatedClipCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mie-tela-rotated-"))).resolve()
        self.work = self.root / "work"
        self.work.mkdir()

    def assert_shows(self, frames, quarters, count=FRAMES):
        self.assertEqual(len(frames), count)
        for number, pixels in enumerate(frames):
            # H3 Canvas repeats the last frame of a clip that it pads.
            wanted = [red(quarter, min(number, FRAMES - 1)) for quarter in quarters]
            np.testing.assert_allclose(corners(pixels), wanted, atol=8)


class UprightClipTests(RotatedClipCase):
    def test_turned_clip_is_stored_upright_with_its_sound_and_rate(self):
        for name, (matrix, shown) in TURNED.items():
            with self.subTest(name):
                clip = write_clip(self.root / "phone.mp4", matrix)
                copy = media.upright_clip(clip, self.work)
                self.assertEqual(copy, self.work / "upright.mkv")
                frames, rotations, rate, sound = read_stored(copy)
                self.assertEqual((frames[0].shape, rotations, rate), ((64, 32, 3), {0}, RATE))
                self.assert_shows(frames, shown)
                np.testing.assert_allclose(sound, read_stored(clip)[3], atol=1e-6)

    def test_turned_clip_without_sound(self):
        copy = media.upright_clip(write_clip(self.root / "phone.mp4", (0, 1, -1, 0), sound=False), self.work)
        frames, _, _, sound = read_stored(copy)
        self.assert_shows(frames, "CADB")
        self.assertIsNone(sound)

    def test_frames_with_exif(self):
        # PyAV 18 has no name for EXIF and refuses all side data of such a frame, also the display matrix.
        for orientation, name in ((6, "270 degrees"), (8, "90 degrees")):
            with self.subTest(name):
                copy = media.upright_clip(write_jpeg_clip(self.root / "camera.mov", orientation), self.work)
                frames, rotations, *_ = read_stored(copy)
                self.assertEqual((frames[0].shape, rotations), ((64, 32, 3), {0}))
                self.assert_shows(frames, TURNED[name][1])

    def test_rotation_replaces_side_data_that_pyav_refuses(self):
        class Frame(SimpleNamespace):
            @property
            def side_data(self):
                raise ValueError("31 is not a valid Type")

        tags = {90: (0, -1, 1, 0), -90: (0, 1, -1, 0), 180: (-1, 0, 0, -1), -180: (-1, 0, 0, -1)}
        for rotation, (a, b, c, d) in tags.items():
            with self.subTest(rotation=rotation):
                matrix = struct.pack("9i", a, b, 0, c, d, 0, 0, 0, 1)
                named = SimpleNamespace(rotation=rotation, side_data={"DISPLAYMATRIX": matrix})
                self.assertEqual(media.shown_turn(Frame(rotation=rotation)), media.shown_turn(named))

    def test_sound_keeps_its_distance_to_the_picture(self):
        # Trimming a clip without encoding it leaves tracks that start at different times.
        def times(path):
            with av.open(str(path)) as clip:
                picture = next(clip.decode(video=0)).time
            with av.open(str(path)) as clip:
                return picture, next(clip.decode(audio=0)).time

        for name, options in {"picture first": {"silence": 4800}, "sound first": {"starts": range(12, 36, 4)}}.items():
            with self.subTest(name):
                clip = write_clip(self.root / "phone.mp4", (0, 1, -1, 0), **options)
                copy = media.upright_clip(clip, self.work)
                self.assert_shows(read_stored(copy)[0], "CADB")
                (picture, sound), (start, first) = times(clip), times(copy)
                self.assertGreater(abs(picture - sound), 0.05)
                self.assertEqual(start, 0)
                wave, heard = read_stored(clip)[3], read_stored(copy)[3]
                lost = wave.shape[1] - heard.shape[1]  # Whole frames of sound from before the first picture.
                self.assertAlmostEqual(first, sound + lost / 48000 - picture, delta=0.001)
                np.testing.assert_allclose(heard, wave[:, lost:], atol=1e-6)

    def test_other_clips_keep_their_own_file(self):
        for name, (matrix, _) in KEPT.items():
            with self.subTest(name):
                clip = write_clip(self.root / "phone.mp4", matrix)
                self.assertIs(media.upright_clip(clip, self.work), clip)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_files_that_pyav_cannot_read_are_left_to_tela(self):
        clip = write_clip(self.root / "phone.mp4", (0, 1, -1, 0)).read_bytes()
        for name, data in {"empty": b"", "text": b"not a video", "cut off": clip[:len(clip) // 2],
                           "unknown codec": clip.replace(b"mp4v", b"zzzz").replace(b"esds", b"zzzz")}.items():
            with self.subTest(name):
                broken = self.root / "broken.mp4"
                broken.write_bytes(data)
                if name == "unknown codec":  # PyAV opens this file but has no decoder for it.
                    self.assertIs(media.upright_clip(broken, self.work), broken)
                    continue
                with self.assertLogs(media.logger, "WARNING") as log:
                    self.assertIs(media.upright_clip(broken, self.work), broken)
                self.assertIn("broken.mp4", log.output[0])
        sound = self.root / "sound.wav"
        with av.open(str(sound), "w") as container:
            stream = container.add_stream("pcm_s16le", rate=8000)
            frame = av.AudioFrame.from_ndarray(np.zeros((1, 800), np.int16), format="s16", layout="mono")
            frame.sample_rate = 8000
            container.mux(stream.encode(frame))
        with self.assertLogs(media.logger, "WARNING"):
            self.assertIs(media.upright_clip(sound, self.work), sound)

    def test_damaged_sound_does_not_stop_the_copy(self):
        clip = write_clip(self.root / "phone.mp4", (0, 1, -1, 0))
        with av.open(str(clip)) as container:
            packets = [(packet.pos, packet.size) for packet in container.demux(audio=0) if packet.size]
        data = bytearray(clip.read_bytes())
        start, size = packets[len(packets) // 2]
        data[start:start + size] = b"\xff" * size
        clip.write_bytes(data)
        self.assert_shows(read_stored(media.upright_clip(clip, self.work))[0], "CADB")

    def test_copy_can_be_cancelled(self):
        clip = write_clip(self.root / "phone.mp4", (0, 1, -1, 0))
        with patch.object(media.model_management, "throw_exception_if_processing_interrupted",
                          side_effect=InterruptedError), self.assertRaises(InterruptedError):
            media.upright_clip(clip, self.work)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg")
class TelaReadingTests(RotatedClipCase):
    """The same programs, options and pairing of size and bytes as Tela's native/src/engine/media.cpp."""

    @staticmethod
    def run_tool(*args, **options):
        return subprocess.run([str(arg) for arg in args], check=True, capture_output=True, **options).stdout

    def write_clip(self, matrix, rate=RATE, count=FRAMES):
        path = self.root / "phone.mp4"
        # Nine whole AAC frames of sound. FFmpeg before 9 keeps the silence that fills up an incomplete last one.
        self.run_tool("ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "64x32",
                      "-framerate", rate, "-i", "-", "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=0.192",
                      "-pix_fmt", "yuv420p", path, input=stored_frames()[:count].tobytes())
        return tag(path, matrix)

    def read(self, path):
        probe = json.loads(self.run_tool("ffprobe", "-v", "error", "-show_entries",
                                         "stream=codec_type,width,height,avg_frame_rate,sample_rate", "-of", "json", path))
        streams = {stream["codec_type"]: stream for stream in probe["streams"]}
        video, sound = streams["video"], streams.get("audio")
        ffmpeg = ("ffmpeg", "-v", "error", "-nostdin", "-i", path)
        frames = np.frombuffer(self.run_tool(*ffmpeg, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"), np.uint8)
        frames = frames.reshape(-1, video["height"], video["width"], 3)
        rate = Fraction(video["avg_frame_rate"])
        if not sound:
            return frames, rate, None, None
        samples = np.frombuffer(self.run_tool(*ffmpeg, "-vn", "-ac", "2", "-f", "f32le", "-"), np.float32)
        return frames, rate, int(sound["sample_rate"]), samples

    def test_tela_reads_upright_frames(self):
        for name, (matrix, shown) in {**KEPT, **TURNED}.items():
            with self.subTest(name), patch.object(InputImpl, "VideoFromFile", ComfyVideo):
                clip = self.write_clip(matrix)
                source = media.upright_video_source(ComfyVideo(clip), self.work)
                own_frames, own_rate, own_hz, own_sound = self.read(clip)
                frames, rate, hz, sound = self.read(source)
                self.assert_shows(frames, shown)
                self.assertEqual((rate, hz), (own_rate, own_hz))
                np.testing.assert_allclose(sound, own_sound, atol=1e-6)
                if name in KEPT:
                    self.assertEqual(source, clip)
                else:
                    self.assertEqual(frames.shape[1:3], (64, 32))
                    with self.assertRaises(AssertionError, msg="Tela now reads turned clips by itself."):
                        self.assert_shows(own_frames, shown)

    def test_tela_reads_upright_canvas(self):
        for name, (matrix, shown) in {**KEPT, **TURNED}.items():
            for count in (5, FRAMES):  # The longer clip is padded to 22 frames.
                with self.subTest(name, count=count), patch.object(InputImpl, "VideoFromFile", ComfyVideo):
                    edit = canvas.TelaH3Canvas.execute(ComfyVideo(self.write_clip(matrix, 24, count)),
                                                       frame_policy=canvas.PAD).args[0]
                    frames, rate, *_ = self.read(self.work / edit.options(self.work)["canvas"])
                    self.assertEqual((*frames.shape[2:0:-1], len(frames), rate), (*edit.size, 24))
                    self.assert_shows(frames, shown, edit.size[2])


MODEL = dict(checkpoint="c", text_encoder="te", video_vae="v", audio_vae="a")
# Module, the function that starts Tela, the option that carries the clip, and the node.
NODES = {
    "Viggle Remake": (viggle, "run_cli", "--ref", lambda video: viggle.TelaViggleRemake.execute(
        video, "c", "te", "v", "a", "swap", "prompt", 0, 42, "", "", "auto", size_mode="Match Source")),
    "RefVSR Video": (refvsr, "run_cli", "--canvas", lambda video: refvsr.TelaRefVSRVideo.execute(
        MODEL, refvsr.TelaRefVSRSettings.execute("up.safetensors").args[0], video, "prompt", 42)),
    "Video Upscaler": (upscaler, "run_cli", "-i", lambda video: upscaler.TelaVideoUpscaler.execute(
        video, upscaler="up", decoder="v", scale="2", family={"family": "RelayVSR", "detail": 0, "batch": 5})),
    "Create RefMod": (create_refmod, "run_output_process", "--ref", lambda video: create_refmod.TelaCreateRefMod.execute(
        "motion", video_vae="v", reference_video=video)),
    "Render": (nodes, "run_render", "--guide", lambda video: nodes.TelaRender.execute(
        "c", "Ref2VA", "prompt", 640, 352, 73, 8, 42, "none", 1., "lcm", 12., "generate", "auto", reference_video=video)),
}


class NodeTests(RotatedClipCase):
    def render(self, name, clip):
        """The command without its program, and the clip in it."""
        module, start, option, execute = NODES[name]
        seen = []

        def tela(*args, **_options):
            command = args[1] if start == "run_cli" else args[0][1:]
            path = Path(command[command.index(option) + 1].removesuffix(":1mp"))
            seen.append((command, path, *read_stored(self.root / path)[:2]))
            return self.root / "result.mp4"

        with (patch.object(InputImpl, "VideoFromFile", ComfyVideo),
              patch.object(module, start, side_effect=tela),
              patch.object(module, "allocate_comfy_task_directory", return_value=self.root),
              patch.object(module, "find_executable", return_value=Path("tela"), create=True),
              patch.object(module, "find_weight", side_effect=lambda _category, weight: Path(weight), create=True),
              patch.object(module, "resolve_upscaler", side_effect=lambda selection, *_: selection, create=True),
              patch.object(module, "prepare_vram_for_subprocess", create=True),
              patch.object(module, "tela_subprocess_env", return_value={}, create=True),
              patch.object(module, "publish_refmod", return_value=self.root / "motion.safetensors", create=True)):
            execute(ComfyVideo(clip))
        (result,) = seen
        return result

    def test_nodes_send_turned_clips_upright(self):
        for name in NODES:
            for angle, (matrix, shown) in TURNED.items():
                with self.subTest(name, angle=angle):
                    command, path, frames, rotations = self.render(name, write_clip(self.root / "phone.mp4", matrix))
                    self.assertFalse((self.root / path).exists(), "The copy has to be deleted after the run.")
                    self.assertEqual((frames[0].shape, rotations), ((64, 32, 3), {0}))
                    self.assert_shows(frames, shown)
                    if name == "Viggle Remake":
                        self.assertEqual(command[command.index("--size") + 1], "32x64")

    def test_viggle_checks_size_and_weights_before_it_writes_a_clip(self):
        for width, error in ((1000, "multiples of 32"), (960, "weight is missing")):
            with (self.subTest(error), patch.object(viggle, "upright_video_source") as copy,
                  patch.object(viggle, "allocate_comfy_task_directory", return_value=self.root),
                  patch.object(viggle, "weight_path", side_effect=ValueError("weight is missing"))):
                with self.assertRaisesRegex(ValueError, error):
                    viggle.TelaViggleRemake.execute(None, "c", "te", "v", "a", "swap", "prompt", 0, 42, "", "", "auto",
                                                    size_mode="Custom", width=width)
                copy.assert_not_called()

    def test_nodes_send_other_clips_as_they_are(self):
        for name in NODES:
            for angle, (matrix, _) in KEPT.items():
                with self.subTest(name, angle=angle):
                    clip = write_clip(self.root / "phone.mp4", matrix)
                    command, path, frames, _ = self.render(name, clip)
                    if name == "Render":  # This node always sends the copy that ComfyUI writes for it.
                        self.assertEqual(path.name, "guide.mp4")
                    else:
                        self.assertEqual(path, clip)
                    self.assert_shows(frames, "ABCD")
                    if name == "Viggle Remake":
                        self.assertEqual(command[command.index("--size") + 1], "64x32")


class CanvasTests(RotatedClipCase):
    """H3 Canvas takes 5 + 17n frames at 24 fps. The mask is drawn on the frames that ComfyUI shows."""

    def canvas(self, clip, **settings):
        with patch.object(InputImpl, "VideoFromFile", ComfyVideo):
            return canvas.TelaH3Canvas.execute(ComfyVideo(clip), **settings).args[0]

    def test_turned_clip_and_its_mask_are_sent_as_shown(self):
        for name, (matrix, shown) in TURNED.items():
            with self.subTest(name):
                clip = write_clip(self.root / "竖屏.mp4", matrix, rate=24, count=5)
                white = [255 * (quarter == "D") for quarter in shown]
                mask = torch.tensor(white).reshape(2, 2).repeat_interleave(32, 0).repeat_interleave(16, 1) / 255
                edit = self.canvas(clip, mask=mask.expand(5, -1, -1), facefix=True)
                sent = edit.options(self.work)
                self.assertTrue(sent["canvas"].isascii())
                frames, rotations, rate, sound = read_stored(self.work / sent["canvas"])
                self.assertEqual((edit.size, frames[0].shape, rotations, rate), ((32, 64, 5), (64, 32, 3), {0}, 24))
                self.assert_shows(frames, shown, 5)
                self.assertIsNotNone(sound)
                self.assertEqual([corners(pixels) for pixels in read_stored(self.work / sent["mask"])[0]], [white] * 5)
                self.assertNotEqual(edit.options(self.work)["canvas"], sent["canvas"])  # Every render has its own names.
                with self.assertRaisesRegex(ValueError, "32×64 mask"):
                    self.canvas(clip, mask=torch.zeros(32, 64))

    def test_other_clips_keep_their_own_file(self):
        for name, (matrix, _) in KEPT.items():
            with self.subTest(name):
                clip = write_clip(self.root / "phone.mp4", matrix, rate=24, count=5)
                edit = self.canvas(clip, mask=torch.zeros(32, 64))
                self.assertEqual((edit.size, edit.options(self.work)["canvas"]), ((64, 32, 5), str(clip)))

    def test_a_name_outside_ascii_is_copied(self):
        clip = write_clip(self.root / "横屏.mp4", rate=24, count=5)
        name = self.canvas(clip).options(self.work)["canvas"]
        self.assertTrue(name.isascii())
        self.assertEqual((self.work / name).read_bytes(), clip.read_bytes())

    def test_padded_clips_are_sent_as_shown(self):
        for name, (matrix, shown) in {**KEPT, **TURNED}.items():
            with self.subTest(name):
                edit = self.canvas(write_clip(self.root / "phone.mp4", matrix, rate=24), frame_policy=canvas.PAD)
                frames, rotations, *_ = read_stored(self.work / edit.options(self.work)["canvas"])
                self.assertEqual((edit.valid, rotations), (FRAMES, {0}))
                self.assert_shows(frames, shown, 22)

    def test_padded_clip_with_exif_is_sent_as_shown(self):
        edit = self.canvas(write_jpeg_clip(self.root / "camera.mov", 3), frame_policy=canvas.PAD)
        self.assert_shows(read_stored(self.work / edit.options(self.work)["canvas"])[0], KEPT["180 degrees"][1], 22)

    def test_uneven_frame_times_are_refused(self):
        # The upright copy numbers its frames anew, so the original has to be checked.
        for name, (matrix, _) in {**KEPT, **TURNED}.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "constant 24 fps and a fixed size"):
                self.canvas(write_clip(self.root / "phone.mp4", matrix, rate=24, count=5, starts=(0, 4, 10, 15, 20)))

    def test_first_frame_speaks_for_the_clip(self):
        # PyAV reports the tag of some H.264 clips for the first frame only. This clip has it only there.
        edit = self.canvas(write_jpeg_clip(self.root / "camera.mov", 6, tagged=1), frame_policy=canvas.PAD)
        self.assertEqual(edit.size, (32, 64, 22))
        self.assert_shows(read_stored(self.work / edit.options(self.work)["canvas"])[0], TURNED["270 degrees"][1], 22)

    def test_side_data_is_left_alone_without_a_rotation(self):
        # PyAV 18 crashes on the colour profile of a PNG clip.
        self.assertEqual(media.shown_turn(SimpleNamespace(rotation=0)), (False, False, False))


class FaceTests(RotatedClipCase):
    """Tela Face Detection makes the mask for H3 Canvas from the same file, and Tela Face Blend reads it once more."""

    def test_detector_mask_canvas_and_blend_share_the_shown_picture(self):
        for name, (matrix, shown) in {**KEPT, **TURNED}.items():
            for count in (5, FRAMES):  # Canvas pads the longer clip to 22 frames.
                with self.subTest(name, count=count), patch.object(InputImpl, "VideoFromFile", ComfyVideo):
                    video = ComfyVideo(write_clip(self.root / "phone.mp4", matrix, rate=24, count=count))
                    seen = []

                    def detect(images, *_options):  # The face is quarter D, the brightest one.
                        seen.append(images[0].mul(255).numpy())
                        rows, columns = np.nonzero(seen[-1][..., 0] > 212)
                        box = columns.min(), rows.min(), columns.max() + 1, rows.max() + 1
                        return None, [SimpleNamespace(bbox=box, confidence=0.9)]

                    detector = SimpleNamespace(detect=detect)
                    mask, found, _, track = face.TelaFaceDetection.execute(video, detector, min_face=8).args
                    self.assertTrue(found)
                    self.assert_shows(seen, shown, count)
                    white = [255 * (quarter == "D") for quarter in shown]
                    edit = canvas.TelaH3Canvas.execute(video, mask=mask, frame_policy=canvas.PAD).args[0]
                    sent = read_stored(self.work / edit.options(self.work)["mask"])[0]
                    self.assertEqual([corners(pixels) for pixels in sent], [white] * edit.size[2])
                    height, width = track.size
                    self.assertEqual((width, height, count), (*edit.size[:2], edit.valid))
                    # A white protection mask keeps the original picture everywhere.
                    track = face.TelaFaceDetection.execute(video, detector, min_face=8, protect=torch.ones(height, width)).args[3]
                    kept = face.TelaFaceBlend.execute(track, torch.zeros(count, height, width, 3)).args[0]
                    self.assert_shows(kept.mul(255).numpy(), shown, count)


if __name__ == "__main__":
    unittest.main()
