"""CPU checks for MAGI-2. Run with python -m unittest inference.magi2.test_inference."""

import io
import json
import os
import shlex
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from safetensors.torch import save_file

from inference.magi2 import codecopsd_magi2 as plugin, generate
from inference.magi2.codecopsd_magi2 import filter_rows, wait_for_masks


class InferenceTest(unittest.TestCase):
    def setUp(self):
        self.args = [
            "--model", "base", "--prompt", "ref_1 and ref_2", "--reference", "motion.mp4",
            "--reference", "a photo.jpg", "--out", "example.mp4", "--dry-run",
        ]

    def test_modes_share_sampling_and_prompt_order(self):
        commands = []
        for flags in [["--mode", "baseline"], ["--mode", "compress", "--lora", "student.safetensors"]]:
            with redirect_stdout(io.StringIO()) as out:
                generate.main(self.args + flags)
            commands.append(shlex.split(out.getvalue().splitlines()[-1]))
        self.assertEqual(commands[0], commands[1])
        cmd = commands[0]
        groups = json.loads(cmd[cmd.index("--reference-groups") + 1])
        self.assertEqual(groups, [{"video_path": "motion.mp4"}, {"image_path": "a photo.jpg"}])
        for key, expected in [("--width", "896"), ("--height", "512"), ("--fps", "25"),
                              ("--num-frames", "122"), ("--num-inference-steps", "16"), ("--num-gpus", "8")]:
            self.assertEqual(cmd[cmd.index(key) + 1], expected)
        self.assertEqual(cmd[cmd.index("--enable-cache-dit") + 1], "false")

    def test_delivered_frames(self):
        for decoded in (49, 121, 125, 377):
            self.assertEqual(generate.delivered_frames(decoded), decoded + 1)
            self.assertEqual(generate.delivered_frames(decoded + 1), decoded + 1)
        for invalid in (-3, 0, 120, 123):
            with self.assertRaises(ValueError):
                generate.delivered_frames(invalid)

    def test_reference_rate(self):
        with redirect_stdout(io.StringIO()) as out:
            generate.main(self.args + ["--fps", "12.5", "--frames", "121"])
        cmd = shlex.split(out.getvalue().splitlines()[-1])
        self.assertEqual(json.loads(cmd[cmd.index("--target") + 1]), {"fps": 12.5})
        self.assertNotIn("--fps", cmd)
        self.assertEqual(cmd[cmd.index("--num-frames") + 1], "121")
        with self.assertRaises(ValueError):
            generate.delivered_frames(122, 12.5)

    def test_eval_pair(self):
        args = self.args + ["--dmd2", "v3.safetensors", "--width", "864", "--height", "480",
                            "--fps", "12.5", "--frames", "121", "--square-images"]
        commands = []
        for flags in [[], ["--mode", "compress", "--lora", "r128.safetensors"]]:
            with redirect_stdout(io.StringIO()) as log:
                generate.main(args + flags)
            cmd = shlex.split(log.getvalue().splitlines()[-1])
            self.assertEqual(Path(cmd[2]).name, "eval_size.py")
            self.assertEqual(cmd[cmd.index("--num-inference-steps") + 1], "6")
            commands.append(cmd)
        self.assertEqual(commands[0], commands[1])
        self.assertIn("70.0%", log.getvalue())

    def test_square_evaluation_padding(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "subject.png"
            Image.new("RGB", (100, 200), "white").save(path)
            groups = [generate.reference(Path("motion.mp4")), generate.reference(path)]
            prepared = generate.square_images(groups, root)
            self.assertEqual(prepared[0], groups[0])
            with Image.open(prepared[1]["image_path"]) as rgb:
                self.assertEqual(rgb.size, (1024, 1024))
                self.assertEqual(rgb.getpixel((0, 512)), (0, 0, 0))
                self.assertEqual(rgb.getpixel((512, 512)), (255, 255, 255))
            with Image.open(path) as src:
                self.assertEqual(src.size, (100, 200))

    def test_invalid_combinations(self):
        for flags in [["--mode", "compress"], ["--lora", "student.safetensors"], ["--frames", "123"],
                      ["--video-drop", "0.70"], ["--mode", "compress", "--lora", "s.safetensors", "--video-drop", "1"],
                      ["--mode", "compress", "--lora", "latest.pt"], ["--dmd2", "latest.pt"]]:
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                generate.main(self.args + flags)

    def test_student_requires_all_workers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("base", "text_encoder", "vae", "ear_vae", "turbo_vae"):
                (root / name).mkdir()
            ref, adapter, output = root / "subject.jpg", root / "lora.safetensors", root / "out.mp4"
            (root / "python").touch()
            ref.touch()
            adapter.touch()
            args = ["--mode", "compress", "--model", str(root), "--reference", str(ref), "--prompt",
                    "ref_1", "--lora", str(adapter), "--codec-python", str(root / "python"), "--out", str(output)]

            codec_started, model_started = threading.Event(), threading.Event()

            def prepare(groups, python, run, video_drop):
                self.assertEqual(video_drop, 0.70)
                codec_started.set()
                self.assertTrue(model_started.wait(3))

            def launch(command, env, check):
                model_started.set()
                self.assertTrue(codec_started.wait(3))
                run = Path(env["CODECOPSD_MAGI2_RUN"])
                wait_for_masks(run, 3)
                for rank in range(workers):
                    (run / f"v01_applied_{rank}").touch()
                Path(command[command.index("--output-file-path") + 1]).write_bytes(b"stub")

            args.extend(["--video-drop", "0.70"])
            with patch("importlib.metadata.entry_points", return_value=[True]), \
                    patch("inference.magi2.generate.prepare_masks", side_effect=prepare), \
                    patch("inference.magi2.generate.subprocess.run", side_effect=launch):
                workers = 7
                with self.assertRaisesRegex(RuntimeError, "confirmation"):
                    generate.main(args)
                self.assertFalse(output.exists())
                workers = 8
                with redirect_stdout(io.StringIO()):
                    generate.main(args)
                self.assertEqual(output.read_bytes(), b"stub")

    def test_no_partial_masks_on_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(TimeoutError):
                wait_for_masks(root, 0)
            with patch("inference.magi2.generate.prepare_masks", side_effect=ValueError("bad frame")):
                with self.assertRaisesRegex(ValueError, "bad frame"):
                    generate.publish_masks([], None, root, 0.66)
            self.assertFalse((root / "masks.ready").exists())
            with self.assertRaisesRegex(RuntimeError, "codec failed"):
                wait_for_masks(root, 0)

    def test_token_positions_and_audio(self):
        rows = [(tag, torch.arange(n), torch.arange(n) + 10) for tag, n in [("a", 3), ("v", 2), ("v", 4)]]
        cond = {"ref_audios": [None], "ref_images": [torch.zeros(1, 1, 1, 2)], "ref_videos": [torch.zeros(1, 2, 1, 2)]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.save(root / "image_000.npy", np.array([[[False, True]]]))
            np.save(root / "video_001.npy", np.array([[[True, False]], [[False, True]]]))
            result = filter_rows(iter(rows), cond, root)
            self.assertIs(result[0], rows[0])
            self.assertEqual(result[1][1].tolist(), [1])
            self.assertEqual(result[2][1].tolist(), [0, 3])
            self.assertEqual(result[2][2].tolist(), [10, 13])
            for bad in (np.ones((2, 1, 1), bool), np.zeros((1, 1, 2), bool)):
                np.save(root / "image_000.npy", bad)
                with self.assertRaises(ValueError):
                    filter_rows(rows, cond, root)


class AdapterTest(unittest.TestCase):
    """Use real safetensors and BF16 arithmetic with reduced feature dimensions on CPU."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = SimpleNamespace(blocks={})
        for i in plugin.LAYERS:
            layers = {}
            for name in plugin.EXPANDED:
                rows = 6 if name in plugin.VIDEO else 2
                layers[name] = SimpleNamespace(weight=torch.ones(rows, 3, dtype=torch.bfloat16),
                                               clear_quant_cache=Mock())
            self.model.blocks[i] = SimpleNamespace(get_submodule=layers.__getitem__,
                                                   attention=SimpleNamespace(_set_qkv_q_grouped=Mock()))

    def adapter(self, rank, invalid=None):
        # Two updates of 1/256 are each half a BF16 ULP at 1.0.
        # Rounding twice would lose both. The correct combined value is 1 + 1/128.
        if rank == 32:
            meta = dict(version="v3", gen_step="42", lora_rank="32", lora_alpha="32")
        elif rank == 64:
            meta = dict(rank="64", alpha="32")
        else:
            meta = dict(rank="128", alpha="128", layout="magi2_visual_444_v1", update="1000")
        state = {}
        for i in plugin.LAYERS:
            for name in (plugin.EXPANDED if rank == 128 else plugin.TARGETS):
                prefix = f"block.layers.{i}.{name}.lora_"
                state[prefix + "A"] = torch.ones(rank, 3)
                small = rank == 32 or (rank == 128 and name in plugin.TARGETS)
                state[prefix + "B"] = torch.full((2, rank), (1 / 256 if small else 1) / rank)
        if invalid == "layout":
            meta["layout"] = "wrong"
        if invalid == "shape":
            state[prefix + "B"] = torch.ones(3, rank)
        if invalid == "missing":
            del state[prefix + "A"]
        if invalid == "nan":
            state[prefix + "A"][0, 0] = float("nan")
        path = self.root / f"{rank}.safetensors"
        save_file(state, str(path), metadata=meta)
        return path

    def test_stacked_visual_adapter(self):
        codec, dmd = self.adapter(128), self.adapter(32)
        plugin.merge(self.model, codec, dmd)
        for block in self.model.blocks.values():
            block.attention._set_qkv_q_grouped.assert_called_once_with(False)
            for name in plugin.EXPANDED:
                layer = block.get_submodule(name)
                layer.clear_quant_cache.assert_called_once()
                expected = 1 + 1 / 128 if name in plugin.TARGETS else 2
                self.assertTrue((layer.weight[:2] == expected).all())
                if name in plugin.VIDEO:
                    self.assertTrue((layer.weight[2:] == 1).all())
        with self.assertRaises(RuntimeError):
            plugin.merge(self.model, codec)

    def test_legacy_alpha(self):
        plugin.merge(self.model, self.adapter(64))
        block = self.model.blocks[2]
        for name in plugin.EXPANDED:
            self.assertTrue((block.get_submodule(name).weight == (1.5 if name in plugin.TARGETS else 1)).all())

    def test_visual_adapter_alone(self):
        plugin.merge(self.model, self.adapter(128))
        block = self.model.blocks[37]
        self.assertTrue((block.get_submodule("mlp.merge_linear").weight == 2).all())
        self.assertFalse(self.model._dmd_loaded)

    def test_dmd2_teacher_bypasses_masks(self):
        env = {"CODECOPSD_MAGI2_RUN": str(self.root), "CODECOPSD_MAGI2_DMD2": str(self.adapter(32))}
        with patch.dict(os.environ, env, clear=True), patch("torch.distributed.get_rank", return_value=0), \
                patch.object(plugin, "wait_for_masks", side_effect=AssertionError("unexpected mask read")):
            plugin.after_load(None, None, self.model, SimpleNamespace(expert_fmt="gptq_int4"), None)
            references = iter([1, 2])
            self.assertIs(plugin.after_rows(references, {}, 7, 1), references)
            self.assertTrue((self.root / "v01_applied_0").is_file())
            self.assertTrue(self.model._dmd_loaded)
            self.assertFalse(self.model._codecopsd_merged)

    def test_preflight_before_mutation(self):
        for invalid in ("layout", "shape", "missing"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                plugin.merge(self.model, self.adapter(128, invalid), self.adapter(32))
        self.model.blocks[2].attention._set_qkv_q_grouped.assert_not_called()

    def test_finite_guard(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            plugin.merge(self.model, self.adapter(128, "nan"))
