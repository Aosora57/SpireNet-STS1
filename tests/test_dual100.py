from pathlib import Path
import tempfile, sys, unittest
from unittest.mock import patch
import torch
from spire1.packed_save import Writer


class TestDual100(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "Linux GPU guard")
    def test_per_device_cooldown(self):
        from scripts import gpu_job as job, dual_window as w

        cards = {"4": dict(index=4, pids={100}), "6": dict(index=6, pids={200})}
        after = {
            "4": dict(index=4, pids={100, 900}, free=13000),
            "6": dict(index=6, pids={200, 900, 33}, free=13000),
        }
        self.assertEqual(job.release_reasons(cards, after, 900), {6: "new_process"})
        after["6"]["free"] = 8500
        self.assertEqual(job.release_reasons(cards, after, 900), {6: "low_memory+new_process"})
        after["6"]["pids"].remove(33)
        self.assertEqual(job.release_reasons(cards, after, 900), {6: "low_memory"})
        window = object.__new__(w.Window)
        with tempfile.TemporaryDirectory() as folder, patch.object(w, "D", Path(folder)):
            with patch.object(w.time, "time", return_value=100):
                window.release({6: "low_memory"})
            state = {str(i): dict(index=i, pids=set(), load=6, free=18000) for i in [4, 5, 6]}
            with (
                patch.object(w.time, "time", return_value=699),
                patch.object(job, "status", return_value=state),
                patch.object(job.time, "sleep"),
                patch.object(window, "live", return_value=True),
            ):
                self.assertEqual(window.avoid(), {6})
                self.assertEqual(list(job.choose(2, window=window)), ["4", "5"])
                with self.assertRaises(SystemExit):
                    job.choose(2, fixed=(5, 6), window=window)
            with patch.object(w.time, "time", return_value=701):
                self.assertEqual(window.avoid(), set())

    def test_split(self):
        from spire1.async_pair import share_short
        import numpy as np

        for length in (0, 1, 2, 8, 16, 26, 32):
            blocks = np.arange(length * 256).reshape(length, 256)
            used, extra = share_short(blocks, 8192)
            self.assertLessEqual(extra.size, 2048)
            self.assertEqual(len(extra), min(8, max(0, length - 1)))
            np.testing.assert_array_equal(np.concatenate([extra, used]), blocks)

    def test_snapshot(self):
        model = torch.nn.Linear(4, 4)
        opt = torch.optim.AdamW(model.parameters())
        model(torch.ones(3, 4)).sum().backward()
        opt.step()
        base = model.weight.detach().clone()
        opt_step = opt.state[model.weight]["step"].item()
        state = dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            recent=[1, 2, 3],
            rng=torch.get_rng_state(),
        )
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            w = Writer(folder)
            w.submit("latest.pt", state)
            opt.step()
            state["recent"].append(4)
            w.close()
            ck = torch.load(folder / "latest.pt", weights_only=True, map_location="cpu", mmap=True)
            torch.testing.assert_close(ck["model"]["weight"], base, rtol=0, atol=0)
            self.assertEqual(ck["recent"], [1, 2, 3])
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            self.assertEqual(opt.state[model.weight]["step"].item(), opt_step)
            opt.step()
            self.assertEqual(opt.state[model.weight]["step"].item(), opt_step + 1)

    @unittest.skipIf(sys.platform == "win32", "Linux process and file locks")
    def test_window(self):
        from scripts import dual_window as w

        left, right = dict(index=4, pids={15}), dict(index=5, pids={16})
        o = object.__new__(w.Window)
        o.job = dict(scheduler=[4, 100, 2, 300])
        ids = {15: (100, 4, 999), 16: (100, 4, 998), 4: (100, 2, 300)}
        with (
            patch.object(o, "live", return_value=True),
            patch.object(w, "_identity", side_effect=ids.__getitem__),
            patch.object(w, "pair_reason", return_value=None),
        ):
            self.assertTrue(o.reason(left, right))
            ids[4] = (100, 2, 301)
            self.assertIsNone(o.reason(left, right))
            ids[4] = (100, 2, 300)
            ids[15] = (100, 5, 888)
            self.assertIsNone(o.reason(left, right))
            self.assertIsNone(o.reason(left, dict(index=5, pids={16, 17})))
        with patch.object(o, "live", return_value=False):
            self.assertIsNone(o.reason(left, right))

    @unittest.skipIf(sys.platform == "win32", "Linux scheduler")
    def test_continuation_scope(self):
        import json
        from scripts import dual_window as w

        o = object.__new__(w.Window)
        params = (
            "--async-pair --size 4m-ref --horizon 256 --envs 304 --updates 96 --run course4 "
            "--campaign --async --graphs --graph-step --bf16 --resume checkpoints/course4/latest.pt"
        ).split() + list(w.FLAGS["e"])
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(w, "D", Path(folder)),
            patch.object(w, "MARK", "dual100b"),
            patch.object(o, "live", return_value=True),
        ):
            (w.D / "start.json").write_text(json.dumps({"samples": 235_000_000}))
            o.job = dict(params=params, samples=235_000_000, phase="train")
            o.validate(2, params)
            for count in [1, 3]:
                with self.assertRaises(ValueError):
                    o.validate(count, params)
            for flag in ("--bf16-residual", "--fast-rollout", "--packed-save", "--graphs"):
                o.job["params"] = [p for p in params if p != flag]
                with self.assertRaises(ValueError):
                    o.validate(2, o.job["params"])
            o.job["params"] = params
            o.job["samples"] += 100_000_000
            with self.assertRaises(ValueError):
                o.validate(2, params)

    @unittest.skipIf(sys.platform == "win32", "Linux scheduler")
    def test_budget(self):
        from scripts.dual_window import next_slice, BUDGET

        samples = steps = 0
        while samples < BUDGET:
            n, k = next_slice(samples)
            self.assertIn(n, [303, 304])
            self.assertTrue(0 < k <= 96)
            for i in range(k):
                self.assertEqual(next_slice(samples + i * n * 256)[0], n)
            steps += k
            samples += k * n * 256
        self.assertEqual((steps, samples), (1285, 100000000))
        for value in (-1, 1234, BUDGET, BUDGET + 1):
            with self.assertRaises(ValueError):
                next_slice(value)
