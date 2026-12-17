import hashlib, os, tempfile, unittest, contextlib, io
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import torch
from scripts import course_watch as watch
from spire1 import devices
from spire1.course import Course, mix, slots
from spire1.fast import fits
from spire1.model import Spire1
from spire1.train import Actor


def record(i, wins=120, focus=True):
    return dict(
        panel=i,
        n=512,
        step=i * 3,
        samples=i * 233472,
        active_s=(i - 1) * 1800.0,
        version=watch.PANEL_VERSION,
        focus=focus,
        dev={"10": dict(wins=wins, cuts=0, floor=35)},
        sha256=hashlib.sha256(bytes([i])).hexdigest(),
    )


class TestCourse(unittest.TestCase):
    def test_visibility(self):
        self.assertEqual(devices.ALLOWED, (4, 5, 6))
        self.assertEqual(devices.MAX_CARDS, 2)
        with patch.object(devices, "query", return_value=[[str(i), "gpu" + str(i)] for i in range(8)]):
            for spec in [
                "gpu2",
                "gpu4,gpu1",
                "gpu7,gpu5",
                "gpu0,gpu6",
                "gpu3,gpu3",
                "gpu4,gpu4",
                "gpu4,gpu5,gpu7",
                "gpu4,gpu5,gpu6",
                "0,1",
                "gpu0,gpu1,gpu7",
            ]:
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=spec), self.assertRaises(RuntimeError):
                    devices.verify_training_visibility(len(spec.split(",")))
            for raw in ("gpu4", "gpu6,gpu5"):
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=raw):
                    devices.verify_training_visibility(len(raw.split(",")))

    def test_mix_and_resume(self):
        self.assertEqual(slots(mix(0), 100), {0: 40, 1: 30, 2: 20, 10: 10})
        for i in range(11):
            self.assertEqual(sum(slots(mix(i), 304).values()), 304)
        c = Course()
        e = [dict(won=i < 30, truncated=False, ascension=2) for i in range(200)]
        self.assertFalse(c.ingest(e, 1199, 1))
        self.assertTrue(c.ingest([], 1200, 2))
        self.assertEqual(c.level, 2)
        c = Course(c.state())
        self.assertEqual(c.level, 2)
        self.assertTrue(c.ingest([dict(r, ascension=10) for r in e], 2400, 3))
        self.assertEqual(c.weights(), {10: 1.0})
        self.assertEqual(Course(c.state()).weights(), {10: 1.0})
        self.assertFalse(c.ingest(e * 11, 3600, 4))

    def test_layout(self):
        torch.set_num_threads(2)
        a = SimpleNamespace(
            hero="ironclad",
            threads=2,
            envs=20,
            horizon=28,
            bf16=False,
            seed=499,
            cap=24,
            s49=False,
            s36=True,
        )
        b = Actor(a, 0, Course())
        data, episodes, _ = b.collect(Spire1("tiny"), 0)
        self.assertEqual({e["ascension"] for e in episodes}, {0, 1, 2, 10})
        x, m = data["obs"][::3], data["legal"][::3]
        layout = (96, 40)
        self.assertTrue(fits(x, m, layout).all())
        self.assertFalse(fits(x, m, (1, 1)).any())
        with torch.no_grad():
            net = Spire1("4m-ref").eval()
            z = net(x, m)
            q = net(x, m, layout)
            for k in z:
                torch.testing.assert_close(z[k], q[k], atol=5e-5, rtol=1e-5)

    def test_no_false_plateau(self):
        self.assertFalse(watch.plateau([record(i, 0) for i in range(1, 23)])["ready"])
        self.assertFalse(watch.plateau([record(i, 200, False) for i in range(1, 23)])["ready"])
        self.assertFalse(watch.plateau([record(i, 100 + i) for i in range(1, 23)])["ready"])
        self.assertFalse(watch.plateau([record(i, 150 - i) for i in range(1, 23)])["ready"])
        self.assertFalse(watch.plateau([record(i) for i in range(1, 22)])["ready"])
        self.assertTrue(watch.plateau([record(i) for i in range(1, 23)])["ready"])
        broken = [record(i) for i in range(1, 23)]
        broken[-2]["active_s"] += 800
        self.assertFalse(watch.plateau(broken)["ready"])

    def test_handoff_and_release(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            d = Path(folder)
            with patch.multiple(watch, BASE=d, MAIN=d / "course4", BIG=d / "course19"):
                watch.MAIN.mkdir()
                watch.BIG.mkdir()
                rows = [record(i) for i in range(1, 23)]
                for i in range(20, 23):
                    (watch.MAIN / f"panel-{i:06}.pt").write_bytes(bytes([i]))
                watch.act(watch.MAIN, rows)
                self.assertTrue((watch.MAIN / "DRAIN").exists())
                self.assertTrue((d / "teacher.pt").exists())
                watch.act(watch.BIG, [record(i, 100) for i in range(1, 4)])
                self.assertFalse((watch.BIG / "KICK_RELEASE").exists())
                watch.act(watch.BIG, rows[:3])
                self.assertTrue((watch.BIG / "KICK_RELEASE").exists())
                self.assertFalse((watch.BIG / "DRAIN").exists())
                (watch.BIG / "panel-000004.pt").write_bytes(bytes([4]))
                rows[3]["kick_factor"] = 0.0
                watch.act(watch.BIG, rows[:4])
                self.assertTrue((watch.BIG / "DRAIN").exists())
                self.assertTrue((d / "student.pt").exists())
