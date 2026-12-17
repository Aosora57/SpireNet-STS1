"""On-demand decision bridge. Defaults to a non-GUI protocol check. --watch opts in to the local game."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from replay import ROOT, SANDBOX

sys.path.insert(0, str(ROOT))
from spire1.train import restore
from spire1.stalls import CombatProgress
from verify import env_replay as er
from verify.replay import diff


class UntilCommand:
    """Feed the converter just enough model decisions to produce one CM transaction.
    Multi-pick and card removal can consume several Env steps per transaction."""

    def __init__(self, agent):
        self.agent = agent

    def __len__(self):
        return 32

    def __iter__(self):
        a = self.agent
        n = len(a.c.commands)
        while len(a.c.commands) == n and not a.c.module.done:
            if a.c.module.steps >= 4096:
                raise RuntimeError("4096 decision limit")
            yield a.decide()


class Online:
    def __init__(self, model, seed, hero, asc, greedy=False, standalone=False):
        self.model = model
        self.greedy = greedy
        self.rng = np.random.default_rng(seed)
        self.c = er.Converter(
            dict(seed=seed, character=hero, ascension=asc, actions=[], final_act=False),
            True,
            offline_three_acts=standalone,
        )
        if self.c.module is None:
            raise ImportError("sts_env module required")
        self.c.actions = UntilCommand(self)
        self.i = 0
        self.guards = 0
        self.progress = CombatProgress()

    @torch.inference_mode()
    def decide(self):
        e = self.c.module
        x = e.observe()
        m = e.mask()
        # Only the visible, aligned public frame enters the network.
        if x[7] and x[902] > 100:
            raise RuntimeError("100-turn limit in one combat")
        out = self.model(torch.tensor(x)[None], torch.tensor(m)[None])
        self.guards += int(out["legal"].sum() < int(m.sum()))
        logits = out["logits"][0]
        if self.progress.stalled(x):
            return self.progress.sample(logits.numpy(), self.rng)
        if self.greedy:
            return int(logits.argmax())
        cdf = logits.double().softmax(-1).cumsum(-1).numpy()
        return int(np.searchsorted(cdf, cdf[-1] * self.rng.random(), side="right"))

    def __call__(self, state):
        c = self.c
        got = c.cm.project(state)
        want = c.cm.project(c.proj[self.i])
        mismatched = diff(got, want)
        if mismatched:
            raise RuntimeError(f"DIFF after command {self.i}, stopped: {mismatched[:2]}")
        self.i += 1
        if self.i == len(c.commands):
            if c.module.done:
                return None
            status = c.run()
            if status not in ("actions_exhausted", "env_done") or self.i >= len(c.commands):
                raise RuntimeError(f"conversion stopped at decision {c.module.steps}: {status}")
        cmd = c.commands[self.i]
        if not state.get("_proj"):
            print(f"{self.i:4d}  F{got.get('floor')}  HP {got.get('hp')}  {cmd}", flush=True)
        return cmd

    def offline(self):
        # An independent copy receives only CM commands, never the policy observation.
        peer = er.CMAdapter(sections=er.SECTIONS)
        try:
            peer.reset(
                dict(
                    seed=self.c.seed_str,
                    character=self.c.character,
                    ascension=self.c.asc,
                    profile=self.c.profile,
                    offline_three_acts=self.c.profile is None,
                )
            )
            cmd = self.c.commands[0]
            while cmd is not None:
                cmd = self(peer.step(cmd))
        finally:
            peer.close()
        if not self.c.module.done:
            raise RuntimeError("unfinished trace")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, default=ROOT / "checkpoints/base217/policy.pt")
    p.add_argument("--seed", type=int, default=73000005)
    p.add_argument("--watch", action="store_true")
    p.add_argument(
        "--greedy",
        action="store_true",
        help="Take the highest-scoring legal action outside of stalled fights.",
    )
    p.add_argument("--delay", type=float, default=0.3)
    args = p.parse_args()
    if args.watch:
        from oracle import launch, run_trace

        if launch.TRUTH_ROOT.resolve() != SANDBOX.resolve() or SANDBOX.is_symlink():
            raise RuntimeError("private game path mismatch")
        launch.verify_target()
    torch.set_num_threads(2)
    model, ck = restore(args.policy)
    cfg = ck["args"]
    agent = Online(model, args.seed, cfg["hero"], cfg["asc"], args.greedy, standalone=not args.watch)
    c = agent.c
    try:
        if args.watch:
            os.environ["STS_RECORDER_PLAYTIME"] = "1000"
            out = ROOT / "results" / f"online-{time.time_ns()}.jsonl"
            print("Trace", out, flush=True)
            run_trace.record(
                c.seed_str,
                c.character,
                c.asc,
                "online:" + cfg["run"],
                6000,
                c.profile,
                out,
                policy=agent,
                delay_s=args.delay,
            )
            _, _, footer = run_trace.read_trace(out)
            if (
                not footer
                or not c.module.done
                or footer.get("stop_reason") not in ("policy_stopped", "left_game")
            ):
                raise RuntimeError(f"incomplete game: {footer}")
            if footer["stop_reason"] == "left_game":
                print("Game exited before the final snapshot could be checked.")
            from audit_game import audit

            result = audit(out)
            dest = out.with_suffix(".audit.json")
            dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
            print("实战结束。已比对", result["compared"], "个状态，差异", result["differing_steps"], "个。")
            print("核对报告", dest)
            if result["status"] != "exact":
                raise RuntimeError("DIFF during independent audit")
        else:
            agent.offline()
            print("Offline protocol test. No game was started.")
        ep = c.module.episode()
        print(
            "Seed",
            ep["seed"],
            "floor",
            ep["floor"],
            "won",
            ep["won"],
            "actions",
            ep["steps"],
            "commands",
            len(c.commands),
            "cycle guards",
            agent.guards,
            "stall interventions",
            agent.progress.triggers,
        )
        if not args.watch:
            suffix = "-greedy" if args.greedy else ""
            result = ROOT / "results" / f"offline-{cfg['run']}-{args.seed}{suffix}.json"
            result.write_text(
                json.dumps(dict(episode=ep, commands=c.commands, guard_count=agent.guards)), encoding="utf8"
            )
    finally:
        c.close()


if __name__ == "__main__":
    main()
