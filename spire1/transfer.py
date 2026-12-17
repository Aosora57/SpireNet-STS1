"""CPU-only initialization of an STS1 policy from a verified STS2 Ironclad EMA."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .env import ENGINE, ROOT
from .model import SIZES, Spire1

SOURCE = "ironclad-4m-ema.pt"
SIZE = "4m-ref"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upstream():
    url, digest, _ = json.loads((ROOT / "config/sources.json").read_text("utf8"))[SOURCE]
    file = ROOT / "vendor" / SOURCE
    if sha(file) != digest:
        raise ValueError("Unverified STS2 checkpoint")
    ck = torch.load(file, map_location="cpu", weights_only=True)
    cfg = ck["extra"]["model_config"]
    if (
        tuple(cfg[k] for k in ("d_model", "n_layers", "n_heads", "d_ff", "d_id")) != SIZES[SIZE]
        or cfg["d_cond"] != 64
    ):
        raise ValueError("Incompatible STS2 configuration")
    vocab = json.loads((ROOT / "vendor/spire/host/vocab/vocab.json").read_text("utf8"))
    canonical = json.dumps(vocab, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf8")
    vh = int.from_bytes(hashlib.sha256(canonical).digest()[:4], "little", signed=True)
    if vh != ck["extra"]["vocab_hash"]:
        raise ValueError("Vocabulary mismatch")
    iron = vocab["categories"]["character"]["entries"].index("IRONCLAD")
    return ck["ema"], {
        "url": url,
        "sha256": digest,
        "vocab_hash": vh,
        "ironclad": iron,
        "version": ck["counters"]["version"],
        "samples": ck["counters"]["samples_seen"],
    }


def transfer_pointer(put, dst, src, iron):
    """Reassemble reference projections and calibrate the extra STS1 LayerNorm at A0.

    In STS2 the source, target and seat form one linear projection. In STS1,
    the seat joins the global state. The actual entities and action-type
    embeddings remain STS1-specific, so the two policies need not agree.
    """
    for out, old in (
        ("structured.in_norm", "in_norm"),
        ("norm", "out_norm"),
        ("structured.cond.1", "cond_mlp.0"),
        ("structured.cond.3", "cond_mlp.2"),
        ("structured.act_score.1", "act_score.1"),
    ):
        for field in (".weight", ".bias"):
            put(out + field, src[old + field], old + field)
    a, b, seat = src["act_refs.weight"].chunk(3, dim=1)
    put("src.weight", a, "act_refs.weight:source")
    put("tgt.weight", b, "act_refs.weight:target")
    put(
        "query.weight", torch.cat([src["act_ctx.weight"], seat], 1), "act_ctx.weight + act_refs.weight:seat"
    )
    put("score.weight", src["act_score.3.weight"], "act_score.3.weight")
    put("query.bias", torch.zeros_like(dst["query.bias"]), "zero", False)
    put("structured.act_ctx.weight", torch.eye(a.shape[0]), "identity", False)
    # STS1 seat 1 is Ironclad. STS2 seats counts the players, not the class.
    seats = dst["seat.weight"].clone()
    seats[1] = src["cond_char.weight"][iron] + src["cond_seats.weight"][1]
    put("seat.weight", seats, "row 1 = Ironclad + solo; other rows unchanged", False)
    asc = dst["asc.weight"].clone()
    asc[:11] = src["cond_asc.weight"][:11]
    put("asc.weight", asc, "A0..10 from cond_asc; higher rows unchanged", False)
    at_zero = seats[1] + asc[0]
    for field, val in (("weight", (at_zero.var(unbiased=False) + 1e-5).sqrt()), ("bias", at_zero.mean())):
        key = "structured.cond.0." + field
        put(key, val.expand_as(dst[key]), "solo A0 LayerNorm calibration", False)


@torch.no_grad()
def initialize(mode, seed):
    src, info = upstream()
    torch.manual_seed(seed)
    net = Spire1(SIZE, False).eval()
    dst = dict(net.named_parameters())
    copied = {}
    adapted = {}

    def put(key, tensor, source, exact=True):
        target = dst[key]
        if tensor.shape != target.shape or tensor.dtype != target.dtype or not torch.isfinite(tensor).all():
            raise ValueError(f"Unexpected tensor for {key}")
        target.copy_(tensor)
        if not torch.equal(target, tensor):
            raise RuntimeError(key)
        (copied if exact else adapted)[key] = {"source": source, "numel": target.numel()}

    keys = {k for k in dst if k.startswith("blocks.")}
    if keys != {k for k in src if k.startswith("blocks.")} or mode not in ("scratch", "blocks", "pointer"):
        raise ValueError("Unexpected block layout or transfer mode")
    if mode != "scratch":
        for key in sorted(keys):
            put(key, src[key], key)
    if mode == "pointer":
        transfer_pointer(put, dst, src, info["ironclad"])
    count = sum(p.numel() for p in dst.values())
    n = sum(r["numel"] for r in copied.values())
    meta = {
        "mode": mode,
        "source": info,
        "seed": seed,
        "parameters": count,
        "exact_values": n,
        "fraction": n / count,
        "copied": copied,
        "adapted": adapted,
    }
    return net, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["scratch", "blocks", "pointer"], required=True)
    p.add_argument("--seed", default=620, type=int)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    net, meta = initialize(a.mode, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "size": SIZE,
        "run": a.out.parent.name,
        "text": False,
        "hero": "ironclad",
        "asc": 0,
        "seed": a.seed,
    }
    obj = {
        "args": cfg,
        "step": 0,
        "samples": 0,
        "engine": ENGINE,
        "ema": net.state_dict(),
        "transfer": meta,
    }
    with a.out.open("xb") as f:
        torch.save(obj, f)
    from .train import restore

    model, _ck = restore(a.out)
    if not all(torch.equal(t, model.state_dict()[k]) for k, t in net.state_dict().items()):
        raise RuntimeError("STS1 reload failed")
    meta["sha256"] = sha(a.out)
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(a.mode, meta["exact_values"], "/", meta["parameters"], meta["sha256"])


if __name__ == "__main__":
    main()
