"""Build an STS1-compatible 4M warm start, using public card features only."""

import argparse
import json
import re
import sys
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from .env import ENGINE, ROOT, native
from .transfer import initialize, sha, upstream

DATA = ROOT / "vendor/ironclad-v114.json"
SOURCE = "https://spire-codex.com/api/cards?channel=beta&version=v0.114.0&color=ironclad"
DIGEST = "0d0453935ac874a98c9ea3c8ffdbe898ce89a8ef57c13fdaaddfa7595f606635"
TEXT = ROOT / "data/card_text.npy"
TEXT_SHA = "198ff11c9896900df15a5126d90f7250ce0799fc8b3bf0f07f65140b8bf7428a"
EXTRA = {
    "BASH": {"Vulnerable": "enemy_Vulnerable"},
    "THUNDERCLAP": {"Vulnerable": "enemy_Vulnerable"},
    "DEMON_FORM": {"StrengthPower": "magic"},
    "INFLAME": {"StrengthPower": "self_Strength"},
    "RAGE": {"Power": "magic"},
    "FEEL_NO_PAIN": {"Power": "magic"},
    "JUGGERNAUT": {"JuggernautPower": "magic"},
    "SWORD_BOOMERANG": {"Repeat": "hits"},
    "FEED": {"MaxHp": "magic"},
    "UPPERCUT": {"Power": "enemy_Weak"},
    "RUPTURE": {"Strength": "magic"},
    "RAMPAGE": {"Increase": "magic"},
}
# Dynamic effects that cannot be identified from static damage/block numbers.
AMBIGUOUS = {
    "PERFECTED_STRIKE",
    "BODY_SLAM",
    "SECOND_WIND",
    "WHIRLWIND",
    "FIEND_FIRE",
    "ARMAMENTS",
    "TRUE_GRIT",
    "HAVOC",
    "INFERNAL_BLADE",
    "CORRUPTION",
    "DARK_EMBRACE",
    "BARRICADE",
}


def norm(s):
    return re.sub("[^A-Z0-9]", "", s.upper())


def anchors(vocab, off):
    if sha(DATA) != DIGEST:
        raise ValueError("card snapshot hash")
    cards = json.loads(DATA.read_bytes())
    assert len(cards) == 90 and all(c["color"] == "ironclad" for c in cards)
    freq = Counter(norm(n) for n in native.CARD_NAMES)
    byname = {norm(n): i for i, n in enumerate(native.CARD_NAMES) if freq[norm(n)] == 1}
    byname.update(STRIKE=native.CARD_IDS.index("Strike_R"), DEFEND=native.CARD_IDS.index("Defend_R"))
    details = []
    for c in cards:
        tag = c["id"]
        i = byname.get(norm(c["name"]))
        if i is None:
            continue
        idx = vocab.id("card", tag)
        if idx < 2 or vocab.name("card", idx) != tag:
            continue
        if norm(c["name"]) in ("STRIKE", "DEFEND") and not tag.endswith("_IRONCLAD"):
            continue
        levels = []
        reasons = []
        if tag in AMBIGUOUS:
            reasons.append("dynamic_or_special")
        for up in (0, 1):
            f = dict(zip(native.CARD_FACT_NAMES, native.CARD_FACTS[up, i].astype(int).tolist()))
            var = c["vars"] or {}
            upgrade = (c["upgrade"] or {}) if up else {}
            ty = c["type_key"].lower()
            target = (
                "AnyEnemy"
                if f["targets_enemy"]
                else "AllEnemies"
                if f["aoe"]
                else "RandomEnemy"
                if f["random_target"]
                else "Self"
            )
            if c["target"] != target:
                reasons.append("target")
            if not f.get(ty):
                reasons.append("type")
            if bool(f["x_cost"]) != bool(c["is_x_cost"]):
                reasons.append("x_cost")
            if c.get("star_cost") or c.get("multiplayer_only"):
                reasons.append("star_or_multiplayer")
            fields = {
                "Damage": "damage",
                "Block": "block",
                "Cards": "draw",
                "Energy": "energy",
                "HpLoss": "lose_hp",
            }
            fields.update(EXTRA.get(tag, {}))
            test = {"cost": int(upgrade.get("cost", c["cost"] or 0))}
            for name, field in fields.items():
                v = var.get(name, c.get(name.lower()) or 0)
                delta = upgrade.get(name.lower(), 0)
                test[field] = int(v or 0) + int(delta or 0)
            if tag == "TWIN_STRIKE":
                test["hits"] = int(c["hit_count"]) + int(upgrade.get("hitcount", 0))
            if tag == "UPPERCUT":
                test["enemy_Vulnerable"] = test["enemy_Weak"]
            for key, val in test.items():
                if val != f[key]:
                    reasons.append(key)
            levels.append(
                {
                    "upgraded": bool(up),
                    "sts1": {k: f[k] for k in test},
                    "sts2": test,
                    "target_1": target,
                    "target_2": c["target"],
                    "type2": ty,
                }
            )
        details.append(
            {
                "name": c["name"],
                "card1": i,
                "id1": native.CARD_IDS[i],
                "card2": idx,
                "id2": tag,
                "row": off + idx,
                "accepted": not reasons,
                "reasons": sorted(set(reasons)),
                "levels": levels,
            }
        )
    keep = [r for r in details if r["accepted"]]
    assert len({r["card1"] for r in keep}) == len(keep) == len({r["row"] for r in keep})
    assert {"STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH"} <= {r["id2"] for r in keep}
    return details, keep


def features():
    if sha(TEXT) != TEXT_SHA:
        raise ValueError("check the pinned Qwen3 card features")
    text = torch.from_numpy(np.load(TEXT, allow_pickle=False)).double()
    facts = torch.as_tensor(native.CARD_FACTS.copy()).double().reshape(742, -1)
    # Unit-normalize separate kernels. Base and upgraded cards share words,
    # but not costs, damage, block, draw, statuses or the upgrade feature.
    text = F.normalize(text, dim=1).repeat(2, 1)
    numeric = facts.sign() * facts.abs().log1p()
    level = torch.arange(2).repeat_interleave(371)[:, None].double()
    return torch.cat((text, F.normalize(numeric, dim=1), level * 0.25), dim=1)


def aligned_inputs():
    sys.path.insert(0, str(ROOT / "vendor/spire/py"))
    from spire.tokenize import Ent, TokenLayout
    from spire.vocab import Vocab

    w, info = upstream()
    vocab = Vocab.load(ROOT / "vendor/spire/host/vocab/vocab.json")
    assert vocab.hash == info["vocab_hash"]
    layout = TokenLayout(
        vocab,
        cycle_ban=True,
        coop_features=True,
        mend_target=True,
        forecast=True,
        calc=True,
        route_summary=True,
        second_boss_table=True,
        rules_mode="free",
    )
    off, rows = layout.regions["card"]
    assert layout.n_learned == len(w["ids.weight"]) and rows >= vocab.size("card")
    details, keep = anchors(vocab, off)
    assert len(keep) >= 12
    cards = torch.tensor([r["card1"] for r in keep], dtype=torch.long)
    ids = torch.tensor([r["row"] for r in keep], dtype=torch.long)
    indices = torch.cat((cards, cards + 371))
    x = features()
    projection = w["in_proj.weight"][:, :64].double()
    # Project the cost and upgrade directions into the shared 64-D ID basis.
    # The separate STS1 fact MLP stays trainable for card-specific effects.
    cols = layout.num_columns[Ent.CARD]
    q = w["in_proj.weight"][:, [64 + i for i in cols[1:9]]].double()
    vals = torch.as_tensor(native.CARD_FACTS.copy()).reshape(742, -1).double()[:, 1]
    z = torch.stack(
        [
            torch.arange(2).repeat_interleave(371).double() * 0.5,
            vals * 0.2,
            *((vals == v).double() for v in range(6)),
        ],
        dim=1,
    )
    mech = (z - z[indices].mean(0)) @ torch.linalg.lstsq(projection, q).solution.T
    y = w["ids.weight"][ids].double().repeat(2, 1) + mech[indices]
    # Kernel ridge maps Qwen text + STS1 mechanics into the STS2 ID basis.
    # No labels, trajectories, validation seeds or win rates enter this fit.
    xa = x[indices]
    reg = 0.12
    pred = x @ xa.T @ torch.linalg.solve(xa @ xa.T + reg * torch.eye(len(indices), dtype=torch.float64), y)
    similarity = F.cosine_similarity(pred[indices], y).mean().item()
    pred[indices] = y
    pred[0] = 0
    pred[371] = 0
    mask = torch.zeros(len(pred), dtype=torch.bool)
    mask[indices] = True
    # Only exact anchors replace a full row. Retain a random residual for others.
    audit = {
        "source": SOURCE,
        "sha256": DIGEST,
        "text_sha256": TEXT_SHA,
        "vocab_hash": vocab.hash,
        "offset": off,
        "matched": len(details),
        "anchors": len(keep),
        "level_rows": len(indices),
        "ridge": reg,
        "projection_fit_cosine": similarity,
        "card_columns": list(map(int, cols[1:9])),
        "cards": details,
    }
    return pred.float(), mask, projection.float(), audit


@torch.no_grad()
def build(seed, table, mask, proj, audit):
    out = ROOT / f"checkpoints/align_init_{seed}"
    out.mkdir(exist_ok=True, parents=True)
    original, meta = initialize("scratch", seed)
    net, info = initialize("blocks", seed)
    conditioned, _ = initialize("pointer", seed)
    for name, param in net.named_parameters():
        if name.startswith(("structured.cond.", "structured.in_norm.", "seat.", "asc.")):
            param.copy_(conditioned.state_dict()[name])
    # Preserve the pretrained card directions without changing the scale of
    # the other STS1 entity embeddings that share this projection.
    scale = net.project.weight.std() / proj.std()
    net.project.weight.copy_(proj * scale)
    ids = net.cards.id.weight
    target = table * (ids.std() / table[mask].std())
    ids.copy_(torch.where(mask[:, None], target, 0.65 * ids + 0.35 * target))
    info.update(
        mode="aligned",
        anchor_ids=[r["id2"] for r in audit["cards"] if r["accepted"]],
        data_sha256=DIGEST,
        text_sha256=TEXT_SHA,
        projection_scale=scale.item(),
        extra_modules=[
            "cards.id",
            "project.weight",
            "structured.cond",
            "structured.in_norm",
            "seat",
            "asc",
        ],
    )
    for key, model, m in [("base", original, meta), ("aligned", net, info)]:
        ck = {
            "args": {
                "size": "4m-ref",
                "text": False,
                "run": out.name,
                "asc": 0,
                "hero": "ironclad",
                "seed": seed,
            },
            "transfer": m,
            "ema": model.state_dict(),
            "engine": ENGINE,
            "samples": 0,
            "step": 0,
        }
        path = out / (key + ".pt")
        if path.exists():
            old = torch.load(path, map_location="cpu", weights_only=True)
            if not all(torch.equal(v, old["ema"][k]) for k, v in model.state_dict().items()):
                raise FileExistsError(f"Different initialization at {path}")
        else:
            torch.save(ck, path)
        print(seed, key, sha(path))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[620, 621, 622])
    a = p.parse_args()
    torch.set_num_threads(1)
    table, mask, proj, audit = aligned_inputs()
    path = ROOT / "results/alignment"
    path.mkdir(exist_ok=True, parents=True)
    (path / "cards.json").write_bytes(json.dumps(audit, indent=2).encode())
    print({k: v for k, v in audit.items() if k != "cards"})
    print([(r["id2"], r["reasons"]) for r in audit["cards"] if not r["accepted"]])
    for seed in a.seeds:
        build(seed, table, mask, proj, audit)


if __name__ == "__main__":
    main()
