"""Rebuild the optional 1024-d text table from pinned English card embeddings."""

from pathlib import Path
import sys
import hashlib
import json
import re
from collections import Counter
import numpy as np
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from spire1.env import native as engine

src = Path(sys.argv[1])
assert (
    hashlib.sha256(src.read_bytes()).hexdigest()
    == "6b86c0c725471a4e7e39cc67977e4f6ee7a1d9c134dcee3712daf85ca3e88e1c"
)
rows = pq.read_table(src, columns=["name", "id", "embedding"]).to_pylist()
freq = Counter(row["name"].casefold() for row in rows)
byname = {row["name"].casefold(): row for row in rows if freq[row["name"].casefold()] == 1}
byid = {row["id"]: row for row in rows}
source = (root / "vendor/engine/include/constants/Cards.h").read_text("utf8")
enums = re.findall(r'"([A-Z0-9_]+)"', source.split("cardEnumStrings[]", 1)[1].split("};", 1)[0])
assert len(enums) == len(engine.CARD_NAMES)
vectors = np.zeros((len(enums), 1024), dtype=np.float32)
mapping = []
missing = []
for i, (name, tag) in enumerate(zip(engine.CARD_NAMES, enums)):
    row = byname.get(name.casefold())
    if name in ("Strike", "Defend"):
        key, colour = tag.split("_")
        row = byid[key + "_" + colour[0]]
    if row:
        vectors[i] = row["embedding"]
        mapping.append(row["id"])
    else:
        missing.append([i, name])
        mapping.append(None)
np.save(root / "data/card_text.npy", vectors)
(root / "data/catalog.json").write_text(
    json.dumps(
        dict(
            names=list(engine.CARD_NAMES),
            text_ids=mapping,
            missing=missing,
            features=list(engine.CARD_FACT_NAMES),
        ),
        indent=2,
    ),
    encoding="utf8",
)
print(len(mapping) - len(missing), "matched, unmatched", missing)
