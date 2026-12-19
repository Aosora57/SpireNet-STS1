# Card embeddings

[中文](来源.md) · [Attribution](../NOTICE.en.md)

The optional numeric features come from t22000t's [Slay the Spire 1 card embeddings](https://huggingface.co/datasets/t22000t/slay-the-spire-1-card-embeddings/tree/ebd9491c6a47a988e592ff7f1df9e4cee2052282), marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original encoder was a frozen Qwen3-Embedding-0.6B applied to English card metadata and descriptions. This experiment uses stored vectors without online calls.

[align_text.py](../scripts/align_text.py) reorders `vendor/embeddings.parquet` to the simulator enumeration. It matches unique English names without regard to case, separating Strike and Defend by class. The original 1,024-dimensional vectors are preserved. The 12 missing cards and the INVALID row receive zeros. Upgrades share the base text vector but have separate mechanics features. [The mapping](catalog.json) covers 358 of 370 vocabulary entries. Frequencies in actual play were not measured.

| File | SHA-256 |
|---|---|
| Original parquet | `6b86c0c725471a4e7e39cc67977e4f6ee7a1d9c134dcee3712daf85ca3e88e1c` |
| Reordered `card_text.npy` | `198ff11c9896900df15a5126d90f7250ce0799fc8b3bf0f07f65140b8bf7428a` |
