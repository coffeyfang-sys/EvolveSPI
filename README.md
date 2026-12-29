# EvolveSPI

Reference implementation of **EvolveSPI** (paper naming).
Qwen3-VL-8B is the library-building backbone. This snapshot is for inspection, not a drop-in runner.

## Layout

```
evolvespi/
  orchestrator.py     RSI outer loop
  coordinator.py      Coordinator sign-off (Coordinator-G / Coordinator-R)
  cycle_report.py     Engine CycleReport
  versioning.py       version slots and rollback
  harness.py          CURRENT pointer, snapshot, meta keep/tune/focus/explore/revert
  generator/evolve.py generation Map-Reduce (V_G)
  retriever/          recall gates, A1/A2/A3/A4_out postprocessing
  ontology/           O(v3)
  runtime/            judge injection
```

## Paper names

| Paper | Code |
| --- | --- |
| EvolveSPI / RSI | `orchestrator.py` |
| Coordinator | `CoordinatorSession` |
| Generation improvement | `generator/evolve.py` |
| Heuristic recall gating | `retriever/gate_tune.py`, `gated_recall.py` |
| Postprocessing Map-Reduce | `retriever/path_evolve.py` paths A1 A2 A3 A4_out |
| Raw Inference | no-injection baseline (formerly BM) |
| Ontology O(v3) | `ontology/ontology_v3.yaml` |

Environment variables use `WORKSPACE` as the data root. Set `VLLM_BASE_URL` and `EMBED_BASE_URL` locally. Do not commit API keys.
