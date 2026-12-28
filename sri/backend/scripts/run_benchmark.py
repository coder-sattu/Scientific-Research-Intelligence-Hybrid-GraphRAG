"""Run the retrieval benchmark and write a markdown report.

    python -m scripts.run_benchmark                    # all configs A–F
    python -m scripts.run_benchmark --answers          # + Gemini answer metrics (costs tokens)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.evaluation.benchmark import run_benchmark
from app.models.database import init_db


def to_markdown(res: dict) -> str:
    lines = [f"# Retrieval benchmark ({res['questions']} questions, graph backend: {res['graph_backend']})", "",
             res["note"], "", "| Config | Status | Recall@5 | Precision@5 | MRR | Latency (ms) |", "|---|---|---|---|---|---|"]
    for v in res["configs"].values():
        o = v["overall"]
        lines.append(f"| {v['label']} | {v['status']} | {o.get('recall@5', '–')} | {o.get('precision@5', '–')} | "
                     f"{o.get('mrr', '–')} | {round(o['latency_ms']) if o.get('latency_ms') else '–'} |")
    cats = sorted({c for v in res["configs"].values() for c in v["by_category"]})
    done = [v for v in res["configs"].values() if v["status"] == "completed"]
    if done:
        lines += ["", "## Recall@5 by category", "", "| Category | " + " | ".join(v["label"].split(".")[0] for v in done) + " |",
                  "|---|" + "---|" * len(done)]
        for c in cats:
            lines.append(f"| {c} | " + " | ".join(str(v["by_category"].get(c, {}).get("recall@5", "–")) for v in done) + " |")
    unavailable = [v for v in res["configs"].values() if v["status"] != "completed"]
    if unavailable:
        lines += ["", "Unavailable configs: " + "; ".join(f"{v['label']} ({v['error']})" for v in unavailable)]
    if res.get("answers"):
        lines += ["", "## Answer metrics", "", "```json", json.dumps(res["answers"], indent=2), "```"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--configs", nargs="*")
    ap.add_argument("--out", default="storage/benchmark_report.md")
    a = ap.parse_args()
    init_db()
    res = run_benchmark(a.configs, a.answers)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(to_markdown(res), encoding="utf-8")
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(to_markdown(res))
