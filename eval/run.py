"""Run eval/questions.jsonl under one TRACING mode.

usage: python eval/run.py --mode none|langfuse|catalyst|both --tag r1 [--ids q01,q02] [--async] [--fail-node grader]
Writes eval/raw/<tag>/<mode>.jsonl (per-question outputs, gitignored) and prints a one-line summary.
"""
import argparse
import asyncio
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["none", "langfuse", "catalyst", "both"])
ap.add_argument("--tag", required=True)
ap.add_argument("--ids", default="")
ap.add_argument("--async", dest="use_async", action="store_true")
ap.add_argument("--fail-node", default="")
args = ap.parse_args()

out_dir = os.path.join(ROOT, "eval", "raw", args.tag)
os.makedirs(out_dir, exist_ok=True)
os.environ["TRACING"] = args.mode
os.environ["RAGAAI_TRACE_DIR"] = os.path.join(out_dir, f"catalyst_{args.mode}")
if args.fail_node:
    os.environ["FAIL_NODE"] = args.fail_node
sys.path.insert(0, os.path.join(ROOT, "backend"))
os.chdir(os.path.join(ROOT, "backend"))

from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402

t0 = time.perf_counter()
import tracing  # noqa: E402  (setup happens on import)
from graph import run_pipeline, arun_pipeline  # noqa: E402
setup_s = time.perf_counter() - t0


class GroundTruth(BaseCallbackHandler):
    """Tracer-independent record of node starts and provider-reported token usage per LLM call."""

    def __init__(self):
        self.node_starts, self.llm_calls, self._node_of = [], [], {}

    def on_chain_start(self, serialized, inputs, *, run_id, metadata=None, **kw):
        node = (metadata or {}).get("langgraph_node")
        if node and kw.get("name") == node:
            self.node_starts.append(node)

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kw):
        self._node_of[run_id] = (metadata or {}).get("langgraph_node")

    def on_llm_end(self, response, *, run_id, **kw):
        raw = (response.llm_output or {}).get("token_usage") or {}
        self.llm_calls.append({
            "node": self._node_of.get(run_id),
            "prompt_tokens": raw.get("prompt_tokens"),
            "completion_tokens": raw.get("completion_tokens"),
            "total_tokens": raw.get("total_tokens"),
            "model": (response.llm_output or {}).get("model_name"),
        })


questions = [json.loads(l) for l in open(os.path.join(ROOT, "eval", "questions.jsonl"), encoding="utf-8")]
if args.ids:
    keep = set(args.ids.split(","))
    questions = [q for q in questions if q["id"] in keep]

rows = []
for q in questions:
    gt = GroundTruth()
    row = {"id": q["id"], "category": q["category"], "mode": args.mode, "async": args.use_async}
    start = time.perf_counter()
    try:
        if args.use_async:
            res = asyncio.run(arun_pipeline(q["question"], "owasp", callbacks=[gt]))
        else:
            res = run_pipeline(q["question"], "owasp", callbacks=[gt])
        row.update(res, error=None)
    except Exception as e:
        row.update(error=f"{type(e).__name__}: {e}")
    row["latency_s"] = round(time.perf_counter() - start, 3)
    row["node_starts"] = gt.node_starts
    row["llm_calls"] = gt.llm_calls
    for h in tracing.callbacks():
        if hasattr(h, "last_trace_id"):
            row["langfuse_trace_id"] = h.last_trace_id
    rows.append(row)
    print(f"{q['id']} {row['latency_s']:>7.2f}s visited={row.get('visited')} err={row['error']}", flush=True)

t1 = time.perf_counter()
flush_err = None
try:
    tracing.flush()
except Exception as e:
    flush_err = f"{type(e).__name__}: {e}"
flush_s = time.perf_counter() - t1

with open(os.path.join(out_dir, f"{args.mode}.jsonl"), "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, default=str) + "\n")
meta = {"mode": args.mode, "tag": args.tag, "setup_s": round(setup_s, 3), "flush_s": round(flush_s, 3),
        "flush_error": flush_err, "n": len(rows), "errors": sum(r["error"] is not None for r in rows)}
json.dump(meta, open(os.path.join(out_dir, f"{args.mode}.meta.json"), "w"))
print(json.dumps(meta))
