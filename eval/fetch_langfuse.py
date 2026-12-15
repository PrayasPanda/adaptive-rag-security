"""Download the Langfuse traces referenced in eval/raw/<tag>/{langfuse,both}.jsonl into eval/raw/<tag>/langfuse_<mode>/."""
import json
import os
import sys
import time

from dotenv import load_dotenv
from langfuse import get_client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, "backend", ".env"))
lf = get_client()

for tag in sys.argv[1:]:
    for mode in ("langfuse", "both"):
        path = os.path.join(ROOT, "eval", "raw", tag, f"{mode}.jsonl")
        if not os.path.exists(path):
            continue
        out = os.path.join(ROOT, "eval", "raw", tag, f"langfuse_{mode}")
        os.makedirs(out, exist_ok=True)
        for row in map(json.loads, open(path, encoding="utf-8")):
            tid = row.get("langfuse_trace_id")
            if not tid:
                print(f"{tag}/{mode}/{row['id']}: no trace id")
                continue
            for attempt in range(6):  # ingestion is async on the Langfuse side
                try:
                    trace = lf.api.trace.get(tid)
                    break
                except Exception as e:
                    err = e
                    time.sleep(5)
            else:
                print(f"{tag}/{mode}/{row['id']}: fetch failed: {type(err).__name__}")
                continue
            with open(os.path.join(out, f"{row['id']}.json"), "w", encoding="utf-8") as f:
                f.write(trace.json() if hasattr(trace, "json") else json.dumps(trace, default=str))
        print(f"{tag}/{mode}: done")
