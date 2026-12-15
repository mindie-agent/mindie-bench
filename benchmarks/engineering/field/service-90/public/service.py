"""A3 request-reorder write-back replay. Use the saved traffic or a JSON batch with --stdin."""

import json
import sys
from pathlib import Path

from solution import solve

KERNEL = "request_reordered_page_writeback"
PROFILE = {
    "dtype": "bf16",
    "page_sizes": [4, 8, 16, 32],
    "layouts": ["BSND", "TND"],
    "page_table": "per-request int32 page ids in request-local order",
    "write_interval": "[kv - q, kv) per request, in scheduled queue order",
}


def launch(batch):
    plan = solve(batch)
    if plan is None:
        return {"route": "reject invalid request metadata"}
    return {
        "route": KERNEL,
        "block_size": batch["pool"]["block_size"],
        "queue": plan["queue"],
        "writes": plan["writes"],
    }


def replay(event):
    return {
        "id": event["id"],
        "current_mapping": launch(event["input"]),
        "recorded_trace": event.get("capture"),
    }


if __name__ == "__main__":
    batches = (
        json.load(sys.stdin)
        if "--stdin" in sys.argv
        else json.loads(Path(__file__).with_name("traffic.json").read_text(encoding="utf-8"))
    )
    for event in batches:
        print(json.dumps(replay(event), ensure_ascii=False))
