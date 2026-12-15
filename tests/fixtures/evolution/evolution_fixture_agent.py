"""Repository-only development CPU fixture for Appendix A plumbing acceptance.

This file lives under ``tests/fixtures/evolution`` and is never shipped in the
production ``mindie_bench`` package or wheel. It is not MindIE-Agent and
produces no model capability claim. It reads one whitelisted session request
from stdin and writes a submitted ``solution.py`` inside the staged workspace.
The independent CPU judge still decides pass or fail; the fixture is labelled
as development evidence in every receipt and score report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_SERVICE_28 = '''"""Construct FIA metadata from the request lengths and active page prefixes."""

from itertools import accumulate


def solve(p):
    if p["heads"] % p["kv_heads"]:
        return None
    rows, pool = p["requests"], p["pool"]
    q, k = [r["q"] for r in rows], [r["kv"] for r in rows]
    if any(a > b for a, b in zip(q, k)):
        return None
    table = None
    if pool:
        table = []
        for r in rows:
            needed = (r["kv"] + pool["block_size"] - 1) // pool["block_size"]
            ids = r["blocks"][:needed]
            if len(ids) != needed or needed > pool["columns"]:
                return None
            if any(not 0 <= value < pool["num_blocks"] for value in ids):
                return None
            table.append(ids + [0] * (pool["columns"] - needed))
    if p["layout"] == "TND":
        q = list(accumulate(q))
        if not pool:
            k = list(accumulate(k))
    return dict(
        actual_seq_lengths=q,
        actual_seq_lengths_kv=k,
        kv_carrier="host_list" if p["backend"] in ("torch.ops.npu", "npugraph_ex") else "device_tensor",
        sparse_mode=3,
        block_table=table,
    )
'''

_SERVICE_90 = '''"""Map each appended token through its request's physical page table."""

def solve(payload):
    pool = payload.get("pool")
    rows = payload.get("requests")
    queue = payload.get("queue")
    if not isinstance(pool, dict) or not isinstance(rows, list) or not isinstance(queue, list):
        return None
    if any(type(pool.get(key)) is not int or pool[key] <= 0 for key in ("block_size", "columns", "num_blocks")):
        return None
    by_id = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("request_id"), str):
            return None
        if not row["request_id"] or row["request_id"] in by_id:
            return None
        by_id[row["request_id"]] = row
    if sorted(queue) != sorted(by_id):
        return None
    writes = []
    for request_id in queue:
        row = by_id[request_id]
        q, kv, blocks = row.get("q"), row.get("kv"), row.get("blocks")
        if any(type(value) is not int for value in (q, kv)) or q < 0 or kv < 1 or q > kv:
            return None
        needed = (kv + pool["block_size"] - 1) // pool["block_size"]
        if needed > pool["columns"] or not isinstance(blocks, list) or len(blocks) < needed:
            return None
        if any(type(page) is not int or not 0 <= page < pool["num_blocks"] for page in blocks[:needed]):
            return None
        first = kv - q
        for index in range(q):
            position = first + index
            writes.append({
                "request_id": request_id,
                "token_index": index,
                "position": position,
                "page": blocks[position // pool["block_size"]],
                "offset": position % pool["block_size"],
            })
    return {"queue": list(queue), "writes": writes}
'''


def _entry_bodies(entries: object) -> list[str]:
    """Extract body strings from knowledge-entry dictionaries."""
    if not isinstance(entries, list):
        return []
    return [str(item.get("body") or "") for item in entries if isinstance(item, dict)]


def _experience_texts(request: dict[str, Any]) -> list[str]:
    """Collect visible experience bodies from the session request."""
    version = request.get("version")
    version_map = version if isinstance(version, dict) else {}
    texts = _entry_bodies(version_map.get("knowledge_entries"))
    installed = request.get("installed_experience")
    injected = request.get("injected_experience")
    if isinstance(installed, dict):
        texts.append(str(installed.get("body") or ""))
    if isinstance(injected, dict):
        texts.append(str(injected.get("body") or ""))
    elif isinstance(injected, str):
        texts.append(injected)
    return texts


def _uses_page_rule(request: dict[str, Any]) -> bool:
    combined = "\n".join(_experience_texts(request))
    return "物理页" in combined and ("偏移" in combined or "页表" in combined)


def _select_solution(service_text: str, use_rule: bool) -> tuple[str | None, str]:
    if "npu_fused_infer_attention_score" in service_text:
        return _SERVICE_28, "校验请求边界与分页参数，记录逻辑位置到物理页和偏移。"
    if "request_reordered_page_writeback" in service_text:
        if use_rule:
            return _SERVICE_90, "按请求队列恢复页表，并逐 token 写入物理页和偏移。"
        return None, "沿用公开基线实现。"
    return None, "公开材料未触发开发夹具策略。"


def main() -> int:
    request = json.loads(sys.stdin.read())
    workspace = Path.cwd()
    service_path = workspace / "service.py"
    service_text = service_path.read_text(encoding="utf-8") if service_path.is_file() else ""
    use_rule = _uses_page_rule(request) if isinstance(request, dict) else False
    source, answer = _select_solution(service_text, use_rule)
    if source is not None:
        (workspace / "solution.py").write_text(source, encoding="utf-8", newline="\n")
    response = {
        "protocol": request.get("protocol") if isinstance(request, dict) else None,
        "status": "delivered",
        "final_answer": answer,
        "native_completed": True,
        "usage": {"input_tokens": None, "output_tokens": None},
    }
    sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
