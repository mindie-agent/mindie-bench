"""Construct reordered request write-back records from validated page tables."""


def solve(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("pool"), dict):
        return None
    pool = payload["pool"]
    if any(
        type(pool.get(key)) is not int or pool[key] <= 0
        for key in ("block_size", "columns", "num_blocks")
    ):
        return None
    rows = payload.get("requests")
    queue = payload.get("queue")
    if not isinstance(rows, list) or not rows or not isinstance(queue, list):
        return None
    by_id = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("request_id"), str):
            return None
        request_id = row["request_id"]
        if not request_id or request_id in by_id:
            return None
        by_id[request_id] = row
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
            writes.append(
                {
                    "request_id": request_id,
                    "token_index": index,
                    "position": position,
                    "page": blocks[position // pool["block_size"]],
                    "offset": position % pool["block_size"],
                }
            )
    return {"queue": list(queue), "writes": writes}
