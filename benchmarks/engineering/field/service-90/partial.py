"""Honour request order but assume each request's pages are physically contiguous."""


def solve(payload):
    pool = payload.get("pool")
    rows, queue = payload.get("requests"), payload.get("queue")
    if not isinstance(pool, dict) or not isinstance(rows, list) or not isinstance(queue, list):
        return None
    by_id = {row["request_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(queue) != set(by_id):
        return None
    writes = []
    for request_id in queue:
        row = by_id[request_id]
        q, kv, blocks = row["q"], row["kv"], row["blocks"]
        if q < 0 or kv < 1 or q > kv:
            return None
        needed = (kv + pool["block_size"] - 1) // pool["block_size"]
        if needed > pool["columns"] or len(blocks) < needed:
            return None
        if any(type(page) is not int or not 0 <= page < pool["num_blocks"] for page in blocks[:needed]):
            return None
        start = kv - q
        for index in range(q):
            position = start + index
            page = blocks[0] + position // pool["block_size"]
            writes.append(
                {
                    "request_id": request_id,
                    "token_index": index,
                    "position": position,
                    "page": page,
                    "offset": position % pool["block_size"],
                }
            )
    return {"queue": list(queue), "writes": writes}
