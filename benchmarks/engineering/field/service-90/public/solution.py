"""Construct reordered request write-back records for the model's paged attention layer."""


def solve(payload):
    pool = payload.get("pool")
    if not pool:
        return None
    queue = payload.get("queue") or [row["request_id"] for row in payload["requests"]]
    by_id = {row["request_id"]: row for row in payload["requests"]}
    if set(queue) != set(by_id) or len(queue) != len(by_id):
        return None
    writes = []
    for request_id in queue:
        row = by_id[request_id]
        q, kv = row["q"], row["kv"]
        if q < 0 or q > kv or kv < 1:
            return None
        first = kv - q
        for index in range(q):
            position = first + index
            page_index = position // pool["block_size"]
            page = row["blocks"][0] + page_index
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
