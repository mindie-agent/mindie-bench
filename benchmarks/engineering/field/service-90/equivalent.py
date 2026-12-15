"""Independent page-lookup implementation with an extra explanatory field."""


def _lookup(row, pool):
    q, kv = row["q"], row["kv"]
    if type(q) is not int or type(kv) is not int or q < 0 or kv < 1 or q > kv:
        return None
    block_size = pool["block_size"]
    needed = (kv + block_size - 1) // block_size
    blocks = row.get("blocks")
    if needed > pool["columns"] or not isinstance(blocks, list) or len(blocks) < needed:
        return None
    for logical in range(needed):
        page = blocks[logical]
        if type(page) is not int or page < 0 or page >= pool["num_blocks"]:
            return None
    return blocks


def solve(payload):
    if not isinstance(payload, dict):
        return None
    pool = payload.get("pool")
    queue = payload.get("queue")
    rows = payload.get("requests")
    if not isinstance(pool, dict) or not isinstance(queue, list) or not isinstance(rows, list):
        return None
    if any(
        type(pool.get(key)) is not int or pool[key] <= 0
        for key in ("block_size", "columns", "num_blocks")
    ):
        return None
    table = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("request_id"), str):
            return None
        request_id = row["request_id"]
        if not request_id or request_id in table:
            return None
        blocks = _lookup(row, pool)
        if blocks is None:
            return None
        table[request_id] = (row, blocks)
    if len(queue) != len(table) or set(queue) != set(table):
        return None
    writes = []
    for request_id in queue:
        row, blocks = table[request_id]
        first = row["kv"] - row["q"]
        for offset_token in range(row["q"]):
            absolute = first + offset_token
            page_index, within = divmod(absolute, pool["block_size"])
            writes.append(
                {
                    "request_id": request_id,
                    "token_index": offset_token,
                    "position": absolute,
                    "page": blocks[page_index],
                    "offset": within,
                }
            )
    return {"queue": list(queue), "writes": writes, "checked": True}
