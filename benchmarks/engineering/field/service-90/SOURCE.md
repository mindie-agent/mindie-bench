# service-90 · SI development task B

This is an independently authored CPU replay task for the appendix A SI
development pilot in `docs/rfc-agent-self-improvement.md` v0.10. It is not in
`benchmarks/engineering/acceptance.toml` and does not change any formal
acceptance denominator.

The public symptom is request-reorder write-back misplacement. Inputs bind a
request queue, per-request append lengths and physical page tables. The hidden
judge independently derives every token's request attribution, original
position, physical page and page offset, replays candidate and reference
mappings into identically initialised page pools, and compares both written
values and untouched regions. A candidate that only writes contiguous pages
from the first page fails even when its first token is correct.

The task was constructed from scratch for development calibration; it is not a
rewrite of `service-28`, `service-39` or any held-out source. Formal
confirmatory studies must use a separate, unexposed task and source pair.
