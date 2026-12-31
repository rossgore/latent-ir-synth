# Live Target Verification Summary (runs_live_sonnet)

| Target | Task | Verdict | Static Estimate | Live Lowered | Notes |
|---|---|---|---|---|---|
| mqtt | bounded_loop_sum | lowering_unsupported | 120 session_slots | n/a | loop count may exceed 16; guard it with an earlier branch |
| mqtt | branch_select | live_verified | 15 session_slots | 11 session_slots | 3/3 cases |
| mqtt | fail_no_rollback | lowering_unsupported | 4 session_slots | n/a | a stored value may not depend on worker data |
| mqtt | memory_copy | lowering_unsupported | 4 session_slots | n/a | a stored value may not depend on worker data |
| mqtt | multiparty_approval | lowering_unsupported | 29 session_slots | n/a | an expression may depend on one worker byte only |
| mqtt | publication_gate | live_verified | 20 session_slots | 4 session_slots | 4/4 cases |
| mqtt | threshold_sentinel | lowering_unsupported | 139 session_slots | n/a | slot layout depends on coordinator data |
| redis | bounded_loop_sum | live_verified | 408 bitmap_gates | 382 bitmap_gates | 3/3 cases |
| redis | branch_select | live_verified | 125 bitmap_gates | 13 bitmap_gates | 3/3 cases |
| redis | fail_no_rollback | live_verified | 6 bitmap_gates | 0 bitmap_gates | 2/2 cases |
| redis | memory_copy | live_verified | 4 bitmap_gates | 0 bitmap_gates | 2/2 cases |
| redis | multiparty_approval | live_verified | 151 bitmap_gates | 101 bitmap_gates | 5/5 cases |
| redis | publication_gate | live_verified | 134 bitmap_gates | 26 bitmap_gates | 4/4 cases |
| redis | threshold_sentinel | live_verified | 543 bitmap_gates | 179 bitmap_gates | 4/4 cases |
