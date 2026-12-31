# Latent IR Synthesis Summary

| Target | Task | Tier | Status | Rounds | Estimated Cost |
|---|---|---:|---|---:|---|
| mqtt | branch_select | 1 | accepted | 3 | 15 session_slots |
| mqtt | bounded_loop_sum | 1 | accepted | 1 | 120 session_slots |
| mqtt | fail_no_rollback | 1 | accepted | 1 | 4 session_slots |
| mqtt | publication_gate | 2 | accepted | 1 | 20 session_slots |
| mqtt | threshold_sentinel | 2 | accepted | 1 | 139 session_slots |
| mqtt | multiparty_approval | 2 | accepted | 1 | 29 session_slots |
| mqtt | memory_copy | 3 | accepted | 1 | 4 session_slots |
| redis | branch_select | 1 | accepted | 3 | 125 bitmap_gates |
| redis | bounded_loop_sum | 1 | accepted | 1 | 408 bitmap_gates |
| redis | fail_no_rollback | 1 | accepted | 1 | 6 bitmap_gates |
| redis | publication_gate | 2 | accepted | 1 | 134 bitmap_gates |
| redis | threshold_sentinel | 2 | accepted | 1 | 543 bitmap_gates |
| redis | multiparty_approval | 2 | accepted | 1 | 151 bitmap_gates |
| redis | memory_copy | 3 | accepted | 1 | 4 bitmap_gates |
| modbus | branch_select | 1 | refused_infeasible | 1 | n/a |
| modbus | bounded_loop_sum | 1 | refused_infeasible | 1 | n/a |
| modbus | fail_no_rollback | 1 | refused_capability_gate | 1 | 2 register_transactions |
| modbus | publication_gate | 2 | refused_infeasible | 1 | n/a |
| modbus | threshold_sentinel | 2 | refused_infeasible | 1 | n/a |
| modbus | multiparty_approval | 2 | refused_infeasible | 1 | n/a |
| modbus | memory_copy | 3 | accepted | 2 | 4 register_transactions |
