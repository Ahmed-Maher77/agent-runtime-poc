# Postmortem: False-Positive Loop Detection on Bidirectional Agent Handoffs

## Incident Summary
During verification of bidirectional `analyst <-> reviewer` revision handoffs in `Supervisor.run()`, legitimate multi-turn revisions were falsely aborted on step 3 with `LoopDetectedError: Loop detected routing to 'analyst' for task='analyze outage'`. The same defect also caused forward-progressing stateful loops (`test_max_steps_enforced`) to trip `LoopDetectedError` before reaching `max_steps`.

## Observed Failure Output
Captured directly from `pytest tests/test_orchestration.py -v` before the fix:

```text
tests/test_orchestration.py::test_dynamic_routing_and_bidirectional_revision_handoff FAILED [ 25%]
tests/test_orchestration.py::test_loop_detection_blocks_identical_state_and_respects_ttl PASSED [ 50%]
tests/test_orchestration.py::test_max_steps_enforced FAILED              [ 75%]
tests/test_orchestration.py::test_partial_failure_isolation_and_consensus_voting PASSED [100%]

>                   raise LoopDetectedError(
                        f"Loop detected routing to {current_agent!r} for task={current_subtask!r}"
                    )
E                   agent_runtime.orchestration.loop_guard.LoopDetectedError: Loop detected routing to 'analyst' for task='analyze outage'

src\agent_runtime\orchestration\supervisor.py:130: LoopDetectedError
```

## Root Cause
`compute_state_fingerprint(target_agent, task, payload)` in `src/agent_runtime/orchestration/loop_guard.py` initially hashed only `f"{target_agent}::{task}"` to avoid including per-hop metadata such as `handoff_id` and `created_at`.

Because `task` stays constant across a bidirectional revision cycle (`analyst` -> `reviewer` -> `analyst`), step 3 (`reviewer` returning `needs_revision` with `revision_notes` back to `analyst`) produced the exact same SHA-256 fingerprint as step 1 (`supervisor` -> `analyst`), even though the handoff payload had materially changed (`draft`, `checks_included`, `revision_notes`).

## Resolution
1. Updated `compute_state_fingerprint` in `src/agent_runtime/orchestration/loop_guard.py` to hash a canonical JSON structure (`sort_keys=True`) containing `target_agent`, `task`, and `stable_payload` (filtering only volatile transport keys: `handoff_id`, `created_at`, `trace_context`, `step`).
2. Verified that:
   - Legitimate bidirectional revision handoffs (`analyst` -> `reviewer` -> `analyst` with `revision_notes` -> `reviewer` approved) receive distinct fingerprints and complete in 4 steps.
   - True no-progress loops (same `target_agent`, `task`, and unchanged payload within TTL) still trigger `LoopDetectedError`.
   - Monotonically advancing state (`counter` incrementing) progresses until `MaxStepsExceededError` at `max_steps`.

## Regression Verification
- `tests/test_orchestration.py::test_dynamic_routing_and_bidirectional_revision_handoff`
- `tests/test_orchestration.py::test_loop_detection_blocks_identical_state_and_respects_ttl`
- `tests/test_orchestration.py::test_max_steps_enforced`
