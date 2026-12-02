# ADR-0003: Tenant-Partitioned Memory Architecture and Budgeted Compression

## Status
Accepted

## Context
Agent sessions need short-term TTL state, long-term semantic fact recall, timestamped episodic event logs, strict multi-tenant isolation, and bounded context windows.

## Decision
1. Enforce `TenantAccessController` (`authorize_read` / `authorize_write`) on every operation across `ShortTermMemory`, `VectorFactStore`, and `EpisodicMemory`.
2. Partition Redis short-term keys under `tenant:{tenant_id}:stm:{session_id}` with millisecond/second TTLs (`psetex`/`setex`), and partition vector/episodic stores per `tenant_id` keyspace.
3. Implement `WorkingMemoryCompressor` to preserve system prompts and recent turns while summarizing older turns and hard-capping total estimated tokens at `<= max_tokens`.

## Consequences
- Cross-tenant reads/writes and read-only mutations fail closed with `TenantAccessDeniedError`.
- Token budgets cannot be exceeded even with oversized turns.
