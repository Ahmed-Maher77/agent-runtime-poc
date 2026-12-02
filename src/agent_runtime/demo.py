"""End-to-end CLI demo proving all runtime skills (`python -m agent_runtime.demo`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

import fakeredis.aioredis
import httpx

from agent_runtime.config import RuntimeSettings
from agent_runtime.embeddings import TfidfSvdEmbedder
from agent_runtime.hitl import (
    ApprovalWorkflowManager,
    calibrate_threshold,
    load_historical_samples,
)
from agent_runtime.llm import FakeLLM, LLMMessage, build_llm_from_env
from agent_runtime.mcp_server import AgentMCPClient, MCPToolWorker
from agent_runtime.memory import (
    EpisodicMemory,
    SessionMessage,
    SessionState,
    ShortTermMemory,
    TenantAccessDeniedError,
    TenantContext,
    VectorFactStore,
    WorkingMemoryCompressor,
    total_tokens,
)
from agent_runtime.orchestration import (
    AnalystWorker,
    ConsensusEngine,
    ConsensusVoterWorker,
    ReviewerWorker,
    Supervisor,
)
from agent_runtime.structured import (
    AgentAnalysisV2,
    StructuredOutputMetrics,
    StructuredOutputRunner,
    build_default_registry,
)
from agent_runtime.telemetry import TracingManager


async def run_demo(write_report_path: Path | None = None) -> str:
    """Execute the full runtime walkthrough and optionally save a markdown report."""
    settings = RuntimeSettings()
    llm = build_llm_from_env(settings)
    is_stub = isinstance(llm, FakeLLM)

    lines: list[str] = []
    if is_stub:
        lines.append("Generated with a deterministic stub model — not real model quality")
        lines.append("")

    lines.extend(
        [
            "# Agent Runtime POC — End-to-End Demo Transcript",
            "",
            f"- **LLM Provider:** `{llm.provider_name}` (`{llm.model_name}`)",
            "- **Embedder:** `TfidfSvdEmbedder` (local)",
            "",
        ]
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        redis_client = fakeredis.aioredis.FakeRedis()

        # 1. S09-P2 / S09-P3: Memory + Tenant ACL + Compression
        corpus = [
            "Increase Redis max_connections to 64 and enable health_check_interval.",
            "Renew ingress TLS certificates 30 days early via cert-manager.",
            "Pause low-confidence actions in Redis and batch low-priority Slack alerts.",
        ]
        embedder = TfidfSvdEmbedder(dim=16).fit(corpus)
        vstore = VectorFactStore(embedder=embedder)
        episodic = EpisodicMemory(embedder=embedder)
        stm = ShortTermMemory(redis_client)

        acme = TenantContext(tenant_id="acme", principal_id="demo-agent")
        beta = TenantContext(tenant_id="beta", principal_id="beta-intruder")

        vstore.add_facts(acme, "acme", [(f"fact-{i}", "ops", txt) for i, txt in enumerate(corpus)])
        episodic.record_event(
            acme,
            tenant_id="acme",
            session_id="demo-sess",
            actor="analyst",
            event_type="finding",
            content=corpus[0],
        )
        await stm.save_session(
            acme,
            SessionState(
                tenant_id="acme",
                session_id="demo-sess",
                messages=[SessionMessage(role="user", content="Investigate Redis pool errors")],
                variables={"ticket": "INC-404"},
            ),
            ttl_seconds=120.0,
        )
        cross_tenant_blocked = False
        try:
            vstore.search(beta, "acme", "Redis")
        except TenantAccessDeniedError:
            cross_tenant_blocked = True

        history = [
            LLMMessage(role="system", content="You are an SRE incident coordinator."),
            LLMMessage(
                role="user",
                content=(
                    "Turn 1: check database replication lag across primary and standby shards."
                ),
            ),
            LLMMessage(
                role="assistant",
                content="Turn 1: replication lag is below 200ms across all healthy nodes.",
            ),
            LLMMessage(
                role="user",
                content=("Turn 2: inspect Redis connection pool exhaustion during checkout surge."),
            ),
            LLMMessage(
                role="assistant",
                content="Turn 2: checkout pool reached 100% saturation at 14:02 UTC.",
            ),
        ]
        raw_tok = total_tokens(history)
        compressed = WorkingMemoryCompressor(max_tokens=75, keep_recent=2).compress(history)
        comp_tok = total_tokens(compressed)

        top_hit = vstore.search(acme, "acme", "Redis pool saturation", top_k=1)[0].fact.fact_id
        event_count = len(episodic.list_events(acme, "acme"))
        lines.extend(
            [
                "## 1. Memory, Tenant Isolation & Compression (S09-P2 / S09-P3)",
                f"- Top vector retrieval hit: `{top_hit}`",
                f"- Episodic events recorded for `acme`: `{event_count}`",
                f"- Cross-tenant read blocked (`beta -> acme`): `{cross_tenant_blocked}`",
                f"- Working-memory compression: `{raw_tok}` -> `{comp_tok}` tokens "
                "(budget `<= 75`)",
                "",
            ]
        )

        # 2. S11-P2 / S11-P3: Official MCP SDK stdio ClientSession + JSONL Audit
        mcp_audit = tmp_path / "mcp_demo_audit.jsonl"
        mcp_client = AgentMCPClient(audit_log_path=str(mcp_audit))
        async with mcp_client.connect_stdio() as session:
            kb_v2 = await mcp_client.call_tool_json(
                session,
                "search_knowledge",
                {"query": "Redis max_connections", "tenant_id": "default", "top_k": 1},
            )
            kb_v1 = await mcp_client.call_tool_json(
                session,
                "search_knowledge_v1",
                {"query": "TLS renewal", "tenant_id": "default"},
            )
            ver = await session.read_resource("runtime://server/version")
            ver_json = json.loads(getattr(ver.contents[0], "text", "{}"))
            prompt = await session.get_prompt(
                "incident_triage_prompt",
                arguments={"service": "checkout-api", "severity": "high"},
            )
        audit_entries = [
            json.loads(line) for line in mcp_audit.read_text(encoding="utf-8").splitlines() if line
        ]
        audit_prefix = audit_entries[0]["args_hash"][:12]
        lines.extend(
            [
                "## 2. Official MCP SDK Session & Audit (S11-P2 / S11-P3)",
                f"- MCP server resource `runtime://server/version`: `{ver_json.get('version')}`",
                f"- `search_knowledge` top hit: `{kb_v2['results'][0]['fact_id']}`",
                f"- Deprecated `search_knowledge_v1` notice: `{kb_v1['deprecation_notice']}`",
                f"- Prompt template `incident_triage_prompt` messages: `{len(prompt.messages)}`",
                f"- JSONL audit entries written: `{len(audit_entries)}` "
                f"(first args_hash prefix `{audit_prefix}...`)",
                "",
            ]
        )

        # 3. S07-P1/P2/P3: Multi-Agent Supervisor, Bidirectional Handoffs, Consensus & OTel
        tracing = TracingManager()
        supervisor = Supervisor(
            workers=[
                MCPToolWorker(client=mcp_client),
                AnalystWorker(route_to_reviewer=True),
                ReviewerWorker(),
            ],
            tracing=tracing,
            max_steps=8,
        )
        orch = await supervisor.run(
            "Triage Redis pool exhaustion",
            initial_agent="analyst",
            correlation_id="demo-corr-01",
            voters=[
                ConsensusVoterWorker("voter-sre", "scale_pool", confidence=0.92),
                ConsensusVoterWorker("voter-db", "scale_pool", confidence=0.86),
                ConsensusVoterWorker("voter-net", "reject", confidence=0.75, should_fail=True),
            ],
            consensus_engine=ConsensusEngine(min_quorum=2),
        )
        spans = tracing.get_finished_spans()
        trace_ids = {f"{s.context.trace_id:032x}" for s in spans}
        handoff_path = " -> ".join(h.target_agent for h in orch.handoffs)
        approved = orch.final_output.get("approved")
        revisions = orch.final_output.get("revision_count")
        cons_decision = orch.consensus.decision if orch.consensus else "n/a"
        cons_quorum = orch.consensus.quorum_met if orch.consensus else False
        iso_failures = list(orch.partial_failures.keys())
        lines.extend(
            [
                "## 3. Multi-Agent Orchestration, Consensus & OTel (S07-P1 / P2 / P3)",
                f"- Handoff path: `{handoff_path}`",
                f"- Reviewer approved after revision: `{approved}` (revisions={revisions})",
                f"- Consensus decision: `{cons_decision}` "
                f"(quorum_met={cons_quorum}, isolated failures={iso_failures})",
                f"- OTel spans captured: `{len(spans)}` sharing trace_id "
                f"`{next(iter(trace_ids))}` and correlation_id `{orch.correlation_id}`",
                "",
            ]
        )

        # 4. S13-P3: Structured Output Repair Loop, v1->v2 Migration & /metrics
        metrics = StructuredOutputMetrics()
        scripted_llm = (
            FakeLLM(
                responses=[
                    "not valid json",
                    (
                        '{"schema_version": "1.0", "summary": "Redis pool saturated", '
                        '"risk_level": "high", "confidence": 0.91, '
                        '"recommendations": ["Raise max_connections to 64"]}'
                    ),
                ]
            )
            if is_stub
            else llm
        )
        runner = StructuredOutputRunner(
            scripted_llm,
            metrics=metrics,
            registry=build_default_registry(),
            max_attempts=3,
            base_delay_s=0.0,
        )
        structured = await runner.generate_structured(
            [LLMMessage(role="user", content="Return AgentAnalysis JSON")],
            AgentAnalysisV2,
            schema_name="AgentAnalysis",
            target_version="2.0",
        )
        v_rate = metrics.get_violation_rate("AgentAnalysis", "2.0")
        lines.extend(
            [
                "## 4. Structured Output Repair, Migration & Prometheus (S13-P3)",
                f"- Attempts: `{structured.attempts}`, repaired: `{structured.repaired}`, "
                f"migrated_from: `{structured.migrated_from}`",
                f"- Violation rate (`AgentAnalysis@2.0`): `{v_rate:.4f}`",
                "",
            ]
        )

        # 5. S12-P2/P3: Calibration, Pause/Persist/Resume via FastAPI Webhook, Fatigue Batching
        data_file = Path(__file__).resolve().parents[2] / "data" / "historical_confidence.json"
        cal = calibrate_threshold(load_historical_samples(data_file))
        from agent_runtime.api.app import create_app

        # In-process demo only: throwaway credentials, never reachable over a network.
        demo_secret = "demo-only-webhook-secret"
        demo_settings = settings.model_copy(
            update={
                "approval_webhook_secret": demo_secret,
                "mcp_api_keys": "demo-api-key:demo-operator:acme",
                "enable_demo_confidence_override": True,
            }
        )
        run_headers = {"X-API-Key": "demo-api-key"}
        approval_headers = {"X-Webhook-Secret": demo_secret}
        app = create_app(
            settings=demo_settings,
            redis_client=redis_client,
            llm=llm,
            metrics=metrics,
            audit_dir=tmp_path / "api_logs",
        )
        # Override calibrated threshold explicitly
        hitl: ApprovalWorkflowManager = app.state.hitl
        hitl.threshold = cal.threshold

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://demo.local",
            ) as api,
        ):
            low_run = await api.post(
                "/runs",
                json={
                    "tenant_id": "acme",
                    "session_id": "demo-sess",
                    "task": "Apply Redis config change",
                    "confidence_override": 0.62,
                    "priority": "high",
                },
                headers=run_headers,
            )
            paused_json = low_run.json()
            approval_id = paused_json["approval_id"]

            # Enqueue 2 LOW-priority items to show fatigue batching
            await api.post(
                "/runs",
                json={
                    "tenant_id": "acme",
                    "session_id": "demo-sess",
                    "task": "Tag stale backup snapshot",
                    "confidence_override": 0.55,
                    "priority": "low",
                },
                headers=run_headers,
            )
            await api.post(
                "/runs",
                json={
                    "tenant_id": "acme",
                    "session_id": "demo-sess",
                    "task": "Prune old debug index",
                    "confidence_override": 0.58,
                    "priority": "low",
                },
                headers=run_headers,
            )
            pending_before = (await api.get("/approvals/pending", headers=approval_headers)).json()
            flushed = (await api.post("/approvals/flush-batch", headers=approval_headers)).json()

            resumed = (
                await api.post(
                    "/approvals/webhook",
                    json={
                        "approval_id": approval_id,
                        "decision": "approved",
                        "approver_id": "ahmed.maher@example.com",
                        "comment": "Approved during demo walkthrough",
                    },
                    headers=approval_headers,
                )
            ).json()
            audit_resp = (await api.get("/approvals/audit", headers=approval_headers)).json()

        c = cal.confusion
        lines.extend(
            [
                "## 5. HITL Calibration, Pause/Resume Webhook & Fatigue Prevention (S12-P2 / P3)",
                f"- Calibrated confidence threshold: `{cal.threshold:.2f}` "
                f"(TP={c.tp}, FP={c.fp}, FN={c.fn}, TN={c.tn}, recall={c.recall:.2%})",
                f"- Paused run `{paused_json['run_id']}` (`status={paused_json['status']}`) "
                f"-> resumed via `/approvals/webhook` (`status={resumed['status']}`, "
                f"approver=`{resumed['approver_id']}`)",
                "- Pending priority queue size before decision: "
                f"`{len(pending_before['pending'])}`; "
                f"low-priority buffered: `{pending_before['low_priority_buffered']}` "
                f"-> flushed in single digest (`count={len(flushed['digest']['items'])}`)",
                f"- Approval audit entries recorded: `{len(audit_resp['entries'])}`",
                "- Demo-only note: escalation is forced with `confidence_override`, which is "
                "disabled by default (`ENABLE_DEMO_CONFIDENCE_OVERRIDE`); the API calls used "
                "an API key bound to tenant `acme` and the webhook secret",
                "",
            ]
        )

        close_fn = getattr(redis_client, "aclose", None)
        if close_fn is not None:
            await close_fn()

    output = "\n".join(lines)
    if write_report_path is not None:
        write_report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report_path.write_text(output, encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end Agent Runtime POC demo")
    parser.add_argument("--write-report", type=Path, default=None)
    args = parser.parse_args()
    transcript = asyncio.run(run_demo(write_report_path=args.write_report))
    print(transcript)


if __name__ == "__main__":
    main()
