import type { ReactNode } from "react";
import type { AskAnswer } from "@/lib/api";
import {
  ABSTENTION, ABSTENTION_REASON, CHECK, CLOUD, DOMAIN, NODATA, NOT_RECORDED, RECEIPT, REFUSAL, REFUSED, REGION, SEP, STATS,
  TOOL_STATUS, TRUST, gateLine, hashLabel,
} from "@/lib/trustWording";

type Summary = Record<string, unknown>;
type Trace = { events: Record<string, unknown>[]; verified: boolean };

const str = (v: unknown) => (typeof v === "string" && v ? v : undefined);
const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? `${Number(v.toFixed(2))}` : undefined);

function cloudCheck(gate: Summary[]) {
  const limit = gate.find((s) => s.rule === "cloud_threshold");
  const cloud = gate.filter((s) => s.rule === "cloud");
  const observed = num(limit?.observed), threshold = num(limit?.threshold);
  // Uploads record "cloud unknown" and then "cloud pass": the warning decides, never the pass.
  if (cloud.some((s) => s.outcome === "refused")) return observed && threshold ? CLOUD.refused(observed, threshold) : REFUSAL.cloud;
  if (cloud.some((s) => s.warning === "cloud_unknown")) return CLOUD.unknown;
  if (cloud.some((s) => s.outcome === "fusion_route")) return CLOUD.fusion;
  if (cloud.some((s) => s.warning === "monsoon_mode")) return CLOUD.radar;
  if (cloud.some((s) => s.outcome === "pass") && observed && threshold) return CLOUD.checked(observed, threshold);
  if (cloud.some((s) => s.outcome === "not_applicable")) return CLOUD.notApplicable;
  return NOT_RECORDED;
}

function regionCheck(gate: Summary[]) {
  const outcome = str(gate.find((s) => s.rule === "region")?.outcome);
  return (outcome && (REGION as Record<string, string>)[outcome]) || NOT_RECORDED;
}

function nodataCheck(gate: Summary[]) {
  if (gate.some((s) => s.rule === "nodata" && s.outcome === "refused")) return NODATA.refused;
  const used = gate.find((s) => s.rule === "nodata_threshold");
  const observed = num(used?.observed), threshold = num(used?.threshold);
  return observed && threshold ? NODATA.checked(observed, threshold) : NOT_RECORDED;
}

function statsCheck(gate: Summary[]) {
  const ood = gate.filter((s) => s.rule === "ood");
  if (ood.some((s) => s.outcome === "shift")) return STATS.shift;
  if (ood.some((s) => s.warning === "ood_unknown")) return STATS.unknown;
  if (ood.some((s) => s.outcome === "not_applicable")) return STATS.notApplicable;
  if (ood.length && ood.every((s) => s.outcome === "pass")) return STATS.pass;
  return NOT_RECORDED;
}

const reasonWords = (reason?: string) => (reason ? ABSTENTION_REASON[reason] ?? reason : NOT_RECORDED);

function Hash({ value }: { value?: string }) {
  if (!value) return <>{NOT_RECORDED}</>;
  return <code title={value} aria-label={hashLabel(value)}>{value.slice(0, 12)}</code>;
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="grid gap-1 py-2 sm:grid-cols-[10rem_1fr]">
      <dt className="text-xs font-semibold text-deepgray">{label}</dt>
      <dd className="min-w-0 break-words text-sm">{children}</dd>
    </div>
  );
}

export function TrustPanel({ answer, trace, traceError }: { answer: AskAnswer; trace?: Trace; traceError?: string }) {
  const summaries = answer.evidence.map((e) => e.summary);
  const result = summaries.find((s) => str(s.type)) ?? {};
  const abstention = (typeof result.abstention === "object" && result.abstention !== null ? result.abstention : {}) as Summary;
  const events = trace?.events ?? [];
  const tool = answer.primary?.tool ?? str(summaries.find((s) => str(s.tool))?.tool)
    ?? str(events.find((e) => e.phase === "route" && e.rank === 1)?.tool);
  const toolStatus = str(summaries.find((s) => s.rule === "tool_available")?.status) ?? str(summaries.find((s) => str(s.tool_status))?.tool_status);
  const checkpoint = str(result.adapter_sha256) ?? str(events.find((e) => str(e.checkpoint_sha))?.checkpoint_sha);
  const domain = str(result.domain);
  const gate = str(abstention.gate);
  const gateCommit = str(abstention.gate_commit), selection = str(abstention.selection_commit);
  const refusalDetail = str(summaries.find((s) => s.outcome === "refused" && str(s.detail))?.detail);

  let refused: string = NOT_RECORDED;
  if (answer.status === "refused") {
    const code = answer.refusal_reason ?? "";
    refused = REFUSED.refused(refusalDetail ?? REFUSAL[code] ?? (code || NOT_RECORDED));
  } else if (answer.status === "abstained_low_confidence") {
    refused = REFUSED.withheld(reasonWords(str(abstention.reason)));
  } else if (answer.status === "answered" || answer.status === "low_confidence" || answer.status === "checks_not_run") {
    refused = REFUSED.no;
  }

  const abstained = str(abstention.outcome) === "abstained" ? ABSTENTION.abstained(reasonWords(str(abstention.reason)))
    : str(abstention.outcome) === "answered" ? ABSTENTION.answered : NOT_RECORDED;

  return (
    <details aria-label={TRUST.title} className="mt-4 rounded-xl border border-border bg-white px-4 py-2">
      <summary className="cursor-pointer text-sm font-medium">{TRUST.title}</summary>
      <dl className="mt-1 divide-y divide-border">
        <Row label={TRUST.model}>
          <p>{tool ?? NOT_RECORDED}</p>
          <p className="text-xs text-deepgray">{TRUST.version}{SEP}{(answer.primary && str(answer.primary.tool_version)) ?? NOT_RECORDED}</p>
          <p className="text-xs text-deepgray">{TRUST.checkpoint}{SEP}<Hash value={checkpoint} /></p>
        </Row>
        <Row label={TRUST.tested}>
          <p>{domain ?? NOT_RECORDED}</p>
          {domain && DOMAIN[domain] && <p className="text-xs text-deepgray">{DOMAIN[domain]}</p>}
          <p className="text-xs text-deepgray">{TRUST.toolStatus}{SEP}{toolStatus ? TOOL_STATUS[toolStatus] ?? toolStatus : NOT_RECORDED}</p>
        </Row>
        <Row label={TRUST.gate}>{gate && gateCommit && selection ? gateLine(gate, gateCommit, selection) : NOT_RECORDED}</Row>
        <Row label={TRUST.checks}>
          <ul className="space-y-0.5">
            <li>{CHECK.cloud}{SEP}{cloudCheck(summaries)}</li>
            <li>{CHECK.region}{SEP}{regionCheck(summaries)}</li>
            <li>{CHECK.nodata}{SEP}{nodataCheck(summaries)}</li>
            <li>{CHECK.stats}{SEP}{statsCheck(summaries)}</li>
            <li>{CHECK.abstention}{SEP}{abstained}</li>
          </ul>
        </Row>
        <Row label={TRUST.refused}>{refused}</Row>
        <Row label={TRUST.receipt}>
          <p>{traceError ? NOT_RECORDED : !trace ? RECEIPT.loading : trace.verified ? RECEIPT.verified : RECEIPT.broken}</p>
          <p className="break-all text-xs text-deepgray">{TRUST.recordId}{SEP}<code>{answer.trace_id || NOT_RECORDED}</code></p>
        </Row>
      </dl>
    </details>
  );
}
