import { render, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import type { AskAnswer } from "@/lib/api";
import { TrustPanel } from "./TrustPanel";
// Recorded live from the finale profile (see each file); answered_derived.json is derived, not recorded.
import abstained from "@/test/__fixtures__/trust/abstained_low_confidence.json";
import answered from "@/test/__fixtures__/trust/answered_derived.json";
import checksNotRun from "@/test/__fixtures__/trust/checks_not_run.json";
import grounding from "@/test/__fixtures__/trust/low_confidence_grounding.json";
import vqa from "@/test/__fixtures__/trust/low_confidence_vqa.json";
import refusedCloud from "@/test/__fixtures__/trust/refused_cloud.json";
import refusedInput from "@/test/__fixtures__/trust/refused_input.json";

type Fixture = { answer: unknown; trace: { events: Record<string, unknown>[]; verified: boolean } };

function show({ answer, trace }: Fixture, override: Partial<AskAnswer> = {}) {
  render(<TrustPanel answer={{ ...(answer as AskAnswer), ...override }} trace={trace} />);
  const rows = Object.fromEntries(screen.getAllByRole("term").map((dt) => [dt.textContent, dt.nextElementSibling as HTMLElement]));
  return (label: string) => within(rows[label]).getByText((_, el) => el === rows[label]);
}

it("is closed by default and opens to plain-English rows", () => {
  render(<TrustPanel answer={checksNotRun.answer as AskAnswer} trace={checksNotRun.trace} />);
  const panel = screen.getByRole("group", { name: "Why trust this answer?" });
  expect(panel).not.toHaveAttribute("open");
  expect(within(panel).getByText("Why trust this answer?").tagName).toBe("SUMMARY");
});

it("checks_not_run: validated counting, cloud and statistics not checked, abstention rule recorded", () => {
  const row = show(checksNotRun);
  expect(row("Model")).toHaveTextContent("qwen-counting-v2");
  const hash = screen.getByLabelText(/^SHA-256 d43e6bab402b/);
  expect(hash).toHaveTextContent(/^d43e6bab402b$/);
  expect(hash).toHaveAttribute("title", "d43e6bab402bb521385b5318308a8f507988f858ce7d2e96829360ce3681a579");
  expect(row("Tested?")).toHaveTextContent("validated domainImagery of the type this tool's gate scored.Tool status: validated");
  expect(row("Gate")).toHaveTextContent("Abstention rule CONFIDENCE-COUNT-V1, gate commit 65e6644, selection commit df13c3c");
  const checks = row("Checks run");
  expect(checks).toHaveTextContent("Cloud cover: not checked (no cloud metadata)");
  expect(checks).toHaveTextContent("India region: not recorded");
  expect(checks).toHaveTextContent("No-data pixels: not recorded");
  expect(checks).toHaveTextContent("Image statistics: not checked (no band statistics for this tool)");
  expect(checks).toHaveTextContent("Abstention: count given (score above the frozen abstention threshold)");
  expect(row("Refused or withheld?")).toHaveTextContent(/^No$/);
  expect(row("Receipt")).toHaveTextContent(`Trace chain verified ✓Record id: ${checksNotRun.answer.trace_id}`);
});

it("low_confidence grounding: unverified domain and no gate recorded", () => {
  const row = show(grounding);
  expect(row("Model")).toHaveTextContent("qwen-grounding-v1");
  expect(row("Tested?")).toHaveTextContent("outside tested domain, unverifiedNot covered by a gate");
  expect(row("Gate")).toHaveTextContent(/^not recorded$/);
  expect(row("Checks run")).toHaveTextContent("Abstention: not recorded");
});

it("low_confidence VQA: base model, unvalidated, checkpoint not recorded", () => {
  const row = show(vqa);
  expect(row("Model")).toHaveTextContent("qwen2.5vl-3bVersion: Qwen/Qwen2.5-VL-3B-InstructCheckpoint SHA-256: not recorded");
  expect(row("Tested?")).toHaveTextContent("Tool status: experimental, not validated");
  expect(row("Gate")).toHaveTextContent(/^not recorded$/);
});

it("abstained_low_confidence: count withheld below the frozen threshold", () => {
  const row = show(abstained);
  expect(row("Model")).toHaveTextContent("qwen-counting-v2Version: not recorded");
  expect(row("Refused or withheld?")).toHaveTextContent("Yes, withheld: score below the frozen abstention threshold");
  expect(row("Checks run")).toHaveTextContent("Abstention: count withheld: score below the frozen abstention threshold");
  expect(row("Gate")).toHaveTextContent("CONFIDENCE-COUNT-V1");
  expect(abstained.answer.evidence.some((e) => JSON.stringify(e).includes("0.66"))).toBe(true);
  expect(screen.queryByText(/0\.66/)).not.toBeInTheDocument();  // the recorded uncalibrated score is never shown
});

it("refused for cloud: observed cloud, India region and no-data are shown as recorded", () => {
  const row = show(refusedCloud);
  expect(row("Model")).toHaveTextContent("landcover");
  expect(row("Refused or withheld?")).toHaveTextContent("Yes, refused: too cloudy for optical imagery");
  const checks = row("Checks run");
  expect(checks).toHaveTextContent("Cloud cover: refused: 99.98% cloud, over the 50% limit");
  expect(checks).toHaveTextContent("India region: checked: inside India");
  expect(checks).toHaveTextContent("No-data pixels: checked: 0% no-data, within the 50% limit");
  expect(row("Tested?")).toHaveTextContent(/^not recordedTool status: not recorded$/);
});

it("refused input: the recorded refusal sentence is shown", () => {
  const row = show(refusedInput);
  expect(row("Refused or withheld?")).toHaveTextContent("Yes, refused: No answer: counting and grounding require optical imagery.");
  expect(row("Checks run")).toHaveTextContent("Cloud cover: not recorded");
});

it("answered (derived fixture): no warnings, nothing refused", () => {
  const row = show(answered);
  expect(row("Refused or withheld?")).toHaveTextContent(/^No$/);
  expect(row("Checks run")).toHaveTextContent("Image statistics: not recorded");
});

it("an unknown status or missing fields show not recorded instead of breaking", () => {
  render(<TrustPanel answer={{ status: "future_status", text: "", evidence: [], primary: null, refusal_reason: null,
    confidence: null, trace_id: "" } as unknown as AskAnswer} traceError="Trace unavailable." />);
  const rows = screen.getAllByRole("definition");
  expect(rows).toHaveLength(6);
  expect(rows[0]).toHaveTextContent("not recordedVersion: not recordedCheckpoint SHA-256: not recorded");
  expect(rows[4]).toHaveTextContent(/^not recorded$/);
  expect(rows[5]).toHaveTextContent("not recordedRecord id: not recorded");
});
