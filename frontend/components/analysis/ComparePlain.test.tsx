import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import type { AskAnswer } from "@/lib/api";
import { AskWorkspace } from "./AskWorkspace";
import { PlainColumn } from "./ComparePlain";
import { TrustPanel } from "./TrustPanel";
// Fixtures carry synthetic outputs only (marked "_derived"); the plain reply below is synthetic too.
import checksNotRun from "@/test/__fixtures__/trust/checks_not_run.json";
import vqa from "@/test/__fixtures__/trust/low_confidence_vqa.json";

afterEach(() => vi.unstubAllGlobals());

const PLAIN = { outcome: "answered", text: "Synthetic plain reply:\n456 ships." };

function serve(health: Record<string, unknown>) {
  const urls: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: string) => {
    urls.push(input);
    const url = new URL(input);
    const responses: Record<string, unknown> = {
      "/health": { status: "ready", unavailable_on_host: {}, disabled_by_decision: {}, capability_checks: {}, ...health },
      "/scenes/fetch": {
        scene_ref: { pack_id: "fresh-backups", patch_id: "ludhiana-s2" }, image: "data:image/png;base64,",
        preview_kind: "RGB quicklook", scene: { sensor: "S2", source: "Earth Search", acquired: "2026-10-28", cloud_pct: null },
      },
      "/ask": { ...checksNotRun.answer, ...(url.search === "?compare=1" ? { compare_plain: PLAIN } : {}) },
      [`/trace/${checksNotRun.answer.trace_id}`]: checksNotRun.trace,
    };
    return new Response(JSON.stringify(responses[url.pathname] ?? {}), { status: url.pathname in responses ? 200 : 503 });
  }));
  render(<AskWorkspace />);
  return urls;
}

async function ask() {
  fireEvent.change(screen.getByLabelText("Place or latitude, longitude"), { target: { value: "Ludhiana" } });
  fireEvent.change(screen.getByLabelText("Start date (UTC)"), { target: { value: "2026-10-28" } });
  fireEvent.click(screen.getByRole("button", { name: /^Ask$/ }));
  await screen.findByRole("region", { name: "Result" });
}

it("flag off: no toggle, plain /ask, one column", async () => {
  const urls = serve({});
  await ask();
  expect(screen.queryByLabelText("Compare with a plain AI")).not.toBeInTheDocument();
  expect(urls.filter((u) => new URL(u).pathname === "/ask").map((u) => new URL(u).search)).toEqual([""]);
  expect(screen.queryByRole("region", { name: "Plain model — no checks, no gates" })).not.toBeInTheDocument();
});

it("flag on: toggle asks for the comparison and shows both columns, trust panel only for SatQuery", async () => {
  const urls = serve({ compare: true });
  fireEvent.click(await screen.findByLabelText("Compare with a plain AI"));
  await ask();
  expect(urls.filter((u) => new URL(u).pathname === "/ask").map((u) => new URL(u).search)).toEqual(["?compare=1"]);
  const plain = await screen.findByRole("region", { name: "Plain model — no checks, no gates" });
  expect(within(plain).getByText(/Synthetic plain reply:\s+456 ships\./)).toHaveClass("whitespace-pre-wrap");
  expect(plain).toHaveTextContent("Same base model without SatQuery's adapters, gates or abstention. For comparison only.");
  expect(within(plain).queryByRole("group", { name: "Why trust this answer?" })).not.toBeInTheDocument();
  expect(within(plain).queryByText("validated domain")).not.toBeInTheDocument();
  const result = screen.getByRole("region", { name: "Result" });
  expect(within(result).getByRole("group", { name: "Why trust this answer?" })).toBeInTheDocument();
  expect(within(result).queryByText(/Synthetic plain reply/)).not.toBeInTheDocument();
  expect(screen.getByRole("heading", { name: "SatQuery" })).toBeInTheDocument();
});

it("flag on, toggle unticked: plain /ask", async () => {
  const urls = serve({ compare: true });
  await screen.findByLabelText("Compare with a plain AI");
  await ask();
  expect(urls.filter((u) => new URL(u).pathname === "/ask").map((u) => new URL(u).search)).toEqual([""]);
});

it("a not-run comparison shows its reason verbatim", () => {
  render(<PlainColumn plain={{ outcome: "not_run", reason: "The plain model did not answer within 60 s." }} />);
  expect(screen.getByText("Not run: The plain model did not answer within 60 s.")).toBeInTheDocument();
});

it("a compare_plain trace event does not change any trust panel row", () => {
  const { container: before } = render(<TrustPanel answer={vqa.answer as AskAnswer} trace={vqa.trace} />);
  const html = before.innerHTML;
  const event = { trace_id: vqa.answer.trace_id, phase: "compare_plain", model_id: "Qwen/Qwen2.5-VL-3B-Instruct",
    adapters: "disabled", prompt: "question verbatim", max_new_tokens: 50, outcome: "answered", text: "synthetic" };
  const { container: after } = render(<TrustPanel answer={vqa.answer as AskAnswer} trace={{ ...vqa.trace, events: [...vqa.trace.events, event] }} />);
  expect(after.innerHTML).toBe(html);
});
