import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "@playwright/test";

// Driven by `python -m eval.mac_demo_soak`, which starts the instrumented servers first.
const output = process.env.SATQUERY_SOAK_OUTPUT;
const rounds = Number(process.env.SATQUERY_SOAK_ROUNDS ?? "10");
// With SATQUERY_COMPARE=1 every question also runs the plain-model comparison, so memory covers it.
const compare = process.env.SATQUERY_COMPARE === "1";
const QUESTIONS = [
  ["How many ships are in this image?", "qwen-counting-v2"],
  ["Locate a yellow ship.", "qwen-grounding-v1"],
  ["Are there boats visible in the image?", "qwen2.5vl-3b"],
] as const;

test("three-path memory soak on 07272.jpg", async ({ page }) => {
  test.skip(!output, "Run through python -m eval.mac_demo_soak");
  test.setTimeout(60 * 60_000);
  await page.goto("/ask");
  await page.getByLabel("Image source for upload").selectOption("aerial");
  await page.getByLabel("Upload image").setInputFiles(resolve("../data/demo/grounding/07272.jpg"));
  await expect(page.getByRole("combobox", { name: "Scene", exact: true })).toHaveValue(/^upload_/);
  if (compare) await page.getByLabel("Compare with a plain AI").check();
  const question = page.getByRole("textbox", { name: "Question" });
  const submit = page.getByRole("button", { name: "Ask", exact: true });
  const records = [];
  for (let round = 1; round <= rounds; round++) {
    for (const [text, expectedTool] of QUESTIONS) {
      await question.fill(text);
      const reply = page.waitForResponse((response) =>
        response.request().method() === "POST" && new URL(response.url()).pathname === "/ask",
      { timeout: 10 * 60_000 });
      const started = Date.now() / 1000;
      await submit.click();
      const response = await reply;
      const ended = Date.now() / 1000;
      const answer = await response.json();
      const primary = answer.primary ?? null;
      records.push({
        round, question: text, expected_tool: expectedTool, started, ended,
        latency_s: ended - started, http_status: response.status(), status: answer.status,
        text: answer.text, refusal_reason: answer.refusal_reason ?? null, tool: primary?.tool ?? null,
        value: primary?.value ?? null, evidence: (primary?.evidence ?? []).map((e: { summary: unknown }) => e.summary),
        ...(compare ? { compare_plain: answer.compare_plain ?? null } : {}),
      });
      writeFileSync(output!, JSON.stringify(records, null, 2));
    }
  }
  const wrong = records.filter((r) => r.tool !== r.expected_tool);
  expect(wrong, "every question must be served by its expected tool").toEqual([]);
  if (compare) {
    expect(records.filter((r) => r.compare_plain?.outcome !== "answered"), "every comparison must run").toEqual([]);
  }
});
