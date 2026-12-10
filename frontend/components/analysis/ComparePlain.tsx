import type { AskAnswer } from "@/lib/api";

// SATQUERY_COMPARE wording, in one place.
export const COMPARE = {
  toggle: "Compare with a plain AI",
  satquery: "SatQuery",
  plain: "Plain model — no checks, no gates",
  note: "Same base model without SatQuery's adapters, gates or abstention. For comparison only.",
  notRun: "Not run: ",
};

// Display-only: the plain reply is shown verbatim, with no badges, boxes or trust panel.
export function PlainColumn({ plain }: { plain: NonNullable<AskAnswer["compare_plain"]> }) {
  return (
    <section aria-label={COMPARE.plain} className="panel min-w-0 p-5">
      <h2 className="text-sm font-semibold">{COMPARE.plain}</h2>
      <p className="mt-1 text-xs text-deepgray">{COMPARE.note}</p>
      <p className="mt-3 whitespace-pre-wrap break-words text-lg leading-relaxed">
        {plain.outcome === "answered" ? plain.text : `${COMPARE.notRun}${plain.reason ?? ""}`}
      </p>
    </section>
  );
}
