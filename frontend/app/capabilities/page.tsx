import type { Metadata } from "next";
import { CapabilitiesPanel, type Capability } from "@/components/status/CapabilitiesPanel";
import { API_URL, type getAskCapabilities } from "@/lib/api";

export const metadata: Metadata = { title: "Capabilities" };

export default async function CapabilitiesPage() {
  const apiBase = process.env.SATQUERY_INTERNAL_API_URL ?? (API_URL || "http://127.0.0.1:8000");
  const response = await fetch(`${apiBase}/capabilities`, { cache: "no-store" }).catch(() => null);
  const catalog: (Awaited<ReturnType<typeof getAskCapabilities>> & { evidence: Capability[] }) | null =
    response?.ok ? await response.json() : null;
  const runtime = Object.fromEntries(["Counting", "Grounding"].map((name) => {
    const cap = catalog?.capabilities.find((entry) => entry.capability === name.toLowerCase());
    const available = cap?.available && (name !== "Grounding" || cap.tool === "qwen-grounding-v1");
    return [name, available ? "Available on this host." : "Unavailable live; Kaggle-validated results only."];
  }));
  return (
    <main>
      <h1 className="text-[42px] sm:text-[54px]">Capabilities</h1>
      {catalog?.domain_rules && <p className="mt-4 text-sm">{catalog.domain_rules}</p>}
      {catalog ? <CapabilitiesPanel rows={catalog.evidence} runtime={runtime} /> : (
        <p role="status" className="mt-6">The local capabilities API is unavailable.</p>
      )}
    </main>
  );
}
