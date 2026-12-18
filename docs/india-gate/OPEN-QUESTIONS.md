# Labelling decisions — RESOLVED

- **Assignment.** Eight regions, 40 centres per region and at least 30 usable chips per region. Soham gets all 320 IDs. Aalef gets the fixed 80-ID random subset.
- **Presence threshold.** Use at least roughly 5% of the full chip by eye. Use `?` when the threshold call is unclear on a usable chip.
- **Dominant class.** Use the clearly largest class marked `1`. Leave it blank when the dominant cover is unlisted, no class qualifies or the lead is uncertain.
- **Exclusion.** Set `cloud_or_nodata=1` if cloud, shadow or missing pixels obscure at least half the chip, or the organiser confirms an unavailable chip. Keep the row, leave all five presence cells and `dominant_class` blank, and record the reason in `note`.
- **Time per chip.** Aim for one minute. Stop at two minutes and mark unresolved classes `?` on usable chips.
- **Sharing and submission.** Share Aalef's assigned PNG pairs and blank template via a private link accessible through Aalef's own account if sign-in is required. Use a separate private submission route. If Soham collects both CSVs, he submits his before opening Aalef's.
- **Low agreement.** Once both v1 sheets are locked, review only the disagreed known binary pairs for each supported class with original kappa below 0.60. Agree final labels and write a short clarification. Soham applies it to that class across all his usable chips before scoring. Keep original sheets in `labels/india-gate/v1/` and adjudicated sheets and clarifications in `labels/india-gate/v2/`. Report original kappa, final agreed labels in the private evidence, the clarification and how many of Soham’s labels changed.

Both raters work independently through v1. Neither uses the other person's account or receives the other person's original sheet. AI may explain the process and troubleshoot text-only tool errors. Chip interpretation and adjudication are reserved for the two human labellers. [Gate protocol](../gates/INDIA-LANDCOVER-GATE.md)
