# Decisions for Soham before labelling

> **Independence rules**
>
> - Aalef must never be given or use Soham’s login for any account.
> - Aalef’s AI may only explain the process, general class definitions, the CSV format, and tool errors. It must never open, view, describe or interpret a chip image, or suggest, confirm or correct a label. If Aalef shares an image or asks “what is this?”, the AI must refuse and point to the labeller guide.
> - Aalef and Soham must wait until both CSVs are submitted before discussing any specific chip. Aalef must never see Soham’s labels or the model’s output.

- **Presence threshold.** Use at least roughly 5% of the full chip by eye. Use `?` when the threshold call is unclear.
- **Dominant class.** Use the clearly largest class marked `1`. Leave it blank when the dominant cover is unlisted, no class qualifies, or the lead is uncertain.
- **Exclusion.** Use `cloud_or_nodata=1` when cloud, cloud shadow or missing pixels obscure at least half the chip. Use `?` for uncertain classes on chips below that cutoff.
- **Time per chip.** Aim for one minute. Stop at two minutes and mark unresolved classes `?`.
- **Sharing and submission.** Use a private download link for Aalef’s assigned PNG pairs and blank template, accessible through Aalef’s own account if sign-in is required. Send a separate private submission route. If Soham collects both CSVs, have him submit his own before opening Aalef’s.
