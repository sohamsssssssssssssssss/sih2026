# Aalef, start here

> **Independence rules**
>
> - You must never be given or use Soham’s login for any account. Use your own account if the file share requires one.
> - Your AI may only explain the process, general class definitions, the CSV format, and tool errors. It must never open, view, describe or interpret a chip image, or suggest, confirm or correct a label. If you share an image or ask “what is this?”, it must refuse and point to the labeller guide.
> - Work independently until both original CSVs are submitted and locked. Keep original sheets private and keep model outputs out of labelling and adjudication.

1. **Get your files.** Soham will send the private location and submission instructions before you start. The cohort is 40 centres per region across eight regions. Your private link contains the template for your 80 assigned IDs and PNG pairs for the available chips. Download and unzip with your usual file manager if needed. Your built-in image viewer and a text editor or spreadsheet app are enough.
2. **Read the [labeller guide](LABELLER-GUIDE.md).** Use the confirmed presence, exclusion and time rules. If you want help with the process, paste [the AI prompt](AALEF-AI-SYSTEM-PROMPT.txt) into a fresh chat. Keep the chip folder out of its workspace. Share text-only error messages with chip details removed.
3. **Open each pair yourself.** Match the two PNGs by chip ID. Compare the RGB and false-colour views. Work only through the chips assigned to you.
4. **Fill one row per chip.** Keep the original header and chip ID. Set `labeller` to `aalef`. Use `1`, `0` or `?` for each presence field according to the guide. If you exclude a chip, set `cloud_or_nodata` to `1` and leave all five presence fields and `dominant_class` empty. Use a short note for the reason.
5. **Submit privately.** Export a UTF-8 comma-separated file, for example `aalef.csv`. Check that every assigned chip appears once and the column order is intact. Use the separate private submission route. Keep the original in `labels/india-gate/v1/`.

6. **Join adjudication only if asked after v1 is locked.** For a supported class with kappa below 0.60, review only that class’s disagreed chips together. Agree final labels and write a short clarification. Soham applies that clarification to the class across all his usable chips. Save the reviewed sheets and clarification in `labels/india-gate/v2/` and preserve both originals.
