# Aalef, start here

> **Independence rules**
>
> - You must never be given or use Soham’s login for any account. Use your own account if the file share requires one.
> - Your AI may only explain the process, general class definitions, the CSV format, and tool errors. It must never open, view, describe or interpret a chip image, or suggest, confirm or correct a label. If you share an image or ask “what is this?”, it must refuse and point to the labeller guide.
> - Wait until both CSVs are submitted before discussing any specific chip with Soham. You must never see his labels or the model’s output.

1. **Get your files.** Soham will send the private location and submission instructions before you start. The proposed setup is a private link containing your assigned PNG pairs, the blank CSV template and these instructions. Download and unzip with your usual file manager if needed. Your built-in image viewer and a text editor or spreadsheet app are enough.
2. **Read the [labeller guide](LABELLER-GUIDE.md).** Check which threshold, exclusion rule and time limit Soham has confirmed. If you want help with the process, paste [the AI prompt](AALEF-AI-SYSTEM-PROMPT.txt) into a fresh chat. Keep the chip folder out of its workspace. Share text-only error messages with chip details removed.
3. **Open each pair yourself.** Match the two PNGs by chip ID. Compare the RGB and false-colour views. Work only through the chips assigned to you.
4. **Fill one row per chip.** Keep the original header and chip ID. Set `labeller` to `aalef`. Use `1`, `0` or `?` for each presence field according to the guide. If you exclude a chip, set `cloud_or_nodata` to `1` and leave all five presence fields and `dominant_class` empty. Use a short note for the reason.
5. **Submit privately.** Export a UTF-8 comma-separated file, for example `aalef.csv`. Check that every assigned chip appears once and the column order is intact. Use the private submission route Soham provides and keep your copy.
