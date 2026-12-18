# India land-cover labeller guide

> **Independence rules**
>
> - Aalef must never be given or use Soham’s login for any account.
> - Aalef’s AI may only explain the process, general class definitions, the CSV format, and tool errors. It must never open, view, describe or interpret a chip image, or suggest, confirm or correct a label. If Aalef shares an image or asks “what is this?”, the AI must refuse and point to this guide.
> - Work independently until both original CSVs are submitted and locked. Keep each original sheet private. The only joint review is the adjudication below. Neither labeller sees model outputs during labelling or review.

You will mark which types of land cover you can see in Sentinel-2 image chips from India. A chip is a small crop of a satellite image. The cohort has 40 centres in each of eight regions (320 total). Soham (`sam`) gets all 320 IDs. Aalef (`aalef`) gets the 80 IDs selected by the frozen random assignment. Working independently lets us measure how often two people agree. The model is scored once against the labels.

## Open a chip pair

Find the two PNGs for the same chip ID, such as `IG-example-0001`. Open them side by side at the same zoom in your normal image viewer. RGB shows familiar colours. False colour shows near-infrared, red and green. Healthy vegetation often looks red in that view. Compare the shapes and textures in both views. Colour alone can mislead.

## What to look for

| Class ID | What it covers | RGB clues | False-colour clues and common mix-ups |
| --- | --- | --- | --- |
| `trees` | Forest, woods and clearly tree-covered agroforestry. | Green or dark green, with uneven canopy texture and shadows. | Healthy canopy often looks red with a lumpy texture. Use canopy shape and field boundaries to distinguish trees from uniform crops and low vegetation. |
| `shrub_grass` | Low shrubs, natural grassland, sparse low vegetation and pasture. | Mottled green or tan. Open patches often have irregular edges. | Healthy patches may look red or pink. Sparse cover may look dull. Look for low, patchy vegetation. Straight field boundaries or repeated rows can indicate crops. |
| `cropland` | Fields used for crops, including permanent crops and mixed cultivation. | Look for field boundaries, rows or repeated parcel shapes. Recognizable fields may be green, tan or bare after harvest. | Growing crops often look red in blocks or rows. Harvested fields may look pale. Use field patterns to distinguish crops from grass or bare ground. Use `?` when field use is unclear. |
| `built` | Settlements and industrial or commercial built-up areas. | Roof clusters, blocks, yards and a street pattern. Bare soil may be just as bright. | Roofs and paving often look pale, grey or cyan. Use sharp edges and repeated structures. Bright bare ground alone is insufficient evidence. |
| `water` | Visible open water, including rivers, lakes, reservoirs and sea. | Often dark blue or green. Muddy water can be brown. Look for a smooth surface and a channel or shoreline. | Often dark because water absorbs near-infrared. Shadows can also be dark. Count visible open water within a wetland. Marsh vegetation and wet soil alone do not count as water. |

Bare ground and wetland have no dedicated class in this CSV. Mark any of the five listed classes that you can identify within those areas.

## Fill one row per chip

- **Presence.** Use `1` when a class clearly covers at least about **5% of the full chip**, or about one twentieth. Add separate patches of the same class together by eye. Use `0` when you can tell the class is absent or clearly below that threshold. Use `?` when you cannot tell, including close calls near 5% or a partly hidden area that could change the answer. Several classes can be present.
- **Dominant class.** Enter the exact ID of the clearly largest class marked `1`. Leave it blank if none qualifies, if the lead is unclear, or if you cannot rule out a larger hidden or uncertain class. Do not promote a small mapped patch to dominant when most of the chip clearly belongs to an unlisted cover type.
- **Cloud or missing pixels.** Enter `1` if cloud, cloud shadow or missing pixels hide at least half the chip. Keep the row and leave all five presence fields and `dominant_class` blank. Use the note to record the reason. Otherwise enter `0` and use `?` only for the classes you cannot judge. Report a missing or unreadable PNG privately. If the organiser confirms that the assigned centre has no usable image, keep its row, mark it excluded and record the reason. Retain the original chip ID.
- **Time.** Aim for one minute per chip. Stop at two minutes and use `?` for unresolved class decisions. Use a short note when it helps explain uncertainty or exclusion.

Keep the header and column order exactly as shown. This row is made up.

```csv
chip_id,labeller,trees_present,shrub_grass_present,cropland_present,built_present,water_present,dominant_class,cloud_or_nodata,note
IG-example-0001,aalef,0,?,1,0,0,cropland,0,Low vegetation near threshold
```

## Save and submit

Save your own copy of the template as UTF-8 comma-separated CSV. Keep the chip IDs as supplied and enter your labeller ID on each row. Check that each assigned ID appears once and that rows marked `cloud_or_nodata=1` have empty class fields. Submit the CSV through the separate private submission route. If Soham collects both files, he submits his before opening Aalef’s. Keep each locked original CSV in `labels/india-gate/v1/`.

## Review disagreements after submission

The organiser computes original Cohen’s kappa per class on Aalef’s paired known labels. A class with at least five paired positives and five paired negatives per rater and kappa below 0.60 goes to review.

Soham and Aalef jointly look at only the chips where their original binary calls differ for that class. They agree a final label for each reviewed chip and write a short rule clarification. Use only the images and the guide during review. Keep original sheets private and model outputs, WorldCover maps and class priors out of the review.

Soham then applies the clarification for that class across all his usable chips. Preserve the jointly agreed calls. Aalef records the agreed calls for the reviewed chips. Save the reviewed sheets and clarification log under `labels/india-gate/v2/`, keeping v1 intact. The organiser reports original kappa, the post-adjudication labels in private evidence, the clarification and the number of Soham’s labels that changed before freezing the final labels for scoring.
