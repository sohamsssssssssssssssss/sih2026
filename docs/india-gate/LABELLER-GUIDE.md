# India land-cover labeller guide

> **Independence rules**
>
> - Aalef must never be given or use Soham’s login for any account.
> - Aalef’s AI may only explain the process, general class definitions, the CSV format, and tool errors. It must never open, view, describe or interpret a chip image, or suggest, confirm or correct a label. If Aalef shares an image or asks “what is this?”, the AI must refuse and point to this guide.
> - Aalef and Soham must wait until both CSVs are submitted before discussing any specific chip. Aalef must never see Soham’s labels or the model’s output.

You will mark which types of land cover you can see in Sentinel-2 image chips from India. A chip is a small crop of a satellite image. Soham (`sam`) labels every chip. Aalef (`aalef`) labels a randomly selected subset of about 25%. Working independently lets us measure how often two people agree. The model is scored once against the labels.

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

The rules marked **proposed** need Soham’s confirmation before either person labels the scored set.

- **Presence, proposed.** Use `1` when a class clearly covers at least about **5% of the full chip**, or about one twentieth. Add separate patches of the same class together by eye. Use `0` when you can tell the class is absent or clearly below that threshold. Use `?` when you cannot tell, including close calls near 5% or a partly hidden area that could change the answer. Several classes can be present.
- **Dominant class, proposed.** Enter the exact ID of the clearly largest class marked `1`. Leave it blank if none qualifies, if the lead is unclear, or if you cannot rule out a larger hidden or uncertain class. Do not promote a small mapped patch to dominant when most of the chip clearly belongs to an unlisted cover type.
- **Cloud or missing pixels, proposed.** Enter `1` if cloud, cloud shadow or missing pixels hide at least half the chip. Keep the row and leave all five presence fields and `dominant_class` blank. Use the note to record the reason. Otherwise enter `0` and use `?` only for the classes you cannot judge. A missing or unreadable PNG is a file error. Report the issue privately and wait for the replacement.
- **Time, proposed.** Aim for one minute per chip. Stop at two minutes and use `?` for unresolved class decisions. Use a short note when it helps explain uncertainty or exclusion.

Keep the header and column order exactly as shown. This row is made up.

```csv
chip_id,labeller,trees_present,shrub_grass_present,cropland_present,built_present,water_present,dominant_class,cloud_or_nodata,note
IG-example-0001,aalef,0,?,1,0,0,cropland,0,Low vegetation near threshold
```

## Save and submit

Save your own copy of the template as UTF-8 comma-separated CSV. Keep the chip IDs as supplied and enter your labeller ID on each row. Check that each assigned ID appears once and that rows marked `cloud_or_nodata=1` have empty class fields. Submit the CSV through the private route Soham confirms. Keep your local copy. Wait for both submissions before discussing chips.
