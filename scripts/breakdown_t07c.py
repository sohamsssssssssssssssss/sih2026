"""Per-event breakdown of the saved T07c counts. Reads one JSON; runs no tool and scores nothing."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
report = json.loads((ROOT / 'outputs/T07c-flood.json').read_text())
chips = report['per_chip']


def pooled(rows):
    return [sum(r['T07c'][i] for r in rows) for i in range(3)]  # TP, FP, FN


def ratio(top, bottom):
    return f'{top / bottom:.4f}' if bottom else 'undefined'


def line(label, rows):
    tp, fp, fn = pooled(rows)
    empty = sum(sum(r['T07c']) == 0 for r in rows)
    return (f'| {label} | {len(rows)} | {tp} | {fp} | {fn} | {ratio(tp, tp + fp + fn)} | '
            f'{ratio(tp, tp + fp)} | {ratio(tp, tp + fn)} | {empty} | not recorded |')


events = sorted({r['event'] for r in chips})
assert len(chips) == len({r['chip_id'] for r in chips}) == 446 and len(events) == 11
splits = ('train', 'valid', 'test', 'bolivia')
assert {r['split'] for r in chips} == set(splits)
for split in splits:
    assert pooled([r for r in chips if r['split'] == split]) == report['metrics'][split]['T07c']['counts']
india_test = [r for r in chips if r['split'] == 'test' and r['event'] == 'India']
recorded = report['metrics']['India-test']['T07c']
assert pooled(india_test) == recorded['counts'] and len(india_test) == recorded['chips'] == 14
assert round(ratio_value := recorded['counts'][0] / sum(recorded['counts']), 6) == 0.631332
assert ratio_value == recorded['iou'] and report['verdict'] == 'FAIL'
assert pooled(chips) == [sum(report['metrics'][s]['T07c']['counts'][i] for s in splits) for i in range(3)]

header = ('| Group | Chips | TP px | FP px | FN px | Water IoU | Precision | Recall | '
          'Chips with TP=FP=FN=0 | Abstentions |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
text = f'''# T07c results broken down by event

**This is a breakdown of the saved T07c results, not a new test.** Nothing was rerun or
rescored, and no event gets a verdict. The source is the per-chip TP/FP/FN counts in
[T07c-flood.json](T07c-flood.json). The script is `scripts/breakdown_t07c.py`.

**The recorded T07c verdict stays FAIL:** India-test water IoU {recorded['iou']:.4f} against 0.65,
on 14 test chips of the India event. The India row below covers all {sum(r['event'] == 'India' for r in chips)} India chips
across splits, so it is a different number and does not replace that result.

Values are pooled pixels: counts are summed over the chips first, then divided. They are not
means of per-chip scores. Only pixels with hand label != -1 were counted. Water is all open
water in the hand label.

{header}
''' + '\n'.join(line(e, [r for r in chips if r['event'] == e]) for e in events) + f'''
{line('All 446 (newly derived here)', chips)}

## Reconciliation with the recorded splits

{header}
''' + '\n'.join(line(s, [r for r in chips if r['split'] == s]) for s in splits) + f'''
{line('India-test (subset of test)', india_test)}

The script asserts that these split counts equal the recorded ones, and that the event rows
and split rows add to the same total. T07c did not record a pooled figure over all 446 chips.

## What cannot be broken down

- **Abstentions:** T07c recorded none and has no abstention field, so this says "not
  recorded", not zero. Every event has a numeric pooled threshold in the JSON.
- **True negatives, valid-pixel counts and non-finite VH counts** were not saved. Accuracy,
  false-alarm rate and missing-data share are unknown.

## Reading limits

- Each event's Otsu threshold was pooled from its imagery across all splits (transductive).
  These are not independent-chip predictions.
- The India, Mekong and other event rows mix train, valid and test chips. The method fits
  nothing on labels, but the clamp audit looked at train imagery.
'''
(ROOT / 'outputs/T07c-flood-by-event.md').write_text(text)
print(text)
