# T07c results broken down by event

**This is a breakdown of the saved T07c results, not a new test.** Nothing was rerun or
rescored, and no event gets a verdict. The source is the per-chip TP/FP/FN counts in
[T07c-flood.json](T07c-flood.json). The script is `scripts/breakdown_t07c.py`.

**The recorded T07c verdict stays FAIL:** India-test water IoU 0.6313 against 0.65,
on 14 test chips of the India event. The India row below covers all 68 India chips
across splits, so it is a different number and does not replace that result.

Values are pooled pixels: counts are summed over the chips first, then divided. They are not
means of per-chip scores. Only pixels with hand label != -1 were counted. Water is all open
water in the hand label.

| Group | Chips | TP px | FP px | FN px | Water IoU | Precision | Recall | Chips with TP=FP=FN=0 | Abstentions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Bolivia | 15 | 401825 | 176262 | 53039 | 0.6367 | 0.6951 | 0.8834 | 0 | not recorded |
| Ghana | 53 | 319469 | 163515 | 258239 | 0.4310 | 0.6614 | 0.5530 | 5 | not recorded |
| India | 68 | 1421687 | 1431005 | 434005 | 0.4326 | 0.4984 | 0.7661 | 0 | not recorded |
| Mekong | 30 | 1381712 | 73203 | 338472 | 0.7704 | 0.9497 | 0.8032 | 0 | not recorded |
| Nigeria | 18 | 578152 | 47748 | 370179 | 0.5804 | 0.9237 | 0.6097 | 0 | not recorded |
| Pakistan | 28 | 263201 | 1373847 | 139906 | 0.1481 | 0.1608 | 0.6529 | 0 | not recorded |
| Paraguay | 67 | 1140639 | 1673373 | 258500 | 0.3712 | 0.4053 | 0.8152 | 0 | not recorded |
| Somalia | 26 | 232853 | 1569323 | 117016 | 0.1213 | 0.1292 | 0.6655 | 0 | not recorded |
| Spain | 30 | 785144 | 258866 | 231356 | 0.6156 | 0.7520 | 0.7724 | 0 | not recorded |
| Sri-Lanka | 42 | 1019724 | 1195297 | 155687 | 0.4301 | 0.4604 | 0.8675 | 0 | not recorded |
| USA | 69 | 694384 | 3510726 | 110416 | 0.1609 | 0.1651 | 0.8628 | 0 | not recorded |
| All 446 (newly derived here) | 446 | 8238790 | 11473165 | 2466815 | 0.3715 | 0.4180 | 0.7696 | 5 | not recorded |

## Reconciliation with the recorded splits

| Group | Chips | TP px | FP px | FN px | Water IoU | Precision | Recall | Chips with TP=FP=FN=0 | Abstentions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| train | 252 | 4132282 | 6735344 | 1314753 | 0.3392 | 0.3802 | 0.7586 | 1 | not recorded |
| valid | 89 | 1702563 | 2398878 | 535042 | 0.3672 | 0.4151 | 0.7609 | 3 | not recorded |
| test | 90 | 2002120 | 2162681 | 563981 | 0.4234 | 0.4807 | 0.7802 | 1 | not recorded |
| bolivia | 15 | 401825 | 176262 | 53039 | 0.6367 | 0.6951 | 0.8834 | 0 | not recorded |
| India-test (subset of test) | 14 | 594080 | 254487 | 92427 | 0.6313 | 0.7001 | 0.8654 | 0 | not recorded |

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
