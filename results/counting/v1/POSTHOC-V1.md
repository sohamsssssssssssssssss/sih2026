# Counting V1 outlier analysis — INFORMATIONAL

The V1 verdict remains **FAIL**. This analysis uses the adapter with real inputs and the verified V1 predictions. A large reply is a valid V1 integer greater than 999. The last column drops those rows from its denominator to show how much the tail contributed to the official MAE.

| Gold subset | Large replies | V1 MAE, all rows | Diagnostic MAE, excluding large replies |
| --- | ---: | ---: | ---: |
| Overall | 56/1000 (5.6%) | 870,649.298 | 0.810 |
| Present | 45/500 (9.0%) | 1,457,136.158 | 1.640 |
| Absent | 11/500 (2.2%) | 284,162.438 | 0.039 |
