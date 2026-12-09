# CHANGE-V2: OSCD (non-India cities) change detection

**PASS**

## Pooled test F1 and IoU, OSCD (non-India cities)

| Method | F1 | IoU |
| --- | ---: | ---: |
| model | 0.5586 | 0.3876 |
| a | 0.2586 | 0.1485 |
| b | 0.2303 | 0.1302 |
| c | 0.2548 | 0.1460 |
| d | 0.0000 | 0.0000 |

Model minus strongest baseline (a): +0.3001 [+0.1685, +0.4010] (city-cluster bootstrap over 10 test cities; wide).

Identical-pair change fraction, max over cities: 0.0000
Swap agreement: 1.0000

## Per-city F1

| City | model | a | b | c | d |
| --- | ---: | ---: | ---: | ---: | ---: |
| brasilia | 0.473 | 0.131 | 0.118 | 0.114 | 0.000 |
| chongqing | 0.464 | 0.402 | 0.407 | 0.330 | 0.000 |
| dubai | 0.543 | 0.407 | 0.397 | 0.389 | 0.000 |
| lasvegas | 0.688 | 0.620 | 0.410 | 0.391 | 0.000 |
| milano | 0.481 | 0.007 | 0.234 | 0.192 | 0.000 |
| montpellier | 0.762 | 0.476 | 0.376 | 0.388 | 0.000 |
| norcia | 0.272 | 0.049 | 0.042 | 0.067 | 0.000 |
| rio | 0.571 | 0.309 | 0.302 | 0.302 | 0.000 |
| saclay_w | 0.291 | 0.026 | 0.025 | 0.040 | 0.000 |
| valencia | 0.036 | 0.014 | 0.011 | 0.012 | 0.000 |
