20 seeds. Each: 6 weeks train, 2 weeks calibration (~8,414 orders), 2 weeks test (~8,413 orders). ± is the 95% margin over seeds.

### Overall (target: 90% on time)

| method | on time | mean promise (min) | pinball loss | late orders are late by (min) | worst day |
|---|---|---|---|---|---|
| buffer_10min | 87.0 ± 0.5% | 51.2 ± 0.3 | 2.4 ± 0.1 | 10.4 ± 0.2 | 79.1 ± 1.5% |
| buffer_25pct | 87.1 ± 0.5% | 51.5 ± 0.4 | 2.3 ± 0.1 | 9.7 ± 0.2 | 79.6 ± 1.4% |
| split_conformal | 89.8 ± 0.6% | 53.7 ± 0.4 | 2.3 ± 0.0 | 10.6 ± 0.2 | 83.1 ± 1.3% |
| quantile_raw | 89.2 ± 0.4% | 53.3 ± 0.4 | 2.2 ± 0.0 | 9.5 ± 0.2 | 82.5 ± 1.2% |
| cqr | 89.8 ± 0.5% | 53.8 ± 0.4 | 2.2 ± 0.0 | 9.6 ± 0.2 | 83.3 ± 1.2% |
| cqr_segment | 89.8 ± 0.5% | 54.0 ± 0.4 | 2.2 ± 0.0 | 9.3 ± 0.2 | 83.7 ± 1.2% |
| aci_cqr | 90.0 ± 0.0% | 54.5 ± 0.7 | 2.3 ± 0.1 | 9.4 ± 0.2 | 87.1 ± 0.3% |
| in_sample_residuals | 89.3 ± 0.4% | 53.1 ± 0.3 | 2.3 ± 0.0 | 10.6 ± 0.2 | 82.4 ± 1.4% |

### On time by segment

| segment | share of orders | buffer_10min | split_conformal | quantile_raw | cqr | cqr_segment | aci_cqr |
|---|---|---|---|---|---|---|---|
| rain | 12.5% | 82.6% | 85.5% | 87.2% | 87.7% | 89.5% | 88.8% |
| dry | 87.5% | 87.5% | 90.4% | 89.5% | 90.1% | 89.8% | 90.1% |
| peak | 62.7% | 84.1% | 87.2% | 88.8% | 89.3% | 89.7% | 89.2% |
| off_peak | 37.3% | 91.8% | 94.3% | 89.9% | 90.6% | 89.9% | 91.1% |
| center | 49.9% | 88.4% | 91.0% | 89.8% | 90.4% | 90.0% | 90.5% |
| suburb | 34.9% | 87.1% | 90.1% | 89.2% | 89.7% | 89.7% | 89.9% |
| outskirts | 15.2% | 82.0% | 85.4% | 87.4% | 88.0% | 89.3% | 88.2% |
| distance_over_8km | 8.9% | 78.6% | 82.4% | 86.5% | 87.1% | 87.6% | 87.4% |
| slow_restaurant | 30.1% | 84.7% | 88.1% | 88.0% | 88.6% | 88.7% | 88.8% |
| short_supply_day (hidden) (in 19 of 20 seeds) | 20.7% | 82.0% | 85.7% | 84.8% | 85.7% | 85.8% | 88.5% |

### Checks

- Spread of split-conformal coverage across seeds: sd 1.33 points; if orders were independent it would be about 0.46.
- cqr_segment fell back to the global constant for 2.13% of test orders (smallest calibration segment seen: 8 orders; minimum used: 50).

| calibration orders | coverage with the (n+1) correction | without it (plain quantile) |
|---|---|---|
| 9 | 90.0 ± 0.5% | 83.6 ± 0.6% |
| 19 | 89.9 ± 0.5% | 86.4 ± 0.7% |
| 49 | 89.9 ± 0.5% | 88.4 ± 0.6% |
| 199 | 89.9 ± 0.6% | 89.5 ± 0.6% |
