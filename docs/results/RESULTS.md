# Manuscript results

800 test maps with 3–6 target ships. Learning methods use five training seeds.

| Method | Success (%) | Collision or boundary (%) | Timeout (%) | COLREGs (%) | Separation (m) | Speed (m/s) | Path (m) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| DRL-VO | 68.175 (2.460) | 31.700 (2.324) | 0.125 (0.153) | 53.991 (5.441) | 2.763 (0.130) | 1.261 (0.003) | 32.242 (0.494) | 1.35 (0.31) |
| MSE-PPO | 77.550 (4.189) | 22.350 (4.267) | 0.100 (0.105) | 85.281 (9.137) | 3.034 (0.096) | 1.423 (0.034) | 34.604 (0.643) | 1.62 (0.33) |
| Lag-U | 73.650 (3.705) | 26.300 (3.709) | 0.050 (0.068) | 33.621 (14.700) | 2.909 (0.099) | 1.425 (0.020) | 31.795 (0.384) | 1.57 (0.30) |
| Hetero-PPO | 77.700 (8.794) | 21.700 (9.130) | 0.600 (0.428) | 67.539 (30.899) | 3.076 (0.055) | 1.390 (0.067) | 34.782 (0.487) | 1.63 (0.29) |
| Proposed CWVL | 83.025 (1.827) | 16.300 (2.087) | 0.675 (0.274) | 88.517 (5.921) | 3.132 (0.082) | 1.355 (0.018) | 34.900 (0.174) | 1.67 (0.32) |
| COLREGs-MPCC | 41.375 | 47.000 | 11.625 | 25.091 | 2.680 | 0.754 | 28.977 | 85.32 |

Across 200 ten-target maps the success rates were 69.5% for CWVL, 73.0% with CBF-VO and 85.5% with CoReCBF-QP.

Target-count breakdown for the three execution configurations, including success and control latency: [safety_results.csv](safety_results.csv).

[Main test results by training seed](test_results_by_seed.csv)
