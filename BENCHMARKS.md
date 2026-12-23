# Benchmarks

Reference 1X2 metrics for the current `v1_placement_dc` model and simple
baselines across the five supported leagues: Premier League, La Liga,
Bundesliga, Serie A and Ligue 1. Lower is better for log loss, Brier and RPS;
accuracy is the top-pick hit rate with correct/total in parentheses.

All probabilities are H/D/A and are scored with `xg_core.metrics`:

- **Log loss**: mean negative log-probability of the observed outcome.
- **Brier**: mean squared error over the three one-hot outcomes.
- **RPS**: mean normalized ranked probability score (H/D/A order).
- **Accuracy**: fraction of matches where the highest-probability outcome is correct.

## 2025/26 (final, n = 1,752)

| Model | Log loss | Brier | RPS | Accuracy |
|---|---:|---:|---:|---:|
| **Current model (frozen snapshot)** | **0.995163** | **0.593137** | **0.202540** | **51.94%** (910/1752) |
| A+C + global DC (no placement, context) | 0.997187 | 0.594306 | 0.203026 | 51.77% (907/1752) |
| Basic Dixon-Coles | 1.001406 | 0.597866 | 0.204898 | 51.08% (895/1752) |
| Time-weighted team Poisson | 1.002207 | 0.598271 | 0.204966 | 51.03% (894/1752) |
| Elo/Poisson | 1.070700 | 0.647310 | 0.228859 | 44.01% (771/1752) |
| League/venue average Poisson | 1.071676 | 0.648174 | 0.229136 | 44.01% (771/1752) |
| Closing market average (reference) | 0.977441 | 0.582045 | 0.197540 | 53.48% (937/1752) |

The current-model row is the default frozen 2025/26 snapshot replay. Running
the bundled live boosters gives log loss 0.995288, Brier 0.593208,
RPS 0.202599 and accuracy 51.83% (908/1752).

## 2026/27 (through 2026-12-21, n = 744)

| Model | Log loss | Brier | RPS | Accuracy |
|---|---:|---:|---:|---:|
| **Current model (live, causal)** | **0.977347** | **0.579446** | **0.201558** | **54.17%** (403/744) |
| A+C + global DC (no placement, context) | 0.980026 | 0.581388 | 0.202499 | 54.70% (407/744) |
| A+C Poisson (no placement, context) | 0.980570 | 0.581566 | 0.202529 | 54.70% (407/744) |
| Time-weighted team Poisson | 0.981235 | 0.582609 | 0.202746 | 53.23% (396/744) |
| Basic Dixon-Coles | 0.981409 | 0.582790 | 0.202776 | 53.23% (396/744) |
| Elo/Poisson | 1.062515 | 0.642063 | 0.231418 | 45.03% (335/744) |
| League/venue average Poisson | 1.064844 | 0.643871 | 0.232145 | 45.03% (335/744) |

The 2026/27 row is in-progress and will change as the season continues. The
current model was run causally with refreshed history and fixtures through
2026-12-21. Market odds are not available for 2026/27 in this repository.

## Baseline methodology

Baselines are fitted only on seasons strictly before the evaluated season:

- **A+C + global DC / A+C Poisson**: frozen Model A + C base rates with
  UTC-day venue additions, scored with the global Dixon-Coles rho
  (`-0.039300823489099544`) or independent Poisson.
- **Time-weighted team Poisson**: per-league intercept and home advantage plus
  team attack/defence, fitted by weighted Poisson MLE with a 365-day half-life
  and L2 ridge `0.05`.
- **Basic Dixon-Coles**: the same time-weighted team ratings plus a weighted
  low-score Dixon-Coles `rho` correction fitted on training matches.
- **Elo/Poisson**: causal UTC-day Elo ratings (K=20, initial 1500) with a
  Poisson-GLM goal calibration; 2025/26 uses the 2022-2024 fit and 2026/27
  uses expanding 2022-2025 prior seasons.
- **League/venue average Poisson**: constant home and away average goals per
  league from prior seasons.
- **Closing market average**: market-average closing odds with multiplicative
  vig removal, 2025/26 only.
