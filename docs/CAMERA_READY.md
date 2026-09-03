# Camera-ready profile

The repository defaults to the `submitted` report and verification profile. That profile preserves the submitted cells, including known inconsistencies, so the submitted manuscript remains reproducible. Set `profile: camera_ready` in both `configs/report.yaml` and `configs/verify.yaml` to build and gate the approved corrected bundle.

| Field | Submitted | Camera-ready |
|---|---:|---:|
| Figure 3 BC R@10 at 5% | 49.9 | 49.91 |
| Image-encoder table basis | submitted bundle | unified bundle |
| Area and depth strata basis | submitted bundle | unified records |
| Mechanism reference cap | whole-child batch | exact cap |
| Cascade cost | 551 TFLOPs | 367 TFLOPs |
| Exhaustive MaxSim label | MaxSim | MaxSim over cosine top 200 |
| Text query count | 4,000 | 4,522 |

The generated `PROVENANCE.json` repeats these flags in machine-readable form, and the numbers gate records every intentional table difference. The submitted profile accepts a one-display-unit boundary cell only when no more than 0.01 percent of that arm's per-query records differ; the gate reports the differing-record count explicitly.

The camera-ready S-T9 build requires `s_t9_exact_cap.json` under `GEODIVE_CAMERA_READY_ROOT`. Its `reference_cap` field must be `exact`, and its `rows` mapping must provide the exact-cap reference metrics for `greedy`, `attention`, `levelsync`, and `zoomsearch`. The submitted bundle cannot derive those values because its records omit each mechanism query's realized node count.
Until that regeneration is supplied, the submitted profile passes and records the unavailable camera-ready flag, while the camera-ready profile fails preflight.
