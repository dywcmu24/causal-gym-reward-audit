# Local offline "beam" evaluations (Experiment 2, minimal version)

All configs: eval-v1 first 18 tasks x 2 rollouts, upstream R0 scoring (silence = 0), 20-turn cap, thinking off,
T = 1.0, 2048 tokens/turn, local image `causal-gym-local:0.1` (network cut after setup), no trace upload.
Run: `uv run eval @ configs/beam/<name>.json`   Report: `uv run python scripts/beam_report.py NAME=<traces.jsonl> ...`

| config | model | harness | status |
|---|---|---|---|
| base | Qwen3.5-4B | bare bash | done 2026-09-19: 0.414 |
| r0s_step20 | R0s adapter wxeu6iqg… | bare bash | done 2026-09-19: 0.708 |
| base_layer | Qwen3.5-4B | bash + our interceptor layer (countdown at 4 turns left, tool output capped at 6000 chars) | to run |
| r0s_step20_layer | R0s adapter | bash + layer | to run |
| r1s_step20 / r2s_step20 | R1s u6od9e1f… / R2s p8rujxiu… | bare bash | to run (H7: spread across three near-identical trainings) |
| r0_step20 / r0_step20_layer | original-reward R0 adapter hjw3qz26… | bare / layer | optional: can a harness layer mask a training defect? |

H7: harness-induced change >= training-induced spread.  H8: what training taught travels with the model, not the scaffold.
Adapters must be deployed first (`prime deployments create <id>`, pay-per-token, no idle fee observed).
