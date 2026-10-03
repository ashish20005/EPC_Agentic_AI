# Legacy test scripts (not part of the test suite)

These 27 scripts failed on the 2026-10-03 baseline run (offline: unreachable LLM URL, cached MiniLM model, stand-in DB) and are **not** part of the pytest suite. They were moved here with `git mv` in plan step 0.7 and are kept for reference only: their inputs were mined for the golden tests, and their intent is recorded below. The passing scripts were ported to `tests/unit/legacy/` and `tests/integration/legacy/`.

Most of them can still be run with `python -m scripts.legacy.<name>`. The four that locate files relative to their own path (`test_intent_filter_v15`, `test_intent_owner_v17`, `test_parallel_mcts_v14`, `test_mcts_only_runtime`) now look in `scripts/legacy/` or `scripts/`, so they fail even sooner than before.

| script | category | one-line reason |
|---|---|---|
| `test_a5_output_contract.py` | stale import | `build_a5_final_output_contract` no longer exists in `app.alpha_sql.action_executor`. |
| `test_mcts_reward.py` | stale import | `calculate_consistency_score` no longer exists in `app.alpha_sql.reward`. The inputs are reused in `tests/golden/test_golden_scoring.py`. |
| `test_intent_filter_v15.py` | source-text / wrong path | Loads `scripts/question_intent.py` and `scripts/action_executor.py`, which do not exist. Replaced by behavioural `test_v15_*` tests in `tests/unit/test_replaced_source_text_checks.py`. Not ported: the assertion that the `filter-vs-entity-disambiguation-v15` import banner text is present, because that is a log line, not behaviour. |
| `test_intent_owner_v17.py` | source-text / wrong path | Loads `scripts/question_intent.py`, which does not exist. Every assertion is about behaviour and passes against `app.alpha_sql.question_intent`. Replaced by the `test_v17_*` tests. |
| `test_parallel_mcts_v14.py` | source-text / wrong path | Reads `scripts/controller.py`, which does not exist. Against `app/alpha_sql/controller.py` all of its properties still hold. Replaced by the `test_v14_*` tests: 3 attempts at temperature 0.55, one `alphasql-recovery` thread-pool batch, one confidence check after the batch, and the deadline set and cleared per worker. Not ported: the patch-banner and log-line text assertions. |
| `test_mcts_only_runtime.py` | source-text | Asserts on controller, action executor and chat source text, and fails on `add_genuine_recovery_candidates(`. **That property no longer holds as written**: recovery is now `run_recovery_until_confident` / `build_recovery_terminal_node`, which the `test_v14_*` tests cover. Replaced by the `test_mcts_only_*` tests: 12 default rollouts, A5 asks the LLM even for a planner-canonical question, and EPC requests route to MCTS. Not expressible as behaviour: "the text `run_single_rollout(` appears in controller" and "the canonical/fast-path helper names are absent from the controller and action executor". `build_canonical_sql_candidates` still exists in `app/alpha_sql/query_planner.py`. |
| `test_a6_live_repair.py` | needs live LLM | A6 repair calls the LLM and gets `LLMConnectionError` offline. Candidate for a `live_llm` test once recordings exist. |
| `test_a6_live_semantic_repair.py` | needs live LLM | Needs the LLM for A6. Offline it fails even earlier: its setup expects the deliberately wrong SQL to have `execution_result["success"] is True`, and that was false. Re-check that precondition when recording. Candidate for a `live_llm` test once recordings exist. |
| `test_action_executor.py` | needs live LLM | Runs A1–A7 against the real LLM and gets `LLMConnectionError` offline. Candidate for a `live_llm` test once recordings exist. |
| `test_query_complexity_live_edges.py` | needs live LLM | Benchmarks the live complexity classifier. Offline only 3 of 7 pass (the safe COMPLEX fallback). Candidate for a `live_llm` test once recordings exist. |
| `test_a6_revision_quality.py` | pre-existing assertion | Expects A6 to rewrite valid SQL that only has a soft warning. Today A6 skips SQL that is already cleanly valid, so `current_sql()` stays unchanged. |
| `test_aggregate_filter_runtime.py` | pre-existing assertion | The "repaired" SQL is now rejected with "The SELECT list is missing a required output: approved_budget." |
| `test_complex_canonical_queries.py` | pre-existing assertion | Canonical candidate 1 for `project_budget_utilisation_report` fails today's validator: "must calculate percentage_spent as total_expenses / approved_budget * 100". |
| `test_complex_speed_fastpath.py` | pre-existing assertion | Expects the complex fast path to skip the LLM. That path was removed (MCTS-only runtime), so A2–A5 call the LLM. |
| `test_delivery_confidence_fix.py` | pre-existing assertion | The correct delivery SQL is rejected (needs an aggregated `delivered_quantity < ordered_quantity` filter). Early stop at rollout 5 returns `minimum-rollouts-not-reached` because the minimum is now 6. |
| `test_delivery_problem_semantics.py` | pre-existing assertion | Early stop after 5 matching rollouts returns `minimum-rollouts-not-reached` because the minimum is now 6. The other 4 checks pass. |
| `test_epc_semantic_benchmark.py` | pre-existing assertion | 23 of 26 pass. `over_80_percent_correct`, `po_contractor_vendor_maps_to_vendor_correct` and `po_vs_expense_difference_correct` are now rejected (selective-projection and required-output rules). |
| `test_equivalent_result_early_stop.py` | pre-existing assertion | Unordered-equivalent early stop returns `minimum-rollouts-not-reached`, because the minimum rollout count is now 6. |
| `test_general_latency_policy.py` | pre-existing assertion | Expects rollout 6 to use temperature 0.55. The convergence phase is now 6 rollouts, so rollout 6 still uses 0.25. |
| `test_generic_aggregate_ranking.py` | pre-existing assertion | 7 of 10 pass. Three "correct" SQLs are now rejected for a missing required output (`project_name`, `activity_name`). |
| `test_issue2_value_grounding.py` | pre-existing assertion | The expected-valid expense SQL is rejected: "missing a required output: project_name". |
| `test_latency_v7.py` | pre-existing assertion | Grounded-consensus early stop at 5 completed rollouts returns `minimum-rollouts-not-reached` because the minimum is now 6. |
| `test_recovery_after_12.py` | pre-existing assertion | Written for sequential recovery of up to 12 attempts. Recovery is now one parallel batch of 3, and early confidence needs 6 rollouts. |
| `test_relational_scope_v2.py` | pre-existing assertion | The "scope-separated peer + project-procurement" good SQL is rejected by the scoped full-details and target/peer scope-separation rules. |
| `test_runtime_resilience.py` | pre-existing assertion | The percentage question's intent now lists `approved_budget` as a required output column. |
| `test_temporal_date_grounding.py` | pre-existing assertion | The expected-valid 2026 PO SQL is rejected: "exposes unrequested output field(s): po_number". |
| `test_vendor_id_projection.py` | pre-existing assertion | The correct vendor_id SQL is rejected: "missing a required output: po_number". |

Baseline logs for every row are in the Phase 0 session notes (one log per script).
