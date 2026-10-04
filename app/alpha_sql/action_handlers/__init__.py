"""
Action handlers split out of app.alpha_sql.action_executor (refactoring Phase 4).
Layers, bottom to top: grounding, prompt_builders, column_ownership, sanitizers,
support_plan, revision_prompts, sql_repair, execution, executor.
"""
