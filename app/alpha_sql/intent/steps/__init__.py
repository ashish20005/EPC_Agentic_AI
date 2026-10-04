"""Intent pipeline steps (refactoring step 4.10).

``build_question_intent`` runs these small steps in a fixed order. Each step
reads the question and the partially built ``IntentBuildState`` and updates
the intent; a step returns ``FINAL`` to end the pipeline early. The ordered
step list lives in ``app.alpha_sql.intent.pipeline``.
"""
