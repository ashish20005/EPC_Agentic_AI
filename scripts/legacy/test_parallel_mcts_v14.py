from pathlib import Path
import ast

SOURCE = Path(__file__).with_name('controller.py').read_text(encoding='utf-8')
TREE = ast.parse(SOURCE)

assert "[AlphaSQL patch] parallel-recovery-v16 controller loaded" in SOURCE
assert "MCTS_MAX_RECOVERY_ATTEMPTS = 3" in SOURCE
assert 'MCTS_RECOVERY_MAX_TEMPERATURE = 0.55' in SOURCE
assert 'MCTS_RECOVERY_PARALLEL_WORKERS' in SOURCE
assert 'thread_name_prefix="alphasql-recovery"' in SOURCE
assert '[AlphaSQL recovery parallel]' in SOURCE
assert 'starting_from_same_post_R12_evidence=true' in SOURCE
assert 'set_search_deadline(deadline_monotonic)' in SOURCE
assert 'clear_search_deadline()' in SOURCE

functions = {
    node.name: node
    for node in TREE.body
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
}

assert '_run_parallel_recovery_worker' in functions
assert 'run_recovery_until_confident' in functions

recovery_src = ast.get_source_segment(SOURCE, functions['run_recovery_until_confident']) or ''
assert 'ThreadPoolExecutor' in recovery_src
assert 'executor.submit' in recovery_src
assert 'attempt_numbers = list(range(1, MCTS_MAX_RECOVERY_ATTEMPTS + 1))' in recovery_src
assert 'should_stop_recovery_search_early' in recovery_src
assert 'for future in futures' in recovery_src

# Ensure the old sequential recovery loop is gone.
assert 'while attempt < MCTS_MAX_RECOVERY_ATTEMPTS' not in recovery_src
assert 'before recovery attempt {attempt + 1}' not in recovery_src

print('ALL PARALLEL RECOVERY V16 SOURCE-CONTRACT TESTS PASSED')
