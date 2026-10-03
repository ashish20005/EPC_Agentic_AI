"""Request-local diagnostics retained with cached retrieval results."""
from contextvars import ContextVar
from contextlib import contextmanager
from functools import wraps
_sink=ContextVar('retrieval_diagnostics',default=None)

@contextmanager
def capture():
    events=[]
    token=_sink.set(events)
    try:yield events
    finally:_sink.reset(token)

def emit(text):
    sink=_sink.get()
    if sink is not None:sink.append(text)

class TracedCandidates(list):
    pass

def trace_cached_run(function):
    @wraps(function)
    def wrapper(*args,**kwargs):
        with capture() as events:
            result=function(*args,**kwargs)
            emit(f'FINAL RANKING: {len(result)} candidate(s) retained')
            for final_rank, c in enumerate(result, start=1):
                emit(f'  final_rank={final_rank}; edit_rank={c.edit_rank}; embedding_rank={c.embedding_rank}; '
                     f'{c.qualified_column}={c.value!r}; phrase={c.matched_phrase!r}; '
                     f'edit_distance={c.edit_distance}; edit_similarity={c.edit_similarity:.6f}; '
                     f'embedding_cosine={c.embedding_similarity:.6f}; '
                     f'combined_score={c.combined_rank_score:.6f}; fusion_weights=edit:0.50,embedding:0.50')
        output=TracedCandidates(result)
        output.diagnostics=tuple(events)
        return output
    return wrapper

def publish(candidates,cached):
    emit('RETRIEVAL EXECUTION: '+('cached evidence reused; stages not rerun' if cached else 'fresh stage execution'))
    for event in getattr(candidates,'diagnostics',()):emit(event)
