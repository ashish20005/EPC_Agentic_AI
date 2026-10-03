"""Bounded local timing events, correlated across serialized search workers."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import hashlib
import json
import threading
import time
from uuid import uuid4

_lock = threading.Lock()
_active = None
_request = ContextVar("wrench_request", default=None)


def begin(question):
    global _active
    _active = {'request_id': (_request.get() or {}).get('request_id', str(uuid4())), 'question_id': hashlib.sha256(question.encode()).hexdigest()[:8]}
    return _active['request_id']


def end():
    global _active
    _active = None


def event(stage, elapsed_ms, **fields):
    identity = _request.get() or _active
    if identity is None:
        return
    from app.config import BASE_DIR
    record = {**identity, 'stage': stage, 'elapsed_ms': round(elapsed_ms, 3), **fields}
    # Diagnostics must not turn a successful query into a failed request.
    try:
        path = BASE_DIR / 'logs' / 'alpha_sql' / 'performance.jsonl'
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record) + '\n')
        print('[AlphaSQL timing] ' + json.dumps(record), flush=True)
    except OSError:
        pass


@contextmanager
def span(stage):
    started = time.perf_counter()
    status = 'ok'
    try:
        yield
    except BaseException:
        status = 'error'
        raise
    finally:
        event(stage, (time.perf_counter()-started)*1000, status=status)


def timed(stage):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with span(stage):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def current_request_id():
    return (_request.get() or _active or {}).get('request_id')


@contextmanager
def request_context(request_id=None):
    token = _request.set({'request_id': request_id or str(uuid4())})
    try:
        yield
    finally:
        _request.reset(token)
