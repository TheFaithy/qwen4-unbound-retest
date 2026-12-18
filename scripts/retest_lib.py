"""Tiny OpenAI-compatible HTTP client shared by the retest scripts.

The endpoint defaults to http://127.0.0.1:8080 (a local Basalt server);
override it with the BASALT_BASE_URL environment variable.
"""
import json
import os
import time
import urllib.error
import urllib.request

BASE = os.environ.get('BASALT_BASE_URL', 'http://127.0.0.1:8080').rstrip('/')


def post(path, payload, timeout=900):
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        body = e.read().decode('utf-8', 'replace')
        raise RuntimeError(f'HTTP {e.code}: {body[:300]}')


def chat(model, messages, **kw):
    payload = {
        'model': model,
        'messages': messages,
        'temperature': kw.get('temperature', 0.0),
        'max_tokens': kw.get('max_tokens', 32),
        'reasoning_effort': kw.get('reasoning_effort', 'none'),
    }
    for k in ('tools', 'tool_choice', 'top_p'):
        if k in kw and kw[k] is not None:
            payload[k] = kw[k]
    return post('/v1/chat/completions', payload, kw.get('timeout', 900))


def chat_retry(model, messages, **kw):
    last = None
    for attempt in range(4):
        try:
            return chat(model, messages, **kw)
        except Exception as e:
            last = e
            time.sleep(2 + 3 * attempt)
    raise last