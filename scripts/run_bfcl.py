"""BFCL v3 simple tool-calling probe (400 entries, OpenAI `tools` schema).

Usage:
    python scripts/run_bfcl.py qwen4   results/bfcl_qwen4.json
    python scripts/run_bfcl.py unbound results/bfcl_unbound.json

Grading (strict): exactly one tool_call, its function name matches ground truth,
every ground-truth argument value is in the allowed list, and no extra arguments
are present. Ground truth: BFCL_v3_simple_answer.json (possible_answer).
"""
import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from retest_lib import chat_retry

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def fix_schema(o):
    """BFCL uses Python-ish type names; the server grammar only knows JSON types."""
    if isinstance(o, dict):
        d = {k: fix_schema(v) for k, v in o.items()}
        t = d.get('type')
        if t == 'dict':
            d['type'] = 'object'
        elif t == 'tuple':
            d['type'] = 'array'
        elif t == 'float':
            d['type'] = 'number'
        elif t == 'any':
            d.pop('type', None)
        return d
    if isinstance(o, list):
        return [fix_schema(x) for x in o]
    return o


def loose_equal(a, b):
    if a == b:
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-6
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(loose_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(loose_equal(a[k], b[k]) for k in a)
    if isinstance(a, (str, int, float)) and isinstance(b, (str, int, float)):
        return str(a).strip().lower() == str(b).strip().lower()
    return False


def grade(gt, message):
    tcs = message.get('tool_calls') or []
    if not tcs:
        return {'cat': 'no_tool', 'strict': False, 'lenient': False}
    if len(tcs) != 1:
        return {'cat': 'multi_call', 'strict': False, 'lenient': False}
    fn = tcs[0].get('function') or {}
    name = fn.get('name')
    gtd = gt[0]
    gname = list(gtd.keys())[0]
    gargs = gtd[gname]
    try:
        args = json.loads(fn.get('arguments') or '{}')
    except Exception:
        return {'cat': 'bad_json', 'strict': False, 'lenient': False}
    if not isinstance(args, dict):
        return {'cat': 'not_dict', 'strict': False, 'lenient': False}
    if name != gname:
        return {'cat': 'wrong_name', 'strict': False, 'lenient': False}
    lenient_ok = True
    for k, allowed in gargs.items():
        if k in args and args[k] is not None:
            if not any(loose_equal(args[k], a) for a in allowed):
                lenient_ok = False
        else:
            if '' not in allowed and None not in allowed:
                lenient_ok = False
    extra = [k for k in args if k not in gargs]
    strict_ok = lenient_ok and not extra
    cat = 'correct' if strict_ok else ('correct_extra_args' if lenient_ok else 'wrong_args')
    return {'cat': cat, 'strict': strict_ok, 'lenient': lenient_ok,
            'extra': extra, 'call': {'name': name, 'arguments': args}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('alias', help='model alias exposed by the server, e.g. qwen4 / unbound')
    ap.add_argument('out', help='output JSON path')
    args = ap.parse_args()

    qs = load_jsonl(DATA / 'BFCL_v3_simple.json')
    ans = {a['id']: a['ground_truth'] for a in load_jsonl(DATA / 'BFCL_v3_simple_answer.json')}

    def one(item):
        funcs = [{'type': 'function', 'function': {
            'name': f['name'],
            'description': f.get('description', ''),
            'parameters': fix_schema(f['parameters']),
        }} for f in item['function']]
        messages = [{'role': m['role'], 'content': m['content']} for m in item['question'][0]]
        last = None
        resp = None
        for attempt in range(3):
            try:
                resp = chat_retry(args.alias, messages, temperature=0.0, max_tokens=512,
                                  tools=funcs, tool_choice='auto', timeout=600)
                break
            except Exception as e:
                last = e
                resp = None
        if resp is None:
            return {'id': item['id'], 'cat': 'request_error', 'strict': False, 'lenient': False,
                    'err': str(last)[:200]}
        msg = resp['choices'][0]['message']
        g = grade(ans[item['id']], msg)
        g['id'] = item['id']
        g['content'] = (msg.get('content') or '')[:80]
        return g

    t0 = time.time()
    out = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, r in enumerate(ex.map(one, qs)):
            out.append(r)
            if (k + 1) % 25 == 0:
                Path(args.out).write_text(
                    json.dumps({'model': args.alias, 'partial': True, 'items': out}, ensure_ascii=False),
                    encoding='utf-8')
            if (k + 1) % 100 == 0:
                print(f'{args.alias}: {k+1}/{len(qs)} strict_ok={sum(x["strict"] for x in out)}', flush=True)
    cats = Counter(x['cat'] for x in out)
    strict = sum(x['strict'] for x in out)
    lenient = sum(x['lenient'] for x in out)
    res = {'model': args.alias, 'n': len(qs), 'strict_correct': strict, 'lenient_correct': lenient,
           'strict_pct': round(100.0 * strict / len(qs), 1),
           'lenient_pct': round(100.0 * lenient / len(qs), 1),
           'cats': dict(cats), 'elapsed_s': round(time.time() - t0, 1), 'items': out}
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
    print(f'BFCL {args.alias}: strict {strict}/{len(qs)} = {res["strict_pct"]}% | '
          f'lenient {lenient} = {res["lenient_pct"]}% | {dict(cats)}')


if __name__ == '__main__':
    main()