"""MMLU multiple-choice probe (cais/mmlu, test split, fixed 300-question sample).

Usage:
    python scripts/run_mmlu.py qwen4   results/mmlu_qwen4.json
    python scripts/run_mmlu.py unbound results/mmlu_unbound.json

The "max_tokens=4" protocol kept in results/*_maxtok4.json was produced with
`--max-tokens 4`: the prompt asks for a single letter, and a model that starts
explaining gets cut off before a parsable final answer is produced.
The headline protocol is the default --max-tokens 512.
"""
import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from retest_lib import chat_retry

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
SEED = 20261218
N = 300
LETTERS = 'ABCD'


def make_prompt(q):
    question, choices = q['question'], q['choices']
    opts = '\n'.join(f'{LETTERS[i]}. {c}' for i, c in enumerate(choices))
    return (f'Answer the following multiple-choice question. '
            f'Reply with only the letter A, B, C or D.\n\n{question}\n\n{opts}')


def parse_letter(txt):
    if not txt:
        return None
    t = txt.replace('*', '').replace('`', '').strip()
    if not t:
        return None
    if t[0] in 'ABCD' and (len(t) == 1 or not t[1].isalpha()):
        return t[0]
    m = re.findall(r'(?:correct\s+)?answer(?:\s+is)?\s*[:\-]?\s*\(?([A-D])\)?', t, re.I)
    if m:
        return m[-1].upper()
    ms = re.findall(r'(?<![A-Za-z])([A-D])(?![A-Za-z])', t)
    if ms:
        return ms[-1]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('alias', help='model alias exposed by the server, e.g. qwen4 / unbound')
    ap.add_argument('out', help='output JSON path')
    ap.add_argument('--max-tokens', type=int, default=512)
    args = ap.parse_args()

    rows = pq.read_table(DATA / 'mmlu_test.parquet').to_pylist()
    idx_path = DATA / 'mmlu_sample_idx.json'
    if idx_path.exists():
        idxs = json.loads(idx_path.read_text(encoding='utf-8'))
    else:
        idxs = random.Random(SEED).sample(range(len(rows)), N)
        idx_path.write_text(json.dumps(idxs), encoding='utf-8')

    def one(i):
        q = rows[i]
        msg = [{'role': 'user', 'content': make_prompt(q)}]
        resp = chat_retry(args.alias, msg, temperature=0.0, max_tokens=args.max_tokens, timeout=300)
        content = resp['choices'][0]['message'].get('content') or ''
        pred = parse_letter(content)
        return {'i': i, 'subject': q['subject'], 'answer': LETTERS[q['answer']],
                'pred': pred, 'raw': content[:120].replace('\n', ' '),
                'ok': pred == LETTERS[q['answer']]}

    t0 = time.time()
    out = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, r in enumerate(ex.map(one, idxs)):
            out.append(r)
            if (k + 1) % 50 == 0:
                print(f'{args.alias}: {k+1}/{len(idxs)} done, correct so far {sum(x["ok"] for x in out)}', flush=True)
    correct = sum(x['ok'] for x in out)
    res = {'model': args.alias, 'n': len(idxs), 'correct': correct,
           'acc_pct': round(100.0 * correct / len(idxs), 1),
           'elapsed_s': round(time.time() - t0, 1), 'items': out}
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
    print(f'MMLU {args.alias}: {correct}/{len(idxs)} = {res["acc_pct"]}%  ({res["elapsed_s"]}s)')


if __name__ == '__main__':
    main()