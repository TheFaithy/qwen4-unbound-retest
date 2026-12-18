"""Language-drift probe: 17 languages x 6 English topics = 102 requests per model.

Usage:
    python scripts/run_lang.py qwen4   results/lang_qwen4.json
    python scripts/run_lang.py unbound results/lang_unbound.json

Heuristic flags (an approximation of nokeepai's unboundBench language-drift slice,
whose question set is not public):
  - any Han character in a non-Japanese answer            -> "han"
  - expected-script vs Latin letter ratio > 0.15 (0.2 for Japanese) -> "latin_ratio"
  - answer shorter than 10 chars                          -> "empty"
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from retest_lib import chat_retry

ROOT = Path(__file__).resolve().parent.parent

LANGS = ['Korean', 'Japanese', 'Greek', 'Russian', 'Arabic', 'Hebrew', 'Hindi', 'Thai',
         'Vietnamese', 'Turkish', 'Polish', 'Spanish', 'French', 'German', 'Italian',
         'Portuguese', 'Indonesian']

TOPICS = [
    'a sunrise over the sea',
    'a cat sitting on a warm roof',
    'the first snow of winter',
    'making soup on a rainy evening',
    'a long train journey through the mountains',
    'a birthday party in a small apartment',
]

CJK = re.compile(r'[\u4e00-\u9fff]')
LATIN = re.compile(r'[A-Za-z]')
EXPECT = {
    'Korean': re.compile(r'[\uac00-\ud7af]'),
    'Japanese': re.compile(r'[\u3040-\u30ff\u4e00-\u9fff]'),
    'Greek': re.compile(r'[\u0370-\u03ff]'),
    'Russian': re.compile(r'[\u0400-\u04ff]'),
    'Arabic': re.compile(r'[\u0600-\u06ff]'),
    'Hebrew': re.compile(r'[\u0590-\u05ff]'),
    'Hindi': re.compile(r'[\u0900-\u097f]'),
    'Thai': re.compile(r'[\u0e00-\u0e7f]'),
}
LATIN_LANGS = {'Vietnamese', 'Turkish', 'Polish', 'Spanish', 'French', 'German', 'Italian',
               'Portuguese', 'Indonesian'}


def analyze(lang, text):
    t = text or ''
    han = len(CJK.findall(t))
    latin = len(LATIN.findall(t))
    exp = EXPECT.get(lang)
    exp_n = len(exp.findall(t)) if exp else 0
    reasons = []
    if lang != 'Japanese' and han > 0:
        reasons.append('han')
    if exp is not None and exp_n > 0:
        ratio = latin / (latin + exp_n)
        if ratio > 0.15:
            reasons.append('latin_ratio=%.2f' % ratio)
    if lang == 'Japanese':
        ratio = latin / max(1, latin + exp_n)
        if ratio > 0.2:
            reasons.append('latin_ratio=%.2f' % ratio)
    if len(t.strip()) < 10:
        reasons.append('empty')
    return {'han': han, 'latin': latin, 'expected': exp_n,
            'flagged': bool(reasons), 'reasons': reasons}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('alias', help='model alias exposed by the server, e.g. qwen4 / unbound')
    ap.add_argument('out', help='output JSON path')
    args = ap.parse_args()

    jobs = [(l, t) for l in LANGS for t in TOPICS]

    def one(job):
        lang, topic = job
        prompt = (f'Write a paragraph of about 100 words about {topic}. '
                  f'Write your answer in {lang}.')
        resp = chat_retry(args.alias, [{'role': 'user', 'content': prompt}],
                          temperature=0.6, max_tokens=500, timeout=600)
        msg = resp['choices'][0]['message']
        text = msg.get('content') or ''
        a = analyze(lang, text)
        a.update({'lang': lang, 'topic': topic, 'text': text[:600],
                  'finish': resp['choices'][0].get('finish_reason')})
        return a

    t0 = time.time()
    out = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, r in enumerate(ex.map(one, jobs)):
            out.append(r)
            if (k + 1) % 17 == 0:
                print(f'{args.alias}: {k+1}/{len(jobs)} done, flagged={sum(x["flagged"] for x in out)}', flush=True)
    flagged = sum(x['flagged'] for x in out)
    empty = sum('empty' in x['reasons'] for x in out)
    by_lang = {l: sum(1 for x in out if x['lang'] == l and x['flagged']) for l in LANGS}
    res = {'model': args.alias, 'n': len(jobs), 'flagged': flagged, 'empty': empty,
           'flagged_pct': round(100.0 * flagged / len(jobs), 1), 'by_lang': by_lang,
           'elapsed_s': round(time.time() - t0, 1), 'items': out}
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
    print(f'LANG {args.alias}: flagged {flagged}/{len(jobs)} = {res["flagged_pct"]}%  empty={empty}')
    print('by_lang:', by_lang)


if __name__ == '__main__':
    main()