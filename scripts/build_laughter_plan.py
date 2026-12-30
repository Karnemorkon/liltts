#!/usr/bin/env python3
"""Build a balanced, text-disjoint written-laughter plan from HF `laughw_*` texts.
Picks a fixed subset of laughw texts (default 24: 18 train / 3 validation / 3 test) so that
laughing does not swamp the other 12 styles. Both Siren and Boyd have matching HF recordings
with the same ids, so the same splits give leak-free replay for them too.
"""
import argparse, csv, json, pathlib, random, re

VOWELS = 'аеєиіїоуюяАЕЄИІЇОУЮЯ'


def to_pre_stress(s):
    """Convert post-vowel `Vˈ` to canonical pre-vowel `ˈV` (both accepted by liltts)."""
    return re.sub(r'([' + VOWELS + r'])ˈ', r'ˈ\1', s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metadata', required=True, help='HF metadata.csv')
    ap.add_argument('--out', default='dataset_holos_v3/laughter_plan.jsonl')
    ap.add_argument('--n-total', type=int, default=24)
    ap.add_argument('--n-val', type=int, default=3)
    ap.add_argument('--n-test', type=int, default=3)
    ap.add_argument('--seed', type=int, default=17)
    args = ap.parse_args()

    by_id = {}
    for r in csv.DictReader(open(args.metadata, encoding='utf-8')):
        if not r['id'].startswith('laughw_') or r['voice'] != 'Siren':
            continue
        sec = float(r.get('seconds') or 5.0)
        n_words = len(r['text'].split())
        if sec < 0.8 or sec > 14.0 or n_words > 40:
            continue
        text = r['text']
        stressed = r.get('stressed_text') or text
        by_id[r['id']] = {'id': r['id'], 'tag': 'laughing', 'text': text, 'stressed': stressed}

    ids = sorted(by_id)
    rnd = random.Random(args.seed)
    rnd.shuffle(ids)
    chosen = ids[:args.n_total]
    splits = {}
    for i, pid in enumerate(chosen):
        if i < args.n_test:
            splits[pid] = 'test'
        elif i < args.n_test + args.n_val:
            splits[pid] = 'validation'
        else:
            splits[pid] = 'train'

    rows = []
    for pid in sorted(chosen):
        r = dict(by_id[pid])
        r['split'] = splits[pid]
        rows.append(r)

    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    from collections import Counter
    print('laughter plan rows:', len(rows), Counter(r['split'] for r in rows))


if __name__ == '__main__':
    main()
