#!/usr/bin/env python3
"""Build liltts v2 input rows (for `liltts prepare`) + config.json + styles.json.
Compatible with liltts prepare/annotate:
  - rows have: id, text (stressed with `ˈ`), voice_id, audio, text_id, provenance...
  - styles.json: {row_id: tag_name} ONLY for the 12 tagged styles (neutral omitted -> style_id 0).
  - text-disjoint train/validation/test splits (checked globally, raises on any leak).

Sources:
  - main emotion plan (195 rows) converted to 17 new voices via OpenVoice
  - extra plans (e.g. written laughter subset) via --extra "<plan.jsonl>:<converted_root>"
  - balanced paired + extra replay for Siren/Boyd from HF skypro1111/ukrainian_emotional_dataset
  - optional per-clip QC filtering via --qc-files (qc_rows.jsonl from ov_convert_v2.py)
"""
import argparse, csv, hashlib, json, pathlib, random

STYLE_NAMES = ["excited", "angry", "happy", "annoyed", "sad", "surprised", "thoughtful",
               "curious", "whispers", "shouting", "sarcastic", "laughing"]


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def norm_text(s):
    return ' '.join(s.replace('ˈ', '').strip().split())


def norm_key(s):
    return norm_text(s).lower()


def hash_split(text):
    h = int(hashlib.md5(norm_key(text).encode('utf-8')).hexdigest()[:8], 16) % 100
    if h < 85:
        return 'train'
    if h < 93:
        return 'validation'
    return 'test'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', default='dataset_holos_v3/masters_plan.jsonl')
    ap.add_argument('--converted-root', required=True)
    ap.add_argument('--extra', action='append', default=[], help='plan.jsonl:converted_root; repeatable')
    ap.add_argument('--voice-map', default='test/refs_final/voice_map.json')
    ap.add_argument('--refs-root', default='test/refs_final')
    ap.add_argument('--config-src', default='test/refs_final/data_config.new.json')
    ap.add_argument('--qc-files', default='', help='comma-separated qc_rows.jsonl paths')
    ap.add_argument('--replay-meta', default='')
    ap.add_argument('--replay-audio-root', default='')
    ap.add_argument('--replay-max-per-text', type=int, default=1, help='HF clips per (voice, plan text)')
    ap.add_argument('--replay-extra-per-tag', type=int, default=12,
                    help='additional non-plan HF texts per tag for Siren/Boyd replay (0 disables)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='data_v2')
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = load_jsonl(args.plan)
    vmap = [v for v in json.load(open(args.voice_map, encoding='utf-8')) if v.get('include')]
    new_voices = [v['id'] for v in vmap]

    cfg = json.load(open(args.config_src, encoding='utf-8'))
    expected = ['Siren', 'Boyd'] + new_voices
    if cfg['voice_names'] != expected:
        raise SystemExit(f"config voice_names {cfg['voice_names']} != expected {expected}")
    json.dump(cfg, open(out / 'config.json', 'w'), ensure_ascii=False, indent=2)

    # QC bad-key set: (voice_id, row_id) for converted clips that failed basic sanity
    bad_qc = {}
    if args.qc_files:
        for qp in args.qc_files.split(','):
            qp = qp.strip()
            if not qp or not pathlib.Path(qp).exists():
                continue
            for line in open(qp, encoding='utf-8'):
                if not line.strip():
                    continue
                q = json.loads(line)
                tag = q.get('tag') or ''
                cer_lim = 0.80 if tag == 'whispers' else 0.65
                reason = None
                if q.get('cer') is not None and q['cer'] > cer_lim:
                    reason = 'high_cer'
                elif q.get('cos') is not None and q['cos'] < 0.20:
                    reason = 'low_cos'
                elif q.get('rms_db') is not None and q['rms_db'] < -45:
                    reason = 'too_quiet'
                if reason:
                    bad_qc[(q['voice_id'], q['row_id'])] = reason

    rows_out = []
    seen_ids = set()
    stats_drop = {'high_cer': 0, 'low_cos': 0, 'too_quiet': 0}

    def add_row(rid, text_stressed, voice, audio_path, text_id, origin, source_id, license_s, tag, split, extra=None):
        if rid in seen_ids:
            return False
        seen_ids.add(rid)
        row = {
            'id': rid,
            'text': text_stressed,
            'voice_id': voice,
            'audio': str(audio_path),
            'text_id': text_id,
            'origin': origin,
            'source_id': source_id,
            'source_license': license_s,
            'source_voice_tag': tag,
            'plan_split': split,
        }
        if extra:
            row.update(extra)
        rows_out.append(row)
        return True

    missing = 0
    dropped_qc = 0
    conv_root = pathlib.Path(args.converted_root)

    all_plans = [(plan, conv_root, 'OpenVoice V2 conversion of liltts masters')]
    for spec in args.extra:
        p_path, c_root = spec.split(':', 1)
        all_plans.append((load_jsonl(p_path), pathlib.Path(c_root), 'OpenVoice V2 written-laughter conversion'))

    for v in vmap:
        vid = v['id']
        teacher = 'Siren' if v['gender'] == 'f' else 'Boyd'
        ref0 = str((pathlib.Path(args.refs_root) / vid / '0000.wav').resolve())
        for p_rows, c_root, origin in all_plans:
            for r in p_rows:
                wav = (c_root / vid / f"{r['id']}.wav").resolve()
                if not wav.exists():
                    missing += 1
                    continue
                if (vid, r['id']) in bad_qc:
                    dropped_qc += 1
                    stats_drop[bad_qc[(vid, r['id'])]] += 1
                    continue
                add_row(
                    f"{vid}__{r['id']}", r.get('stressed') or r['text'], vid, wav,
                    f"{vid}__{r['id']}", origin, teacher,
                    'Siren/Boyd & prompts CC BY 4.0; timbre refs Common Voice 27.0 UA CC0-1.0 (HolosTTS clone renders)',
                    r['tag'], r['split'],
                    extra={'reference_audio': ref0}
                )

    replay_stats = {}
    if args.replay_meta and args.replay_audio_root:
        root = pathlib.Path(args.replay_audio_root)
        hf_rows = list(csv.DictReader(open(args.replay_meta, encoding='utf-8')))

        # maps for matching
        plan_by_key = {}
        for r in plan:
            plan_by_key.setdefault((norm_key(r['text']), r['tag']), r)
        plan_texts = {norm_key(r['text']) for r in plan}
        extra_by_id = {}
        for p_rows, _, _ in all_plans[1:]:
            for er in p_rows:
                extra_by_id[er['id']] = er

        # index HF by voice
        hf_by_voice = {'Siren': [], 'Boyd': []}
        for r in hf_rows:
            if r['voice'] in hf_by_voice:
                hf_by_voice[r['voice']].append(r)

        # choose extra non-plan texts per voice & tag deterministically
        extra_ids_by_voice = {}
        for vi, voice in enumerate(('Siren', 'Boyd')):
            chosen = set()
            if args.replay_extra_per_tag > 0:
                for ti, tag in enumerate(STYLE_NAMES + ['neutral']):
                    pool = [r for r in hf_by_voice[voice]
                            if r['tag'] == tag
                            and not r['id'].startswith('laughw_')
                            and r.get('liltts_split') != 'not_used'
                            and norm_key(r['text']) not in plan_texts
                            and 1.0 <= float(r.get('seconds') or 5.0) <= 13.0]
                    # group by normalized text so one row per text
                    by_t = {}
                    for r in pool:
                        by_t.setdefault(norm_key(r['text']), r)
                    t_list = sorted(by_t)
                    rnd = random.Random(args.seed * 1000 + vi * 100 + ti)
                    rnd.shuffle(t_list)
                    for t in t_list[:args.replay_extra_per_tag]:
                        chosen.add(by_t[t]['id'])
            extra_ids_by_voice[voice] = chosen

        counts = {}
        for voice in ('Siren', 'Boyd'):
            added_v = 0
            for row in hf_by_voice[voice]:
                if row.get('liltts_split') == 'not_used':
                    # keep author's exclusions out everywhere
                    continue
                rid = row['id']
                pr = None
                split = None
                # 1) explicit extra plan (laughw) by id
                if rid in extra_by_id and extra_by_id[rid]['tag'] == row['tag']:
                    pr = extra_by_id[rid]
                    split = pr['split']
                else:
                    # 2) exact plan text+tag match (only when not laughw id collision)
                    m = plan_by_key.get((norm_key(row['text']), row['tag']))
                    if m is not None:
                        pr = m
                        split = m['split']
                    elif rid in extra_ids_by_voice[voice]:
                        split = hash_split(row['text'])
                    else:
                        continue
                # allow --replay-max-per-text for plan matches, 1 for extras/laughw
                is_plan_match = pr is not None and (pr['id'] in {r['id'] for r in plan}) and norm_key(row['text']) == norm_key(pr['text'])
                cap = args.replay_max_per_text if is_plan_match else 1
                ckey = (voice, norm_key(row['text']))
                if counts.get(ckey, 0) >= cap:
                    continue
                wav = (root / row['file_name']).resolve()
                if not wav.exists():
                    continue
                counts[ckey] = counts.get(ckey, 0) + 1
                out_id = f"{voice.lower()}__hf_{row['id']}"
                text_st = row.get('stressed_text') or row['text']
                if add_row(out_id, text_st, voice, wav, out_id,
                           'skypro1111/ukrainian_emotional_dataset (replay)',
                           voice, 'CC BY 4.0', row['tag'], split):
                    added_v += 1
            replay_stats[voice] = added_v
        print('replay rows per master voice:', replay_stats)
    else:
        print('WARN: no replay-meta/replay-audio-root provided; Siren/Boyd replay NOT added')

    # Enforce BOTH disjointness rules of liltts before writing manifests:
    #  - liltts annotate raises on any exact stressed string (text_hash) present in two splits;
    #  - we also require stress-independent normalized text (norm_key) to be unique to one split.
    # Assign each distinct key to its first-seen split in priority order train > validation > test and
    # drop rows of that key from other splits (never abort the pipeline).
    SPLIT_ORDER = {'train': 0, 'validation': 1, 'test': 2}
    rows_out.sort(key=lambda r: (SPLIT_ORDER.get(r.get('plan_split'), 9), r['id']))
    owner_exact, owner_norm = {}, {}
    kept_rows, dropped_cross_split = [], 0
    for r in rows_out:
        sp = r.get('plan_split')
        hk = hashlib.sha256(r['text'].strip().encode('utf-8')).hexdigest()
        nk = norm_key(r['text'])
        prev_sp = owner_exact.setdefault(hk, sp)
        prev_nk = owner_norm.setdefault(nk, sp)
        if prev_sp != sp or prev_nk != sp:
            dropped_cross_split += 1
            continue
        kept_rows.append(r)
    rows_out = kept_rows
    print('dropped cross-split duplicate text rows:', dropped_cross_split)

    # write splits
    for split in ('train', 'validation', 'test'):
        sub = [r for r in rows_out if r.get('plan_split') == split]
        p = out / f'{split}.jsonl'
        with open(p, 'w', encoding='utf-8') as f:
            for r in sub:
                r_clean = {k: v for k, v in r.items() if k != 'plan_split'}
                f.write(json.dumps(r_clean, ensure_ascii=False) + '\n')
        print(split, len(sub))

    # global text leakage check (stress-independent, case-insensitive) — must be 0 after filtering
    seen_texts, seen_exact = {}, {}
    leaks, exact_leaks = [], []
    for split in ('train', 'validation', 'test'):
        for r in rows_out:
            if r.get('plan_split') != split:
                continue
            t = norm_key(r['text'])
            h = hashlib.sha256(r['text'].strip().encode('utf-8')).hexdigest()
            if t in seen_texts and seen_texts[t] != split:
                leaks.append((t, seen_texts[t], split))
            if h in seen_exact and seen_exact[h] != split:
                exact_leaks.append(h)
            seen_texts[t] = split
            seen_exact[h] = split
    print('text leakage count:', len(leaks), 'exact text_hash leaks:', len(exact_leaks),
          'dropped by QC:', dropped_qc, stats_drop)
    if leaks or exact_leaks:
        raise SystemExit('TEXT LEAKAGE DETECTED AFTER FILTERING')

    styles = {}
    for r in rows_out:
        tag = r.get('source_voice_tag')
        if tag in STYLE_NAMES:
            styles[r['id']] = tag
    json.dump(styles, open(out / 'styles.json', 'w'), ensure_ascii=False)
    print('styles.json entries:', len(styles), 'of', len(rows_out), 'rows (neutral omitted)')

    json.dump({'total': len(rows_out), 'voices': cfg['voice_names'], 'new_voices': new_voices,
               'missing_converted': missing, 'dropped_qc': dropped_qc, 'qc_drop_reasons': stats_drop,
               'dropped_cross_split': dropped_cross_split,
               'replay_rows': replay_stats},
              open(out / 'manifest.json', 'w'), ensure_ascii=False, indent=2)
    if missing:
        print(f'WARN: {missing} converted wav files were missing at build time')


if __name__ == '__main__':
    main()
