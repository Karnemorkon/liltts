#!/usr/bin/env python3
"""Generate Siren/Boyd masters for written laughter in one GPU process (resume-safe)."""
import argparse, json, pathlib, time
import soundfile as sf
from liltts.checkpoint import load_checkpoint
from liltts.speak import PEAK, limit_peak, speak


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--plan', default='dataset_holos_v3/laughter_plan.jsonl')
    ap.add_argument('--checkpoint', default='liltts.pt')
    ap.add_argument('--out-root', default='laugh_masters')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--style-strength', type=float, default=1.0)
    args=ap.parse_args()
    rows=[json.loads(l) for l in open(args.plan, encoding='utf-8') if l.strip()]
    model=load_checkpoint(args.checkpoint, args.device, True)
    out_root=pathlib.Path(args.out_root)
    t0=time.time()
    for teacher, subdir in (('Siren','siren'), ('Boyd','boyd')):
        d=out_root/subdir
        d.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(rows):
            p=d/f"{r['id']}.wav"
            if p.exists() and p.stat().st_size > 1000:
                continue
            raw, _ = speak(model, r['text'], teacher, peak=None, style=r.get('tag') or 'laughing',
                           style_strength=args.style_strength, seed=args.seed + i)
            audio = limit_peak(raw, PEAK)
            sf.write(str(p), audio, model.config.sampling_rate_hz, subtype='PCM_16')
            if i % 25 == 0:
                print(f'[{subdir}] {i}/{len(rows)} ({time.time()-t0:.0f}s)', flush=True)
        print(f'[done] {teacher}: {len(list(d.glob("*.wav")))} wavs', flush=True)


if __name__ == '__main__':
    main()
