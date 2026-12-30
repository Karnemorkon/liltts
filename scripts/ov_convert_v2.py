#!/usr/bin/env python3
"""OpenVoice V2 conversion for the new voice set (parameterized, resume-safe, QC-logged).
Maps each new voice to a teacher master set (siren/boyd by gender) and converts plan WAVs.
Writes:
  <out>/<voice_id>/<row_id>.wav
  <report>/ov_qc.json        (per-voice summary, updated after every voice)
  <report>/qc_rows.jsonl     (per-clip QC: cer, cos, f0_med, rms_db)
"""
import argparse, ctypes, glob as _glob, json, pathlib, re, sys, time, unicodedata
for _lib in (_glob.glob('/usr/local/lib/python3.*/dist-packages/nvidia/cublas/lib/libcublas*.so.12')
             + _glob.glob('/usr/local/lib/python3.*/dist-packages/nvidia/cublas/lib/libcublas*.so.13')
             + _glob.glob('/usr/local/lib/python3.*/dist-packages/nvidia/cu13/lib/libcublas*.so.13')
             + _glob.glob('/usr/local/cuda-*/targets/x86_64-linux/lib/libcublas*.so.*')):
    try: ctypes.CDLL(_lib, mode=ctypes.RTLD_GLOBAL)
    except Exception: pass

ap_pre = argparse.ArgumentParser(add_help=False)
ap_pre.add_argument('--openvoice-dir', default='OpenVoice')
pre_args, _ = ap_pre.parse_known_args()
sys.path.insert(0, str(pathlib.Path(pre_args.openvoice_dir).resolve()))

import numpy as np
import librosa, soundfile as sf, torch

from openvoice import utils
from openvoice.models import SynthesizerTrn
from openvoice.mel_processing import spectrogram_torch

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
SR_OUT = 24000


def unit(v): return v / (np.linalg.norm(v) + 1e-9)
def cos(a, b): return float(np.dot(unit(a), unit(b)))


def load16(y, sr):
    if y.ndim > 1: y = y.mean(axis=1)
    if sr != 16000: y = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type='soxr_vhq')
    return (y / (np.max(np.abs(y)) + 1e-9)).astype(np.float32)


def norm_text(s):
    s = unicodedata.normalize('NFKC', s).lower().replace('ʼ', "'").replace('’', "'")
    return ' '.join(re.sub(r"[^а-щьюяєіїґa-z0-9']+", ' ', s).split())


def cer(ref, hyp):
    r, h = norm_text(ref), norm_text(hyp)
    if not r: return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, cr in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, ch in enumerate(h, 1):
            tmp = dp[j]
            dp[j] = min(prev + (cr != ch), dp[j] + 1, dp[j - 1] + 1)
            prev = tmp
    return dp[-1] / len(r)


def stats(y, sr=24000):
    if y.ndim > 1: y = y.mean(axis=1)
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    f0 = librosa.yin(y, fmin=60, fmax=500, sr=sr, frame_length=2048, hop_length=512)
    f0 = f0[np.isfinite(f0) & (f0 > 60) & (f0 < 500)]
    return {'f0_med': round(float(np.median(f0)), 1) if len(f0) else None,
            'rms_db': round(20 * np.log10(rms + 1e-9), 2)}


class OV:
    def __init__(self, ckpt):
        ckpt = pathlib.Path(ckpt)
        hps = utils.get_hparams_from_file(str(ckpt / 'config.json'))
        self.hps = hps
        self.model = SynthesizerTrn(len(getattr(hps, 'symbols', [])),
            hps.data.filter_length // 2 + 1, n_speakers=hps.data.n_speakers, **hps.model).to(DEVICE)
        ck = torch.load(str(ckpt / 'checkpoint.pth'), map_location=DEVICE, weights_only=True)
        a, b = self.model.load_state_dict(ck['model'], strict=False)
        print(f'[ov] ckpt missing={len(a)} unexpected={len(b)}', flush=True)
        self.model.eval()
        self.watermark_model = None  # watermark OFF

    @torch.no_grad()
    def convert(self, src, dst, src_se, tgt_se, tau=0.3):
        if dst.exists() and dst.stat().st_size > 1000: return True
        hps = self.hps
        y, sr = sf.read(str(src), dtype='float32')
        if y.ndim > 1: y = y.mean(axis=1)
        if sr != hps.data.sampling_rate:
            y = librosa.resample(y, orig_sr=sr, target_sr=hps.data.sampling_rate, res_type='soxr_vhq')
        spec = spectrogram_torch(torch.FloatTensor(y).unsqueeze(0), hps.data.filter_length,
                                 hps.data.sampling_rate, hps.data.hop_length,
                                 hps.data.win_length, center=False).to(DEVICE)
        sl = torch.LongTensor([spec.size(-1)]).to(DEVICE)
        a = self.model.voice_conversion(spec, sl, sid_src=src_se, sid_tgt=tgt_se, tau=tau)[0][0, 0].data.cpu().float().numpy()
        a = librosa.resample(a, orig_sr=hps.data.sampling_rate, target_sr=SR_OUT, res_type='soxr_vhq')
        peak = float(np.max(np.abs(a))) if a.size else 0.0
        if peak > 0.99:
            a = a * (0.99 / peak)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix('.tmp.wav')
        sf.write(str(tmp), a, SR_OUT)
        tmp.replace(dst)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--openvoice-dir', default='OpenVoice')
    ap.add_argument('--plan', default='dataset_holos_v3/masters_plan.jsonl')
    ap.add_argument('--masters-siren', default='holos4/masters/siren')
    ap.add_argument('--masters-boyd', default='holos4/masters/boyd')
    ap.add_argument('--voice-map', default='test/refs_final/voice_map.json')
    ap.add_argument('--refs-root', default='test/refs_final')
    ap.add_argument('--ckpt', default='OpenVoice/ckpt_v2/converter')
    ap.add_argument('--se-dir', default='holos_refs_v2/se')
    ap.add_argument('--src-se', default='', help='optional src_se.pth {female,male}; default <se-dir>/src_se.pth')
    ap.add_argument('--out', default='ov_out_v2')
    ap.add_argument('--report', default='ov_report_v2')
    ap.add_argument('--tau', type=float, default=0.3)
    ap.add_argument('--skip-qc', action='store_true')
    args = ap.parse_args()

    out_root = pathlib.Path(args.out); rep = pathlib.Path(args.report)
    out_root.mkdir(parents=True, exist_ok=True); rep.mkdir(parents=True, exist_ok=True)
    se_dir = pathlib.Path(args.se_dir); se_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in pathlib.Path(args.plan).read_text(encoding='utf-8').splitlines() if l.strip()]
    vmap = [v for v in json.load(open(args.voice_map, encoding='utf-8')) if v.get('include')]
    mdirs = {'f': pathlib.Path(args.masters_siren), 'm': pathlib.Path(args.masters_boyd)}

    t0 = time.time()
    ov = OV(args.ckpt)
    src_se_file = pathlib.Path(args.src_se) if args.src_se else (se_dir / 'src_se.pth')
    src_se = {}
    if src_se_file.exists():
        d = torch.load(str(src_se_file), map_location=DEVICE, weights_only=True)
        src_se = {'f': d['female'].to(DEVICE), 'm': d['male'].to(DEVICE)}
        print('[ov] loaded src_se from', src_se_file, flush=True)
    else:
        for g, md in mdirs.items():
            wavs = sorted(md.glob('*.wav'))[:39]
            gs = []
            for p in wavs:
                y, sr = sf.read(str(p), dtype='float32')
                if y.ndim > 1: y = y.mean(1)
                if sr != ov.hps.data.sampling_rate:
                    y = librosa.resample(y, orig_sr=sr, target_sr=ov.hps.data.sampling_rate, res_type='soxr_vhq')
                spec = spectrogram_torch(torch.FloatTensor(y).unsqueeze(0), ov.hps.data.filter_length,
                    ov.hps.data.sampling_rate, ov.hps.data.hop_length, ov.hps.data.win_length, center=False).to(DEVICE)
                gs.append(ov.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1))
            src_se[g] = torch.stack(gs).mean(0)
        torch.save({'female': src_se['f'].cpu(), 'male': src_se['m'].cpu()}, se_dir / 'src_se.pth')
        print('[ov] computed and saved src_se.pth', flush=True)

    cl = None; w = None
    if not args.skip_qc:
        from speechbrain.inference.speaker import EncoderClassifier
        from faster_whisper import WhisperModel
        cl = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb',
            savedir='/content/speechbrain_ecapa', run_opts={'device': DEVICE})
        w = WhisperModel('small', device='cuda', compute_type='float16', cpu_threads=2)

    def embed(p):
        y, sr = sf.read(str(p), dtype='float32')
        return cl.encode_batch(torch.from_numpy(load16(y, sr)).unsqueeze(0)).squeeze().cpu().numpy()

    # resume-safe QC rows store
    qc_path = rep / 'qc_rows.jsonl'
    qc_map = {}
    if qc_path.exists():
        for line in qc_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                qc_map[(r['voice_id'], r['row_id'])] = r

    summary = {'setup': {'tau': args.tau, 'watermark': False, 'sr_out': SR_OUT}, 'voices': {}}
    if (rep / 'ov_qc.json').exists():
        try:
            summary['voices'] = json.loads((rep / 'ov_qc.json').read_text(encoding='utf-8')).get('voices', {})
        except Exception:
            pass

    for v in vmap:
        vid = v['id']; g = v['gender']; md = mdirs[g]
        tgt_se = torch.load(str(se_dir / f'{vid}.pth'), map_location=DEVICE)
        ref_wavs = sorted((pathlib.Path(args.refs_root) / vid).glob('*.wav'))
        ref_c = unit(np.mean(np.stack([embed(p) for p in ref_wavs[::3]]), axis=0)) if cl else None
        cers, coses, sts, wh_cers = [], [], [], []
        missing = 0
        for r in rows:
            mp = md / f"{r['id']}.wav"
            if not mp.exists():
                missing += 1
                continue
            dp = out_root / vid / f"{r['id']}.wav"
            ov.convert(mp, dp, src_se[g], tgt_se, tau=args.tau)
            c_val = c_ref = None
            if cl:
                y16 = load16(*sf.read(str(dp), dtype='float32'))
                hyp = ' '.join(s.text for s in w.transcribe(
                    y16, language='uk', beam_size=5, vad_filter=False, condition_on_previous_text=False)[0])
                c_val = cer(r['text'], hyp)
                c_ref = cos(embed(dp), ref_c)
                y24, sr24 = sf.read(str(dp), dtype='float32')
                st = stats(y24, sr24)
                cers.append(c_val)
                if r['tag'] == 'whispers': wh_cers.append(c_val)
                coses.append(c_ref)
                sts.append(st)
                qc_map[(vid, r['id'])] = {'voice_id': vid, 'row_id': r['id'], 'tag': r['tag'],
                                          'cer': round(c_val, 4), 'cos': round(c_ref, 4), **st}
        f0_vals = [x['f0_med'] for x in sts if x['f0_med'] is not None]
        rms_vals = [x['rms_db'] for x in sts]
        rec = {'gender': g, 'n_files': sum(1 for r in rows if (out_root / vid / f"{r['id']}.wav").exists()),
               'n_missing_src': missing, 'teacher': 'siren' if g == 'f' else 'boyd',
               'license': 'source audio from user test/ + liltts masters (Siren/Boyd CC BY 4.0)'}
        if cers:
            rec.update({'cer_mean': round(float(np.mean(cers)), 4),
                        'cer_whispers': round(float(np.mean(wh_cers)), 4) if wh_cers else None,
                        'cos_ref_mean': round(float(np.mean(coses)), 4),
                        'f0_med_median': round(float(np.median(f0_vals)), 1) if f0_vals else None,
                        'rms_db_median': round(float(np.median(rms_vals)), 2) if rms_vals else None})
        summary['voices'][vid] = rec
        (rep / 'ov_qc.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        with open(qc_path, 'w', encoding='utf-8') as f:
            for (vv, rr) in sorted(qc_map):
                f.write(json.dumps(qc_map[(vv, rr)], ensure_ascii=False) + '\n')
        print(f"[{vid}] cer={rec.get('cer_mean')} wh={rec.get('cer_whispers')} cos={rec.get('cos_ref_mean')} "
              f"f0={rec.get('f0_med_median')} missing_src={missing} ({time.time()-t0:.0f}s)", flush=True)

    summary['elapsed_s'] = round(time.time() - t0, 1)
    (rep / 'ov_qc.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[ov] ALL DONE {summary["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
