#!/usr/bin/env python3
"""Extract OpenVoice V2 tone-color embeddings for new reference voices (v2 set).
Creates tgt_se/<voice_id>.pth and src_se.pth (mean of Siren/Boyd masters).
"""
import argparse, json, pathlib, sys, glob as _glob, ctypes
# preload cublas when on colab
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
import torch, soundfile as sf, librosa
from openvoice import utils
from openvoice.models import SynthesizerTrn
from openvoice.mel_processing import spectrogram_torch

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'


class OV:
    def __init__(self, ckpt):
        ckpt = pathlib.Path(ckpt)
        hps = utils.get_hparams_from_file(str(ckpt / 'config.json'))
        self.hps = hps
        self.model = SynthesizerTrn(len(getattr(hps, 'symbols', [])),
            hps.data.filter_length // 2 + 1, n_speakers=hps.data.n_speakers, **hps.model).to(DEVICE)
        ck = torch.load(str(ckpt / 'checkpoint.pth'), map_location=DEVICE, weights_only=True)
        a,b = self.model.load_state_dict(ck['model'], strict=False)
        print('[ov] missing/unexpected', len(a), len(b), flush=True)
        self.model.eval()

    @torch.no_grad()
    def extract_se(self, wav_list):
        hps=self.hps; gs=[]
        for fname in wav_list:
            y,sr = sf.read(str(fname), dtype='float32')
            if y.ndim>1: y=y.mean(1)
            if sr != hps.data.sampling_rate:
                y = librosa.resample(y, orig_sr=sr, target_sr=hps.data.sampling_rate, res_type='soxr_vhq')
            spec = spectrogram_torch(torch.FloatTensor(y).unsqueeze(0), hps.data.filter_length,
                                     hps.data.sampling_rate, hps.data.hop_length,
                                     hps.data.win_length, center=False).to(DEVICE)
            gs.append(self.model.ref_enc(spec.transpose(1,2)).unsqueeze(-1))
        return torch.stack(gs).mean(0)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--openvoice-dir', default='OpenVoice')
    ap.add_argument('--refs', required=True, help='dir containing <voice_id>/*.wav')
    ap.add_argument('--voice-map', required=True)
    ap.add_argument('--ckpt', default='OpenVoice/ckpt_v2/converter')
    ap.add_argument('--masters-siren', default='masters_siren')
    ap.add_argument('--masters-boyd', default='masters_boyd')
    ap.add_argument('--out-se', required=True)
    ap.add_argument('--manifest-out', required=True)
    args=ap.parse_args()
    refs=pathlib.Path(args.refs); out=pathlib.Path(args.out_se); out.mkdir(parents=True, exist_ok=True)
    vmap=[v for v in json.load(open(args.voice_map, encoding='utf-8')) if v.get('include')]
    ov=OV(args.ckpt)

    # src_se from masters (clean)
    def list_wavs(d):
        return sorted([str(p) for p in pathlib.Path(d).glob('*.wav')])
    src = {
        'female': ov.extract_se(list_wavs(args.masters_siren)),
        'male': ov.extract_se(list_wavs(args.masters_boyd)),
    }
    torch.save({'female': src['female'].cpu(), 'male': src['male'].cpu()}, out/'src_se.pth')
    print('[ok] src_se.pth')

    manifest={'voices':[]}
    for v in vmap:
        wavs = sorted((refs/v['id']).glob('*.wav'))
        assert wavs, f"no wavs for {v['id']}"
        se = ov.extract_se([str(w) for w in wavs])
        torch.save(se.cpu(), out/f"{v['id']}.pth")
        manifest['voices'].append({**v, 'n_clips': len(wavs)})
        print(f"[ok] {v['id']} clips={len(wavs)}")
    pathlib.Path(args.manifest_out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.manifest_out).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[ok] manifest', args.manifest_out)

if __name__=='__main__':
    main()
