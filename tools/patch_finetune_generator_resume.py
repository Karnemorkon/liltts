#!/usr/bin/env python3
"""Ідемпотентна латка авторського scripts/finetune_generator.py (skypro1111/liltts).

Додає ДВІ речі, не змінюючи математику навчання, гіперпараметри чи рецепт run_v2.sh:
1. Сумісність із сучасним PyTorch (перевірено на 2.14.1) під autocast(bfloat16): Vocos `waveforms`
   для `fake` рахується у fp32 (autocast(enabled=False)), бо `log_magnitude.exp()` у autocast дає
   float32, а `phase` лишається bfloat16 і `torch.polar` падає з RuntimeError.
2. Повноцінне збереження/відновлення стану GAN (--resume, --resume-every, --resume-seconds):
   - resume.pt містить ваги вокодера, дискримінаторів periods/resolutions, стани обох AdamW,
     стан LengthGroupedSampler, RNG кропів `chooser`, глобальні RNG CPU/CUDA та номер кроку.
   - У навчальному циклі робиться ЛИШЕ швидка копія тензорів у CPU (~0.5–1 с), а запис на повільний
     диск Colab (~40–60 МБ/с) і копіювання на Google Drive виконує окремий фоновий потік-воркер
     із чергою maxsize=1 (старі незаписані знімки витісняються новішими — накопичення немає).
   - Дзеркала (одночасно і атомарно через .tmp + os.replace):
     * <output>/resume.pt та <output>/vocoder.pt (останні кроки теж оновлюються);
     * жорсткі лінки (os.link — миттєво, без додаткового запису/місця на диску) у --resume-backup-dir
       (типово /content/backups/gan_resume/resume.pt — стягується локальним rsync-демоном);
     * копії на Google Drive у --resume-drive-dir (resume.pt і vocoder_latest.pt).
   - Після циклу (перед "done") робиться фінальне збереження + queue.join() — гарантія, що останній
     стан дописаний на диск і на Drive до виходу процесу.

Використання:
    python3 patch_finetune_generator_resume.py /content/scripts/finetune_generator.py
"""
from __future__ import annotations

import os
import pathlib
import shutil
import sys

FP32_OLD = """        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            fake = vocoder.waveforms(piece, slice(CONTEXT, CONTEXT + SEGMENT)).float()"""

FP32_NEW = """        with torch.amp.autocast("cuda", enabled=False):
            fake = vocoder.waveforms(piece.float(), slice(CONTEXT, CONTEXT + SEGMENT)).float()"""

MARKER = "# [LILTTS_RESUME_PATCH_V3]"

ANCHOR_ARGS = """    parser.add_argument("--checkpoint-every", type=int, default=5000)"""

INSERT_ARGS = ANCHOR_ARGS + """
    parser.add_argument("--resume", default="", help="full-state resume.pt to continue from (vocoder, critics, optimizers, sampler, RNG, step)")
    parser.add_argument("--resume-every", type=int, default=250, help="queue full resume snapshot every N steps (0 disables step trigger)")
    parser.add_argument("--resume-seconds", type=float, default=900.0, help="also queue snapshot if this many seconds passed since last one (0 disables)")
    parser.add_argument("--resume-drive-dir", default="/content/drive/MyDrive/holos-rvc-backups/generator_v2/gan_resume")
    parser.add_argument("--resume-backup-dir", default="/content/backups/gan_resume")"""

ANCHOR_EVAL0 = """    print(json.dumps({"step": 0, "held_out_mel": held_out()}), flush=True)"""

INSERT_EVAL0 = """    if not (args.resume and Path(args.resume).is_file()):
        print(json.dumps({"step": 0, "held_out_mel": held_out()}), flush=True)"""

ANCHOR_LOOP = """    use_bf16 = bool(args.bf16 and str(device).startswith("cuda"))
    started, running = time.time(), {}
    for step in range(1, args.steps + 1):"""

INSERT_LOOP = """    import os, queue, threading
    start_step = 1
    last_resume_save = [time.time()]
    last_queued_step = [-1]
    _save_queue = queue.Queue(maxsize=1)

    def _opt_cpu(opt):
        sd = opt.state_dict()
        return {
            "state": {
                k: {kk: (vv.detach().cpu() if torch.is_tensor(vv) else vv) for kk, vv in v.items()}
                for k, v in sd["state"].items()
            },
            "param_groups": sd["param_groups"],
        }

    def _write_atomic(obj, final_path):
        final_path = Path(final_path)
        tmp_path = final_path.parent / f".{final_path.name}.{os.getpid()}.tmp"
        torch.save(obj, tmp_path)
        os.replace(tmp_path, final_path)

    def _update_hardlink(src_path, link_dir):
        link_dir = Path(link_dir)
        link_dir.mkdir(parents=True, exist_ok=True)
        dst = link_dir / "resume.pt"
        tmp_link = link_dir / f".resume.pt.{os.getpid()}.tmp"
        if tmp_link.exists():
            tmp_link.unlink()
        os.link(src_path, tmp_link)
        os.replace(tmp_link, dst)

    def _writer_worker():
        while True:
            item = _save_queue.get()
            try:
                if item is None:
                    return
                step_num, payload, voc_payload = item
                t0 = time.time()
                out_resume = Path(args.output) / "resume.pt"
                _write_atomic(payload, out_resume)
                _write_atomic(voc_payload, Path(args.output) / "vocoder.pt")
                bdir = (args.resume_backup_dir or "").strip()
                if bdir:
                    _update_hardlink(out_resume, bdir)
                t_local = time.time() - t0
                ddir = (args.resume_drive_dir or "").strip()
                if ddir and os.path.isdir("/content/drive/MyDrive"):
                    try:
                        Path(ddir).mkdir(parents=True, exist_ok=True)
                        import shutil
                        for src_p, dst_name in ((out_resume, "resume.pt"), (Path(args.output) / "vocoder.pt", "vocoder_latest.pt")):
                            dst_tmp = Path(ddir) / f"{dst_name}.{os.getpid()}.tmp"
                            shutil.copyfile(src_p, dst_tmp)
                            os.replace(dst_tmp, Path(ddir) / dst_name)
                    except Exception as exc:
                        print(json.dumps({"resume_drive_error": str(exc)[:300]}), flush=True)
                print(json.dumps({"resume_saved_step": int(step_num), "write_seconds": round(t_local, 2)}), flush=True)
            except Exception as exc:
                print(json.dumps({"resume_save_error": str(exc)[:300]}), flush=True)
            finally:
                _save_queue.task_done()

    _writer_thread = threading.Thread(target=_writer_worker, name="resume-writer", daemon=True)
    _writer_thread.start()

    def save_resume_state(step_num):
        if step_num <= last_queued_step[0]:
            return
        last_queued_step[0] = step_num
        t0 = time.time()
        voc_cpu = {k: v.detach().cpu() for k, v in vocoder.state_dict().items()}
        payload = {
            "format_version": 1,
            "step": int(step_num),
            "vocoder": voc_cpu,
            "periods": {k: v.detach().cpu() for k, v in periods.state_dict().items()},
            "resolutions": {k: v.detach().cpu() for k, v in resolutions.state_dict().items()},
            "optimizer": _opt_cpu(optimizer),
            "critic_optimizer": _opt_cpu(critic_optimizer),
            "sampler": sampler.state(),
            "chooser": chooser.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": [t.cpu() for t in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None,
            "vocoder_kind": args.vocoder,
            "saved_at": time.time(),
        }
        voc_payload = {"vocoder": dict(voc_cpu), "step": int(step_num)}
        last_resume_save[0] = t0
        snap_seconds = time.time() - t0
        while True:
            try:
                _save_queue.put_nowait((int(step_num), payload, voc_payload))
                break
            except queue.Full:
                try:
                    _save_queue.get_nowait()
                    _save_queue.task_done()
                except queue.Empty:
                    pass
        print(json.dumps({"resume_queued_step": int(step_num), "snapshot_cpu_seconds": round(snap_seconds, 2)}), flush=True)

    if args.resume and Path(args.resume).is_file():
        rstate = torch.load(args.resume, map_location="cpu", weights_only=True)
        vocoder.load_state_dict(rstate["vocoder"])
        periods.load_state_dict(rstate["periods"])
        resolutions.load_state_dict(rstate["resolutions"])
        optimizer.load_state_dict(rstate["optimizer"])
        critic_optimizer.load_state_dict(rstate["critic_optimizer"])
        sampler.restore(rstate["sampler"])
        chooser.set_state(rstate["chooser"])
        _rng_cpu = rstate.get("torch_rng")
        _rng_cuda = rstate.get("cuda_rng")
        start_step = int(rstate["step"]) + 1
        del rstate
        print(json.dumps({"resumed_from_step": start_step - 1, "next_step": start_step}), flush=True)
        if _rng_cpu is not None:
            torch.set_rng_state(_rng_cpu)
        if _rng_cuda is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(_rng_cuda)
        del _rng_cpu, _rng_cuda
    elif args.resume:
        print(json.dumps({"resume_warning": f"file not found: {args.resume}; starting from step 1"}), flush=True)

    use_bf16 = bool(args.bf16 and str(device).startswith("cuda"))
    started, running = time.time(), {}
    for step in range(start_step, args.steps + 1):"""

ANCHOR_SPS = """            print(json.dumps({"step": step, **{k: round(v, 4) for k, v in running.items()}, "steps_per_second": round(step / (time.time() - started), 2)}), flush=True)"""

INSERT_SPS = """            print(json.dumps({"step": step, **{k: round(v, 4) for k, v in running.items()}, "steps_per_second": round((step - start_step + 1) / max(1e-6, time.time() - started), 2)}), flush=True)"""

ANCHOR_END = """            print(json.dumps({"step": step, "held_out_mel": held_out()}), flush=True)
            render(args.output / f"clips-{step:06d}")
    print("done", flush=True)"""

INSERT_END = """            print(json.dumps({"step": step, "held_out_mel": held_out()}), flush=True)
            render(args.output / f"clips-{step:06d}")
        now_ts = time.time()
        due_steps = bool(args.resume_every and args.resume_every > 0 and step % args.resume_every == 0)
        due_time = bool(args.resume_seconds and args.resume_seconds > 0 and (now_ts - last_resume_save[0]) >= args.resume_seconds)
        if due_steps or due_time:
            save_resume_state(step)
    save_resume_state(args.steps)
    _save_queue.join()
    _save_queue.put(None)
    _writer_thread.join(timeout=60)
    print("done", flush=True)"""


def patch_source(src: str) -> tuple[str, list[str]]:
    applied = []
    out = src

    if FP32_NEW in out:
        pass
    elif FP32_OLD in out:
        out = out.replace(FP32_OLD, FP32_NEW, 1)
        applied.append("fp32_vocoder_autocast")
    else:
        raise SystemExit("ERROR: vocoder.waveforms block not found in finetune_generator.py")

    if "# [LILTTS_RESUME_PATCH_V" in out:
        if MARKER in out:
            for needle in (INSERT_ARGS, INSERT_LOOP, INSERT_END):
                if needle not in out:
                    raise SystemExit("ERROR: resume marker present but expected patched block is missing/corrupted")
            return out, applied
        raise SystemExit(
            "ERROR: older LILTTS_RESUME_PATCH version detected. Restore clean finetune_generator.py "
            "from backup (.orig_autocast) and re-run this patcher."
        )

    pairs = (
        ("resume_args", ANCHOR_ARGS, INSERT_ARGS),
        ("skip_step0_eval_on_resume", ANCHOR_EVAL0, INSERT_EVAL0),
        ("resume_loop_setup", ANCHOR_LOOP, INSERT_LOOP),
        ("steps_per_second_session", ANCHOR_SPS, INSERT_SPS),
        ("resume_loop_tail", ANCHOR_END, INSERT_END),
    )
    for name, old, new in pairs:
        count = out.count(old)
        if count != 1:
            raise SystemExit(f"ERROR: anchor '{name}' matched {count} times (expected exactly 1); refusing to patch")
        out = out.replace(old, new, 1)
        applied.append(name)

    target = "\nimport argparse, json, math, time\n"
    if target not in out:
        raise SystemExit("ERROR: import header anchor not found for marker insertion")
    out = out.replace(target, "\n" + MARKER + "\nimport argparse, json, math, time\n", 1)
    applied.append("marker")

    compile(out, "finetune_generator.py", "exec")
    return out, applied


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: patch_finetune_generator_resume.py /path/to/finetune_generator.py", file=sys.stderr)
        return 2
    p = pathlib.Path(sys.argv[1])
    src = p.read_text(encoding="utf-8")
    dst, applied = patch_source(src)
    if dst == src:
        print(f"[patch] {p}: already patched, no changes", flush=True)
        return 0
    bak = p.with_suffix(".py.orig_resume_patch")
    if not bak.exists():
        shutil.copy2(p, bak)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(dst, encoding="utf-8")
    shutil.copystat(p, tmp)
    os.replace(tmp, p)
    compile(p.read_text(encoding="utf-8"), str(p), "exec")
    print(f"[patch] {p}: applied {len(applied)} parts: {', '.join(applied)} (backup: {bak})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
