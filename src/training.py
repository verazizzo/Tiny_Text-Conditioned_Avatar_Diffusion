"""Training loop of the DDPM: optimizer, EMA, mixed precision, checkpoints.

- AdamW, constant learning rate CFG.lr, gradient clipping at CFG.grad_clip.
- EMA of the weights (decay CFG.ema_decay): the averaged model gives
  smoother samples than the raw weights and is the one used for sampling
  and evaluation.
- Mixed precision (fp16 autocast + GradScaler) only on CUDA: roughly halves
    memory and speeds up training on the T4. MPS runs in full precision. The
    loss is computed in fp32.
- Checkpoints (checkpoints/<run>/<dataset>/<resolution>px/last.pt) hold model, EMA,
  optimizer, scaler, step, the global RNG states (python, numpy, torch, cuda)
  and the loss/val history, so an interrupted run continues from the same
  weights without mixing image resolutions. The resume is deterministic but
  not identical to an uninterrupted run: it starts a new epoch, and the
  caption-shuffle RNG of the dataset is not saved.
- The loss history is also mirrored to history.csv (step, loss) next to
  last.pt at every log, for the loss curves of the report.
- Cost (for the cost table of the report): training_cost.json next to last.pt
  (written at every checkpoint and at the end, also stored in the checkpoint so
  it accumulates across resumes): training time of the steps only (no
  validation, sampling, checkpoints), wall-clock time, steps/s, images/s and
  the peak GPU memory (allocated and reserved, CUDA only). A resume restores
  the totals of the checkpoint, so steps trained after it and then lost are
  not counted; steps_timed is lower than step for checkpoints saved before
  the cost was recorded.
- Validation (src/validation.py): every CFG.val_every steps the EMA model is
  evaluated on fixed val batches; the values go to val_history.csv and the
  checkpoint, and the checkpoint with the lowest val loss is also saved as
  best.pt (the one used by default by generate.py / evaluation.py).
- Early stopping: the loop ends when ValTracker.should_stop() (no relative
  val-loss improvement of CFG.early_stop_min_delta for CFG.early_stop_patience
  validations in a row); `steps` (CFG.train_steps) is only a cap.

Provenance: standard training recipe, written by us. Where each choice comes
from is noted in the docstrings ("Source:").

References:
[1] Ho, Jain, Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS
    2020 (sec. 4 and App. B: Adam, lr 2e-4, grad clip 1.0, EMA of the
    weights for sampling). Code: github.com/hojonathanho/diffusion.
[2] Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models",
    ICML 2021. Code: github.com/openai/improved-diffusion (MIT),
    improved_diffusion/nn.py (update_ema), train_util.py.
[3] Loshchilov & Hutter, "Decoupled Weight Decay Regularization" (AdamW),
    ICLR 2019.
[4] TensorFlow tf.train.ExponentialMovingAverage (num_updates warmup).
[5] PyTorch documentation, "Automatic Mixed Precision examples"
    (autocast + GradScaler, unscale_ before gradient clipping).
"""

import copy
import csv
import json
from contextlib import contextmanager, nullcontext
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

from src.config import CFG
from src.diffusion import to_display
from src.validation import ValTracker, make_val_batches, validation_loss


class EMA:
    """Exponential moving average of the model weights:
    ema = decay * ema + (1 - decay) * weights, after every optimizer step.

    Warmup: the decay used at update n is min(decay, (1 + n) / (10 + n)), so
    early on the EMA follows the weights closely instead of staying stuck on
    the random initialization for ~1/(1 - decay) = 1000 steps (this matters
    for short runs such as the smoke test).

    Source: EMA of the weights used for sampling as in [1] (decay 0.9999)
    and update_ema of [2] (same lerp update); the warmup formula is the
    num_updates option of [4]. Decay 0.999 instead of 0.9999 because our
    runs are much shorter.
    """

    def __init__(self, model, decay=CFG.ema_decay):
        self.decay = decay
        self.num_updates = 0
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates)) # starts at 0.1 and goes towards 1 as num_updates grows
        # at each step update the parameters
        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.lerp_(p, 1 - decay) # lerp = linear interpolation
        for ema_b, b in zip(self.model.buffers(), model.buffers()):
            ema_b.copy_(b)


def rng_states():
    states = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available() and hasattr(torch.mps, "get_rng_state"):
        states["mps"] = torch.mps.get_rng_state()
    return states


def set_rng_states(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])
    mps = getattr(torch.backends, "mps", None)
    if ("mps" in states and mps is not None and mps.is_available()
            and hasattr(torch.mps, "set_rng_state")):
        torch.mps.set_rng_state(states["mps"])


def save_checkpoint(path, model, ema, optimizer, scaler, step, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "ema": ema.model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "rng": rng_states(),
        "config": asdict(CFG),
        "extra": extra or {},
    }, path + ".tmp")
    os.replace(path + ".tmp", path)  # no half-written checkpoint if interrupted


def load_checkpoint(path, model, ema, optimizer, scaler):
    """Restore everything saved by save_checkpoint; returns (step, extra)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    ema.model.load_state_dict(ckpt["ema"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    set_rng_states(ckpt["rng"])
    return ckpt["step"], ckpt.get("extra", {})


def save_history(path, history, header=("step", "loss")):
    """Rewrite a whole history (list of rows, columns `header`) as a CSV.

    Rewritten rather than appended: after a resume from an older checkpoint
    the history is truncated at that step, and appending would duplicate rows.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(history)
    os.replace(path + ".tmp", path)


def peak_memory_mib(device):
    """(allocated, reserved) peak memory in MiB since the last reset: allocated = tensors,
    reserved = held by the caching allocator (closer to nvidia-smi). CUDA only, else (None, None)."""
    if device.type != "cuda":
        return None, None
    return torch.cuda.max_memory_allocated() / 2 ** 20, torch.cuda.max_memory_reserved() / 2 ** 20


def training_cost(cost, session, device, step, batch_size):
    """Totals over all the sessions of a run: `cost` = totals saved in the checkpoint
    at the start of this session, `session` = what this session added since then."""
    allocated, reserved = peak_memory_mib(device)
    peaks = [(cost.get("peak_memory_allocated_mib"), allocated), (cost.get("peak_memory_reserved_mib"), reserved)]
    allocated, reserved = (max(v for v in pair if v is not None) if any(v is not None for v in pair) else None
                           for pair in peaks)
    train_seconds = cost.get("train_seconds", 0.0) + session["train_seconds"]
    steps_timed = cost.get("steps_timed", 0) + session["steps"]
    return {
        "step": step, "steps_timed": steps_timed,
        "train_seconds": train_seconds,
        "wall_seconds": cost.get("wall_seconds", 0.0) + time.perf_counter() - session["wall_start"],
        "steps_per_second": steps_timed / train_seconds if train_seconds else None,
        "images_per_second": steps_timed * batch_size / train_seconds if train_seconds else None,
        "peak_memory_allocated_mib": allocated, "peak_memory_reserved_mib": reserved,
        "sessions": cost.get("sessions", 0) + 1,
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "batch_size": batch_size, "amp": CFG.use_amp and device.type == "cuda",
    }


def save_cost(path, cost):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(cost, f, indent=2)
    os.replace(path + ".tmp", path)


def save_grid(images, path, titles=None, ncols=8):
    """Save a grid of images (N, 3, H, W) in CFG.normalize_range to a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(images)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.3 * ncols, 1.3 * nrows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(to_display(images[i]), interpolation="nearest")
            if titles:
                ax.set_title(titles[i], fontsize=6)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def infinite(loader):
    """Iterate over the DataLoader forever (a new shuffle at every epoch).

    The position inside an epoch is not checkpointed: after a resume the
    iteration starts from a fresh epoch.
    """
    while True:
        yield from loader


@contextmanager
def keep_awake():
    """Keep the computer from going to idle sleep while training.

    A laptop that sleeps freezes the run until it wakes up. Windows:
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED), reset on exit.
    macOS: `caffeinate -i -s -w <pid>` (-s only while on AC power; -w makes it
    exit by itself if Python dies). Closing the lid still sleeps the machine.
    """
    handle = None
    try:
        if sys.platform == "win32":
            import ctypes
            es_continuous, es_system_required = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
            handle = "win32"
        elif sys.platform == "darwin":
            handle = subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])
        else:
            print("keep_awake: not supported on this OS, make sure the machine does not sleep")
    except Exception as exc:  # never stop a training run because of this
        print(f"keep_awake: could not prevent sleep ({exc})")
    try:
        yield
    finally:
        if handle == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        elif handle is not None:
            handle.terminate()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_loop(model, diffusion, loader, run_name, steps=CFG.train_steps, resolution=CFG.resolution,
               resume=False, sample_every=CFG.sample_every, ckpt_every=CFG.ckpt_every,
               log_every=CFG.log_every, prepare_batch=None, conditional=False, preview_cond=None,
               val_loader=None, val_every=CFG.val_every):
    """Train `model` to predict the noise on the images of `loader`.

    prepare_batch: optional function applied to the images of every batch
    (e.g. downsampling for the smoke test).
    conditional: the model is a TextConditionedUNet; the tokenized captions
    of every batch (ids, mask) are passed to it.
    preview_cond: (ids, mask) of the n_preview_samples fixed prompts used for
    the sample grids of a conditional model (sampled with CFG.guidance_scale).
    val_loader: loader of the val split; if given, the validation loss of the
    EMA model is computed every val_every steps (see src/validation.py), saved
    to val_history.csv, and the best checkpoint is also saved as best.pt.
    Returns (ema, history) where history is the list of (step, mean loss)
    logged; it is saved in the checkpoint (restored on resume) and in
    checkpoints/<run>/<dataset>/<resolution>px/history.csv.
    """
    device = get_device()
    model.to(device).train()
    diffusion.to(device)
    # EMA = class holding the exp. moving average of the model parameters:
    # used for better performance and evaluation
    ema = EMA(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    use_amp = CFG.use_amp and device.type == "cuda"
    # scaler is needed ONLY on CUDA-> it halves the floats from 32 to 16 bit for efficiency:
    # the scaler scales the gradients up and then down so that small ones do not become zero
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = os.path.join(CFG.checkpoints_dir, run_name, CFG.dataset_name,
                             f"{resolution}px", "last.pt")
    history_path = os.path.join(os.path.dirname(ckpt_path), "history.csv")
    best_path = os.path.join(os.path.dirname(ckpt_path), "best.pt")
    val_history_path = os.path.join(os.path.dirname(ckpt_path), "val_history.csv")
    cost_path = os.path.join(os.path.dirname(ckpt_path), "training_cost.json")

    step, history, val, cost = 0, [], ValTracker(), {}
    load_path = ckpt_path
    if resume and os.path.exists(load_path):
        step, extra = load_checkpoint(load_path, model, ema, optimizer, scaler)
        history = list(extra.get("history", []))  # empty for checkpoints saved before history was stored
        val.load_state(extra, step)
        cost = extra.get("cost", {})  # empty for checkpoints saved before the cost was stored
        if os.path.exists(cost_path):
            # Written at the end of the previous session: if it is at the same step it also
            # counts the time spent after the last checkpoint (final validation/sampling)
            with open(cost_path) as f:
                saved = json.load(f)
            if saved.get("step") == step:
                cost = saved
        ema.num_updates = step  # one EMA update per optimizer step
        print(f"Resumed {load_path} at step {step}")
        if val.should_stop():
            print("  this run had already early-stopped: it stops again at the next validation "
                  f"unless the val loss improves by {CFG.early_stop_min_delta:.0%}")
    elif resume:
        print(f"No checkpoint in {ckpt_path}, starting from scratch")

    print(f"Training '{run_name}' on {device}: {model.count_parameters():,} parameters, "
          f"{len(loader.dataset)} images at {resolution}x{resolution}, steps {step} -> {steps}, "
          f"AMP {'on' if use_amp else 'off'}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # Fixed val batches, built once (dedicated generator: the training RNG is untouched)
    val_batches = make_val_batches(val_loader, diffusion, conditional) if val_loader is not None else None

    # Cost of this session: train_seconds counts only the training steps (data loading,
    # forward, backward, optimizer, EMA), not validation, preview sampling or checkpoints
    session = {"train_seconds": 0.0, "steps": 0, "wall_start": time.perf_counter()}
    with keep_awake():
        running, start = [], time.perf_counter()
        batches = infinite(loader)
        while step < steps:
            step_start = time.perf_counter()
            images, _, ids, mask, _ = next(batches) # ignore labels, captions
            images = images.to(device)
            if prepare_batch is not None:
                images = prepare_batch(images)
            model_kwargs = {"ids": ids.to(device), "mask": mask.to(device)} if conditional else {}

            amp_context = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with amp_context:
                loss = diffusion.training_loss(model, images, **model_kwargs)
                
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # clip the true gradients, not the scaled ones (recipe of [5])
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            step += 1
            running.append(loss.item())  # .item() synchronizes CUDA: the step time below is complete
            session["train_seconds"] += time.perf_counter() - step_start
            session["steps"] += 1

            if step % log_every == 0 or step == steps:
                mean = sum(running) / len(running)
                history.append((step, mean))
                save_history(history_path, history)
                print(f"step {step:6d}  loss {mean:.4f}  {(time.perf_counter() - start) / len(running):.3f}s/step")
                running, start = [], time.perf_counter()
                
            # Validation before the checkpoint, so that last.pt contains it
            is_best, stop = False, False
            if val_batches is not None and (step % val_every == 0 or step == steps):
                val_start = time.perf_counter()
                losses = validation_loss(ema.model, diffusion, val_batches, conditional, use_amp)
                is_best = val.update(step, losses)
                stop = val.should_stop()
                save_history(val_history_path, val.history, header=ValTracker.header)
                gap = (f"  null {losses['val_loss_null']:.4f} (text gain "
                       f"{losses['val_loss_null'] - losses['val_loss']:.4f})" if conditional else "")
                print(f"  val loss {losses['val_loss']:.4f}{gap}{'  * best' if is_best else ''}"
                      f"  (no {CFG.early_stop_min_delta:.0%} gain: {val.stale}/{CFG.early_stop_patience})")
                start += time.perf_counter() - val_start  # keep validation out of the s/step timing
            if step % ckpt_every == 0 or step == steps or is_best or stop:
                run_cost = training_cost(cost, session, device, step, loader.batch_size)
                extra = {"history": history, **val.state(), "cost": run_cost}
                save_checkpoint(ckpt_path, model, ema, optimizer, scaler, step, extra=extra)
                save_cost(cost_path, run_cost)
                if is_best:
                    shutil.copyfile(ckpt_path, best_path)
            if step % sample_every == 0 or step == steps or stop:
                # Fixed seed: the grids of different steps are directly comparable
                preview_kwargs = {}
                if conditional:
                    preview_kwargs = {"ids": preview_cond[0].to(device), "mask": preview_cond[1].to(device),
                                      "guidance_scale": CFG.guidance_scale}
                samples, seconds = diffusion.sample(ema.model, CFG.n_preview_samples, resolution,
                                                    seed=CFG.seed, device=device, **preview_kwargs)
                path = os.path.join(CFG.figures_dir, run_name, CFG.dataset_name,
                                    f"{run_name}_samples_{step:06d}.png")
                save_grid(samples.cpu(), path)
                print(f"  {CFG.n_preview_samples} EMA samples in {seconds:.1f}s -> {path}")
                start += seconds  # keep sampling out of the s/step timing
            if stop:
                print(f"Early stopping at step {step}: {CFG.early_stop_patience} validations without a "
                      f"{CFG.early_stop_min_delta:.0%} improvement over step {val.history[-1 - val.stale][0]}")
                break
        else:
            print(f"Reached the step cap {steps}")

    run_cost = training_cost(cost, session, device, step, loader.batch_size)
    save_cost(cost_path, run_cost)
    if device.type == "cuda":
        print(f"Peak GPU memory: {run_cost['peak_memory_allocated_mib']:.0f} MiB allocated, "
              f"{run_cost['peak_memory_reserved_mib']:.0f} MiB reserved")
    elif device.type == "mps":
        memory_fn = getattr(torch.mps, "driver_allocated_memory", None)
        if memory_fn is not None:
            print(f"MPS driver memory: {memory_fn() / 2**20:.0f} MiB")
    if run_cost["steps_per_second"] is not None:
        print(f"Training time {run_cost['train_seconds'] / 3600:.2f} h ({run_cost['steps_per_second']:.2f} steps/s), "
              f"wall clock {run_cost['wall_seconds'] / 3600:.2f} h -> {cost_path}")
    if val.best_step is not None:
        print(f"Best val loss {val.best_val:.4f} at step {val.best_step} -> {best_path}")
    return ema, history
