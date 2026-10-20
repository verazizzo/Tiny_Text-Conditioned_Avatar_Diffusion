"""Validation loss on the val split, used during training.

Role of the validation split: every model choice is made on it (which
checkpoint to keep, which guidance scale to use, see tune_guidance.py);
the ordinary test and the compositional-OOD sets are only used once, at
the end, for the numbers of the report (evaluation.py). The val images
contain no held-out pair, so choosing on them does not tune the model
towards the OOD combinations of the research question.

What is measured: the same noise-prediction MSE as in training, on the
EMA model (the one used for sampling), in eval mode (no dropout, no
classifier-free prompt drop). The DDPM loss of one image depends a lot on
the timestep drawn, so every val image gets ONE fixed timestep and ONE
fixed noise, drawn once with a dedicated generator: the value is
deterministic and the curves of different steps are paired comparisons.
The timesteps are stratified (one per bin of width T / N, then shuffled),
so all noise levels are covered evenly. The dedicated generator does not
touch the global RNGs, so resuming a run stays exact.

For the conditional model the loss is also computed with the null prompt:
    val_loss_null - val_loss
is how much the caption reduces the denoising error, i.e. how much
information the text actually carries into the U-Net (0 = text ignored).

Caveats: the DDPM loss is only a weak proxy of sample quality, but a rising
val loss while the train loss keeps falling is a reliable sign of
overfitting (the CFG.train_steps cap, 120k steps of batch 64 on ~7.5k images,
is ~1000 epochs). It is
therefore used to select the checkpoint (best.pt), while the guidance scale
is chosen with KID on real samples (tune_guidance.py).

Early stopping: training ends when CFG.early_stop_patience validations in a
row bring no relative improvement of at least CFG.early_stop_min_delta over
the last improvement (ValTracker.should_stop); CFG.train_steps is only a cap.
The threshold trades GPU time for the residual gain (see config.py); a lower
val loss is a proxy, not a guarantee, of better samples.
"""

from contextlib import nullcontext

import torch

from src.config import CFG


def make_val_batches(loader, diffusion, conditional, seed=CFG.seed):
    """Fixed validation batches: list of (images, t, noise, ids, mask) on the CPU.

    The captions are the canonical ones (val captions are never shuffled);
    ids/mask are None for the unconditional model.
    """
    generator = torch.Generator().manual_seed(seed)
    n = len(loader.dataset)
    # Stratified timesteps: t_i in [i * T / n, (i + 1) * T / n), then shuffled
    t_all = ((torch.arange(n) + torch.rand(n, generator=generator)) * diffusion.T / n).long()
    t_all = t_all.clamp(max=diffusion.T - 1)[torch.randperm(n, generator=generator)]

    batches, start = [], 0
    # Returns the batch itself with t and noise attached to each image
    for images, _, ids, mask, _ in loader:
        k = len(images)
        noise = torch.randn(images.shape, generator=generator)
        batches.append((images, t_all[start:start + k], noise,
                        ids if conditional else None, mask if conditional else None))
        start += k
    return batches


@torch.no_grad()
def validation_loss(model, diffusion, batches, conditional, use_amp=False):
    """Mean noise-prediction MSE on the fixed val batches.

    Returns {"val_loss": ...} and, for the conditional model, also
    "val_loss_null" (same images, t and noise, null prompt).
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    amp_context = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
    totals, count = {"val_loss": 0.0, "val_loss_null": 0.0}, 0
    for images, t, noise, ids, mask in batches:
        x0, t, noise = images.to(device), t.to(device), noise.to(device)
        with amp_context:
            if conditional:
                ids, mask = ids.to(device), mask.to(device)
                null_ids, null_mask = model.null_prompt(*ids.shape, device)
                totals["val_loss"] += diffusion.training_loss(model, x0, t, noise, ids=ids, mask=mask).item() * len(x0)
                totals["val_loss_null"] += diffusion.training_loss(model, x0, t, noise, ids=null_ids,
                                                                   mask=null_mask).item() * len(x0)
            else:
                totals["val_loss"] += diffusion.training_loss(model, x0, t, noise).item() * len(x0)
        count += len(x0)
    model.train(was_training)
    result = {"val_loss": totals["val_loss"] / count}
    if conditional:
        result["val_loss_null"] = totals["val_loss_null"] / count
    return result


class ValTracker:
    """History of the validation losses and best value seen, for checkpoint selection.

    history: list of (step, val_loss, val_loss_null) (val_loss_null is None for
    the unconditional model). Saved in the checkpoint (state / load_state),
    so a resumed run keeps its curve and does not overwrite an older,
    better best.pt.
    """

    header = ("step", "val_loss", "val_loss_null")

    def __init__(self):
        self.history, self.best_val, self.best_step = [], float("inf"), None
        self.ref_val, self.stale = None, 0

    def _track_plateau(self, val_loss):
        """Early-stopping state: ref_val is the loss of the last validation that
        was at least CFG.early_stop_min_delta (relative) below the previous
        reference, stale the number of validations since then. The reference
        is not the previous validation, so small drops that add up to
        min_delta still count as an improvement."""
        if self.ref_val is None or val_loss < self.ref_val * (1 - CFG.early_stop_min_delta):
            self.ref_val, self.stale = val_loss, 0
        else:
            self.stale += 1

    def update(self, step, losses):
        """Record the losses of `step`; True if val_loss is the best so far.

        best.pt follows the lowest val loss by any amount; only the early
        stopping uses the min_delta threshold.
        """
        self.history.append((step, losses["val_loss"], losses.get("val_loss_null")))
        self._track_plateau(losses["val_loss"])
        if losses["val_loss"] < self.best_val:
            self.best_val, self.best_step = losses["val_loss"], step
            return True
        return False

    def should_stop(self):
        """True after CFG.early_stop_patience validations without an improvement of min_delta."""
        return self.stale >= CFG.early_stop_patience

    def state(self):
        return {"val_history": self.history, "best_val": self.best_val, "best_step": self.best_step}

    def load_state(self, extra, step):
        """Restore from the `extra` dict of a checkpoint saved at `step`.

        Entries after `step` are dropped (they belong to a run that was not
        saved); checkpoints saved before validation existed restore nothing.
        """
        self.history = [tuple(r) for r in extra.get("val_history", []) if r[0] <= step]
        self.best_val = extra.get("best_val", float("inf"))
        self.best_step = extra.get("best_step")
        # The early-stopping state is replayed from the history, so it is not
        # stored in the checkpoint and older checkpoints resume correctly too
        self.ref_val, self.stale = None, 0
        for _, val_loss, _ in self.history:
            self._track_plateau(val_loss)
