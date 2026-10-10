"""Forward diffusion process of the DDPM (Ho et al. 2020), implemented by hand.

The forward process slowly destroys a clean image x_0 by adding Gaussian noise
over T steps:

    q(x_t | x_{t-1}) = N( sqrt(1 - beta_t) * x_{t-1},  beta_t * I )

where beta_t (the "noise schedule") is the variance added at step t. Writing
alpha_t = 1 - beta_t and alpha_bar_t = alpha_1 * ... * alpha_t, the Gaussians
compose and we can jump to any step in closed form, without a loop over t:

    q(x_t | x_0) = N( sqrt(alpha_bar_t) * x_0,  (1 - alpha_bar_t) * I )
    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,   eps ~ N(0, I)

sqrt(alpha_bar_t) is how much of the image survives ("signal"), and
sqrt(1 - alpha_bar_t) how much noise there is (signal^2 + noise^2 = 1:
"variance preserving"). Var(x_t) = alpha_bar_t * Var(x_0) + (1 - alpha_bar_t)
is ~1 at every t only if Var(x_0) ~ 1; our avatars, mostly white background,
have a much lower pixel variance, so Var(x_t) grows towards 1 along the chain.
What holds in any case is that alpha_bar_T ~ 0, so x_T tends to pure N(0, I)
noise whatever x_0 is: the starting point of the reverse (sampling) process.

Training uses exactly this: pick a random t, build x_t with q_sample, ask the
U-Net to predict eps, and minimize ||eps - eps_theta(x_t, t)||^2 (the
"simple" loss of Ho et al., a reweighted variational bound).

Reverse (sampling) process. Given x_0, the posterior of one forward step is
Gaussian and known in closed form:

    q(x_{t-1} | x_t, x_0) = N( c0_t * x_0 + ct_t * x_t,  beta~_t * I )
    c0_t = beta_t * sqrt(alpha_bar_{t-1}) / (1 - alpha_bar_t)
    ct_t = (1 - alpha_bar_{t-1}) * sqrt(alpha_t) / (1 - alpha_bar_t)
    beta~_t = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)

At sampling time x_0 is unknown: it is estimated from the predicted noise,
x0_hat = (x_t - sqrt(1 - alpha_bar_t) * eps_theta) / sqrt(alpha_bar_t),
clipped to [-1, 1] (the valid image range), and plugged into the posterior.
Starting from x_T ~ N(0, I) and applying this step T times gives a sample.
The variance beta~_t is used (fixed, not learned).

Hyperparameters (src/config.py):
- T = 1000 steps (Ho et al.): each step adds very little noise, so each
  reverse step is well approximated by a Gaussian. T only costs at sampling
  time (training samples one t per image), and steps can be skipped later.
- Cosine schedule (Nichol & Dhariwal 2021) instead of the linear one of Ho et
  al.: on small images (32/64 px) the linear schedule destroys the image too
  early. Its signal coefficient drops below 0.1 at t = 673, so the last
  third of the steps is spent on inputs that are almost pure noise (cosine schedule:
  t = 935). Our avatars (flat colors on a white background) are especially
  easy to wipe out. The cosine schedule defines alpha_bar_t directly, so
  that the signal decreases smoothly over all of [0, T]
  (see figures/forward_diffusion.png).
- s = 0.008: small offset so that beta_t is not ~0 near t = 0 (paper value).
- max_beta = 0.999: clips beta_t near t = T, where the cosine formula would
  give beta = 1 (paper value).

Provenance: all the formulas come from the papers below and are implemented
by us; the method names mirror the reference code of [1] and [2] so that the
correspondence is easy to check (see the "Source:" line of each method).

References:
[1] Ho, Jain, Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS
    2020: forward process (eq. 4), posterior (eq. 6-7), L_simple (eq. 14),
    Algorithm 1 (training) and 2 (sampling), linear schedule.
    Code: github.com/hojonathanho/diffusion, diffusion_tf/diffusion_utils_2.py.
[2] Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models",
    ICML 2021: cosine schedule (eq. 17), s = 0.008, max_beta = 0.999.
    Code: github.com/openai/improved-diffusion (MIT),
    improved_diffusion/gaussian_diffusion.py.
"""

import math
import os
import time

import torch
import torch.nn.functional as F

from src.config import CFG


def make_betas(kind=CFG.beta_schedule, T=CFG.diffusion_steps):
    """Noise schedule: tensor (T,) with beta_1..beta_T (float64 for precision).

    Source: linear from sec. 4 of [1]; cosine from eq. 17 of [2]
    (betas_for_alpha_bar in gaussian_diffusion.py of [2])."""
    if kind == "linear":
        # Ho et al. 2020: variances growing linearly from 1e-4 to 0.02
        return torch.linspace(CFG.linear_beta_start, CFG.linear_beta_end, T, dtype=torch.float64)
    if kind == "cosine":
        # Nichol & Dhariwal 2021: alpha_bar(t) = f(t) / f(0),
        # f(t) = cos^2( (t/T + s) / (1 + s) * pi/2 ), decreasing from 1 to 0
        s = CFG.cosine_s
        steps = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos((steps / T + s) / (1 + s) * math.pi / 2) ** 2
        alphas_cumprod = f / f[0]
        # Recover the per-step betas: alpha_bar_t / alpha_bar_{t-1} = 1 - beta_t
        betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        return betas.clamp(max=CFG.max_beta)
    raise ValueError(f"unknown beta schedule: {kind}")


def extract(a, t, shape):
    """Take a[t] for each sample of the batch and reshape it to (B, 1, 1, 1)
    so that it broadcasts over the image dimensions (C, H, W)."""
    return a.gather(0, t).view(-1, *([1] * (len(shape) - 1)))
    # torch.gather() is a PyTorch function used to extract (read) 
    # specific values from an input tensor using an index tensor


class GaussianDiffusion:
    """Precomputed schedule + forward process q(x_t | x_0).

    Timesteps are 0-based: t = 0..T-1 corresponds to steps 1..T of the paper
    (t = 0 is already slightly noisy, t = T-1 is pure noise).
    """

    def __init__(self, kind=CFG.beta_schedule, T=CFG.diffusion_steps):
        self.T = T 
        betas = make_betas(kind, T)
        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)  # alpha_bar_t

        # Computed in float64, stored in float32 (the dtype of the images)
        self.betas = betas.float()
        self.alphas = alphas.float()
        self.alphas_cumprod = alphas_cumprod.float()
        self.sqrt_alphas_cumprod = alphas_cumprod.sqrt().float()                 # signal coefficient
        self.sqrt_one_minus_alphas_cumprod = (1 - alphas_cumprod).sqrt().float()  # noise coefficient

        # Reverse process: posterior q(x_{t-1} | x_t, x_0) (see module docstring).
        # alpha_bar_{-1} = 1 by convention (x_{-1} is the clean image).
        # Source: eq. 6-7 of [1]; same quantities as posterior_variance,
        # posterior_mean_coef1/2 in GaussianDiffusion.__init__ of [1] and [2].

        # prende il vettore degli alpha per ogni t, elimina l'ultimo elemento, aggiunge 1 in testa
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]])
        # verranno utilizzati nel calcolo di x_t-1, presi dal paper Ho et al. 2020
        self.posterior_variance = (betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod)).float()
        self.posterior_coef_x0 = (betas * alphas_cumprod_prev.sqrt() / (1 - alphas_cumprod)).float()
        self.posterior_coef_xt = ((1 - alphas_cumprod_prev) * alphas.sqrt() / (1 - alphas_cumprod)).float()

    def to(self, device):
        """Move the precomputed tensors to `device` (same device as the images)."""
        for name, value in vars(self).items():
            if torch.is_tensor(value):
                setattr(self, name, value.to(device))
        return self

    def sample_timesteps(self, batch_size, device=None):
        """One uniform random timestep per image: every noise level is trained equally."""
        return torch.randint(0, self.T, (batch_size,), device=device)

    def q_sample(self, x0, t, noise=None):
        """Noisy images x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise.

        x0: (B, C, H, W) in [-1, 1]; t: (B,) long; noise: same shape as x0
        (drawn here if not given; during training it is also the target).
        """
        if noise is None:
            noise = torch.randn_like(x0)
        signal = extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sigma = extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        return signal * x0 + sigma * noise

    def training_loss(self, model, x0, t=None, noise=None, **model_kwargs):
        """Noise-prediction loss: MSE between the true and the predicted eps,
        at one random timestep per image.

        t, noise: drawn here if not given; the validation loss passes fixed
        ones so that its value is deterministic (see src/validation.py).

        Source: L_simple, eq. 14 and Algorithm 1 of [1]; training_losses with
        loss_type=MSE in [2]."""
        if t is None:
            t = self.sample_timesteps(x0.size(0), x0.device)
        if noise is None:
            noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        return F.mse_loss(model(x_t, t, **model_kwargs).float(), noise)

    def predict_x0(self, x_t, t, eps):
        """Invert q_sample: estimate of the clean image from x_t and the predicted noise.

        Source: eq. 15 of [1]; predict_start_from_noise in [1],
        _predict_xstart_from_eps in [2]."""
        signal = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sigma = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sigma * eps) / signal

    @torch.no_grad()
    def p_sample(self, model, x_t, t, generator=None, **model_kwargs):
        """One reverse step x_t -> x_{t-1} (all images of the batch at the same t).

        Source: step of Algorithm 2 of [1] with sigma_t^2 = beta~_t, written
        through x0_hat as p_sample / p_mean_variance of [1] and [2]; the clip
        of x0_hat to [-1, 1] is their clip_denoised=True option."""
        eps = model(x_t, t, **model_kwargs).float()
        x0_hat = self.predict_x0(x_t, t, eps).clamp(-1, 1)
        mean = (extract(self.posterior_coef_x0, t, x_t.shape) * x0_hat
                + extract(self.posterior_coef_xt, t, x_t.shape) * x_t)
        if t[0] == 0:
            return mean  # last step: no noise is added
        noise = torch.randn(x_t.shape, generator=generatxor, device=x_t.device)
        return mean + extract(self.posterior_variance, t, x_t.shape).sqrt() * noise # Denoise(x_t, eps) + sigma*z

    @torch.no_grad()
    def sample(self, model, n, resolution, seed=None, device="cpu", **model_kwargs):
        """Generate n images with the full T-step ancestral sampler.

        seed fixes the starting noise and every intermediate noise, so the same
        seed gives the same images. Returns (images in [-1, 1], seconds).

        Source: Algorithm 2 of [1]; p_sample_loop of [1] and [2].
        """
        generator = torch.Generator(device).manual_seed(seed) if seed is not None else None
        was_training = model.training
        model.eval()
        start = time.perf_counter()

        x = torch.randn((n, 3, resolution, resolution), generator=generator, device=device)
        for step in reversed(range(self.T)):
            t = torch.full((n,), step, dtype=torch.long, device=device)
            x = self.p_sample(model, x, t, generator, **model_kwargs)

        # metriche tempo esecuzione
        device_type = torch.device(device).type
        if device_type == "cuda":
            torch.cuda.synchronize()
        elif device_type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        model.train(was_training)
        return x.clamp(-1, 1), elapsed


PREVIEW_STEPS = (0, 50, 100, 200, 300, 500, 700, 999)


def to_display(x):
    """(3, H, W) tensor in CFG.normalize_range -> (H, W, 3) array in [0, 1].
    x_t can go outside the range because of the noise: clipped for display."""
    low, high = CFG.normalize_range
    return ((x - low) / (high - low)).clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def save_forward_preview(x0, caption, run_name, path=None, steps=PREVIEW_STEPS):
    """Figure of one image x0 (3, H, W) at the timesteps `steps`.

    Row 1: cosine schedule, row 2: linear schedule. The same noise eps is used
    for every step and both rows, so the only difference is the schedule.
    Bottom: signal coefficient sqrt(alpha_bar_t) of the two schedules.
    """
    import matplotlib
    matplotlib.use("Agg")  # file output only, no window
    import matplotlib.pyplot as plt

    path = path or os.path.join(CFG.figures_dir, run_name, CFG.dataset_name, "forward_diffusion.png")
    schedules = {"cosine": GaussianDiffusion("cosine"), "linear": GaussianDiffusion("linear")}
    x0 = x0.cpu().unsqueeze(0).expand(len(steps), -1, -1, -1)  # the same image for every step
    noise = torch.randn_like(x0[:1]).expand_as(x0)              # the same eps for every step
    t = torch.tensor(steps)

    fig = plt.figure(figsize=(1.6 * len(steps), 6.5))
    grid = fig.add_gridspec(3, len(steps), height_ratios=[1, 1, 1.2])
    for row, (name, diffusion) in enumerate(schedules.items()):
        x_t = diffusion.q_sample(x0, t, noise)
        for col, step in enumerate(steps):
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(to_display(x_t[col]), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            signal = diffusion.sqrt_alphas_cumprod[step].item()
            ax.set_title(f"t={step}\nsignal={signal:.2f}", fontsize=8)
            if col == 0:
                ax.set_ylabel(name + (" (used)" if name == CFG.beta_schedule else ""), fontsize=9)

    ax = fig.add_subplot(grid[2, :])
    for name, diffusion in schedules.items():
        ax.plot(diffusion.sqrt_alphas_cumprod, label=f"{name}: sqrt(alpha_bar_t)")
    ax.set_xlabel("t"), ax.set_ylabel("signal coefficient"), ax.legend(), ax.grid(alpha=0.3)
    fig.suptitle(caption, fontsize=9)
    fig.tight_layout()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Forward diffusion preview -> {path}")
