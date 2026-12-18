"""Diffusion legere pour la super-resolution x4 (inspiree de SR3).

Le modele ne genere pas l'image HR directement : il genere le residu
r = HR - bicubique(LR), conditionne par l'image bicubique. Le residu ne contient
que les details fins, ce qui rend la tache plus facile pour un petit U-Net.

- Bruitage : planning cosinus sur T = 1000 pas.
- Cible du reseau : v = sqrt(a) * bruit - sqrt(1 - a) * x0 (v-prediction),
  plus stable que la prediction du bruit quand on genere en peu d'etapes.
- Generation : echantillonneur DDIM avec un nombre d'etapes reglable.
  eta = 0 donne un resultat deterministe, eta > 0 donne des variantes differentes
  a chaque tirage (utile pour reperer les details inventes).
- Le reseau est entierement convolutif : entraine sur des patches, il s'applique
  a des images entieres dont les cotes sont multiples de 4.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlockT(nn.Module):
    """Bloc residuel qui recoit aussi l'information sur le pas de temps."""

    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(tdim, cout)
        self.norm2 = nn.GroupNorm(32, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(temb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNetSR(nn.Module):
    """U-Net compact sans attention : entree = residu bruite (3 canaux) + bicubique (3 canaux)."""

    def __init__(self, ch=64, mults=(1, 2, 4), n_res=2):
        super().__init__()
        self.ch = ch
        tdim = ch * 4
        self.time_mlp = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(6, ch, 3, padding=1)

        self.down = nn.ModuleList()
        chans, c = [ch], ch
        for i, m in enumerate(mults):
            for _ in range(n_res):
                self.down.append(ResBlockT(c, ch * m, tdim))
                c = ch * m
                chans.append(c)
            if i < len(mults) - 1:
                self.down.append(Downsample(c))
                chans.append(c)

        self.mid = nn.ModuleList([ResBlockT(c, c, tdim), ResBlockT(c, c, tdim)])

        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(n_res + 1):
                self.up.append(ResBlockT(c + chans.pop(), ch * m, tdim))
                c = ch * m
            if i > 0:
                self.up.append(Upsample(c))

        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x_t, cond, t):
        temb = self.time_mlp(timestep_embedding(t, self.ch))
        h = self.inp(torch.cat([x_t, cond], dim=1))
        hs = [h]
        for layer in self.down:
            h = layer(h, temb) if isinstance(layer, ResBlockT) else layer(h)
            hs.append(h)
        for layer in self.mid:
            h = layer(h, temb)
        for layer in self.up:
            if isinstance(layer, ResBlockT):
                h = layer(torch.cat([h, hs.pop()], dim=1), temb)
            else:
                h = layer(h)
        return self.out(h)


def cosine_alphas_cumprod(T, s=0.008):
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, dim=0).float()


class SRDiffusion(nn.Module):
    def __init__(self, model, scale=4, T=1000, res_scale=5.0):
        super().__init__()
        self.model = model
        self.scale = scale
        self.T = T
        # Le residu HR - bicubique est faible (ecart-type de l'ordre de 0,05) :
        # on le multiplie pour que le signal ne soit pas noye dans le bruit.
        self.res_scale = res_scale
        self.register_buffer("ac", cosine_alphas_cumprod(T))

    def upsample(self, lr):
        return F.interpolate(lr, scale_factor=self.scale, mode="bicubic", align_corners=False)

    def loss(self, lr, hr):
        up = self.upsample(lr)
        x0 = (hr - up) * self.res_scale
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        a = self.ac[t].view(-1, 1, 1, 1)
        x_t = a.sqrt() * x0 + (1 - a).sqrt() * noise
        v = a.sqrt() * noise - (1 - a).sqrt() * x0
        return F.mse_loss(self.model(x_t, up * 2 - 1, t), v)

    @torch.no_grad()
    def sample(self, lr, steps=20, eta=0.0, seed=None, model=None):
        """Genere l'image HR en `steps` etapes DDIM. `model` permet d'utiliser les poids EMA."""
        net = model if model is not None else self.model
        up = self.upsample(lr)
        cond = up * 2 - 1
        g = None
        if seed is not None:
            g = torch.Generator(device=lr.device).manual_seed(seed)
        x = torch.randn(up.shape, generator=g, device=lr.device)

        ts = torch.linspace(self.T - 1, 0, steps, device=lr.device).round().long()
        one = torch.ones((), device=lr.device)
        for i, t in enumerate(ts):
            a_t = self.ac[t]
            a_prev = self.ac[ts[i + 1]] if i + 1 < steps else one
            v = net(x, cond, t.expand(x.shape[0]))
            x0 = (a_t.sqrt() * x - (1 - a_t).sqrt() * v).clamp(-self.res_scale, self.res_scale)
            eps = (1 - a_t).sqrt() * x + a_t.sqrt() * v
            sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).clamp(min=0).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0 and i + 1 < steps:
                x = x + sigma * torch.randn(x.shape, generator=g, device=x.device)
        return (up + x / self.res_scale).clamp(0, 1)

    @torch.no_grad()
    def sample_spread(self, lr, n=8, steps=20, eta=1.0, model=None):
        """Tire n variantes : la moyenne et l'ecart-type par pixel.
        Un ecart-type eleve signale une zone ou le modele invente du detail."""
        outs = torch.stack([self.sample(lr, steps, eta, seed=k, model=model) for k in range(n)])
        return outs.mean(0), outs.std(0).mean(1, keepdim=True)


class EMA:
    """Moyenne glissante des poids : donne des generations plus stables que les poids bruts."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p, 1 - self.decay)
