import os
import sys
import time

import gradio as gr
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.diffusion import SRDiffusion, UNetSR
from src.models import EDSRLight

SCALE = 4
CKPT_DIR = os.environ.get("SR_CKPT_DIR", "/content/drive/MyDrive/sr_project/checkpoints")
device = "cuda" if torch.cuda.is_available() else "cpu"

# Taille maximale du plus grand cote de l'image d'entree (basse resolution).
# La diffusion fait un passage du reseau par etape : on la limite davantage sur CPU.
MAX_SIDE = 256
MAX_SIDE_DIFFUSION = 256 if device == "cuda" else 48
ZOOM_OUT = 320  # taille d'affichage des zooms, en pixels


def load_edsr(filename):
    path = os.path.join(CKPT_DIR, filename)
    if not os.path.exists(path):
        return None
    model = EDSRLight(scale=SCALE, n_feats=64, n_blocks=8).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


def load_diffusion(filename="diffusion_ema.pt", res_scale=8.0):
    path = os.path.join(CKPT_DIR, filename)
    if not os.path.exists(path):
        return None
    unet = UNetSR(ch=64, mults=(1, 2, 4), n_res=2).to(device)
    unet.load_state_dict(torch.load(path, map_location=device))
    return SRDiffusion(unet.eval(), scale=SCALE, T=1000, res_scale=res_scale).to(device)


MODELS = {
    "EDSR léger": load_edsr("edsr_light.pt"),
    "GAN v1": load_edsr("gan_g.pt"),
    "GAN v2": load_edsr("gan_v2_g.pt"),
}
DIFFUSION = load_diffusion()
METHODS = ["Bicubique"] + [name for name, m in MODELS.items() if m is not None]
if DIFFUSION is not None:
    METHODS.append("Diffusion")
DEFAULT = "GAN v2" if "GAN v2" in METHODS else METHODS[-1]


def to_tensor(img):
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0


def to_array(t):
    return (t.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def heatmap(std):
    """Carte d'incertitude (ecart-type entre tirages) en couleurs."""
    s = std.squeeze().cpu().numpy()
    s = s / max(float(s.max()), 1e-8)
    return (matplotlib.colormaps["magma"](s)[..., :3] * 255).astype(np.uint8)


def crop_zoom(arr, cx, cy, size):
    """Recadre un carre de `size` pixels centre en (cx, cy) % et l'agrandit sans lissage."""
    h, w = arr.shape[:2]
    size = int(min(size, h, w))
    x0 = int(np.clip(cx / 100 * w - size / 2, 0, w - size))
    y0 = int(np.clip(cy / 100 * h - size / 2, 0, h - size))
    crop = Image.fromarray(arr[y0:y0 + size, x0:x0 + size])
    return np.array(crop.resize((ZOOM_OUT, ZOOM_OUT), Image.NEAREST))


@torch.no_grad()
def upscale(image, method, steps, show_unc, cx, cy, size):
    if image is None:
        return None, None, None, None, None, "Aucune image fournie.", None

    img = image.convert("RGB")
    limit = MAX_SIDE_DIFFUSION if method == "Diffusion" else MAX_SIDE
    w, h = img.size
    if max(w, h) > limit:
        r = limit / max(w, h)
        img = img.resize((max(1, int(w * r)), max(1, int(h * r))), Image.BICUBIC)

    x = to_tensor(img).unsqueeze(0).to(device)
    bicubic = F.interpolate(x, scale_factor=SCALE, mode="bicubic", align_corners=False)

    unc = None
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    if method == "Bicubique":
        y = bicubic
    elif method == "Diffusion":
        steps = int(steps)
        y = DIFFUSION.sample(x, steps=steps, seed=0)
        if show_unc:
            _, std = DIFFUSION.sample_spread(x, n=4, steps=steps, eta=1.0)
            unc = heatmap(std)
    else:
        y = MODELS[method](x)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.time() - t0) * 1000

    bic_arr, out_arr = to_array(bicubic), to_array(y)
    detail = f" ({int(steps)} étapes)" if method == "Diffusion" else ""
    info = (
        f"Méthode : {method}{detail} | entrée {img.size[0]}×{img.size[1]} "
        f"→ sortie {out_arr.shape[1]}×{out_arr.shape[0]} | {elapsed:.0f} ms sur {device.upper()}"
    )
    if unc is not None:
        info += " | carte d'incertitude : 4 tirages supplémentaires inclus dans le temps"
    state = (bic_arr, out_arr)
    return (bic_arr, out_arr, unc, crop_zoom(bic_arr, cx, cy, size), crop_zoom(out_arr, cx, cy, size),
            info, state)


def update_zoom(state, cx, cy, size):
    if state is None:
        return None, None
    bic_arr, out_arr = state
    return crop_zoom(bic_arr, cx, cy, size), crop_zoom(out_arr, cx, cy, size)


def on_method(method):
    visible = method == "Diffusion"
    return gr.Slider(visible=visible), gr.Checkbox(visible=visible)


with gr.Blocks(title="Super-résolution à faible coût") as demo:
    gr.Markdown(
        "# Super-résolution ×4\n"
        "Chargez une petite image, choisissez une méthode et comparez le résultat avec l'agrandissement "
        "bicubique, en zoomant sur une zone.\n\n"
        f"Taille maximale de l'entrée (plus grand côté) : {MAX_SIDE} pixels, "
        f"{MAX_SIDE_DIFFUSION} pixels pour la diffusion sur {device.upper()}.\n\n"
        "**Attention :** l'image de droite est générée par un modèle. "
        "Les détails ajoutés sont des estimations et peuvent être inexacts. "
        "Ne pas l'utiliser comme preuve ni pour des usages médicaux ou judiciaires."
    )
    state = gr.State(None)
    with gr.Row():
        inp = gr.Image(type="pil", label="Image d'entrée")
        with gr.Column():
            method = gr.Dropdown(METHODS, value=DEFAULT, label="Méthode")
            steps = gr.Slider(5, 50, value=5 if device == "cpu" else 20, step=5,
                              label="Étapes de diffusion (plus d'étapes : plus de détails, plus lent)",
                              visible=DEFAULT == "Diffusion")
            show_unc = gr.Checkbox(False, label="Carte d'incertitude (4 tirages, zones inventées)" + (" : lent sur CPU" if device == "cpu" else ""),
                                   visible=DEFAULT == "Diffusion")
            btn = gr.Button("Agrandir", variant="primary")
            info = gr.Textbox(label="Informations")
    with gr.Row():
        out_bic = gr.Image(label="Bicubique (référence)")
        out_model = gr.Image(label="Résultat (image générée)")
        out_unc = gr.Image(label="Incertitude de la diffusion (clair = détail inventé)")
    gr.Markdown("### Zoom")
    with gr.Row():
        cx = gr.Slider(0, 100, value=50, step=1, label="Position horizontale (%)")
        cy = gr.Slider(0, 100, value=50, step=1, label="Position verticale (%)")
        size = gr.Slider(16, 256, value=64, step=16, label="Taille de la zone (pixels de sortie)")
    with gr.Row():
        zoom_bic = gr.Image(label="Zoom bicubique")
        zoom_model = gr.Image(label="Zoom résultat")

    method.change(on_method, method, [steps, show_unc])
    btn.click(upscale, [inp, method, steps, show_unc, cx, cy, size],
              [out_bic, out_model, out_unc, zoom_bic, zoom_model, info, state])
    for s in (cx, cy, size):
        s.change(update_zoom, [state, cx, cy, size], [zoom_bic, zoom_model])

if __name__ == "__main__":
    # Lien public gradio.live seulement sur demande (SR_SHARE=1), par exemple sur Colab
    demo.launch(share=os.environ.get("SR_SHARE") == "1", inbrowser=True)
