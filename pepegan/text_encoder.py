"""Encodeur de texte CLIP gelé : transforme un prompt en vecteur 512-d normalisé."""
import torch
from transformers import CLIPModel, CLIPTokenizer

CLIP_ID = "openai/clip-vit-base-patch32"


def _as_tensor(out):
    # transformers v5 peut renvoyer un BaseModelOutputWithPooling au lieu d'un tenseur
    return out if torch.is_tensor(out) else out.pooler_output


class TextEncoder:
    def __init__(self, device="cpu", model_id=CLIP_ID):
        self.device = device
        self.tok = CLIPTokenizer.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval().requires_grad_(False)
        self.dim = self.model.config.projection_dim

    @torch.no_grad()
    def encode_text(self, texts, batch=256):
        outs = []
        for i in range(0, len(texts), batch):
            t = self.tok(texts[i:i + batch], padding=True, truncation=True, return_tensors="pt").to(self.device)
            e = _as_tensor(self.model.get_text_features(**t))
            outs.append(torch.nn.functional.normalize(e.float(), dim=-1))
        return torch.cat(outs)

    @torch.no_grad()
    def encode_images(self, pil_images, batch=64):
        from transformers import CLIPImageProcessor
        proc = CLIPImageProcessor.from_pretrained(CLIP_ID)
        outs = []
        for i in range(0, len(pil_images), batch):
            px = proc(images=pil_images[i:i + batch], return_tensors="pt")["pixel_values"].to(self.device)
            e = _as_tensor(self.model.get_image_features(pixel_values=px))
            outs.append(torch.nn.functional.normalize(e.float(), dim=-1))
        return torch.cat(outs)
