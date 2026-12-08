"""Wraps CLIP so the rest of the code only deals with numpy vectors.

CLIP has two encoders, one for images and one for text, trained so that an
image and a sentence describing it end up close together. Every vector we
return is normalised to length 1, so cosine similarity is just a dot product.
"""
import numpy as np
import open_clip
import torch
from PIL import Image

from .config import MODEL_NAME, PRETRAINED


class Clip:
    def __init__(self, model_name=MODEL_NAME, pretrained=PRETRAINED):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        # temperature the model learned in training, used to turn similarities into probabilities
        self.logit_scale = self.model.logit_scale.exp().item()

    @torch.no_grad()
    def encode_images(self, paths):
        batch = torch.stack([self.preprocess(load_image(p)) for p in paths])
        vectors = self.model.encode_image(batch.to(self.device))
        return _normalize(vectors)

    @torch.no_grad()
    def encode_texts(self, texts, batch_size=256):
        chunks = []
        for i in range(0, len(texts), batch_size):
            tokens = self.tokenizer(texts[i:i + batch_size]).to(self.device)
            chunks.append(_normalize(self.model.encode_text(tokens)))
        return np.concatenate(chunks)


def load_image(path):
    image = Image.open(path)
    if image.mode in ("RGBA", "LA", "P"):
        # put transparent sprites on white, like the rest of the dataset
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image)
    return image.convert("RGB")


def _normalize(vectors):
    vectors = vectors.float().cpu().numpy()
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
