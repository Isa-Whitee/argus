"""names the car make with CLIP, locally. stays quiet unless it's pretty sure.

the "not a make" prompts (blurry car, bus, person) soak up bad crops so they don't get a name.
number plates are never read.
"""

from __future__ import annotations

import cv2
import numpy as np

MAKES = ["Toyota", "Honda", "Ford", "Chevrolet", "Nissan", "Hyundai", "Kia", "Subaru", "Mazda", "Volkswagen",
         "BMW", "Mercedes-Benz", "Audi", "Lexus", "Tesla", "Jeep", "Dodge", "GMC", "Volvo", "Acura", "Infiniti",
         "Mitsubishi", "Cadillac", "Buick", "Chrysler", "Porsche", "Land Rover", "Mini", "Lincoln"]
MAKE_PROMPTS = ("a photo of a {} car", "a {} vehicle on the street")
NOT_A_MAKE = ["a photo of a car", "a blurry photo of a car", "a dark photo of a car at night", "part of a car",
              "a city bus", "a truck", "a person", "a building", "a street", "a photo of something"]
MIN_MAKE_MASS = 0.15
MIN_TOP_SHARE = 0.70
MODEL, WEIGHTS = "ViT-B-16", "laion2b_s34b_b88k"


def pick_make(probs: np.ndarray) -> str | None:
    """probs lines up with MAKES + NOT_A_MAKE."""
    makes = probs[:len(MAKES)]
    mass = float(makes.sum())
    k = int(makes.argmax())
    if mass < MIN_MAKE_MASS or makes[k] / mass < MIN_TOP_SHARE:
        return None
    return MAKES[k]


class MakeReader:
    def __init__(self, device: str | None = None) -> None:
        import open_clip
        import torch
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        model, _, self.pre = open_clip.create_model_and_transforms(MODEL, pretrained=WEIGHTS)
        self.model = model.to(self.device).eval()
        tok = open_clip.get_tokenizer(MODEL)
        with torch.no_grad():
            makes = sum(self.model.encode_text(tok([t.format(m) for m in MAKES]).to(self.device))
                        for t in MAKE_PROMPTS)
            text = torch.cat([makes, self.model.encode_text(tok(NOT_A_MAKE).to(self.device))])
            self.text = text / text.norm(dim=-1, keepdim=True)
        self.probs(np.zeros((64, 64, 3), np.uint8))        # warm up so the first real car isn't slow

    def probs(self, crop_bgr: np.ndarray) -> np.ndarray:
        from PIL import Image
        torch = self.torch
        with torch.no_grad():
            x = self.pre(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(self.device)
            f = self.model.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)
            return (100 * f @ self.text.T).softmax(-1)[0].cpu().numpy()

    def __call__(self, crop_bgr: np.ndarray) -> str | None:
        return pick_make(self.probs(crop_bgr))
