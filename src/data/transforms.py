"""Image transforms, with a registry ready for Phase 3/4 perturbations.

Pipeline:  [perturbations on the PIL image at native resolution] -> Resize(224x224)
           -> ToTensor -> ImageNet Normalize

Baselines use NO perturbations (not even horizontal flips).

Registered corruptions (Phase 3): jpeg, downscale, center_crop, gaussian_blur, brightness,
gaussian_noise (see the classes below for parameters and how severity is defined).

Use them from a config, as test-time condition or train-time augmentation (Phase 4):
    eval.conditions:          [{name: jpeg, quality: 50}]
    data.train_perturbations: [{name: jpeg, quality: [30, 95], p: 0.5}]   # range = random per image

Adding another one:

    @register("my_corruption")
    class MyCorruption(Perturbation):
        def __init__(self, strength=1.0, p=1.0): super().__init__(p, strength=strength); ...
        def apply(self, img): ...   # PIL.Image (RGB) -> PIL.Image (RGB)

Perturbations are classes (not lambdas) so they pickle into DataLoader workers on
Windows/macOS (spawn start method).
"""
from __future__ import annotations

import io
import random
import zlib
from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PERTURBATIONS: dict[str, type] = {}


def register(name: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        PERTURBATIONS[name] = cls
        cls.registry_name = name
        return cls
    return deco


class Perturbation:
    """Base class. `p` = probability of applying (1.0 for test-time conditions)."""

    registry_name = "base"

    def __init__(self, p: float = 1.0, **params):
        self.p = p
        self.params = params

    def apply(self, img: Image.Image) -> Image.Image:  # override
        raise NotImplementedError

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.p >= 1.0 or random.random() < self.p:
            return self.apply(img)
        return img

    def __repr__(self) -> str:
        return f"{self.registry_name}(p={self.p}, {self.params})"


@register("identity")
class Identity(Perturbation):
    """No-op; useful as the 'clean' test condition in robustness sweeps."""

    def apply(self, img: Image.Image) -> Image.Image:
        return img


# --------------------------------------------------------------------------- corruptions
# Phase 3 (test-time conditions) and Phase 4 (train-time augmentation).
#
# Parameters accept a number (fixed severity, used for test conditions) or a [low, high]
# pair (sampled uniformly per image, for train-time augmentation).
#
# Resolution matters: real images come in many sizes while fakes are 512x512, and everything
# is resized to 224x224 afterwards. Pixel-based severities (blur sigma, noise sigma) are
# therefore DEFINED AT 512x512 (the fakes' resolution) and scaled with sqrt(width*height)/512,
# so a given level looks the same on a real and a fake image after the final resize —
# otherwise the corruption itself would differ by class. Fractional parameters (downscale
# factor, crop fraction, brightness factor) are scale-free. JPEG works on 8x8 pixel blocks at
# the image's own resolution, as it would in the wild; this is not rescaled.
REF_SIZE = 512


def _value(x, integer: bool = False):
    """Fixed value, or a uniform sample from a [low, high] pair (train-time augmentation)."""
    if isinstance(x, (list, tuple)):
        lo, hi = x
        return random.randint(int(lo), int(hi)) if integer else random.uniform(float(lo), float(hi))
    return int(x) if integer else float(x)


def _scale(img: Image.Image, ref_size: int) -> float:
    w, h = img.size
    return (w * h) ** 0.5 / ref_size


@register("one_of")
class OneOf(Perturbation):
    """With probability p, apply ONE of `choices` (picked uniformly). Used by the Phase 4
    augmentation recipe: {name: one_of, p: 0.5, choices: [{name: jpeg, quality: [30, 95]}, ...]}."""

    def __init__(self, choices: list[dict], p: float = 1.0):
        super().__init__(p, choices=[c["name"] for c in choices])
        self.choices = build_perturbations(choices)

    def apply(self, img: Image.Image) -> Image.Image:
        return random.choice(self.choices)(img)


@register("jpeg")
class Jpeg(Perturbation):
    """JPEG re-compression at `quality` (1-100; lower = stronger), in memory."""

    def __init__(self, quality=75, p: float = 1.0):
        super().__init__(p, quality=quality)
        self.quality = quality

    def apply(self, img: Image.Image) -> Image.Image:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=_value(self.quality, integer=True))
        buf.seek(0)
        with Image.open(buf) as out:
            return out.convert("RGB")


@register("downscale")
class Downscale(Perturbation):
    """Resolution loss: shrink each side to `factor` (0-1), then resize back (bicubic)."""

    def __init__(self, factor=0.5, p: float = 1.0):
        super().__init__(p, factor=factor)
        self.factor = factor

    def apply(self, img: Image.Image) -> Image.Image:
        f = _value(self.factor)
        w, h = img.size
        small = img.resize((max(1, round(w * f)), max(1, round(h * f))), Image.Resampling.BICUBIC)
        return small.resize((w, h), Image.Resampling.BICUBIC)


@register("center_crop")
class CenterCrop(Perturbation):
    """Keep the central `keep` fraction (0-1) of each side; the final resize stretches it back."""

    def __init__(self, keep=0.8, p: float = 1.0):
        super().__init__(p, keep=keep)
        self.keep = keep

    def apply(self, img: Image.Image) -> Image.Image:
        k = _value(self.keep)
        w, h = img.size
        cw, ch = max(1, round(w * k)), max(1, round(h * k))
        left, top = (w - cw) // 2, (h - ch) // 2
        return img.crop((left, top, left + cw, top + ch))


@register("gaussian_blur")
class GaussianBlur(Perturbation):
    """Gaussian blur; `sigma` in pixels at 512x512, scaled with image size (see module notes)."""

    def __init__(self, sigma=1.0, ref_size: int = REF_SIZE, p: float = 1.0):
        super().__init__(p, sigma=sigma)
        self.sigma, self.ref_size = sigma, ref_size

    def apply(self, img: Image.Image) -> Image.Image:
        s = _value(self.sigma) * _scale(img, self.ref_size)
        return img.filter(ImageFilter.GaussianBlur(radius=s)) if s > 0 else img  # radius = std dev


@register("brightness")
class Brightness(Perturbation):
    """Multiply brightness by `factor` (<1 darker, >1 brighter; values clipped to 0-255)."""

    def __init__(self, factor=1.0, p: float = 1.0):
        super().__init__(p, factor=factor)
        self.factor = factor

    def apply(self, img: Image.Image) -> Image.Image:
        return ImageEnhance.Brightness(img).enhance(_value(self.factor))


@register("gaussian_noise")
class GaussianNoise(Perturbation):
    """Additive Gaussian noise; `sigma` on the 0-255 scale at 512x512, scaled with image size.

    With a fixed sigma (test condition) the noise is seeded from the image content, so every
    evaluation of the same image gets the same noise regardless of worker or batch order.
    With a [low, high] range (training) it is random each time.
    """

    def __init__(self, sigma=10.0, ref_size: int = REF_SIZE, seed: int = 0, p: float = 1.0):
        super().__init__(p, sigma=sigma)
        self.sigma, self.ref_size, self.seed = sigma, ref_size, seed

    def apply(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        if isinstance(self.sigma, (list, tuple)):
            rng = np.random.default_rng(random.getrandbits(64))
        else:
            rng = np.random.default_rng([zlib.crc32(arr.tobytes()), self.seed])
        s = _value(self.sigma) * _scale(img, self.ref_size)
        noisy = arr + rng.normal(0.0, s, size=arr.shape).astype(np.float32)
        return Image.fromarray(np.clip(np.rint(noisy), 0, 255).astype(np.uint8))


def build_perturbations(specs: list[dict] | None) -> list[Perturbation]:
    out = []
    for spec in specs or []:
        spec = dict(spec)
        name = spec.pop("name")
        if name not in PERTURBATIONS:
            raise KeyError(f"Unknown perturbation '{name}'. Registered: {sorted(PERTURBATIONS)}")
        out.append(PERTURBATIONS[name](**spec))
    return out


def condition_name(spec: dict | None) -> str:
    """Filesystem-friendly name for a test condition, e.g. 'jpeg_quality-50'."""
    if not spec:
        return "clean"
    params = "_".join(f"{k}-{v}" for k, v in sorted(spec.items()) if k != "name")
    return f"{spec['name']}_{params}" if params else spec["name"]


def build_transform(image_size: int = 224, perturbations: list[dict] | None = None) -> T.Compose:
    steps: list = build_perturbations(perturbations)
    steps += [
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return T.Compose(steps)
