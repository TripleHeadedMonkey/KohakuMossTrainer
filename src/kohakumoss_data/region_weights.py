"""Crop-aligned spatial weights for MOSS training, independent of the loader."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

_DETECTED = {}


def detect_face(image_path, python):
    """Use FizGig's CPU face detector in its own dependency environment."""
    import json
    import subprocess
    import sys
    path = Path(image_path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, python)
    if key not in _DETECTED:
        worker = Path(__file__).with_name('fizgig_detector.py')
        result = subprocess.run([python, '-c', 'import runpy,sys; runpy.run_path(sys.argv[1], run_name="__main__")', str(worker)], input=json.dumps({'path': str(path)}) + '\n',
                                text=True, capture_output=True, timeout=180, check=True)
        if result.stderr:
            print(result.stderr, file=sys.stderr, end='')
            if '[face boost] no face detection' in result.stderr:
                raise RuntimeError(f'FizGig face detector failed for {path}; see diagnostic above')
        response = json.loads(result.stdout.splitlines()[-1])
        if 'error' in response:
            raise RuntimeError(f"Element detector failed for {path}: {response['error']}")
        _DETECTED[key] = response['box']
    return _DETECTED[key]


def detect_element(image_path, python, area):
    """Read FizGig's CPU segmentation as an upright full-image float map."""
    import base64
    import io
    import json
    import subprocess
    import sys
    path = Path(image_path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, python, area)
    if key not in _DETECTED:
        worker = Path(__file__).with_name('fizgig_detector.py')
        result = subprocess.run([python, '-c', 'import runpy,sys; runpy.run_path(sys.argv[1], run_name="__main__")', str(worker)],
                                input=json.dumps({'path':str(path), 'area':area})+'\n',
                                text=True, capture_output=True, timeout=180, check=True)
        if result.stderr:
            print(result.stderr, file=sys.stderr, end='')
            if '[face boost] no person finder' in result.stderr:
                raise RuntimeError(f'FizGig person segmenter failed for {path}; see diagnostic above')
        response = json.loads(result.stdout.splitlines()[-1])
        if 'error' in response:
            raise RuntimeError(f"Element detector failed for {path}: {response['error']}")
        encoded = response['region']
        if encoded is None:
            _DETECTED[key] = None
        else:
            with Image.open(path) as source:
                size = ImageOps.exif_transpose(source).size
            with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as decoded:
                _DETECTED[key] = np.asarray(decoded.convert('L').resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.
    return _DETECTED[key]


def mask_for_image(image_path, suffix='-masklabel'):
    """Find a FizGig/OneTrainer mask without treating its case as significant."""
    image = Path(image_path)
    names = {p.name.casefold(): p for p in image.parent.iterdir() if p.is_file()}
    for ext in ('.png', '.webp', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'):
        found = names.get((image.stem + suffix + ext).casefold())
        if found is not None:
            return found
    return None


def face_region(image_size, box, area='head'):
    """FizGig's feathered face or face-and-hair oval in original image space."""
    if area not in ('face', 'head'):
        raise ValueError('Face region must be face or head')
    width, height = image_size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        raise ValueError('Face box must have positive area')
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if area == 'head':
        cy -= .2 * bh
        ax, ay = max(1., bw), max(1., bh * 1.05)
    else:
        ax, ay = max(1., bw * .72), max(1., bh * .75)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    radius = np.sqrt(((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2)
    return np.clip((1 - radius) / .3, 0, 1)


def pool_region(region, crop_ltrb, target_hw, grid_hw, flip=False):
    """Apply a training crop and flip, and reduce a region map to image tokens."""
    region = np.asarray(region, dtype=np.float32)
    if region.ndim != 2 or not np.isfinite(region).all():
        raise ValueError('Region must be a finite two-dimensional array')
    image = Image.fromarray(np.clip(region, 0, 1), 'F')
    image = image.crop(tuple(crop_ltrb))
    image = image.resize((target_hw[1], target_hw[0]), Image.Resampling.BILINEAR)
    if flip:
        image = ImageOps.mirror(image)
    image = image.resize((grid_hw[1], grid_hw[0]), Image.Resampling.BOX)
    return torch.from_numpy(np.array(image, dtype=np.float32).reshape(-1)).clamp_(0, 1)


def load_region(path, image_size, crop_ltrb, target_hw, grid_hw, flip=False):
    """Load a grayscale sidecar, align it with the source crop, and pool to tokens.

    Missing masks return None. A misaligned aspect ratio is rejected instead of
    silently training on the wrong region. Sizes follow PIL's width/height order.
    """
    path = Path(path)
    if not path.exists():
        return None
    width, height = image_size
    with Image.open(path) as source:
        source = ImageOps.exif_transpose(source)
        if source.mode in ('I;16', 'I;16B', 'I;16L', 'I'):
            pixels = np.asarray(source, dtype=np.float64)
            mask = Image.fromarray(np.clip(pixels / (257.0 if pixels.max() > 255 else 1.0), 0, 255).astype(np.uint8))
        elif source.mode in ('RGBA', 'LA', 'PA') or (source.mode == 'P' and 'transparency' in source.info):
            rgba = source.convert('RGBA')
            mask = Image.alpha_composite(Image.new('RGBA', rgba.size, (0, 0, 0, 255)), rgba).convert('L')
        else:
            mask = source.convert('L')
        if abs((mask.width / mask.height) / (width / height) - 1) > 0.02:
            raise ValueError(f'Mask aspect ratio does not match image: {path}')
        mask = mask.resize((width, height), Image.Resampling.BILINEAR)
        return pool_region(np.asarray(mask, dtype=np.float32) / 255.0, crop_ltrb,
                           target_hw, grid_hw, flip)


@dataclass(frozen=True)
class BoostSchedule:
    steps_per_epoch: int
    on_epochs: int = 3
    off_epochs: int = 1
    until_epochs: int = 12
    until_steps: int = 600

    def active(self, step):
        if self.steps_per_epoch < 1 or self.on_epochs < 1 or self.off_epochs < 0:
            raise ValueError('Invalid element-boost schedule')
        if step < 0 or (self.until_steps and step >= self.until_steps):
            return False
        if self.until_epochs and step >= self.until_epochs * self.steps_per_epoch:
            return False
        epoch = step // self.steps_per_epoch
        return epoch % (self.on_epochs + self.off_epochs) < self.on_epochs


def combine_weights(mask, region, floor=0.1, boost=1.0):
    """FizGig's mask floor and optional element multiplier, without normalizing."""
    if not 0 <= floor <= 1 or boost < 0:
        raise ValueError('Mask floor must be in [0,1] and boost must be nonnegative')
    if mask is None and region is None:
        return None
    if mask is not None:
        mask = mask.clamp(floor, 1)
    if region is not None:
        region = 1 + (boost - 1) * region.clamp(0, 1)
    return region if mask is None else mask if region is None else mask * region


def normalize_image_weights(weights):
    """FizGig normalizes each image's weights to mean one before its loss."""
    if weights.ndim != 1 or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Weights must be a finite nonnegative token vector')
    if not weights.numel() or weights.mean() <= 1e-8:
        raise ValueError('A region must leave at least one positive training weight')
    return weights / weights.mean()


def weights_for_item(image_path, item, grid_hw, image_size, *, mask_enabled=False,
                     mask_floor=.1, face_box=None, face_area='head', boost=9., keep=None,
                     element_map=None, return_outside=False):
    """Build one crop-aligned, normalized weight vector from a planned data item.

    Unmasked samples and samples without a detected face use uniform weights.
    `keep` indexes the retained tokens when the planner drops image tokens.
    """
    mask = None
    if mask_enabled:
        sidecar = mask_for_image(image_path)
        if sidecar:
            mask = load_region(sidecar, image_size, item.crop_ltrb, item.target_hw,
                               grid_hw, item.flip)
    region = None
    if face_box is not None:
        region = pool_region(face_region(image_size, face_box, face_area), item.crop_ltrb,
                             item.target_hw, grid_hw, item.flip)
    elif element_map is not None:
        region = pool_region(element_map, item.crop_ltrb, item.target_hw, grid_hw, item.flip)
    combined = combine_weights(mask, region, mask_floor, boost)
    outside = None if mask is None else (1 - combined).clamp_min(0)
    if combined is None:
        combined = torch.ones(grid_hw[0] * grid_hw[1], dtype=torch.float32)
    if keep is not None:
        combined = combined.index_select(0, keep.to(dtype=torch.long, device='cpu'))
        if outside is not None:
            outside = outside.index_select(0, keep.to(dtype=torch.long, device='cpu'))
    if return_outside:
        return normalize_image_weights(combined), outside
    return normalize_image_weights(combined)
