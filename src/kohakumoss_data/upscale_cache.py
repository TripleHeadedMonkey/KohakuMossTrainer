"""Content-addressed, pre-training image-upscale cache.

The model is provided by the caller and is not kept in the dataset or workers.
"""
import hashlib
import io
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageOps
from kohakumoss_data.loader.decode import to_rgb


def required_scale(dataset, row_id):
    w, h = int(dataset.catalog.w[row_id]), int(dataset.catalog.h[row_id])
    target = tuple(int(x) for x in dataset.planner.targets[row_id])
    cw, ch = dataset.geometry.box_size(w, h, target)
    ratio = max(target[0] / ch, target[1] / cw)
    return 1 if ratio <= 1 else 2 if ratio <= 2 else 4


def prepare_cache(datasets, directory, upscale, *, model_id, revision, creativity, background):
    """Build missing PNGs. `upscale(PIL image, factor)` must return a PIL image."""
    if not datasets:
        return 0
    if not 0 <= creativity <= 8:
        raise ValueError('Kandinsky creativity must be from 0 to 8')
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    count = 0
    # Separate per-phase maps preserve exact 2x vs 4x model choices.
    for dataset in datasets:
        paths = {}
        for row_id, is_live in enumerate(dataset.catalog.live):
            if not is_live:
                continue
            factor = required_scale(dataset, row_id)
            if factor == 1:
                continue
            raw = dataset.open(row_id)
            identity = json.dumps({'version': 1, 'model': model_id, 'revision': revision,
                                   'creativity': creativity, 'background': background,
                                   'factor': factor}, sort_keys=True).encode()
            digest = hashlib.sha256(identity + b'\0' + raw).hexdigest()
            target = root / (digest + '.png')
            with Image.open(io.BytesIO(raw)) as image:
                image = ImageOps.exif_transpose(image)
                image = to_rgb(image, background)
                expected = (image.width * factor, image.height * factor)
                valid = False
                if target.is_file():
                    try:
                        with Image.open(target) as cached:
                            cached.load()
                            valid = cached.mode == 'RGB' and cached.size == expected
                    except (OSError, ValueError):
                        pass
                if not valid:
                    result = upscale(image, factor)
                    if not isinstance(result, Image.Image) or result.size != expected:
                        raise ValueError(f'Upscaler returned incorrect dimensions for row {row_id}')
                    tmp = root / (digest + f'.{os.getpid()}.tmp')
                    result.convert('RGB').save(tmp, format='PNG')
                    os.replace(tmp, target)
                    count += 1
            paths[row_id] = (str(target), factor)
        dataset.kandinsky_paths = paths
    return count


def read_upscaled(dataset, item):
    entry = getattr(dataset, 'kandinsky_paths', {}).get(item.row_id)
    if entry is None:
        return None
    path, factor = entry
    with open(path, 'rb') as handle:
        data = handle.read()
    box = tuple(int(x * factor) for x in item.crop_ltrb)
    return dataset.decode(data, box, item.target_hw, item.flip)
