"""Build optional resolution-specific datasets and the Kandinsky image cache."""
import gc
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
from kohakumoss_data import build_loader
from kohakumoss_data.resolution.scheduled import ScheduledDataset, validate_schedule
from kohakumoss_data.upscale_cache import prepare_cache

MODEL = 'kandinskylab/Kandinsky-ImageSR-2.0'
REVISION = '44f95143faaac940723baba66e82ad01e8f0cba7'


def feature_problems(k):
    issues = []
    schedule = k.get('RESOLUTION_SCHEDULE', ())
    enabled = k.get('KANDINSKY_UPSCALE', False)
    if not isinstance(enabled, bool):
        issues.append('KANDINSKY_UPSCALE must be a boolean')
    if schedule:
        try:
            parsed = validate_schedule(schedule, k.get('SIZE_STEP', 16))
            if k.get('TARGET_AREA', 1024 * 1024) < max(size for _, size in parsed) ** 2:
                issues.append('TARGET_AREA must be at least the largest scheduled resolution squared for memory planning')
        except (ValueError, TypeError) as exc:
            issues.append(str(exc))
        if k.get('STATIC_NOISE_FILE') and k.get('STATIC_NOISE_FIT', 'strict') == 'strict':
            issues.append('A changing resolution with imported static noise needs STATIC_NOISE_FIT=center_crop and a large enough noise tensor')
    if schedule or enabled:
        if k.get('PARALLEL', 'none') != 'none' or k.get('ENCODE_DEVICES'):
            issues.append('Resolution scheduling and Kandinsky currently require the single-device native loader')
        if k.get('DRIVER', 'native') != 'native':
            issues.append('Resolution scheduling and Kandinsky currently require the native driver')
    if enabled:
        if k.get('EDIT_TRAINING', False):
            issues.append('Kandinsky upscale for edit pairs is not yet supported')
        if k.get('LATENT_CACHE', 'offline') == 'offline':
            issues.append('Kandinsky upscale requires LATENT_CACHE online or off to create new latents')
        if isinstance(k.get('KANDINSKY_CREATIVITY', 1), bool) or not isinstance(k.get('KANDINSKY_CREATIVITY', 1), int) or not 0 <= k.get('KANDINSKY_CREATIVITY', 1) <= 8:
            issues.append('KANDINSKY_CREATIVITY must be an integer from 0 to 8')
    return issues


def build_feature_loader(k, cfg, rank, world, transform, device, writer=True, pipeline_factory=None):
    schedule = validate_schedule(k['RESOLUTION_SCHEDULE'], cfg.size_step) if k.get('RESOLUTION_SCHEDULE') else ()
    enabled = k.get('KANDINSKY_UPSCALE', False)
    if feature_problems(k):
        raise ValueError('; '.join(feature_problems(k)))
    if enabled:
        # Separate latent keys from ordinary resized pixels and changes of model/settings.
        weights = k.get('KANDINSKY_WEIGHTS', '')
        weights_id = (str(weights), Path(weights).stat().st_size, Path(weights).stat().st_mtime_ns) if weights and Path(weights).is_file() else str(weights)
        identity = json.dumps([k.get('KANDINSKY_MODEL', MODEL), k.get('KANDINSKY_REVISION', REVISION), weights_id,
                               k.get('KANDINSKY_CREATIVITY', 1)], sort_keys=True).encode()
        suffix = hashlib.sha256(identity).hexdigest()[:16]
        cfg = replace(cfg, upscale='to_area', latent_encoder_id=cfg.latent_encoder_id + '/kandinsky-' + suffix)
    sizes = sorted({size for _, size in schedule}) if schedule else [int(cfg.target_area ** 0.5)]
    loaders = {}
    for size in sizes:
        phase = replace(cfg, target_area=size * size) if schedule else cfg
        loaders[size] = build_loader(phase, rank, world, transform, writer=writer)
    datasets = {size: loader.dataset for size, loader in loaders.items()}
    if enabled:
        if not cfg.cache_dir:
            raise ValueError('Kandinsky requires CACHE_DIR or a filesystem dataset path')
        holder = []
        try:
            creativity = k.get('KANDINSKY_CREATIVITY', 1)
            def run(image, factor):
                if not holder:
                    if pipeline_factory is None:
                        from kohakumoss.training.kandinsky_process import KandinskyProcess
                        holder.append(KandinskyProcess(
                            k.get('KANDINSKY_PYTHON', ''), k.get('KANDINSKY_MODEL', MODEL),
                            k.get('KANDINSKY_REVISION', REVISION), device, creativity, k.get('KANDINSKY_WEIGHTS', '')))
                    else:
                        holder.append(pipeline_factory())
                with torch.inference_mode():
                    return holder[0](image, upscale_factor=factor, creativity=creativity).images[0]
            prepare_cache(list(datasets.values()), Path(cfg.cache_dir) / 'kandinsky', run,
                          model_id=k.get('KANDINSKY_MODEL', MODEL) + '/' + suffix, revision=k.get('KANDINSKY_REVISION', REVISION),
                          creativity=creativity, background=next(iter(datasets.values())).decode.background)
        finally:
            for pipe in holder:
                close = getattr(pipe, 'close', None)
                if close is not None:
                    close()
            holder.clear()
            gc.collect()
            if torch.device(device).type == 'cuda':
                torch.cuda.empty_cache()
    loader = loaders[max(loaders)]
    if schedule:
        loader.dataset = ScheduledDataset(schedule, datasets, cfg.grad_acc)
    loader.dataset.resolution_feature_identity = {
        'schedule': [list(phase) for phase in schedule], 'grad_acc': cfg.grad_acc,
        'upscale': bool(enabled),
        'latent_encoder_id': cfg.latent_encoder_id,
    }
    return loader
