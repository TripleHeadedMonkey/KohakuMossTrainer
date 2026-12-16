"""Make actual per-image MOSS preview settings portable in the PNG."""
import json
from pathlib import PureWindowsPath

from PIL.PngImagePlugin import PngInfo
from kohakumoss.diffusion.sampling.schedule import resolve_sample_sigmas


def sample_receipt(step, index, settings, size):
    if not all(key in settings for key in ('steps','cfg','shift','seeds','prompts')):
        return None
    options=settings.get('preview_overrides') or []
    row=options[index] if index<len(options) else {}
    sigmas=row.get('sigmas',settings.get('sample_sigmas'))
    cfg=row.get('guidance_scale',settings['cfg'])
    steps=row.get('sample_steps',settings['steps'])
    skip=settings.get('skip_layers')
    levels=resolve_sample_sigmas(steps,settings['shift'],sigmas).tolist()
    negatives=settings.get('negative_prompts') or ['']*len(settings['prompts'])
    references=settings.get('official_edit_references')
    if references:
        refs=len(references[index])
        mode='official_moss_edit'
    elif settings.get('edit_sample_images'):
        refs=1
        mode='native_pair'
    else:
        refs=0
        mode='image'
    receipt={'checkpoint_step':step,'sample_index':index,'model_family':'MOSS-Image','mode':mode,
             'sampler':'flowmatch_euler','seed':settings['seeds'][index],
             'width':size[0],'height':size[1],'prompt':settings['prompts'][index],
             'negative_prompt':row.get('neg',negatives[index]),'guidance_scale':cfg,
             'adapter_multiplier':row.get('network_multiplier',1.),'steps':len(levels)-1,
             'sigmas':levels,'sigma_schedule':'explicit' if sigmas is not None else 'shifted_grid',
             'shift_applied':None if sigmas is not None else settings['shift'],
             'unconditional_skip_layers':list(skip or []) if cfg!=1. else [],
             'reference_count':refs}
    if 'positive_contrast' in settings:
        receipt['positive_contrast'] = settings['positive_contrast']
    weights=settings.get('preview_weight_file')
    if weights:
        receipt['weight_file']=PureWindowsPath(weights).name
    return receipt


def png_receipt(receipt):
    if receipt is None:
        return None
    info=PngInfo()
    info.add_itxt('MOSS Sampler Settings',json.dumps(receipt,ensure_ascii=False,separators=(',',':')))
    return info
