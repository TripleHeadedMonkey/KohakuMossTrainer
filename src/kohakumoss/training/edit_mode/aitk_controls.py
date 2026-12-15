"""Input and cache identities for official AITK-style MOSS control folders."""
from hashlib import file_digest
from pathlib import Path

from kohakumoss_data.seeds import text_hash

# Reference folders are ordered by control slot, not by discovered path.
IMAGE_EXTENSIONS=('.png','.jpg','.jpeg','.webp','.bmp','.tiff','.tif','.gif')


def ordered_control_folders(dataset):
    """UI slots override the legacy single/list field, as in AI Toolkit."""
    slots=[dataset.get(f'control_path_{i}') for i in (1,2,3)]
    raw=[value for value in slots if value] or dataset.get('control_path') or []
    if isinstance(raw,str):
        raw=[raw]
    if not isinstance(raw,(tuple,list)) or len(raw)>4 or any(not isinstance(p,str) or not p.strip() for p in raw):
        raise ValueError('MOSS edit needs at most four ordered reference folders')
    return tuple(Path(p) for p in raw)


class ControlFolders:
    """Match image stems inside each root; optional missing slots are skipped."""
    def __init__(self, roots):
        maps=[]
        for root in roots:
            root=root.resolve(strict=True)
            if not root.is_dir():
                raise ValueError('Each MOSS edit control root must be a folder')
            by_stem={}
            for p in sorted(root.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    stem=p.stem.casefold()
                    if stem in by_stem:
                        raise ValueError(f'Duplicate MOSS edit reference stem in one control folder: {p.stem}')
                    by_stem[stem]=p
            maps.append(by_stem)
        self.maps=tuple(maps)

    def for_target(self, target, *, required=True):
        stem=Path(target).stem.casefold()
        paths=tuple(index[stem] for index in self.maps if stem in index)
        if required and not paths:
            raise ValueError(f'No matching MOSS edit reference for {Path(target).name}')
        return paths


def fingerprint_reference(path):
    with open(path,'rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def conditioned_text_key(*, caption, references, encoder_id, storage, vision_area, max_tokens):
    """Rendered text plus ordered reference bytes, independent of root relocation."""
    return text_hash('moss-aitk-edit-text-v1',caption,tuple(references),encoder_id,storage,vision_area,max_tokens)


def reference_latent_identity(*, content, width, height, encoder_id, storage, decoder_policy, draw):
    """Reference latent identity is geometry-specific but not caption-specific."""
    return text_hash('moss-aitk-edit-ref-v1',content,width,height,encoder_id,storage,decoder_policy,draw)
