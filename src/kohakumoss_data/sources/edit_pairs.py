"""Experimental JSONL source for paired edit data in the standard catalog."""
import json
from pathlib import Path

from kohakumoss_data.registry import SOURCES
from kohakumoss_data.sources.base import image_row, read_bytes, is_image


@SOURCES.register('edit_pairs')
class EditPairsSource:
    is_edit_pairs = True
    def __init__(self, path, source_dir='source', target_dir='target', caption_dir=None):
        self.path = Path(path).resolve(strict=True)
        self.source_dir, self.target_dir, self.caption_dir = source_dir, target_dir, caption_dir

    def scan(self):
        if self.path.is_dir():
            yield from self._scan_folders()
            return
        with self.path.open(encoding='utf-8-sig') as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    source, target, instruction = (entry[k] for k in ('source', 'target', 'instruction'))
                    if not all(isinstance(x, str) and x.strip() for x in (source, target, instruction)):
                        raise ValueError('source, target and instruction must be nonempty strings')
                    source = (self.path.parent / source).resolve(strict=True)
                    target = (self.path.parent / target).resolve(strict=True)
                    if not source.is_file() or not target.is_file():
                        raise ValueError('source and target must be files')
                    row = image_row(str(target), str(target), '', False)
                    row.caption_nl = instruction.strip()
                    row.extra['edit_reference'] = str(source)
                    yield row
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    raise ValueError(f'{self.path}:{number}: {exc}') from exc

    def _scan_folders(self):
        def index(folder):
            if not folder.is_dir():
                raise ValueError(f'Edit image folder does not exist: {folder}')
            result = {}
            for path in sorted(folder.rglob('*')):
                if not path.is_file() or not is_image(path.name):
                    continue
                key = path.relative_to(folder).with_suffix('').as_posix().casefold()
                if key in result:
                    raise ValueError(f'Ambiguous edit image pair: {result[key]} and {path}')
                result[key] = path
            return result
        source_root = self.path / self.source_dir
        target_root = self.path / self.target_dir
        captions = target_root if self.caption_dir is None else self.path / self.caption_dir
        sources, targets = index(source_root), index(target_root)
        if not sources or not targets:
            raise ValueError('Edit source and target folders must contain images')
        if sources.keys() != targets.keys():
            raise ValueError(f'Unmatched edit image names: source-only={sorted(sources.keys() - targets.keys())[:5]}, target-only={sorted(targets.keys() - sources.keys())[:5]}')
        for key, target in targets.items():
            relative = target.relative_to(target_root).with_suffix('.txt')
            caption = captions / relative
            try:
                instruction = caption.read_text(encoding='utf-8-sig').strip()
            except OSError as exc:
                raise ValueError(f'Missing edit instruction: {caption}') from exc
            if not instruction:
                raise ValueError(f'Empty edit instruction: {caption}')
            row = image_row(str(target), str(target), '', False)
            row.caption_nl = instruction
            row.extra['edit_reference'] = str(sources[key])
            yield row

    def open(self, locator):
        return read_bytes(locator)
