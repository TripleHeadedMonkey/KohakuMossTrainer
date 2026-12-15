"""Persistent per-cache helper process, started lazily and closed before training."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

MARK = 'KOH_IMAGE_SR:'


class KandinskyProcess:
    def __init__(self, python, model, revision, device, creativity, weights=''):
        if not python or not Path(python).is_file():
            raise ValueError('KANDINSKY_PYTHON must point to the separate Kandinsky environment Python')
        worker = Path(__file__).with_name('kandinsky_worker.py')
        args = [str(python), '-u', str(worker), '--model', str(model), '--revision', str(revision),
                '--device', str(device), '--creativity', str(creativity), '--weights', str(weights)]
        self.temp = tempfile.TemporaryDirectory(prefix='kohaku-imagesr-')
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     encoding='utf-8', errors='replace', bufsize=1,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f'Kandinsky helper exited unexpectedly (code {self.proc.poll()})')
            if line.startswith(MARK):
                result = json.loads(line[len(MARK):])
                if 'error' in result:
                    raise RuntimeError('Kandinsky helper: ' + result['error'])
                return result

    def __call__(self, image, upscale_factor, creativity):
        source = Path(self.temp.name) / 'input.png'
        target = Path(self.temp.name) / 'output.png'
        image.save(source, format='PNG')
        target.unlink(missing_ok=True)
        self.proc.stdin.write(json.dumps({'input':str(source), 'output':str(target), 'factor':upscale_factor}) + '\n')
        self.proc.stdin.flush()
        self._receive()
        with Image.open(target) as image_out:
            image_out.load()
            result = image_out.convert('RGB')
        class Output:
            images = [result]
        return Output()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write('{"stop":true}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self.proc.terminate()
                self.proc.wait(timeout=15)
        if self.proc.stdin:
            self.proc.stdin.close()
        if self.proc.stdout:
            self.proc.stdout.close()
        self.temp.cleanup()
