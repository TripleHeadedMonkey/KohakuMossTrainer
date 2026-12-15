"""Line-oriented, CPU-only detector bridge, run with FizGig's Python environment.

Each input line is a JSON object with an image path. Each output line is JSON with
the largest detected face box or null. Diagnostic messages belong on stderr.
"""
import contextlib
import base64
import io
import json
import os
import sys

source = os.environ.get('FIZGIG_SOURCE_DIR')
if source:
    sys.path.insert(0, source)

with contextlib.redirect_stdout(sys.stderr):
    from fizgig.dataset.masks import face_box, element_map, SEG_AREAS

for line in sys.stdin:
    try:
        request = json.loads(line)
        area = request.get('area', 'head')
        with contextlib.redirect_stdout(sys.stderr):
            if area in SEG_AREAS:
                region = element_map(request['path'], area)
                if region is None:
                    response = {'region': None}
                else:
                    from PIL import Image
                    buffer = io.BytesIO()
                    Image.fromarray(region).save(buffer, format='PNG')
                    response = {'region': base64.b64encode(buffer.getvalue()).decode('ascii')}
            else:
                response = {'box': face_box(request['path'])}
    except Exception as error:
        response = {'error': str(error)}
    print(json.dumps(response), flush=True)
