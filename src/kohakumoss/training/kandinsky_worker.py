"""Isolated ImageSR subprocess. Its environment is independent of Kohaku."""
import argparse
import json
import sys
import traceback

MARK = 'KOH_IMAGE_SR:'


def reply(message):
    print(MARK + json.dumps(message), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--creativity', type=int, required=True)
    parser.add_argument('--weights', default='')
    args = parser.parse_args()
    try:
        import torch
        if args.weights:
            from kandinsky_image_sr.quantization import load_quantized_pipeline
            pipe = load_quantized_pipeline(args.model, args.weights, args.device)
        else:
            from kandinsky_image_sr import KandinskyImageSRPipeline
            pipe = KandinskyImageSRPipeline.from_pretrained(args.model, revision=args.revision,
                                                           dtype=torch.bfloat16).to(args.device)
        reply({'ready': True})
        for line in sys.stdin:
            request = json.loads(line)
            if request.get('stop'):
                return
            try:
                with torch.inference_mode():
                    result = pipe(request['input'], upscale_factor=request['factor'],
                                  creativity=args.creativity).images[0]
                result.save(request['output'], format='PNG')
                reply({'ok': True})
            except Exception as exc:
                reply({'error': f'{type(exc).__name__}: {exc}'})
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        reply({'error': f'{type(exc).__name__}: {exc}'})
        raise


if __name__ == '__main__':
    main()
