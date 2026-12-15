"""Loopback-only Gufo replay of synthetic images saved by comfy_edit_profile.py."""
import argparse
import base64
import io
import json
from pathlib import Path
import time


def instruction(count):
    prefix = ('Use the illustration style from <image1> and the character from <image2>. '
              if count > 1 else 'Use the character from <image1>. ')
    if count == 3:
        prefix += '<image3> shows the same character, not another person. '
    return prefix + ('Draw just one character in left-facing profile on white. Keep the yellow cap '
                     'and blue shirt. The curved red nose must extend past the face outline.')


def replay(args):
    import requests
    from PIL import Image

    session = requests.Session()
    session.trust_env = False
    url = 'http://127.0.0.1:18189/v1/images/edits'
    count = args.refs
    inputs = [(args.directory / f'{count}-off-0-image_{i+1}.png').read_bytes() for i in range(count)]

    def edit(label, images, *, loras=None, seed=21021, prompt=None, invalid=False, small=False):
        data = dict(model='qwen-image-2.1-int8', prompt=prompt or instruction(count),
                    size='128x128' if small else '640x928', steps=2 if small else 4,
                    guidance_scale=1, seed=seed, strength=1)
        if loras is not None:
            data['loras'] = json.dumps(loras)
        start = time.monotonic()
        response = session.post(url, data=data, allow_redirects=False, timeout=(3, 300),
                                files=[('image[]', (f'slot{i}.png', image, 'image/png'))
                                       for i, image in enumerate(images)])
        elapsed = time.monotonic() - start
        print(json.dumps(dict(refs=len(images), run=label, seed=seed, status=response.status_code,
                              seconds=elapsed)), flush=True)
        if invalid:
            assert response.status_code == 400, label
            return
        response.raise_for_status()
        png = base64.b64decode(response.json()['data'][0]['b64_json'], validate=True)
        with Image.open(io.BytesIO(png)) as image:
            image.load()
            assert image.format == 'PNG' and image.size == ((128, 128) if small else (640, 928))
            assert image.mode in ('RGB', 'RGBA')
            if not small:
                assert any(high > low for low, high in image.getextrema()[:3])
                (args.directory / f'gufo-{count}-{label}.png').write_bytes(png)
            return image.tobytes()

    def lightning(scale):
        return [dict(name='lightning', scale=scale)]

    if args.edges:
        edit('unknown', inputs, loras=[dict(name='not-registered', scale=1)], invalid=True)
        edit('bad_png', [b'not an image'], invalid=True)
        edit('overflow', inputs[:1]*11, invalid=True)
        no_adapter = edit('none', inputs, loras=[], small=True)
        assert edit('zero', inputs, loras=lightning(0), small=True) == no_adapter
        half = edit('half', inputs, loras=lightning(.5), small=True)
        full = edit('full', inputs, loras=lightning(1), small=True)
        assert half != full and no_adapter != half
        assert edit('repeat', inputs, loras=lightning(1), small=True) == full
        assert edit('default', inputs, small=True) == full
        assert edit('reset', inputs, loras=[], small=True) == no_adapter
        edit('limit', inputs[:1]*10, loras=lightning(1), small=True)
        return
    original = None
    for run in range(args.runs):
        prompt = instruction(count)
        if run == 5:
            prompt = prompt.replace('left-facing', 'right-facing')
        pixels = edit(run, inputs, loras=lightning(1), seed=21021+(run == 4), prompt=prompt)
        if run == 0:
            original = pixels
        elif run <= 3:
            assert pixels == original, 'seed replay changed'
        else:
            assert pixels != original, 'changed inputs had no effect'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--refs', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--runs', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--edges', action='store_true', help='requires --lora-default lightning:1')
    replay(parser.parse_args())
