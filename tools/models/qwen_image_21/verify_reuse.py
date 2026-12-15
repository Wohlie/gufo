"""Time synthetic Gufo edits on loopback and compare raw PNGs with edit_replay evidence."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import median
import time

from edit_replay import instruction


def loopback(url):
    match = re.fullmatch(r'http://127\.0\.0\.1(?::([0-9]{1,5}))?/?', url)
    if not match or not 1 <= int(match[1] or 80) <= 65535:
        raise argparse.ArgumentTypeError('expected http://127.0.0.1[:port]')
    return url.rstrip('/')


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--url', type=loopback, default='http://127.0.0.1:18189')
    parser.add_argument('--refs', nargs='+', type=int, choices=(1, 2, 3), default=[1, 2, 3])
    parser.add_argument('--out', type=Path, required=True, help='new results directory')
    parser.add_argument('--quick', action='store_true', help='skip the three identical warm edits')
    parser.add_argument('--events', type=Path, required=True,
                        help='fresh local server debug log for this serial replay')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--control-only', action='store_true',
                       help='generate five small controls with edit cache disabled')
    group.add_argument('--invalidate', type=Path, metavar='CONTROL_DIR',
                       help='compare changed and restored edits to cache-off controls')
    variations = parser.add_mutually_exclusive_group()
    variations.add_argument('--vary-control', action='store_true',
                            help='record uncached long/short prompt hashes')
    variations.add_argument('--vary', type=Path, metavar='CONTROL_DIR',
                            help='test chained prompt length changes and restoration')
    args = parser.parse_args(argv)
    if (args.control_only and (args.vary_control or args.vary)) or (args.vary_control and args.invalidate):
        parser.error('generate each cache-off control set in a separate replay')
    return args


def fixtures(root, count):
    return [(root / 'native' / f'{count}-off-0-image_{i}.png').read_bytes()
            for i in range(1, count + 1)]


def baseline(root, count, run):
    return (root / 'api' / f'gufo-{count}-{run}.png').read_bytes()


def edit(session, url, log, images, label, *, run=None, expected=None, different=None,
         size='640x928', scale=1):
    from PIL import Image

    count = len(images)
    prompt = instruction(count)
    if run == 5:
        prompt = prompt.replace('left-facing', 'right-facing')
    elif label == 'long':
        prompt += (' Leave a generous white margin on all four sides. Keep the cap brim visible,'
                   ' retain the original simple linework and leave out all text and shadows.')
    elif label == 'short':
        prompt = 'Draw the same character facing left on white.'
    seed = 21022 if run == 4 else 21021
    data = dict(model='qwen-image-2.1-int8', prompt=prompt, size=size,
                steps=2 if run is None else 4, guidance_scale=1, seed=seed, strength=1,
                loras=json.dumps([dict(name='lightning', scale=scale)]))
    files = [('image[]', (f'slot{i}.png', image, 'image/png')) for i, image in enumerate(images)]
    start = time.monotonic()
    response = session.post(url + '/v1/images/edits', data=data, files=files,
                            allow_redirects=False, timeout=(3, 300))
    seconds = time.monotonic() - start
    if response.status_code != 200:
        raise ValueError(f'{label}: HTTP {response.status_code} after {seconds:.2f}s')
    png = base64.b64decode(response.json()['data'][0]['b64_json'], validate=True)
    with Image.open(io.BytesIO(png)) as image:
        image.load()
        valid = (image.format == 'PNG' and image.mode in ('RGB', 'RGBA')
                 and image.size == tuple(map(int, size.split('x'))))
    ok = valid and (expected is None or png == expected) and png != different
    record = dict(refs=count, run=run, case=label, seed=seed, size=size, scale=scale,
                  seconds=seconds, sha256=hashlib.sha256(png).hexdigest(), ok=ok)
    if expected is not None:
        record['expected_sha256'] = hashlib.sha256(expected).hexdigest()
    line = json.dumps(record)
    print(line, file=log, flush=True)
    print(line, flush=True)
    if not ok:
        raise ValueError(f'{count} refs, {label}: invalid PNG or failed byte comparison')
    return png, seconds


def control_events(path, records, output=None):
    """Validate a serial cache-off replay; retain only verified, non-sensitive fields."""
    events = []
    clean = []
    phases = []
    with path.open() as stream:
        for line in stream:
            fields = line.split()
            if 'event=edit_cache' in fields:
                raise ValueError('cache publication in cache-off replay')
            if 'event=memory' in fields:
                for field in fields:
                    if field.startswith('phase='):
                        phase = field[6:]
                        if phase.endswith('_hit'):
                            raise ValueError('cache hit in cache-off replay')
                        if phase in ('encoded', 'prefilled', 'step0', 'denoised'):
                            phases.append(phase)
            if 'event=generated' not in fields:
                continue
            if len(events) >= len(records):
                raise ValueError('extra generated event in cache-off replay')
            r = records[len(events)]
            label = r['case']
            if r.get('ok') is not True or r.get('n', 1) != 1 or r.get('status', 200) != 200:
                raise ValueError(f'{label}: failed or invalid cache-off run')
            expected = [f"seed={r['seed']}", f"references={r['refs']}", f"size={r['size']}"]
            actual = [v for v in fields if v.startswith(('seed=', 'references=', 'size='))]
            required = ['encoded', 'step0', 'denoised']
            # The fixed synthetic images each contribute ~4096 DiT rows.
            if r['refs'] >= 2 or label == 'over-cutoff':
                required.insert(1, 'prefilled')
            if sorted(actual) != sorted(expected) or phases != required:
                raise ValueError(f'{label}: missing or out-of-order cache-off events')
            if output:
                clean.extend(f'event=memory phase={phase}\n' for phase in phases)
                clean.append('event=generated ' + ' '.join(expected) + '\n')
            events.append(dict(case=label, index=0, hits=[]))
            phases.clear()
    if phases or not events or len(events) != len(records):
        raise ValueError('incomplete cache-off replay')
    if output:
        with output.open('x') as out:
            out.writelines(clean)
    return events


def control_records(path, *, vary, refs):
    with (path / 'runs.jsonl').open() as source:
        records = list(map(json.loads, source))
    cases = ('long', 'short') if vary else ('initial', 'content', 'order', 'size', 'scale')
    expected = [(count, case) for count in (refs if vary else [2]) for case in cases]
    if not expected or len(records) != len(expected) or len(set(expected)) != len(expected):
        raise ValueError('incomplete or duplicate cache-off controls')
    for r, (count, case) in zip(records, expected):
        size = '640x928' if vary else '192x128' if case == 'size' else '128x128'
        if (not isinstance(r, dict) or r.get('case') != case
                or r.get('refs') != count or r.get('seed') != 21021 or r.get('size') != size
                or r.get('scale') != (0.5 if case == 'scale' else 1)
                or 'run' not in r or r['run'] != (0 if vary else None)
                or not isinstance(r.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', r['sha256'])):
            raise ValueError(f'{case}: invalid cache-off control')
    return records


def control_digest(path, evidence, *, vary, refs):
    # Bind the completion marker to these exact runs, phases and synthetic inputs.
    digest = hashlib.sha256()
    for name in ('runs.jsonl', 'control.log'):
        digest.update(hashlib.sha256((path / name).read_bytes()).digest())
    for count in (refs if vary else [2]):
        for image in fixtures(evidence, count):
            digest.update(hashlib.sha256(image).digest())
    if not vary:
        digest.update(hashlib.sha256((evidence / 'native/3-off-0-image_3.png').read_bytes()).digest())
    return digest.hexdigest()


def save_controls(path, evidence, events, summary, *, vary, refs):
    records = control_records(path, vary=vary, refs=refs)
    control_events(events, records, path / 'control.log')
    if vary:
        summary['control_refs'] = refs
    summary['control_sha256'] = control_digest(path, evidence, vary=vary, refs=refs)


def load_controls(path, evidence, *, vary, refs):
    if not all((path / name).is_file() for name in ('summary.json', 'runs.jsonl', 'control.log')):
        raise ValueError('missing control evidence; regenerate on a fresh cache-off server')
    summary = json.loads((path / 'summary.json').read_text())
    if not isinstance(summary, dict) or ('control_refs' in summary) != vary:
        raise ValueError('wrong control set')
    if vary:
        available = summary['control_refs']
        if (not isinstance(available, list) or not all(n in (1, 2, 3) for n in available)
                or not set(refs).issubset(available)):
            raise ValueError('missing or invalid prompt variation controls')
        refs = available
    records = control_records(path, vary=vary, refs=refs)
    control_events(path / 'control.log', records)
    if summary.get('control_sha256') != control_digest(path, evidence, vary=vary, refs=refs):
        raise ValueError('incomplete or mismatched controls; regenerate on a fresh cache-off server')
    return {(r['refs'], r['case']): r['sha256'] for r in records}


def invalidate(session, args, log, controls):
    images = fixtures(args.evidence, 2)
    alternate = [images[0], fixtures(args.evidence, 3)[2]]

    def small(label, inputs=images, size='128x128', **kwargs):
        return edit(session, args.url, log, inputs, label, size=size, **kwargs)[0]

    def compare(label, png):
        if args.invalidate and hashlib.sha256(png).hexdigest() != controls[2, label]:
            raise ValueError(f'{label}: stale conditioning vs cache-off control')

    first = small('initial')
    compare('initial', first)
    for label, change in [('content', dict(inputs=alternate)), ('order', dict(inputs=images[::-1])),
                          ('size', dict(size='192x128')), ('scale', dict(scale=0.5))]:
        compare(label, small(label, different=first, **change))
        if args.invalidate:
            small('reset-' + label, expected=first)


def check_events(args):
    records = list(map(json.loads, (args.out / 'runs.jsonl').read_text().splitlines()))
    if args.control_only or args.vary_control:
        return control_events(args.events, records)
    phases = set()
    index = 0
    known = set()
    seen_images = set()
    for line in args.events.read_text().splitlines():
        if 'event=memory phase=' in line:
            phases.add(line.split('phase=', 1)[1].split()[0])
        if 'event=generated ' not in line:
            continue
        if index >= len(records):
            raise ValueError('extra generated event; use a fresh debug log')
        r = records[index]
        index += 1
        expected = set()
        images = fixtures(args.evidence, r['refs'])
        if r['case'] == 'order':
            images.reverse()
        elif r['case'] == 'content':
            images[-1] = fixtures(args.evidence, 3)[-1]
        keys = tuple(hashlib.sha256(image).digest() for image in images)
        if r['case'] in ('scale', 'reset-scale'):
            known.clear()
            seen_images.clear()
        instruction_key = r['case'] if r['case'] in ('prompt', 'long', 'short') else 'base'
        key = keys, r['size'], r['run'] is None, instruction_key
        if key in known:
            expected.add('condition_hit')
        elif all(k in seen_images for k in keys):
            expected.add('references_hit')
        elif seen_images.intersection(keys):
            expected.add('partial_references_hit')
        known.add(key)
        seen_images.update(keys)
        if r['case'] in ('prompt', 'long', 'short', 'content') and not {
                'prefix_hit', 'encoder_hit'} <= phases:
            raise ValueError(f'missing reusable prefix for {index}: {phases}')
        if r['case'] in ('order', 'scale', 'reset-scale') and phases & {
                'prefix_hit', 'encoder_hit'}:
            raise ValueError(f'stale prefix for {index}: {phases}')
        hits = phases & {'condition_hit', 'references_hit', 'partial_references_hit'}
        generated = (f"seed={r['seed']} " in line and f"references={r['refs']} " in line
                     and f"size={r['size']} " in line and {'step0', 'denoised'} <= phases)
        if not generated or hits != expected or ('condition_hit' in hits and
                                                  phases & {'encoded', 'prefilled'}):
            raise ValueError(f"request {index} ({r['case']}): unexpected phases {phases}")
        phases.clear()
    if index != len(records) or not index:
        raise ValueError(f'expected {len(records)} completed edits, found {index}')


def verify(args):
    import requests

    summary = {}
    controls = {}
    if args.vary:
        controls = load_controls(args.vary, args.evidence, vary=True, refs=args.refs)
    if args.invalidate:
        controls.update(load_controls(args.invalidate, args.evidence, vary=False, refs=args.refs))
    args.out.mkdir(parents=True)
    with requests.Session() as session, (args.out / 'runs.jsonl').open('x') as log:
        session.trust_env = False
        for count in ([] if args.control_only else args.refs):
            images = fixtures(args.evidence, count)
            times = {}
            runs = (0, 4, 5) if args.quick else range(6)
            for run in (() if args.vary_control else runs):
                label = ('cold', 'warm', 'warm', 'warm', 'seed', 'prompt')[run]
                _, seconds = edit(session, args.url, log, images, label, run=run,
                                  expected=baseline(args.evidence, count, run))
                times.setdefault(label, []).append(seconds)
            if args.vary or args.vary_control:
                for label in ('long', 'short'):
                    png, seconds = edit(session, args.url, log, images, label, run=0)
                    if args.vary and hashlib.sha256(png).hexdigest() != controls[count, label]:
                        raise ValueError(f'{count} refs, {label}: differs from cache-off control')
                    times[label] = [seconds]
                if args.vary:
                    for label, run in [('restore', 0), ('restored-seed', 4)]:
                        _, seconds = edit(session, args.url, log, images, label, run=run,
                                          expected=baseline(args.evidence, count, run))
                        times[label] = [seconds]
            summary[count] = {label: dict(n=len(t), median_s=median(t), min_s=min(t), max_s=max(t))
                              for label, t in times.items()}
        if args.invalidate or args.control_only:
            invalidate(session, args, log, controls)
    if args.control_only or args.vary_control:
        save_controls(args.out, args.evidence, args.events, summary, vary=args.vary_control, refs=args.refs)
    else:
        check_events(args)
    result = json.dumps(summary, indent=2)
    (args.out / 'summary.json').write_text(result + '\n')
    print(result)


if __name__ == '__main__':
    verify(arguments())
