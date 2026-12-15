"""Compare synthetic figure edits on loopback with cache-off PNG hashes and seed baselines."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import time

from edit_replay import instruction
from verify_reuse import baseline, control_events, fixtures, loopback


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--url', type=loopback, default='http://127.0.0.1:18189')
    parser.add_argument('--out', type=Path, required=True, help='new results directory')
    parser.add_argument('--events', type=Path, required=True,
                        help='fresh server debug log for this serial replay')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--control-only', action='store_true', help='record unique cache-off controls')
    mode.add_argument('--compare', type=Path, metavar='CONTROL_DIR',
                      help='check cache-on edits and native n=2 against independent renders')
    return parser.parse_args(argv)


def edit(session, url, log, label, images, *, seed=21021, right=False, n=1, expected=None):
    from PIL import Image

    refs = len(images)
    size, steps = ('640x928', 4) if refs == 1 else ('256x192', 2)
    prompt = instruction(refs)
    if right:
        prompt = prompt.replace('left-facing', 'right-facing')
    if label == 'over-cutoff':
        prompt += ' Keep the background white.' * 450
    data = dict(model='qwen-image-2.1-int8', prompt=prompt, size=size, steps=steps,
                guidance_scale=1, strength=1, seed=seed, n=n,
                loras=json.dumps([dict(name='lightning', scale=1)]))
    files = [('image[]', (f'slot{i}.png', image, 'image/png')) for i, image in enumerate(images)]
    start = time.monotonic()
    response = session.post(url + '/v1/images/edits', data=data, files=files,
                            allow_redirects=False, timeout=(3, 300))
    seconds = time.monotonic() - start
    if response.status_code != 200:
        raise ValueError(f'{label}: HTTP {response.status_code} after {seconds:.2f}s')
    results = response.json()['data']
    if len(results) != n:
        raise ValueError(f'{label}: expected {n} images, got {len(results)}')
    pngs = [base64.b64decode(item['b64_json'], validate=True) for item in results]
    for png in pngs:
        with Image.open(io.BytesIO(png)) as image:
            image.load()
            if (image.format != 'PNG' or image.mode not in ('RGB', 'RGBA')
                    or image.size != tuple(map(int, size.split('x')))):
                raise ValueError(f'{label}: invalid PNG')
    hashes = [hashlib.sha256(png).hexdigest() for png in pngs]
    ok = expected is None or hashes == expected
    record = dict(case=label, refs=refs, size=size, seed=seed, n=n, status=response.status_code,
                  seconds=seconds, sha256=hashes, ok=ok)
    line = json.dumps(record)
    print(line, file=log, flush=True)
    print(line, flush=True)
    if not ok:
        raise ValueError(f'{label}: PNG bytes differ, expected {expected}')
    return record, pngs


def check_events(path, records, control=False, output=None):
    if control:
        return control_events(path, records, output)
    # The service emits one generated event per image, even within a single n=2 POST.
    expected = iter((r, i) for r in records for i in range(r['n']))
    phases = set()
    events = []
    with path.open() as stream:
        for line in stream:
            if 'event=memory phase=' in line:
                phases.add(line.split('phase=', 1)[1].split()[0])
            if 'event=generated ' not in line:
                continue
            item = next(expected, None)
            if item is None:
                raise ValueError('extra generated event; use a fresh debug log')
            record, index = item
            label = record['case']
            fields = {f"seed={record['seed'] + index}", f"references={record['refs']}",
                      f"size={record['size']}"}
            if not fields.issubset(line.split()) or not {'step0', 'denoised'} <= phases:
                raise ValueError(f'{label}: missing or out-of-order generation events')
            hits = {phase for phase in phases if phase.endswith('_hit')}
            features = hits - {'encoder_hit', 'prefix_hit'}
            if label == 'A':
                valid = not hits
            elif label == 'B':
                valid = hits == {'partial_references_hit', 'encoder_hit', 'prefix_hit'}
            elif label in ('B-prompt', 'duplicate', 'reversed', 'over-cutoff', 'below-cutoff',
                           'A-restored'):
                valid = hits == {'references_hit', 'encoder_hit', 'prefix_hit'}
            elif label == 'landscape':
                valid = hits == {'partial_references_hit', 'encoder_hit', 'prefix_hit'}
            elif label == 'warmup':
                valid = features == {'references_hit'}
            elif label == 'A-seed' or record['refs'] == 1:
                valid = hits == {'condition_hit'}
            else:
                valid = features == {'references_hit'}
                if label == 'different-first':
                    valid = valid and not hits & {'encoder_hit', 'prefix_hit'}
            if not valid or ('condition_hit' in hits and phases & {'encoded', 'prefilled'}):
                raise ValueError(f'{label}[{index}]: unexpected cache hits {sorted(hits)}')
            events.append(dict(case=label, index=index, hits=sorted(hits)))
            phases.clear()
    if next(expected, None) is not None:
        raise ValueError(f'incomplete debug log after {len(events)} images')
    return events


def verify(args):
    import requests

    style, x, y = fixtures(args.evidence, 3)
    single = fixtures(args.evidence, 1)
    z = single[0]
    a, b = [style, x, y], [style, x, z]
    controls = {}
    if args.compare:
        with (args.compare / 'runs.jsonl').open() as source:
            control_runs = list(map(json.loads, source))
        check_events(args.compare / 'control.log', control_runs, control=True)
        controls = {r['case']: r['sha256'] for r in control_runs}
    args.out.mkdir(parents=True)
    records = []
    with requests.Session() as session, (args.out / 'runs.jsonl').open('x') as log:
        session.trust_env = False

        def run(label, images, **kwargs):
            if args.compare and (len(images) == 3 or label in ('over-cutoff', 'below-cutoff')):
                kwargs['expected'] = controls['A' if label == 'A-restored' else label]
            record, pngs = edit(session, args.url, log, label, images, **kwargs)
            records.append(record)
            return pngs

        run('A', a)
        run('B', b)
        run('A-seed', a, seed=21022)
        run('B-prompt', b, right=True)
        from PIL import Image
        rotated = io.BytesIO()
        with Image.open(io.BytesIO(y)) as image:
            image.transpose(Image.Transpose.ROTATE_90).save(rotated, format='PNG')
        run('landscape', [style, x, rotated.getvalue()])
        run('reversed', [style, rotated.getvalue(), x])
        run('duplicate', [style, x, x])
        run('different-first', [z, x, y])
        if args.compare:
            run('A-restored', a)
            # edit_replay runs 0 and 4 are independent renders of seed and seed + 1.
            originals = [baseline(args.evidence, 1, i) for i in (0, 4)]
            hashes = [hashlib.sha256(png).hexdigest() for png in originals]
            run('warmup', single, expected=hashes[:1])
            batch = run('batch', single, n=2, expected=hashes)
            for i, digest in enumerate(hashes):
                png, = run(f'single-{i}', single, seed=21021 + i, expected=[digest])
                if png != batch[i] or png != originals[i]:
                    raise ValueError(f'seed {21021 + i}: native batch differs from single render')
        run('over-cutoff', single)
        run('below-cutoff', single, right=True)
    times = {r['case']: r['seconds'] for r in records}
    summary = dict(seconds=times, total_s=sum(times.values()))
    summary['events'] = check_events(args.events, records, control=args.control_only,
                                     output=args.out / 'control.log' if args.control_only else None)
    if args.compare:
        summary['sequential_s'] = times['single-0'] + times['single-1']
    result = json.dumps(summary, indent=2)
    (args.out / 'summary.json').write_text(result + '\n')
    print(result)


if __name__ == '__main__':
    verify(arguments())
