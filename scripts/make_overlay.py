"""Build a sparse, out-of-tree vLLM overlay. Never import or modify vLLM."""
import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / 'patches'
HUNK = re.compile(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*')


def apply_diff(source, patch, rel):
    lines = source.splitlines(keepends=True)
    diff = patch.splitlines(keepends=True)
    if [s.rstrip('\n') for s in diff[:2]] != [f'--- a/vllm/{rel}', f'+++ b/vllm/{rel}']:
        raise ValueError(f'{rel}: patch header mismatch')
    i, pos, out = 2, 0, []
    if i == len(diff):
        raise ValueError(f'{rel}: empty patch')
    while i < len(diff):
        header = HUNK.fullmatch(diff[i].rstrip('\n'))
        if not header:
            raise ValueError(f'{rel}: expected hunk at patch line {i+1}')
        old, size, new, count = (int(n or 1) for n in header.groups())
        start = old - (size != 0)
        if not pos <= start <= len(lines):
            raise ValueError(f'{rel}: invalid source range at {old}')
        out.extend(lines[pos:start])
        pos = start
        base = len(out)
        if base != new - (count != 0):
            raise ValueError(f'{rel}: invalid destination range at {new}')
        i += 1
        while i < len(diff) and not diff[i].startswith('@@ '):
            tag, text = diff[i][0], diff[i][1:]
            i += 1
            if i < len(diff) and diff[i].rstrip('\n') == r'\ No newline at end of file':
                text = text.removesuffix('\n')
                i += 1
            if tag not in ' +-':
                raise ValueError(f'{rel}: invalid hunk line {i}')
            if tag != '+':
                if pos == len(lines) or lines[pos] != text:
                    raise ValueError(f'{rel}:{pos+1}: exact patch context mismatch')
                pos += 1
            if tag != '-':
                out.append(text)
        if pos != start + size or len(out) != base + count:
            raise ValueError(f'{rel}: incorrect hunk lengths at {old}')
    return ''.join(out + lines[pos:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vllm-dir', type=Path, help='installed vllm package directory')
    parser.add_argument('--output', type=Path, default=Path('overlay'))
    parser.add_argument('--check', action='store_true', help='validate only; write nothing')
    args = parser.parse_args()
    src = args.vllm_dir
    if src is None:
        spec = find_spec('vllm')
        if spec is None:
            parser.error('install 1Cat-vLLM or pass --vllm-dir')
        src = Path(spec.origin).parent
    src, out = src.resolve(), args.output.resolve()
    if src.is_relative_to(out) or out.is_relative_to(src):
        parser.error('overlay and vllm must be disjoint directories')
    manifest = json.loads((PATCHES / 'manifest.json').read_text(encoding='utf-8'))
    files = {}
    for entry in manifest['patches']:
        rel = entry['rel']
        if 'vllm/' + rel != entry['module'].replace('.', '/') + '.py':
            raise ValueError(f'{rel}: module path mismatch')
        source = (src / rel).read_text(encoding='utf-8')
        patch = (PATCHES / entry['patch']).read_text(encoding='utf-8')
        body = apply_diff(source, patch, rel)
        compile(body, rel, 'exec')
        files[out / 'vllm' / rel] = body
        print('OK', entry['patch'])
    if len(files) != 17:
        raise ValueError(f'expected 17 distinct overlay files, got {len(files)}')
    files[out / 'sitecustomize.py'] = (ROOT / 'python/v1002x2/overlay_sitecustomize.py').read_text(encoding='utf-8')
    files[out / 'manifest.json'] = (PATCHES / 'manifest.json').read_text(encoding='utf-8')
    if not args.check:
        for dest in files:
            if not dest.resolve().is_relative_to(out) or dest.is_symlink():
                parser.error(f'unsafe overlay path: {dest}')
        for dest, body in files.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Replace the directory entry, never write through a hard link.
            with NamedTemporaryFile('w', encoding='utf-8', newline='\n', dir=dest.parent, delete=False) as f:
                f.write(body)
            Path(f.name).replace(dest)
    print(f'{len(files) - 2}/{len(files) - 2} exact patches:', 'check only' if args.check else out)


if __name__ == '__main__':
    main()
