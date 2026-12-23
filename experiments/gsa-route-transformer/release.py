"""Build a standalone GSA runtime from versioned repository sources and pinned external inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORT = REPO / 'results/20261224-gsa-route-transformer'
GRAPH = 'scale/map_nav_src/models/graph_utils.py'


def read(file):
    return json.loads(file.read_bytes())


def verify(file, digest):
    with file.open('rb') as f:
        checksum = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            checksum.update(block)
        actual = checksum.hexdigest()
    if actual != digest:
        raise ValueError(f'SHA-256 mismatch for {file}: {actual}')


def sources():
    files = read(HERE / 'sources.json')
    cfg = read(REPORT / 'config.json')
    observed = read(REPORT / 'migration.json')['source_hashes']
    for dst, record in files.items():
        verify(REPO / record['source'], record['sha256'])
        if dst.startswith('src/') and dst.endswith('.py') and observed[dst] != record['sha256']:
            raise ValueError(f'Run and repository differ at {dst}')
    for key, digest in cfg['source'].items():
        if files['src/' + key]['sha256'] != digest:
            raise ValueError(key)
    for key, digest in cfg['pretrained']['sources'].items():
        if key != GRAPH and files[key]['sha256'] != digest:
            raise ValueError(key)
    verify(REPORT / 'gsa-data.json', cfg['data_manifest'])
    print(f"Verified {len(files)} source files and data manifest for {cfg['revision']}")
    return files, cfg


def scans(manifest):
    return ''.join(scan + '\n' for scan in sorted(
        Path(p).name.removesuffix('_connectivity.json')
        for p in manifest if p.startswith('connectivity_full/')
    ))


def verify_layout(root, inputs):
    # pathlib.glob includes macOS ._ sidecars. Never choose the first of multiple files.
    annotations = 'annotations/ESA_Dataset/'
    names = {k for k in inputs if k.startswith(annotations)}
    found = {p.relative_to(root).as_posix() for p in (root / annotations).rglob('*.json')}
    if found != names:
        raise ValueError(f'Extra or missing annotation files: {sorted(names ^ found)}')
    features = {p.relative_to(root).as_posix() for p in (root / 'features').glob('*.hdf5')}
    if features != {k for k in inputs if k.startswith('features/')}:
        raise ValueError('The feature directory must contain only the pinned B16 file')
    if (root / 'connectivity_full/scans.txt').read_text() != scans(inputs):
        raise ValueError('Unexpected scan list')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('verify')
    check.add_argument('--run', type=Path)
    build = commands.add_parser('assemble')
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--graph-utils', type=Path, required=True)
    build.add_argument('--data-root', type=Path, help='Existing R2R directory. Omit for the download workflow.')
    args = parser.parse_args()
    files, cfg = sources()
    graph_sha = cfg['pretrained']['sources'][GRAPH]
    inputs = read(REPORT / 'gsa-data.json')['hashes'] | cfg['pretrained']['external_assets']
    if args.command == 'assemble':
        run = args.output.resolve()
        verify(args.graph_utils, graph_sha)
        run.mkdir(parents=True, exist_ok=False)
        for target, info in files.items():
            dst = run / target
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / info['source'], dst)
        (run / GRAPH).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.graph_utils, run / GRAPH)
        shutil.copyfile(REPORT / 'gsa-data.json', run / 'gsa-data.json')
        if not args.data_root:
            print('Sources assembled. Download the inputs, then run verify --run.')
            return
        data = run / 'datasets/R2R'
        for name in inputs:
            dest = data / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to((args.data_root / name).resolve(strict=True))
        (data / 'connectivity_full/scans.txt').write_text(scans(inputs))
    else:
        run = args.run
        if not run:
            return
    for name, info in files.items():
        verify(run / name, info['sha256'])
    verify(run / GRAPH, graph_sha)
    verify(run / 'gsa-data.json', cfg['data_manifest'])
    data = run / 'datasets/R2R'
    verify_layout(data, inputs)
    for name, digest in inputs.items():
        verify(data / name, digest)
    print(f'Verified run sources, graph utility and {len(inputs)} external inputs in {run}')


if __name__ == '__main__':
    main()
