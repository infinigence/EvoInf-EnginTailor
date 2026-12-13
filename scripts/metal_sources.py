"""Pack or restore an offline Metal source distribution using pinned Git objects."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(directory, *args, data=None, allowed=(0,)):
    env = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}
    env['GIT_CEILING_DIRECTORIES'] = str(directory.resolve().parent)
    env['GIT_NO_LAZY_FETCH'] = '1'
    result = subprocess.run(['git', *args], cwd=directory, env=env, input=data, stdout=subprocess.PIPE)
    if result.returncode not in allowed:
        result.check_returncode()
    return result.stdout


def inventory(tree):
    records = {}
    for path in sorted(tree.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'unexpected symlink: {path}')
        if path.is_file():
            records[path.relative_to(tree).as_posix()] = [digest(path.read_bytes()), path.stat().st_mode & 0o111]
    return records


def source_map(tree):
    history = (tree / 'docs/METAL-HISTORY.md').read_text()
    sources = {}
    for key, project in [('h3', 'antirez/h3.c'), ('omlx', 'jundot/omlx')]:
        url = 'https://github.com/' + project
        commits = set(re.findall(re.escape(url) + r'/tree/([0-9a-f]{40})\b', history))
        if len(commits) != 1:
            raise ValueError(f'expected one pinned {key} revision in docs/METAL-HISTORY.md')
        sources[key] = {'url': url + '.git', 'commit': commits.pop()}

    models = Path('enginetailor/models')
    h3 = models / 'minimax_h3/vendor'
    inkling = models / 'inkling2'
    files = {}
    for row in (tree / h3 / 'VENDOR.md').read_text().splitlines():
        match = re.match(r'^\| `([^`]+)` \| `([0-9a-f]{64})`', row)
        if match:
            name, checksum = match.groups()
            if name not in {'LICENSE', 'THIRD_PARTY_NOTICES.md', 'linenoise.c', 'linenoise.h'}:
                files[(h3 / 'h3c' / name).as_posix()] = ['h3', name, checksum]
    for row in (tree / inkling / 'vendor/VENDOR.md').read_text().splitlines():
        match = re.match(r'^\| `(vendor/[^`]+)` \| `([^`]+)` \| `([0-9a-f]{64})`', row)
        if match:
            name, upstream, checksum = match.groups()
            files[(inkling / name).as_posix()] = ['omlx', upstream, checksum]
    if {row[0] for row in files.values()} != set(sources):
        raise ValueError('missing upstream file mappings')
    return sources, files


def materialize(tree, repos, sources, files):
    for name, (key, upstream, expected) in files.items():
        path = tree / name
        if not path.resolve().is_relative_to(tree.resolve()) or path.exists():
            raise ValueError(f'invalid or duplicate upstream destination: {name}')
        data = git(repos[key], 'cat-file', 'blob', sources[key]['commit'] + ':' + upstream)
        if digest(data) != expected:
            raise ValueError(f'upstream bytes differ: {name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def restore(package, repos, output):
    manifest = json.loads((package / 'sources.json').read_text())
    patch = (package / 'changes.patch').read_bytes()
    if digest(patch) != manifest['patch_sha256']:
        raise ValueError('patch mismatch')
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        tree = Path(temporary) / 'workspace'
        retained = package / 'files'
        if retained.is_symlink() or any(path.is_symlink() for path in retained.rglob('*')):
            raise ValueError('unexpected symlink in distribution')
        shutil.copytree(retained, tree)
        sources, files = source_map(tree)
        if manifest['repositories'] != sources:
            raise ValueError('upstream revisions do not match the source inventory')
        materialize(tree, repos, sources, files)
        if patch:
            git(tree, 'apply', '--whitespace=nowarn', '-p2', '-', data=patch)
        if inventory(tree) != manifest['files']:
            raise ValueError('restored workspace does not match the original Metal archive')
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        tree.rename(output)
    print(f"Restored {len(manifest['files'])} verified files in {output}")


def pack(archive, repos, output):
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        work = Path(temporary)
        package = work / 'EngineTailor-metal-thin'
        package.mkdir()
        tree = package / 'files'
        with tarfile.open(archive, 'r:gz') as bundle:
            if not all((item.isfile() or item.isdir()) and Path(item.name).parts[:1] == ('EngineTailor-metal',)
                       for item in bundle):
                raise ValueError('expected a Metal archive containing regular files only')
            bundle.extractall(work, filter='data')
        (work / 'EngineTailor-metal').rename(tree)
        if json.loads((tree / '.base-source.json').read_text()).get('profile') != 'metal':
            raise ValueError('not a Metal projection')
        original = inventory(tree)
        sources, files = source_map(tree)
        materialize(work / 'upstream', repos, sources, files)
        for name in files:
            source = tree / name
            dest = work / 'optimized' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            source.rename(dest)
        patch = git(work, 'diff', '--no-index', '--binary', '--no-ext-diff', '--no-renames',
                    '--src-prefix=a/', '--dst-prefix=b/', '--', 'upstream', 'optimized', allowed=(0, 1))
        (package / 'changes.patch').write_bytes(patch)
        manifest = {'files': original, 'patch_sha256': digest(patch), 'repositories': sources}
        (package / 'sources.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        shutil.copyfile(__file__, package / 'restore.py')
        restore(package, repos, work / 'verified')
        with tarfile.open(work / 'thin.tar.gz', 'w:gz') as bundle:
            bundle.add(package, arcname=package.name)
        os.link(work / 'thin.tar.gz', output)
    print(f'Externalized {len(files)} files in {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h3', type=Path, required=True, help='local h3.c Git repository')
    parser.add_argument('--omlx', type=Path, required=True, help='local oMLX Git repository')
    parser.add_argument('--pack-from', type=Path, metavar='METAL.tar.gz')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error('choose a new output path')
    repos = {'h3': args.h3.resolve(), 'omlx': args.omlx.resolve()}
    if args.pack_from:
        pack(args.pack_from, repos, args.output)
    else:
        restore(Path(__file__).resolve().parent, repos, args.output)


if __name__ == '__main__':
    main()
