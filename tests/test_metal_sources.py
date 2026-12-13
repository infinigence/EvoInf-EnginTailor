"""Exercise the distributed restore command without external repositories or devices."""

import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest


PACKER = Path(__file__).resolve().parents[1] / 'scripts/metal_sources.py'
H3 = Path('enginetailor/models/minimax_h3/vendor')
INKLING = Path('enginetailor/models/inkling2/vendor')


def upstream(repo, filename, data):
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    source = repo / filename
    source.parent.mkdir(exist_ok=True, parents=True)
    source.write_bytes(data)
    subprocess.run(['git', 'add', '--', filename], cwd=repo, check=True)
    subprocess.run(['git', '-c', 'user.email=fixture@example.invalid', '-c', 'user.name=Fixture',
                    'commit', '-qm', 'upstream'], cwd=repo, check=True)
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()


@pytest.fixture
def distribution(tmp_path):
    outer = tmp_path / 'project'
    subprocess.run(['git', 'init', '-q', str(outer)], check=True)
    h3, omlx = tmp_path / 'h3', tmp_path / 'omlx'
    initial, unchanged = b'original\n', b'unchanged\n'
    h3_ref = upstream(h3, 'engine.c', initial)
    omlx_ref = upstream(omlx, 'src/model.py', unchanged)
    files = {
        Path('.base-source.json'): b'{"profile":"metal"}',
        Path('docs/METAL-HISTORY.md'): (
            f'https://github.com/antirez/h3.c/tree/{h3_ref}\n'
            f'https://github.com/jundot/omlx/tree/{omlx_ref}\n'
        ).encode(),
        H3 / 'VENDOR.md': f'| `engine.c` | `{hashlib.sha256(initial).hexdigest()}` | none |\n'.encode(),
        H3 / 'h3c/engine.c': b'optimized\n',
        H3 / 'h3c/LICENSE': b'notice\n',
        INKLING / 'VENDOR.md': (
            f'| `vendor/model.py` | `src/model.py` | `{hashlib.sha256(unchanged).hexdigest()}` |\n'
        ).encode(),
        INKLING / 'model.py': unchanged,
        Path('scripts/launch.sh'): b'exit 0\n',
    }
    tree = tmp_path / 'EngineTailor-metal'
    for name, data in files.items():
        entry = tree / name
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_bytes(data)
    (tree / 'scripts/launch.sh').chmod(0o755)
    archive = tmp_path / 'original.tar.gz'
    with tarfile.open(archive, 'w:gz') as bundle:
        bundle.add(tree, arcname=tree.name)
    options = ['--h3', str(h3), '--omlx', str(omlx)]
    subprocess.run([sys.executable, str(PACKER), '--pack-from', str(archive), *options,
                    'thin.tar.gz'], cwd=outer, check=True)
    with tarfile.open(outer / 'thin.tar.gz') as bundle:
        bundle.extractall(outer, filter='data')
    package = outer / 'EngineTailor-metal-thin'
    return package, files, [sys.executable, str(package / 'restore.py'), *options]


def test_offline_round_trip_in_nested_checkout(distribution):
    package, files, command = distribution
    retained = package / 'files'
    assert not (retained / H3 / 'h3c/engine.c').exists()
    assert not (retained / INKLING / 'model.py').exists()
    assert (retained / H3 / 'h3c/LICENSE').read_bytes() == b'notice\n'
    output = package.parent / 'restored tree'
    subprocess.run([*command, output], check=True)
    assert {item.relative_to(output): item.read_bytes() for item in output.rglob('*') if item.is_file()} == files
    assert (output / 'scripts/launch.sh').stat().st_mode & 0o111 == 0o111
    assert subprocess.run([*command, output], capture_output=True).returncode != 0
    assert (output / H3 / 'h3c/engine.c').read_bytes() == b'optimized\n'


@pytest.mark.parametrize('problem', ['wrong-repository', 'patch', 'retained-file', 'mode'])
def test_restore_never_publishes_partial_output(distribution, problem):
    package, _, command = distribution
    if problem == 'wrong-repository':
        command[3] = command[5]
    elif problem == 'patch':
        (package / 'changes.patch').write_bytes(b'corrupt patch')
    elif problem == 'retained-file':
        (package / 'files' / H3 / 'h3c/LICENSE').write_bytes(b'changed')
    else:
        (package / 'files/scripts/launch.sh').chmod(0o644)
    output = package.parent / 'restored'
    result = subprocess.run([*command, output], capture_output=True, text=True)
    assert result.returncode != 0, result.stdout
    assert not output.exists()
