"""CPU-only checks of the d3-lite gate rule and pinned sources; no model or Metal qualification implied."""
from . import gate, kernels
from .gate_final import corrupted


def main():
    rows = [{'id': 'a', 'probabilities': [0.7, 0.2, 0.1]}, {'id': 'b', 'probabilities': [0.1, 0.3, 0.6]}]
    receipt = {'repeat': 2, 'byte_identical': True, 'cases': rows}
    assert gate.gate(receipt, receipt, receipt)['verdict'] == 'passed (exact)'
    assert not gate.gate(receipt, receipt, corrupted(receipt))['verdict'].startswith('passed')
    for name in kernels.KERNELS:
        kernels.read_source(name)
    print('D3-LITE CPU SMOKE PASS; the Metal gate remains separate')


if __name__ == '__main__':
    main()
