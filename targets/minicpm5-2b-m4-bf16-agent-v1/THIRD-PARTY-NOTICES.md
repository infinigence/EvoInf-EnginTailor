# MiniCPM5 M4 attribution and license inventory

EngineTailor's own code retains the repository MIT LICENSE and NOTICE. The
source projection also retains licenses/Apache-2.0.txt referenced by NOTICE.
The selected engine calls external MLX/MLX-LM implementations from the pinned
environment; their full original license texts are supplied below.

OpenBMB's MiniCPM5-2B checkpoint at revision
f97400052a43d642bbc6e9975e2397e3ae6a6b52 is declared Apache-2.0 in both its
[fixed-revision model metadata](https://huggingface.co/api/models/openbmb/MiniCPM5-2B/revision/f97400052a43d642bbc6e9975e2397e3ae6a6b52)
and [fixed-revision model card](https://huggingface.co/openbmb/MiniCPM5-2B/raw/f97400052a43d642bbc6e9975e2397e3ae6a6b52/README.md).
The captured README revision header matches that exact commit. Its Apache
license text is included at licenses/Apache-2.0.txt in the projection. The
provider's model documentation remains available at the fixed link. Weights
are supplied separately as the unchanged local snapshot; this source projection
contains the engine, validation interface, documentation and dependency pins.

| Fixed dependency | Retained full upstream text |
|---|---|
| MLX 0.31.2 | licenses/mlx-0.31.2-LICENSE.txt (MIT, Apple) |
| MLX-Metal 0.31.2 | licenses/mlx-metal-0.31.2-LICENSE.txt (MIT, Apple) and licenses/mlx-metal-0.31.2-metal-cpp-LICENSE.txt (Apache-2.0, Apple) |
| MLX-LM 0.31.3 | licenses/mlx-lm-0.31.3-LICENSE.txt (MIT, Apple) |
| Transformers 5.4.0 | licenses/transformers-5.4.0-LICENSE.txt (Apache-2.0) |
| PyTorch 2.12.1 | licenses/torch-2.12.1-LICENSE.txt and licenses/torch-2.12.1-NOTICE.txt, including bundled third-party terms |
| Safetensors 0.7.0 | licenses/safetensors-0.7.0-LICENSE.txt (Apache-2.0) |

The eight files above were copied byte-for-byte from these exact installed wheels,
preserving every copyright and notice. The main campaign's
licensing/provenance.json records paths, sizes, versions and SHA256 values plus
the pinned public model-metadata/README hashes; licensing/metal-provenance.json
separately records the two MLX-Metal notices and binds the original inventory.
Other locked environment
dependencies retain their own licenses in their installed distributions.
environments/requirements-mac.lock fixes the complete environment used by this
experiment. License inventory does not imply hardware qualification; use the
exact target's run.py status and qualification receipt for that evidence.
