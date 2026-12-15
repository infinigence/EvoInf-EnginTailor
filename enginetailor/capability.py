"""Board-class identity for datacenter GPUs.

Gates, target contracts and run slugs compare a machine against the device it
was qualified on. The driver's reported product name cannot serve that purpose in
a public tree: it is machine-local, it changes between rented hosts, and it names
a part this repository does not publish. Compute capability identifies the board
class, so every CUDA identity check derives one of these tokens instead.

`scripts/install_substrate.sh`, `scripts/install_anchors.sh` and the probes in
`orchestrate/exporter/qualification.py` carry the same three rows in their own
processes; keep them in step with `CLASS_TOKENS`.
"""

CLASS_TOKENS = {(10, 0): "sm100", (10, 1): "sm100", (10, 3): "sm103"}


def class_token(capability: tuple[int, int] | None) -> str:
    """Board-class token (``sm100``/``sm103``); ``cpu`` when there is no CUDA device."""
    if capability is None:
        return "cpu"
    major, minor = capability
    return CLASS_TOKENS.get((major, minor), f"sm{major}{minor}")


def class_token_from_text(capability: str) -> str:
    """Same mapping for the ``compute_cap`` field ``nvidia-smi`` prints (``10.3``)."""
    parts = capability.strip().split(".")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"unexpected compute capability: {capability!r}")
    return class_token((int(parts[0]), int(parts[1])))
