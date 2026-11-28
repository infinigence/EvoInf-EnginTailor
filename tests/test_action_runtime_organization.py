"""Reference-boundary invariants for action/rollout code organization.

Expected semantic ASTs come from immutable base 9cab589. No GPU or external
weights are needed, and future shallow checkouts do not need that Git object.
"""

from __future__ import annotations

# Frozen digests translated from the verified pre-migration source to the
# canonical namespace; full functions remain frozen, including environment keys.

import ast
import hashlib
import json
from pathlib import Path

from orchestrate.guard import _func

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "enginetailor/models/oasis/model.py": {
        "OasisRollout.alphas_cumprod": "d6bf417391fd52bf35336705460fba821f2aa73e1e29f612cf6dd6225c406ade",
        "OasisRollout.decode": "ce5a0dcf4c5ca3c79a5d6fe7e7f3d179ca36346c468792d5f8a89b7e6551e757",
        "OasisRollout.encode_prompt": "cdc2e6a4413db87b5227b2da25fc0e56e109e7bc444fd6815a2c84712bbe785c",
        "OasisRollout.forward_eager": "0d47c2b56b77a17fb2915c82a789509b35f9cc44af13833b79c00cd5379d0677",
        "OasisRollout.pinned_noise": "e5cf54e438cfef7c0fb61aacdc91dcb5d43ecda0b39b9da862632f84adaef15d",
        "OasisRollout.rollout": "84485a94cc8e91b36e541e1b288831f713fa3f983030faaffda3361395a8d62f",
    },
    "enginetailor/models/pi05/model.py": {
        "Pi0Network._all_conds": "ee96db89bd982e5069878cc74d054390a47a2f32a4a9abfd5ab0a05e6377afb2",
        "Pi0Network._denoise_cache": "7f84ec8dced98bb3ee458adaed707a8cacde027ac2be7d915c3f8db8acfc398e",
        "Pi0Network._prepare_attention_masks_4d": "8d58eb207c0fb5fbce45508a063fd9772c705627ffd75057d975207e067148cf",
        "Pi0Network.denoise_step": "a0d4806bf3fb441ca929cfc3d0cee214e3ba950f0f0ec6093cb62d21afb94ee2",
        "Pi0Network.embed_prefix": "d2fbe009b24b24d96d0b1c4a3b32d029f3d8371844531520dad0be00ced7e289",
        "Pi0Network.embed_suffix": "92886e92aafe10848dfa8c60ad21d78ce4565376574055b88a9e5196bc507065",
        "Pi0Network.forward": "9a31eef6cfe7b1f628d3deb325331efa63409acf9008f66f018c6ef35686270e",
        "Pi0Network.run_action_expert_forward": "61fc2d9f6ccf89bedd07bdcc6614753af8278b8bcd9426c350a3fb4d2328a1e5",
        "Pi0Network.run_language_model_prefix": "dad475470e7a57f86c84b62a830509d1458c3a5cb07e35bc4668e983f6c4facf",
        "Pi0Network.sample_noise": "06dd0807fab9e23493dd44e9b93eab515e85ba911db4efdd73dd03eb23411e8c",
        "_get_gemma_config": "24a8cd01f655eadcc84c49bbdbc9807e211040a24154cb0f864ed142b9086a27",
        "create_sinusoidal_pos_embedding": "e78f5d333728aad521fe298dbc225f6f01fc9dcdbe930e3ca4f49e7148ae3560",
        "get_safe_dtype": "971f5cfd1ee1a617e8d0652fd20cb1064c3dcdb075c9404cc619cb703bf228ac",
        "make_att_2d_masks": "be0e022d9a06fdade053153e14f1a4165cd1727e7514304bb9bdd663fde35152",
    },
    "enginetailor/models/walloss/model.py": {
        "WallOSSModel._model_inputs": "1135f198d81b101e49d7a585c006fc2427d2cade3dc7a589fd695f88e597f818",
        "WallOSSModel._official_model": "4cd5bd0ffb94418cb908bb14f296ed74c060caea85d158e83925414de4458607",
        "WallOSSModel._recover_normalized_actions": "42a3aefabbe2735f698cbd533c129f06ef25760e619b5fa957e6d798e38b79cc",
        "WallOSSModel._validate_output_shapes": "4772ace0d2f34a10d31ef38a0b2ad62030d92a087f55b05ceff91afa98c2a5a0",
        "WallOSSModel.forward": "2f7619e6b10347f367ed578eefe034fb445f1b5b3d7d48310048aaa251dc5898",
        "configure_runtime": "204775971979e820e6ab9dd5ef8373244892c59b218e2ca2cf4b1b41f2432032",
        "reset_rngs": "a03bf1c03fe4f293ae95387433857e006410bb3b581a15805bcb32745043c783",
    },
}


def _normal(node):
    if isinstance(node, ast.AST):
        return [
            type(node).__name__,
            [
                (name, _normal(value))
                for name, value in ast.iter_fields(node)
                if not (name == "type_params" and not value)
            ],
        ]
    if isinstance(node, list):
        return [_normal(value) for value in node]
    if node is Ellipsis:
        return {"literal": "Ellipsis"}
    if isinstance(node, bytes):
        return {"bytes": node.hex()}
    return node


def test_frozen_action_and_rollout_reference_asts_are_unchanged():
    for relative, functions in EXPECTED.items():
        tree = ast.parse((ROOT / relative).read_text())
        for name, expected in functions.items():
            node = _func(tree, name)
            assert node is not None, (relative, name)
            digest = hashlib.sha256(
                json.dumps(_normal(node), sort_keys=True).encode()
            ).hexdigest()
            assert digest == expected, (relative, name)
