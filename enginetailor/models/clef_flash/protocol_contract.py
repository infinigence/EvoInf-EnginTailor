"""Hash-bound experiment inputs for the Clef trusted gate and benchmark."""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

from .contract import read_json, sha256
from .review import read_rows

from . import chip

# Each qualified chip's frozen experiment: the M1 Pro campaign (the M1 Pro MLP frontier) and the M4 campaign (the M4 MLP frontier, its stock originals frozen on the M4 at STOCK_COMMIT). Both use the M1 Pro target's request suite.
# `chip.key()` selects one; ENGINETAILOR_CLEF_DATA_ROOT overrides the data root of either.
# The campaign deadline is part of the selected protocol, never a global value: the M1 Pro carries its
# historical 2026-10-11 deadline and the M4 carries the owner-set 2026-12-21 30-day deadline. A None
# deadline keeps the direct path closed (the trusted HMZ adapter still overrides it from its bound config)
# instead of silently letting one protocol expire on another protocol's date.
PROTOCOLS = {
    "m1pro": dict(
        CAMPAIGN="clef-flash9b-m1pro-mlx-12h-20261010",
        STOCK_COMMIT="ad8bb2c74018db8e20784148fbfc7883962912ed",
        DEADLINE="2026-10-11T09:24:14+00:00",
        DATA_ROOT="$ET_DATA_ROOT/EngineTailor-worktrees/archive-main",
        SNAPSHOT="$ET_DATA_ROOT/models/clef-flash-4bit-b5adbe2",
        # Owner bootstrap fills these identities once after stock and A/A completion.
        # An empty inventory cannot qualify or dispatch a candidate.
        BINDINGS={'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/CALIBRATION-REVIEW.md': '1db1be73f8292f80a663f980453ee2e64a8a6c5be8e3fc19e59eb3a3895488ce', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/0-A.context.json': '2926569cf069bd97282e782c14c3a488929d31c593fe467c5a41e7db4455ab60', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/0-A.json': '9e0a34dd70e850bc28eed5c3f0ad6157755984bb9477cb02db28f78b1ff51f26', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/0-A.log': 'c5d2be59909d64dc16686c1d7cee9506aeb7619135dadb2c8bf8a6392bdd5e6b', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/0-A.process.json': '56e72edf482c2e841cdcb18bad16e6757ac436ad59990b3f91f45a87f0c02ed2', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/0-B.context.json': '7cb099ad3a606c05806d6231257a89a5ed835c9b19504b97560b4a37f726f00a', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/0-B.json': '7497688ea34fac3ed0fc200ef50a29c48a1015034b9e2bc2be73591838038b01', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/0-B.log': '8da846bc17cf9c95fd515f427faa85154f796956560b5bf5d9c29d3fab32efd2', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/0-B.process.json': 'dfd65336364912fecfc3a2e96c6ad36c32f477268ca434db6bd84d847af6aeff', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/1-A.context.json': '5ffa72e9dce62abaf27a27cd60df2cdbefb4335bc55fdccd05eb23c7028ed22b', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/1-A.json': '4c5859655939077aa554afe47860dbfbc3745fcf9ff5fcc4e523d4641f0f9ee5', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/1-A.log': 'bbe098d600affabe4b721df6ca1dd82d427438098366f6623fa768c4c0f7be3d', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/1-A.process.json': '981d82a4a4df3e5f3e535ca497ae32c317c114c0af7baed4c41140659cbfd197', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/1-B.context.json': '0338b7401f431cadc07820994c9f2219f15474b1dccb64de697facfe65894994', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/1-B.json': '5a14377682368b6d840f0e63f7f1db83c81f0c5bb6c9abeb851516770269d12b', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/1-B.log': '562bf58df159786c0959e3051fce82ab73f5fa976d8b262545a5f6a1228a404f', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/1-B.process.json': '2fad1c5e420d0b1f0c22390a3de300ec035af3de720c3d4637ca977770dcf2eb', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/2-A.context.json': '4b13e52b4f205fe75200367475d003f148b7a864e171af5c278cc173b11f4711', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/2-A.json': 'a744b8859bf6f9fa3664fb9a1e006b4ad0c3f949800fb4fe10aa614612ff64a5', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/2-A.log': '5cf8f93d368ffec90a42ea87e4bdf69134ff0f6fba2ba0e87c0773ecb890dea1', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/2-A.process.json': 'a6ad01ebf8a53ab1759b68c046bd1f8ed3a3f86164f4d9861b571a56e393d644', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/2-B.context.json': '3e5f2347f609c23d272d1eaef1ce322a82b809d47ae50f62d9ebb41032023326', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/2-B.json': 'dc13770c2448d59f98596ba51b59979e2096f293cb2567fb5e9ecc6af7554d38', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/2-B.log': '4df34bf16503d2300fd87976f1a5ea78d78ef17bd9cd16dcd6bfbd937ff5c90d', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/2-B.process.json': '544b09c348f6d0681fac93a77dd985df840de115570631e7d255ad3307cff319', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/3-A.context.json': '3c95f6e34fd006504c640c68569fbac823f8bb68a38e5061e45892728b54560f', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/3-A.json': 'a4482ddfa8fd885becc589323907cc61abb7a8ac5ad9db0f5ed7e0a4a4038a9d', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/3-A.log': '2e206ba10fc096ac1add69e9435d645fb4744e5157e81a61429dfbc001737a5e', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/3-A.process.json': '42792bc09ef8808ac061135beee71ec74d08f57f64e0258b49427f5758e04d33', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/3-B.context.json': '7eeedc520beb2745c3b87fc6168fff468d5de1b770f8a80b7066914d7028b339', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/3-B.json': 'e2c18722f6ffc9eda9851c74459f49a9b85bcfcf251e6bc1ef9fe5cdc98e5807', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/3-B.log': '04aecb611f567edfaa8677c15c5fa42222e235e1e7cebf8de782675eb2857b3e', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/3-B.process.json': 'cd5bcc7652a191ce29224622db6ee99baec70498cd608469fe675196688853d5', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/4-A.context.json': '1ef4f0e2de95c90414413149735899b1580b2c417f1dbc8c568fa57ba9ff617c', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/4-A.json': '1cda08579a264e8ad37a61c6b6a6ef746f7eb0a5f112ba92496b2ff78a131412', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/4-A.log': 'a8a83b59709e193d24dbaa637a28d4cb96f70055491625c8ed0ba139e85f852f', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/4-A.process.json': '4e8138bae25243c4d50be317a2323ac67e97fcb01d6b0624db8b9712fca0c584', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/4-B.context.json': 'e971674b782f3231bfdf697f967c02f41b3d43b69210481e10ee27dcf2b3af91', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/4-B.json': '62446afaebeda90540e27e7dcba30d08b39f199dd49279f3314655640bec3f2f', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/4-B.log': '2bd105a08aadcf436e7d875ac5f2ed4aad60b94d62182f1ef202eb5858d042f6', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration/4-B.process.json': '20c3b2b935cf123ccfa67212a060eff45de7f377d6c0b98429e3bcda87197a05', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/aa-calibration.json': '48f614ef391a3699d6fb6cb9f48db31cbb421a6ce3480dfaa3ffc5addc6ad8e4', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/assets.json': '0e181600625c68d9fca53218f285cea0b1afdabe1b0dd8d17cc46657ff2a81d9', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/calibrate-stock.py': '8666d7cd563091363e166a962285b7957ce64962d6e0c9a07d0b613e80ed459d', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/cleanup-review.8666d7cd.json': '8a77b1bad05193d0756511a796c247af694bff1c6d8063a0757687d581e2dead', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/environment.json': 'eebe24222cfb8db12980e32e29d7ec44c1c475d66f6f01c489c44fec2d2484ed', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/owner-review-scope.calibration.json': '1969a9cdb3a8639495e71e5156f5b6a6dd8be327887ab31944cf24eba09f3311', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/requirements.lock.txt': '927a4ea875e0535c7ac950e959707cf7d3f8e725f89fd80b42f099f428f9378d', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/runtime-device.json': '7bf2de653eb17ad5cd42351604affbe75b0deca081a72cb7a8d74dd7f4d5556a', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/snapshot-inventory.json': 'a782f086af505232eb5c1b4f1a083e2068ef82a64f62a8e8b7339bbafd3a6784', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/timing-suite.json': '16c571a18e24196e7c6af421f7930398f10c97a019d2a0dba4514b5777162e91', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/tokenization.json': '576faa38c3c5c95269a3c552e6a68e07c54b064a3c92adf45c4b3bd386436071', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/original/continuation.json': 'e6ce562d31c57ee07fc1a1d4682c7c073b1fd0d092efdf7f89f7e4139d43d586', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/original/identity.json': '6e7318e6e713b54adbfa26ba763b26e1b90b97923c853f5ed2bde2220b9432af', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/original/manifest.json': 'fdc9b01dcc413703664a1ab795ef2bbd5144dda8e04d37f179c6813ccf482a96', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/original/outputs.jsonl': 'fd2953258433203390f82d1d3b882069a0a29d1c9fb7a3bd0ef51f7f315cb7fc', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/original/outputs.segment-1.jsonl': '4f5c8752857ba260c933c88456132fcb4c3b4a3ee4a55d39dfc2d1c3df851aa8', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/original/outputs.segment-1.raw': '4f5c8752857ba260c933c88456132fcb4c3b4a3ee4a55d39dfc2d1c3df851aa8', 'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/original/outputs.segment-2.jsonl': 'e9a0967cc128d38ad78b8a39f27bb699cf7e242f0bb30cf23eb9f81082fe5d80', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/SOURCES.json': '0d026aa28671e2fa57ab615477d38be24fb235b9b574b3b79991e04f3efabf3e', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/MANIFEST.json': 'e77bbf9a31ea392c73c80d8619caff49867f2bd511524c7ccff2a7ec315f2a5b', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/interface-tests.json': '919c0aacf178d65c1a7da0e02f7105ca85e6049f97f0591ff22829b7317ab60f', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/length-probes.labels.json': 'cdb6391dde6ca758d0ea385d77e1ed4448b18f9fcff6cd82562da9a8710d43a7', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/length-probes.requests.jsonl': '15dad0eabf1cbc24af8133cb06669fbc9273932e6fc7cc352186436de304997e', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/local-dev.labels.json': '91e3856a43b3a7f99590eda4008dc1f556e2f14038b5c68a37d252f1b580bc42', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/local-dev.requests.jsonl': 'cd109ae93a83d05183a82c22ca138acbe3891685aeb8177bc11183c2b11c669c', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/local-test.labels.json': 'ec1c0376f728a0feebe1ce4a6da5a209842bd1893b72e1c0d6345d5fb6df116d', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/local-test.requests.jsonl': 'f4f3be7c98ce64ba9fa09e8b70beebfeb73be7eba293277dbf4efe0dd2574dc1', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/ordering.labels.json': '3f4b2c6240e14c732af844720fe22168e1e30041c8da3ded236c5efd4b59e209', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/ordering.requests.jsonl': '57602ea873f547914b9c1945f7027f23f10695caf615cc41305b261ba19803b3', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/probability.labels.json': '436867914e48800ee800e727e575ac5032b7c1d411b15f798521a77ff66c51c2', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/probability.requests.jsonl': 'f15707e1f2b706ddca94f3e4422618959b2e21e6868e510fb8726d5d2fa1df70', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/typed-test.labels.json': '98f9ced8de05038ca67f7cc3df8e231033dd96bb397d543f644c9b03a61e60ad', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/typed-test.requests.jsonl': 'dd160277e093a3c2d60415c9d7183084bb6f5b5016f5bb008227fb011edb982a', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/score.py': '00187ab7a025e3c2d2ced525a674b702434b2be27b7b6cd79a939f33778289e3'},
    ),
    "m4": dict(
        CAMPAIGN="clef-flash9b-m4-ane-20261018",
        STOCK_COMMIT="fe66a747e3a3f4e654126dc303318db69db56e7d",
        # Owner decision 2026-11-21 (issue #608): 30 days for the four remaining unblock tasks. Expiry is
        # reported as an overdue blocked result, never silently renewed; a renewal is a new owner-signed
        # value in an owner-reviewed change.
        DEADLINE="2026-12-21T00:00:00+00:00",
        DATA_ROOT="$ET_DATA_ROOT/clef-m4-phase0-20261017/data",
        SNAPSHOT="$ET_DATA_ROOT/models/clef-flash-4bit-b5adbe2",
        BINDINGS={'campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/tokenization.json': '576faa38c3c5c95269a3c552e6a68e07c54b064a3c92adf45c4b3bd386436071', 'campaigns/clef-flash9b-m4-ane-20261018/bootstrap/environment.json': '9262208f354c4f8e9ce57533db576e11795f7ae2a5c69761245e3483816118e6', 'campaigns/clef-flash9b-m4-ane-20261018/bootstrap/freeze-stock.py': 'a59a9c3bfc32ce4b97721d53e857d448f909fd677dc3ce95a9d7870fcb13387c', 'campaigns/clef-flash9b-m4-ane-20261018/bootstrap/lock-requirements.py': '4bfa7510c409956a7f405b2837a8ce07bac68f6deb0099cc5f08b65d10c6d34f', 'campaigns/clef-flash9b-m4-ane-20261018/bootstrap/pin-environment.py': '7bb688dfec14f91b46b048c3b7a3447c00d70beab61793ada128d85f32afba7f', 'campaigns/clef-flash9b-m4-ane-20261018/bootstrap/pin-snapshot-inventory.py': '06e663376b738c1493164f1d8355bdd67e30a714d540f0d3820ab21493ce736e', 'campaigns/clef-flash9b-m4-ane-20261018/bootstrap/requirements.lock.txt': '8ed042ac6b708bfebcf6f434cafb878c457f1b2520cbeda261d45d1d9c107589', 'campaigns/clef-flash9b-m4-ane-20261018/bootstrap/snapshot-inventory.json': 'd72971d0f991f9d597e9b42d50c0819927c93942ddd3c86663e5126a1ce00b89', 'campaigns/clef-flash9b-m4-ane-20261018/original/identity.json': 'f878a7e3d08fd5e74f9e2fd8d8f2205372aa2a2c8da24cfc177dfdcffb20c18d', 'campaigns/clef-flash9b-m4-ane-20261018/original/manifest.json': '2eec01c4a5d5a1edb2c4b1356005994fda4c4ca52cd56f96e78d9b35e473b9ab', 'campaigns/clef-flash9b-m4-ane-20261018/original/outputs.jsonl': '3bede1d99956428b3042ac05acd96ae0c67cd349a1e2aabf95235f4be3fcfbb6', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/SOURCES.json': '0d026aa28671e2fa57ab615477d38be24fb235b9b574b3b79991e04f3efabf3e', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/MANIFEST.json': 'e77bbf9a31ea392c73c80d8619caff49867f2bd511524c7ccff2a7ec315f2a5b', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/interface-tests.json': '919c0aacf178d65c1a7da0e02f7105ca85e6049f97f0591ff22829b7317ab60f', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/length-probes.labels.json': 'cdb6391dde6ca758d0ea385d77e1ed4448b18f9fcff6cd82562da9a8710d43a7', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/length-probes.requests.jsonl': '15dad0eabf1cbc24af8133cb06669fbc9273932e6fc7cc352186436de304997e', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/local-dev.labels.json': '91e3856a43b3a7f99590eda4008dc1f556e2f14038b5c68a37d252f1b580bc42', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/local-dev.requests.jsonl': 'cd109ae93a83d05183a82c22ca138acbe3891685aeb8177bc11183c2b11c669c', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/local-test.labels.json': 'ec1c0376f728a0feebe1ce4a6da5a209842bd1893b72e1c0d6345d5fb6df116d', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/local-test.requests.jsonl': 'f4f3be7c98ce64ba9fa09e8b70beebfeb73be7eba293277dbf4efe0dd2574dc1', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/ordering.labels.json': '3f4b2c6240e14c732af844720fe22168e1e30041c8da3ded236c5efd4b59e209', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/ordering.requests.jsonl': '57602ea873f547914b9c1945f7027f23f10695caf615cc41305b261ba19803b3', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/probability.labels.json': '436867914e48800ee800e727e575ac5032b7c1d411b15f798521a77ff66c51c2', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/probability.requests.jsonl': 'f15707e1f2b706ddca94f3e4422618959b2e21e6868e510fb8726d5d2fa1df70', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/typed-test.labels.json': '98f9ced8de05038ca67f7cc3df8e231033dd96bb397d543f644c9b03a61e60ad', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/typed-test.requests.jsonl': 'dd160277e093a3c2d60415c9d7183084bb6f5b5016f5bb008227fb011edb982a', 'targets/clef-flash9b-4bit-m1pro-text-b1-4k/score.py': '00187ab7a025e3c2d2ced525a674b702434b2be27b7b6cd79a939f33778289e3'},
    ),
}
CHIP = chip.key()
_PROTOCOL = PROTOCOLS[CHIP]
CAMPAIGN = _PROTOCOL["CAMPAIGN"]
TARGET = "clef-flash9b-4bit-m1pro-text-b1-4k"
STOCK_COMMIT = _PROTOCOL["STOCK_COMMIT"]
DATA_ROOT = Path(os.environ.get("ENGINETAILOR_CLEF_DATA_ROOT", _PROTOCOL["DATA_ROOT"])).resolve()
CAMPAIGN_PATH = f"campaigns/{CAMPAIGN}"
EXECUTION_CAMPAIGN_PATH = "campaigns/clef-flash9b-m1pro-mlx-10h-20261010"
TARGET_PATH = f"targets/{TARGET}"
DEADLINE = datetime.fromisoformat(_PROTOCOL["DEADLINE"]) if _PROTOCOL["DEADLINE"] else None
BINDINGS = _PROTOCOL["BINDINGS"]


def remaining_seconds(cap):
    if DEADLINE is None:
        raise ValueError("no owner-approved campaign deadline is configured for the selected protocol")
    remaining = (DEADLINE - datetime.now(timezone.utc)).total_seconds()
    if remaining <= 0:
        raise ValueError("campaign deadline has passed")
    return min(cap, remaining)


def data_path(relative):
    path = (DATA_ROOT / relative).resolve()
    if DATA_ROOT not in path.parents:
        raise ValueError("evidence path escapes the fixed data root")
    return path


def validate_bindings():
    if not BINDINGS or len(BINDINGS) < 20:
        raise ValueError("stock and calibration evidence have not been bound by owner review")
    for relative, expected in BINDINGS.items():
        if sha256(data_path(relative)) != expected:
            raise ValueError("trusted evidence hash changed: " + relative)


def validate_environment():
    path = data_path(f"{CAMPAIGN_PATH}/bootstrap/environment.json")
    if sha256(path) != BINDINGS.get(f"{CAMPAIGN_PATH}/bootstrap/environment.json"):
        raise ValueError("environment manifest is not trusted")
    env = read_json(path.read_text())
    root = Path(sys.prefix).resolve()
    if root != Path(env["root"]) or sha256(Path(sys.executable)) != env["python"]["sha256"]:
        raise ValueError("gate requires the pinned interpreter and isolated environment")
    for package in env["packages"].values():
        for relative, identity in package["files"].items():
            file = (root / relative).resolve()
            if root not in file.parents or file.stat().st_size != identity["size"] or sha256(file) != identity["sha256"]:
                raise ValueError("installed package payload changed: " + relative)
    hardware = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize", "hw.physicalcpu"], text=True)
    if hardware != env["hardware"]:
        raise ValueError("target hardware identity differs")
    inventory_path = data_path(CAMPAIGN_PATH + "/bootstrap/snapshot-inventory.json")
    if sha256(inventory_path) != BINDINGS.get(CAMPAIGN_PATH + "/bootstrap/snapshot-inventory.json"):
        raise ValueError("snapshot runtime inventory is not trusted")
    inventory = read_json(inventory_path.read_text())
    snapshot = Path(os.environ.get("ENGINETAILOR_MODEL_DIR", _PROTOCOL["SNAPSHOT"])).resolve()
    os.environ["ENGINETAILOR_MODEL_DIR"] = str(snapshot)
    actual = sorted(str(p.relative_to(snapshot)) for p in snapshot.rglob("*")
                    if p.is_file() and ".cache" not in p.relative_to(snapshot).parts and "__pycache__" not in p.relative_to(snapshot).parts)
    if actual != inventory["files"]:
        raise ValueError("snapshot gained or lost runtime-affecting files")


def load_experiment():
    validate_bindings()
    base = data_path(CAMPAIGN_PATH)
    original_manifest = read_json((base / "original/manifest.json").read_text())
    if original_manifest["source_commit"] != STOCK_COMMIT or original_manifest["requests"] != 542 or original_manifest["errors"] != 0:
        raise ValueError("frozen stock corpus is incomplete, errored or bound to another source")
    for relative, expected in original_manifest["files"].items():
        if sha256(base / "original" / relative) != expected:
            raise ValueError("frozen stock payload changed")
    original = read_rows(base / "original/outputs.jsonl")
    evaluation = data_path(TARGET_PATH + "/evaluation")
    suite = read_json((evaluation / "MANIFEST.json").read_text())
    cases, labels = [], {}
    for filename, digest in suite["files"].items():
        if sha256(evaluation / filename) != digest:
            raise ValueError("evaluation request or label bytes differ from the frozen manifest")
        if not filename.endswith(".requests.jsonl"):
            continue
        requests = evaluation / filename
        if sha256(requests) != digest:
            raise ValueError("request bytes changed")
        suite_name = filename.removesuffix(".requests.jsonl")
        suite_labels = read_json((evaluation / (suite_name + ".labels.json")).read_text())
        for line in requests.read_text().splitlines():
            row = read_json(line)
            if set(row) != {"id", "record"} or row["id"] in labels:
                raise ValueError("invalid trusted request envelope or duplicate case ID")
            cases.append(dict(row, suite=suite_name))
            labels[row["id"]] = suite_labels[row["id"]]
    if len(cases) != 542 or sum(len(c["record"]["questions"]) for c in cases) != 2386:
        raise ValueError("trusted suite coverage differs")
    return cases, labels, original


def source_commit(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("source must be clean and committed")
    if git("ls-files", "--others", "--exclude-standard", "--", "enginetailor", "orchestrate"):
        raise ValueError("untracked runtime or gate source is forbidden")
    return git("rev-parse", "HEAD")
