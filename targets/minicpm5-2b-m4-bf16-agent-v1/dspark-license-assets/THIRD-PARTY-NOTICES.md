# MiniCPM5 official DSpark source and dependency notices

EngineTailor code retains the repository MIT LICENSE and NOTICE. Include the
repository licenses/Apache-2.0.txt with those files. The PyTorch wheel lists absolute CI build paths in its bundled notices.
This copy makes those file locations relative to the PyTorch source root.
The manifest records both digests. All license terms and attributions are
retained. The other files are byte-for-byte copies.

The native MiniCPM DSpark implementation selectively adapts mlx-dspark model
and generation code at d6042f38f0aa7dd3e03a2a406111d725056d45a3. Its MIT text is
sources/mlx-dspark/LICENSE and its complete upstream notice is
sources/mlx-dspark/NOTICE. DeepSpec algorithm attribution is retained there;
sources/deepspec/LICENSE retains the pinned DeepSpec MIT text at
005e03b81cec38b7da6399833d609ee89a2587f2. The selective native implementation
states that it includes no DeepSpec source code. The upstream notice also
describes other upstream code outside this MiniCPM engine.

Target weights openbmb/MiniCPM5-2B at
f97400052a43d642bbc6e9975e2397e3ae6a6b52 and official BF16 draft weights
openbmb/MiniCPM5-2B-DSpark at 114a20fdbf53220712c7fbdd7dccddbf1dedebb4 are
supplied separately. The [fixed draft model card](https://huggingface.co/openbmb/MiniCPM5-2B-DSpark/blob/114a20fdbf53220712c7fbdd7dccddbf1dedebb4/README.md)
declares Apache-2.0 and links the MiniCPM upstream license.
sources/minicpm/LICENSE preserves that complete text from OpenBMB/MiniCPM at
316cfb1cea39f39cfa16b4f5703b77495c2340be.

The pinned environment uses Python 3.14. manifest.json lists all 41 installed
package versions and each retained file's SHA256 and size. Under dependencies/,
83 files retain installed distributions' license, notice and attribution
texts, including bundled third-party notices. AUTHORS files remain attribution
data. Four Packaging Python source files that matched a broad license-path
search are excluded.

SentencePiece 0.2.2 and Tokenizers 0.22.2 have no named license file in their
installed distribution inventories. Complete exact-version upstream texts are
retained under dependencies/sentencepiece-0.2.2 and dependencies/tokenizers-0.22.2.
The SentencePiece directory also retains its three pinned third-party license
texts. Their upstream revisions and URLs are recorded in manifest.json;
upstream source hashes do not establish installed wheel provenance.

These assets accompany the immutable environment lock and the selected source
closure. Runtime qualification and the final source inventory are recorded
separately. The manifest records provenance without interpreting every bundled
license term.
