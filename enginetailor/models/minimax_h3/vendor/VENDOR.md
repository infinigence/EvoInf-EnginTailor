# Vendored engine: antirez/h3.c

- Upstream: https://github.com/antirez/h3.c at `8974cc055ea9c02fcd14cc27dfda3e1027c05153` (2026-08-11)
- License: MIT, Copyright (c) 2026 Salvatore Sanfilippo (`h3c/LICENSE`). Third-party pieces
  (Iris, linenoise) are listed in `h3c/THIRD_PARTY_NOTICES.md`. Both files are kept unchanged.
- Imported with `git archive 8974cc05`, so every byte comes from the upstream tree.
  67 files: 66 unchanged, 1 deliberate deviation.
- Owner decision 2026-11-24 (option A): the lane baseline is **upstream plus D1**. h3.c is only
  the baseline; all inference in this lane runs through `enginetailor.models.minimax_h3`.

## Deviations

### D1: `h3_shaders.metal`, `h3_gqa_causal_bf16`: a missing threadgroup barrier

```diff
     float maximum = reductions[0];
+    threadgroup_barrier(mem_flags::mem_threadgroup);
     float local_sum = 0.0f;
```

- **Bug.** After the max reduction, every thread reads `reductions[0]`. Thread 0 then
  immediately writes `reductions[0] = local_sum`, with no barrier between the read and the
  write. That is a write-after-read race on threadgroup memory. A late thread can take a
  partial sum as the softmax max, so the result is wrong, and wrong differently on every run.
- **Scope.** Only the Qwen3-VL text encoder uses this kernel. The DiT and both VAEs were
  measured bit-deterministic without the fix.
- **Evidence** (`runs/minimax-h3-native-engine/diag/DETERMINISM.md`):
  - Unmodified upstream, run twice in fresh processes: frames differ, PSNR 29–31 dB with about
    89% of pixels changed; audio SNR is 14 dB.
  - With D1:
    - text encoder: 10/10 identical across two processes, with prefetch both on and off;
    - full t2v-512, run twice: frames and PCM are bit-identical;
    - wall time: no visible cost (31.0 / 30.7 s, against 31.8 / 32.1 s unmodified).
- **Not an optimization.** D1 adds a synchronization point and makes no speed claim. It is part
  of the baseline every candidate is measured against.
- **Upstream report.** Not filed. Filing it is an owner decision.

## File digests (sha256)

| file | upstream sha256 (→ vendored, if different) | deviation |
|---|---|---|
| `.gitignore` | `f720739c3bc6536c7d156b1025a09eab0e3117982d22ed6c2464ac173e578d85` | none |
| `LICENSE` | `663e51edcd9a3a8f858018ce6924ad2895a24c269c26c39ad75325bcd0f7e5bc` | none |
| `Makefile` | `666af550aff09b61ed07eb9140e5dbcfe59f16fee0b63577d0d11698e649db3e` | none |
| `README.md` | `3062bd254c3d1f0f11de52396cd9fce32fad338bd8ff88672918905a1227ff14` | none |
| `THIRD_PARTY_NOTICES.md` | `a0d77db7d2aca0eda811ab3c386cc32b3143f2c2609a042cf4642954f0f6fb09` | none |
| `h3.c` | `38e1fb2a1ec668dc849fc8f1395f681094267505ad7ea8e3b3b082a70184259f` | none |
| `h3.h` | `be11f79818a226fe7d47d31d904be50e900683cd9c07c7900a1d4857dc2e9320` | none |
| `h3_audio_vae.c` | `bdbb0bea5a4056d80d67061d72f1bb9213cb008467f054f832478540c076d817` | none |
| `h3_audio_vae.h` | `f39c42eeadc4f0bfcbc16748586457a2767ef097dbe510027c7ecac2579e06c3` | none |
| `h3_cli.c` | `4e9ab0f636cf0334d09bc3377902ad4a4670521a7163ce9fd6a32424686ede14` | none |
| `h3_cli.h` | `9cefb5107b171cf1515aae0884420806bfea07a0e950f3cce0d65fffba5aebee` | none |
| `h3_dit.c` | `f888013332f327ca5d7449a53a29f46399239a34e12f1a9389200b3079d459e6` | none |
| `h3_dit.h` | `a19f61523284d5f43b3b6d5b2716990265428a062521256af2376cfd48627904` | none |
| `h3_dit_schedule.c` | `d9ca9266a5a2084584c096e9423ff1e0c53e48370f2f0f237e47d04bcc888aa9` | none |
| `h3_dit_schedule.h` | `3b5f6d00114093914df6e92afd337487a1b29730440ee4fb2c147c0d45696d32` | none |
| `h3_ffmpeg.c` | `bd7c902d1b2ddfd6f7da47d5027f2e0a8b21640fb3067e2c880b4ee7402e691a` | none |
| `h3_ffmpeg.h` | `87c55a6914b5994e8ba0975a25e695f64bbba0fc8b22ff880d2eb6673b787405` | none |
| `h3_gpu.h` | `2f5c0ab28582c9baf939b4588523deb57fc076a09f245b8cd7f512102fa35a6b` | none |
| `h3_gpu.m` | `4a41d398bd169a651cce8ab7cba85497811d4adaf9ee6a8428e50924302941e8` | none |
| `h3_host.c` | `da2095c4557068c4cd3082b9c781d02bc018aba8d0d3f425053f985131741786` | none |
| `h3_host.h` | `2f202dbb73e7ca33152ebf83378915f6271268541d5a1d952899dfe7417db666` | none |
| `h3_internal.h` | `65f98435c1290366134b79f05d19c8dd3a9616b482f7d397823dce02453d02fd` | none |
| `h3_metal.h` | `00241135c11315200b5d68ee9dc68cd96702ec24d39e2b18bb2d179edbfb44ca` | none |
| `h3_metal.m` | `205fd4b62a6606ee50fcf5c23805828340429469c5ec51414a87d51bcf986301` | none |
| `h3_multimodal.c` | `48a9a15e7f7e65fda6884cebe668123996d86bdefee73b39199948c9e0650c8b` | none |
| `h3_multimodal.h` | `e7e54f9c7251342f64451bf42164a47119864cd0069f4375ce8cf3354d297a29` | none |
| `h3_safetensors.c` | `30a815d567fefc1b5870347719e68b7fcca651407117c6dd033c72324da2263c` | none |
| `h3_safetensors.h` | `e95d8e21572cf598f793026ac542ef75d8aaa9ba431f3daa1fe0f138b759ae18` | none |
| `h3_shaders.metal` | `95d665ecad0a19b6864708272b4e0a30d41ea445ecc8a74b8f75dd6de323ddd3` → `82d5141739fa2776096fe225bf5406b630e062428685b23f7fb35de834235f93` | **D1** |
| `h3_terminal.c` | `d4a49423f6c543f81aae3ff1f66a8fef029d20dcc004dd07185401c45d963eef` | none |
| `h3_terminal.h` | `de30040bce0148bef4679d6c95572666ad41019e138b35e1b47f7ea84313d907` | none |
| `h3_text_encoder.c` | `b87472da65a17ecd5e10c3de7b78d585c39e545508cbd27af0e1d238d510a40a` | none |
| `h3_text_encoder.h` | `739631dd8bdfaf54c24c12d3035160519a27a7234fc7399aafe8d5a7e62b0052` | none |
| `h3_tokenizer.h` | `3607647577c1bf8a85c0359027f24d94619776c827118975da71f2715aa66483` | none |
| `h3_tokenizer.m` | `bc37558c00eb77bcd6834d000186dafe64407502a853c37d0ab5da0f43f82f29` | none |
| `h3_video_encoder.c` | `6b3c1ddc3abed1f7fb9828dc35d8ec32bd0f71767d06916eb292b9e73debd650` | none |
| `h3_video_encoder.h` | `715486a3dffa061989766c3d327a38f353074faa5a1b6dd44655fa12a61e0f7a` | none |
| `h3_video_vae.c` | `62d2638d0bddfd0e6a477826e5b949a3419d9665c55e969e6c7688dff7bc2c87` | none |
| `h3_video_vae.h` | `341402e15fb2e1dac67e621a48e0414c1c2e286e39f76a703b01b82aff437c8b` | none |
| `h3_vision_encoder.c` | `208820b951376a81123af20d109d40dd15b3a2bb71c6fe9fee9a5c6e8a4b47f2` | none |
| `h3_vision_encoder.h` | `3248a198d654343c38ea82f2462bde0072e03b0a1928184ef207389228a65ba7` | none |
| `h3_weights.c` | `d68476becd34dee90b78797ce9fb9025f65f3e222e01bb3f498b2d005d5f1fcc` | none |
| `h3_weights.h` | `1593bb41730a13ad26d99fcf15863528ceb00b51ef8b482dc0ff2c9714e0bb2e` | none |
| `linenoise.c` | `ce2248444953b66e2c9e6a9c65f4217b31d7f48a5fee86a6a96a9806a6b127c5` | none |
| `linenoise.h` | `8b491cb72a35fb2128a1975de2ac967be72f04e3687b73d31bc5e7619655bbb4` | none |
| `main.c` | `173d0e2682b956db0e1b2e8079f922e5a7a2790c1011a885897c2fb3384c6065` | none |
| `tests/bench_dit.c` | `4347fcfb40eb89ea9fbd291c0d1c0fc572eaf24c1c21c7d5ff68c1b76dd8e28a` | none |
| `tests/test_audio_gpu.c` | `5223a963f578653ac96a567d26fc63429190ee05011773109c9fff1eb7ebb029` | none |
| `tests/test_av_mux.c` | `485a180bc7d0b95475d919208296a215db62bc14603e62b83be88220c2ec0075` | none |
| `tests/test_bf16.c` | `0bf95ad01597cef164f73674cee90a167680bf3225f9aeeea96f37f7b1c95619` | none |
| `tests/test_h3.c` | `509680b971d8b75e42a318de0ebc634a3bc77962723b4f776fbde7697a80b554` | none |
| `tests/test_metal.c` | `07b61909d2dda12980ad10db9690e7c7d3f87afee67c6e6e160c18e53fba6c8d` | none |
| `tests/test_real_audio_encoder.c` | `666162de823a052e3ebe5af9dc2f41faed7a6e72cd19338147352ee8e2c584b4` | none |
| `tests/test_real_audio_vae.c` | `7d9176d90d81a19f55d3542a57dec257df11cc5abcd547660813d0a2d35e78f6` | none |
| `tests/test_real_dit.c` | `c219d1c77f0a1063579c6ce3c47064afe0c12dfd2057b576204370821de6a13e` | none |
| `tests/test_real_dit_block.c` | `5ea44992dba842f008691ec8f8dea22753f635fd5004f4281eec67e89fe2ebb5` | none |
| `tests/test_real_dit_schedule.c` | `209521e554fe923bf4706341b7d444c78fdb66539814c8cb03e96beb86541f15` | none |
| `tests/test_real_multimodal_text.c` | `979917a8d56b393f3449cf716154006ea09b24d2c77c7139440bc9925ed45fd8` | none |
| `tests/test_real_prompt.c` | `eb31145fc6f17668a66ec6448689835c9a1032763ab6c4eee6c3048ebb8203e6` | none |
| `tests/test_real_qwen_vision.c` | `6a2d94c1ddea1d17e1f3c1a743468f54560ad32052c2526e1a0c025f6ddea363` | none |
| `tests/test_real_ref_video_text.c` | `3f128eb623307b54742bd25c128dc27c7b348cfc71d24d615ac7f10abaad0832` | none |
| `tests/test_real_video_encoder.c` | `e803d993efdf28dfbc83aefe1185a1d965442049785f435517f6e3e7adc88082` | none |
| `tests/test_real_video_vae.c` | `ec26b617144dc3ff6a319a54e749ff20a30af32e4e88c660c1dfa92600b437c4` | none |
| `tests/test_semantic_dit.c` | `fa2a66c98f828c421e0553ae396dd1774faf99d4b207f76e2c75881ab9f745c5` | none |
| `tests/test_semantic_vae.c` | `4457594c6a5cd74a8fcf4ead933906206b14eca607757f0e7f53f877c6577efa` | none |
| `tests/test_text_metal.c` | `0b9dacc5c676d2113db8dde7ecf6b91215a28ce0152512a5ea3c113f7a9ed7d1` | none |
| `tests/test_tokenizer.c` | `3f6853923b79f7c55b86b0f400eb43556e13f37dc0061c55f1fa537976643d09` | none |
