---
id: vae-tile-removal-saves-little-at-image-scale-while-tripling-peak
op: vae.decode
technique: layout-change
bottleneck: host-sync
hardware: M4 (Mac mini 16 GB)
regime: decode, B1, 1024x1024 latent 128x128 to RGB, low_ram tiled VAE
verdict: ANTI
effect: 1024x1024/40-step paired baseline->candidate: VAE decode segment 11.41 -> 6.40 s (-43.7%) but generate 643.10 -> 636.77 s (-0.98%); MLX peak 5.99 -> 16.44 GB (+174%, exceeds 16 GB physical RAM); swap 0 -> +227 MB; RGB not bit-exact (PSNR 53.81 dB, rel-L2 0.00253, max diff 17/255, 1.56% pixels |diff|>1)
evidence: hygiene PASS (MemorySaver.__init__ wrapped, original tiles_per_dim=8 -> candidate None); pre-registered falsifiers 2/4 hit (memory + bit-exact); runs/qwen-image21-round11-highres-path-baseline-20261106/RESULT.md §5
source: runs/qwen-image21-round11-highres-path-baseline-20261106
date: 2026-11-06
model-scope: diffusion-VAE with low_ram implicit tiling (mflux MemorySaver installs TilingConfig)
preconditions: --low-ram path installs TilingConfig with vae_decode_tile_size=512 and overlap=8 latent; latent exceeds one tile so the Python tile loop runs; VAE decode is a small fraction of e2e generate (<5%); 16 GB unified memory with no headroom for the full-resolution activation
failure-modes: judging a candidate by its single-segment speedup instead of e2e; disabling tiling without checking that the untiled activation fits in physical memory; assuming untiled and tiled VAE decode are bit-exact (different accumulation order); treating VAE decode time as representative at 512^2 where the latent fits one tile and the loop short-circuits
---

# Disabling VAE decode tiling is faster per-segment but loses on e2e and memory

mflux's `--low-ram` path makes `MemorySaver.__init__` install a default
`TilingConfig()` (tile 512, overlap 8 latent) on every model that does not set
`supports_implicit_tiling`. `VAEUtil.decode` then routes through
`VAETiler.decode_image_tiled`: a Python double loop, one `np.array(mx)` host
sync + float32 copy per tile, and cosine-ramp blending of the overlap region
(decoded twice). At 1024x1024 that is 4 tiles; at 1328x1328 it is 9.

## Mechanism

Replacing the config with `TilingConfig(vae_decode_tiles_per_dim=None)` makes
`VAEUtil.decode` fall through to a single `vae.decode(latent)`. That removes
the per-tile host syncs and Python loop overhead, so the VAE decode *segment*
drops 43.7%. But two costs dominate:

1. **The segment is tiny.** VAE decode is 1.77% of 1024x1024 generate, so the
   5.01 s saving is diluted to 0.98% e2e — below any stable positive-pairing
   threshold. The dilution grows as resolution (and thus denoise cost) grows,
   so the candidate gets *relatively* worse, not better, at higher resolution
   until the tile count itself makes the tiled loop expensive (9 tiles at
   1328x1328 is the plausible re-open point).
2. **Untiled holds the full activation.** Tiled decode materializes one
   64x64-latent tile at a time; untiled holds the whole 128x128 latent plus
   decoder activations. MLX peak triples 5.99 -> 16.44 GB on a 16 GB machine,
   pushing swap +227 MB — exactly the paging risk the recipe
   `ane-resident-mlp-gain-needs-unified-memory-headroom` warns about for any
   candidate that raises resident memory.

The RGB is also not bit-exact: different accumulation order gives PSNR 53.81
dB (1.56% of pixels differ by >1 level), so any exact-RGB gate rejects it.

## Procedure

To evaluate a tiling toggle on a new target: (1) confirm the implicit-tiling
path is actually active (receipt must show original tiles_per_dim > 1 — at
512x512 the latent fits one tile and the loop short-circuits, so VAE time is
recorded under `to_image` instead); (2) measure VAE decode as a share of e2e
generate — if <5%, skip the candidate; (3) if proceeding, run paired
baseline->candidate under the same locks and record MLX peak + swap delta
beside latency; (4) compare RGB bit-exactly before any quality claim.

## Re-open

Viable only when the tiled loop's own overhead becomes material (tile count
>= 9, i.e. 1328x1328+) *and* an untiled (or overlap-free chunked) variant can
hold peak under the memory guard. Requires a fresh pre-registration, AB/BA
pair, and a new structure pair — the 1024x1024 single-pair STOP does not
prejudge that case.
