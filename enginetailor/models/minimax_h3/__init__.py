"""MiniMax-H3 lane: the vendored antirez/h3.c engine (C/Objective-C/Metal) on Apple silicon.

The baseline is upstream 8974cc05 plus one deviation (vendor/VENDOR.md, D1). Every inference
in this lane goes through ``build`` -> ``runner``; the scratch upstream clone is never used.
"""
