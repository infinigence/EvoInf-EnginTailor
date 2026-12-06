"""Work model (bytes and FLOPs per unit, per kernel class) from a parameter inventory and a table of data rules.

A rule is one of:
  {"class", "match", "fraction", "repeat", "rows", "match_kernels", "note"}
      over every parameter whose name matches the regex `match`:
      bytes = nbytes * fraction * repeat, plus FLOPs = 2 * size * rows * fraction * repeat for 2-D parameters.
      fraction (default 1) is the share of the parameter touched per unit, repeat (default 1) the visits per unit,
      rows (default 1) the rows each visit multiplies. A parameter matched by two rules counts in both.
  {"class", "bytes", "flops", "note"}
      fixed traffic that no parameter carries, such as the KV cache.
FLOPs count stored elements, so a packed quantized weight (several values per element) undercounts: give
such a class explicit "flops" instead.
Rules with the same class add up. match_kernels, a shader-name regex, becomes the class's `match`.
Stdlib only, except parameter_inventory (MLX).
"""
from __future__ import annotations

import re


def parameter_inventory(module, prefix=""):
    """[{name, nbytes, size, ndim, shape}] for an MLX module's parameters, names prefixed with `prefix`."""
    from mlx.utils import tree_flatten

    return [{"name": prefix + k, "nbytes": v.nbytes, "size": v.size, "ndim": v.ndim, "shape": list(v.shape)}
            for k, v in tree_flatten(module.parameters())]


def build_work_model(inventory, rules, achievable, unit="cycle", label="", source=""):
    """The work-model JSON that load_work_model reads. A parameter rule that matches nothing is an error."""
    classes = {}
    for rule in rules:
        c = classes.setdefault(rule["class"], {"name": rule["class"], "bytes": 0.0, "flops": 0.0, "match": None})
        if rule.get("match_kernels") and c["match"] is None:
            c["match"] = rule["match_kernels"]
        if "match" not in rule:
            c["bytes"] += rule.get("bytes", 0)
            c["flops"] += rule.get("flops", 0)
            continue
        pattern = re.compile(rule["match"])
        hits = [p for p in inventory if pattern.search(p["name"])]
        if not hits:
            raise ValueError("rule for class %r: no parameter matches %r" % (rule["class"], rule["match"]))
        share = rule.get("fraction", 1.0) * rule.get("repeat", 1)
        c["bytes"] += share * sum(p["nbytes"] for p in hits)
        c["flops"] += 2 * rule.get("rows", 1) * share * sum(p["size"] for p in hits if p["ndim"] == 2)
    return {"unit": unit, "label": label, "source": source, "achievable": achievable,
            "classes": list(classes.values())}


def achievable_from(doc):
    """{bandwidth_GBps, compute_TFLOPs}: given as is, or the best measured rates of a roofline / driver JSON."""
    if "bandwidth_GBps" in doc or "compute_TFLOPs" in doc:
        return doc
    rates = [v for v in (doc.get("roofline") or doc).values() if isinstance(v, dict)]
    out = {}
    for key, field in (("bandwidth_GBps", "GBps_best"), ("compute_TFLOPs", "TFLOPs_best")):
        best = [v[field] for v in rates if v.get(field)]
        if best:
            out[key] = max(best)
    if not out:
        raise ValueError("no achievable bandwidth_GBps or compute_TFLOPs in the rates document; record "
                         "achievable_rates() into the driver roofline or pass them explicitly")
    return out
