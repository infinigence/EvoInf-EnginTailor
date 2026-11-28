"""Structural smoke for the pinned Inkling-2-Mini / oMLX lane.

CPU only, no weights, no server: it checks the lane's frozen contract against
the checkout it is running in, so a drifted constant or a missing pinned
artifact fails here in a second instead of an hour into a measurement.
"""

from __future__ import annotations

from enginetailor.models.inkling2 import contracts
from enginetailor.models.inkling2.runner import agreement


def main() -> int:
    try:
        if not contracts.ARMS:
            raise RuntimeError("no arms are declared")
        for arm in contracts.ARMS:
            checkpoint = contracts.checkpoint_for(arm)
            if not checkpoint.revision or len(checkpoint.revision) != 40:
                raise RuntimeError(f"arm {arm!r} has no immutable 40-hex revision")
        if contracts.checkpoint_for(contracts.MTP_OFF_ARM) is not contracts.CHECKPOINTS["oq4e"]:
            raise RuntimeError("the mtp-off arm must reuse the oQ4e checkpoint pins")

        loop = {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
        }
        if contracts.layer_applications(24, loop) != 48:
            raise RuntimeError("layer-application arithmetic changed")

        prompts = contracts.build_prompts()
        if len(prompts) < 2:
            raise RuntimeError("prompt suite length changed")
        spans = []
        for prompt in prompts:
            spans.append((prompt["start_character"], prompt["end_character"]))
            if prompt["end_character"] - prompt["start_character"] != len(
                str(prompt["text"])
            ):
                raise RuntimeError(
                    f"prompt {prompt['id']} text does not span its frozen characters"
                )
        if any(spans[i][0] < spans[i - 1][1] for i in range(1, len(spans))):
            raise RuntimeError(
                "prompt windows overlap, so one prompt is a prefix of another"
            )
        for prompt in prompts:
            if len(str(prompt["text"])) < int(prompt["tokens"]):
                raise RuntimeError(
                    f"prompt {prompt['id']} has less text than the tokens it must yield"
                )

        overlap = agreement(["a", "b", "c"], ["a", "x", "c"])
        if overlap["matches"] != 2 or overlap["top1_percent"] != 200.0 / 3.0:
            raise RuntimeError("top-1 agreement arithmetic changed")
        try:
            agreement(["a"], ["a", "b"])
        except ValueError:
            pass
        else:
            raise RuntimeError("agreement must reject length mismatches")

        # The oracle pin is deliberately allowed to be empty: the gate fails
        # closed on it, but a structural smoke must still be runnable while the
        # independent oracle is being produced.  The prompt suite is *not*
        # allowed to be, so this is a real check from the moment it is authored.
        oracle_state = "pinned" if contracts.ORACLE_SHA256 else "unpinned"
        print(
            "SMOKE PASS: inkling2 lane "
            f"arms={len(contracts.ARMS)} prompts={len(prompts)} "
            f"suite={contracts.PROMPTS_FILENAME} "
            f"ids={','.join(str(prompt['id']) for prompt in prompts)} "
            f"oracle={oracle_state} "
            f"apps={contracts.layer_applications(24, loop)}"
        )
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"SMOKE FAIL: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
