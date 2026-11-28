"""Frozen Wall-OSS eager oracle and candidate seam for EngineTailor.

The oracle calls the official public Wall-X ``generate_flow_action`` method
unchanged.  Candidate factoring lives in :mod:`enginetailor.walloss_runtime`; keeping
the two paths separate makes it possible for the continuous-action family gate
to prove both agreement and negative-control conviction.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from enginetailor.models.walloss.runtime import run_candidate


@dataclass(frozen=True)
class WallOSSOutput:
    """Normalized and user-space actions from one Wall-OSS invocation."""

    normalized_actions: Any
    actions: Any
    path: str


def configure_runtime() -> None:
    """Pin the floating-point runtime shared by oracle and candidate."""

    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def reset_rngs(seed: int) -> None:
    """Reset every framework RNG used by the official Wall-X path."""

    import numpy as np
    import torch

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WallOSSModel:
    """One-load Wall-OSS oracle/candidate wrapper.

    ``bundle.adapter`` is the official public harrix adapter returned by
    ``build_adapter``.  Its ``_model`` remains the unmodified Wall-X
    ``Qwen2_5_VLMoEForAction`` instance.
    """

    def __init__(self, bundle: Any):
        self.bundle = bundle
        configure_runtime()

    @property
    def _official_model(self) -> Any:
        model = getattr(self.bundle.adapter, "_model", None)
        if model is None:
            raise TypeError(
                "WallOSSBundle.adapter must be the official public harrix "
                "adapter with an initialized _model"
            )
        return model

    @staticmethod
    def _model_inputs(inputs: Any) -> dict[str, Any]:
        try:
            return dict(inputs.model_inputs)
        except (AttributeError, TypeError) as exc:
            raise TypeError(
                "WallOSSInputs.model_inputs must be a mapping of official "
                "generate_flow_action inputs"
            ) from exc

    def _recover_normalized_actions(
        self, actions: Any, model_inputs: dict[str, Any]
    ) -> Any:
        # Lazy by policy: importing model_walloss must not require Wall-X.
        from wall_x.model.core.action.normalizer import (
            normalize_data_with_virtual_tail,
        )

        try:
            dataset_names = model_inputs["dataset_names"]
            dof_mask = model_inputs["dof_mask"]
            normalizer = self._official_model.action_preprocessor.normalizer_action
        except (AttributeError, KeyError) as exc:
            raise RuntimeError(
                "official Wall-X inputs/model are missing action normalization "
                "state (dataset_names, dof_mask, or normalizer_action)"
            ) from exc
        return normalize_data_with_virtual_tail(
            normalizer,
            actions,
            dataset_names,
            dof_mask,
        )

    def _validate_output_shapes(
        self,
        normalized_actions: Any,
        actions: Any,
    ) -> None:
        """Enforce the fixed B=1 Wall-OSS action-chunk contract."""

        import torch

        expected = (
            1,
            int(self.bundle.action_horizon),
            int(self.bundle.action_dim),
        )
        if not isinstance(normalized_actions, torch.Tensor) or not isinstance(
            actions, torch.Tensor
        ):
            raise TypeError(
                "Wall-OSS paths must return Tensor normalized_actions and actions"
            )
        normalized_shape = tuple(normalized_actions.shape)
        action_shape = tuple(actions.shape)
        if normalized_shape != expected or action_shape != expected:
            raise ValueError(
                "Wall-OSS action shape mismatch: "
                f"normalized={normalized_shape}, actions={action_shape}, "
                f"expected={expected}"
            )

    def forward(self, inputs: Any) -> WallOSSOutput:
        """Run the sacred official public eager oracle."""

        configure_runtime()
        reset_rngs(inputs.seed)
        model_inputs = self._model_inputs(inputs)
        model_inputs.update(
            {
                "action_horizon": int(self.bundle.action_horizon),
                "action_dim": int(self.bundle.action_dim),
                "num_inference_timesteps": int(self.bundle.num_flow_steps),
            }
        )

        # Do not factor, monkey-patch, or otherwise intercept the oracle call.
        result = self._official_model.generate_flow_action(**model_inputs)
        actions = result["predict_action"]
        normalized_actions = self._recover_normalized_actions(actions, model_inputs)
        self._validate_output_shapes(normalized_actions, actions)
        return WallOSSOutput(
            normalized_actions=normalized_actions,
            actions=actions,
            path="official_public_eager",
        )

    def forward_candidate(
        self,
        inputs: Any,
        variant: str | None = None,
        negative_control: bool = False,
    ) -> WallOSSOutput:
        """Run a separately dispatched candidate from identical seeded inputs."""

        configure_runtime()
        reset_rngs(inputs.seed)
        import torch

        model_inputs = self._model_inputs(inputs)
        # The official public entry point is decorated with ``torch.no_grad``.
        # Factoring its private stages must preserve that execution contract.
        with torch.no_grad():
            result = run_candidate(
                self._official_model,
                model_inputs,
                action_horizon=self.bundle.action_horizon,
                action_dim=self.bundle.action_dim,
                num_flow_steps=self.bundle.num_flow_steps,
                variant=variant,
                negative_control=negative_control,
            )
            # Match the public oracle's full output path: both timings include
            # final unnormalization followed by recovery into normalized space.
            normalized_actions = self._recover_normalized_actions(
                result.actions, model_inputs
            )
        self._validate_output_shapes(normalized_actions, result.actions)
        return WallOSSOutput(
            normalized_actions=normalized_actions,
            actions=result.actions,
            path=result.path,
        )
