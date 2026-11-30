# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from typing import Callable

import torch

from mattergen.diffusion.sampling.pc_sampler import Diffusable, PredictorCorrector
from mattergen.common.data.collate import collate

BatchTransform = Callable[[Diffusable], Diffusable]


def identity(x: Diffusable) -> Diffusable:
    """
    Default function that transforms data to its conditional state
    """
    return x


class GuidedPredictorCorrector(PredictorCorrector):
    """
    Sampler for classifier-free guidance.
    """

    def __init__(
        self,
        *,
        guidance_scale: float,
        remove_conditioning_fn: BatchTransform,
        keep_conditioning_fn: BatchTransform | None = None,
        **kwargs,
    ):
        """
        guidance_scale: gamma in p_gamma(x|y)=p(x)p(y|x)**gamma for classifier-free guidance
        remove_conditioning_fn: function that removes conditioning from the data
        keep_conditioning_fn: function that will be applied to the data before evaluating the conditional score. For example, this function might drop some fields that you never want to condition on or add fields that indicate which conditions should be respected.
        **kwargs: passed on to parent class constructor.
        """

        super().__init__(**kwargs)
        self._remove_conditioning_fn = remove_conditioning_fn
        self._keep_conditioning_fn = keep_conditioning_fn or identity
        self._guidance_scale = guidance_scale

    def _score_fn(
        self,
        x: Diffusable,
        t: torch.Tensor,
    ) -> Diffusable:
        """For each field, regardless of whether the corruption process is SDE or D3PM, we guide the score in the same way here,
        by taking a linear combination of the conditional and unconditional score model output.

        For discrete fields, the score model outputs are interpreted as logits, so the linear combination here means we compute logits for
        p_\gamma(x|y)=p(x)^(1-\gamma) p(x|y)^\gamma

        """

        def get_unconditional_score():
            return super(GuidedPredictorCorrector, self)._score_fn(
                x=self._remove_conditioning_fn(x), t=t
            )

        def get_conditional_score():
            return super(GuidedPredictorCorrector, self)._score_fn(
                x=self._keep_conditioning_fn(x), t=t
            )

        if abs(self._guidance_scale - 1) < 1e-15:
            return get_conditional_score()
        elif abs(self._guidance_scale) < 1e-15:
            return get_unconditional_score()
        else:
            # guided_score = guidance_factor * conditional_score + (1-guidance_factor) * unconditional_score
            batch_no_condition = self._remove_conditioning_fn(x)
            batch_with_condition = self._keep_conditioning_fn(x)
            joint_batch = collate([batch_no_condition, batch_with_condition])

            for attr,value in batch_no_condition.items():
                if isinstance(value, list):
                    joint_batch[attr] = batch_no_condition[attr]+batch_with_condition[attr]


            combined_score = super(GuidedPredictorCorrector, self)._score_fn(
                x=joint_batch, t=torch.cat([t, t], dim=0),
            )
            # Split the combined score back into unconditional and conditional parts.
            # Any batch.attr: list fields will be wrong here because of the manual concatenation above
            # this should be ok as self._multi_corruption.corrupted_fields are always torch.Tensor
            unconditional_score = combined_score[0]
            conditional_score = combined_score[1]

            return unconditional_score.replace(
                **{
                    k: torch.lerp(
                        unconditional_score[k], conditional_score[k], self._guidance_scale
                    )
                    for k in self._multi_corruption.corrupted_fields
                }
            )


class ComposableGuidedPredictorCorrector(PredictorCorrector):
    """Sampler for composable classifier-free guidance with per-property scales.

    Requires the model to be trained with ``dropout_fields_iid=True`` so that
    it has learned the marginal conditionals p(x|y_i) for each property i.

    At sampling time the guided score is computed as:
        s_guided(x) = s(x) + sum_i gamma_i * [s(x|y_i) - s(x)]

    Each gamma_i independently controls how strongly the model pushes toward
    the target value of property i.  Sweeping (gamma_1, ..., gamma_n) traces
    out the Pareto front in property space.
    """

    def __init__(
        self,
        *,
        per_property_guidance: dict[str, float],
        remove_conditioning_fn: BatchTransform,
        per_property_conditioning_fns: dict[str, BatchTransform],
        guidance_scale: float = 0.0,
        keep_conditioning_fn: BatchTransform | None = None,
        **kwargs,
    ):
        """
        per_property_guidance: {property_name: gamma_i} per-property guidance scales
        remove_conditioning_fn: sets all properties to unconditional
        per_property_conditioning_fns: {property_name: fn} where fn(x) returns a
            batch conditioned only on that single property (all others unconditional)
        guidance_scale: unused, kept for interface compatibility
        keep_conditioning_fn: unused, kept for interface compatibility
        """
        super().__init__(**kwargs)
        self._remove_conditioning_fn = remove_conditioning_fn
        self._per_property_guidance = per_property_guidance
        self._per_property_conditioning_fns = per_property_conditioning_fns

    def _score_fn(
        self,
        x: Diffusable,
        t: torch.Tensor,
    ) -> Diffusable:
        unconditional_score = super()._score_fn(
            x=self._remove_conditioning_fn(x), t=t
        )

        active_properties = [
            (name, gamma) for name, gamma in self._per_property_guidance.items()
            if abs(gamma) > 1e-15
        ]

        if not active_properties:
            return unconditional_score

        guided_updates = {
            k: torch.zeros_like(unconditional_score[k])
            for k in self._multi_corruption.corrupted_fields
        }

        for prop_name, gamma in active_properties:
            cond_fn = self._per_property_conditioning_fns[prop_name]
            marginal_score = super()._score_fn(x=cond_fn(x), t=t)

            for k in self._multi_corruption.corrupted_fields:
                guided_updates[k] = guided_updates[k] + gamma * (
                    marginal_score[k] - unconditional_score[k]
                )

        return unconditional_score.replace(
            **{
                k: unconditional_score[k] + guided_updates[k]
                for k in self._multi_corruption.corrupted_fields
            }
        )
