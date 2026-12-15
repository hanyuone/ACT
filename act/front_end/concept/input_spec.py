from collections.abc import Sequence
from typing import Any, Self

import torch
from torch import Tensor

from act.front_end.specs import BaseInputSpec


class ConceptInputSpec(BaseInputSpec):
    @staticmethod
    def invert_mask(mask: Tensor) -> Tensor:
        return 1 - mask

    def __init__(
        self,
        image: Tensor,
        saliency_map: Tensor,
        eps: Tensor,
        subtlety_threshold: Tensor,
    ):
        """
        Args:
        - `image`: The image we want to generate an input spec for
        - `saliency_map`: Saliency map of the image for a specific concept, with
          values [0, 1]
        - `eps`: Maximum variation for each input
        - `subtlety_threshold`: Maximum `l_2` distance for counterexample to original
          image
        """
        self.center = image
        self.saliency_map = saliency_map
        self.eps = eps
        self.subtlety_threshold = subtlety_threshold

        assert image.shape == saliency_map.shape

        change = saliency_map * eps.reshape(
            eps.shape[0], *([1] * (len(saliency_map.shape) - 1))
        )
        self.lb = torch.clamp(image - change, 0.0, 1.0)
        self.ub = torch.clamp(image + change, 0.0, 1.0)

    def get_kind(self) -> str:
        return "CONCEPT"

    def encode_linear(self) -> dict[str, Any]:
        raise NotImplementedError()

    def satisfied(
        self, x: Tensor, rows: Tensor | None = None
    ) -> tuple[Tensor, Tensor, str]:
        if rows is None:
            center = self.center
            lb = self.lb
            ub = self.ub
            subtlety_thresold = self.subtlety_threshold
        else:
            center = self.center[rows]
            lb = self.lb[rows]
            ub = self.ub[rows]
            subtlety_threshold = self.subtlety_threshold[rows]

        # Check individual `lb`/`ub` bounds
        bound_satisfied = (x >= lb) & (x <= ub)
        if not bound_satisfied.all():
            return x, bound_satisfied, "Bounds not satisfied"

        # Check distance bounds with subtlety threshold
        distances = torch.linalg.vector_norm(x - center, ord=2, dim=(1, 2, 3))
        dist_satisfied = distances <= subtlety_threshold
        if not dist_satisfied.all():
            return x, dist_satisfied, "Bounds not satisfied"

        return x, dist_satisfied, "Bounds satisfied"

    def project(self, tensor: Tensor, indices: Tensor | None = None) -> Tensor:
        if indices is None:
            center = self.center
            lb = self.lb
            ub = self.ub
            subtlety_threshold = self.subtlety_threshold
        else:
            center = self.center[indices]
            lb = self.lb[indices]
            ub = self.ub[indices]
            subtlety_threshold = self.subtlety_threshold[indices]

        # Project each image onto the L2 ball around its own center.
        delta = tensor - center
        distance = torch.linalg.vector_norm(delta, ord=2, dim=(1, 2, 3))
        scale = torch.where(
            distance <= subtlety_threshold, 1, subtlety_threshold / distance
        )
        scaled_delta = delta * scale.reshape(
            scale.shape[0], *([1] * (len(tensor.shape) - 1))
        )
        projected = center + scaled_delta

        # Then clamp to be between `self.lb`, `self.ub`
        return projected.clamp(min=lb, max=ub)

    @classmethod
    def batch(cls, in_specs: Sequence[Self], in_kind: str) -> Self:
        return cls(
            image=torch.cat([i.center for i in in_specs], dim=0),
            saliency_map=torch.cat([i.saliency_map for i in in_specs], dim=0),
            eps=torch.cat([i.eps for i in in_specs], dim=0),
            subtlety_threshold=torch.cat(
                [i.subtlety_threshold for i in in_specs], dim=0
            ),
        )
