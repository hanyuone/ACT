import torch

from act.front_end.verifiable_model import VerifiableModel


class ConceptVerifiableModel(VerifiableModel[tuple[torch.Tensor, torch.Tensor]]):
    """
    A wrapper for `VerifiableModel` that contains type annotations for each layer.
    """
