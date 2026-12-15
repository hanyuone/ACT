from torch import Tensor

from act.front_end.concept.input_spec import ConceptInputSpec
from act.front_end.verifiable_model import VerifiableModel


class ConceptVerifiableModel(VerifiableModel[ConceptInputSpec, tuple[Tensor, Tensor]]):
    """
    A wrapper for `VerifiableModel` that contains type annotations for each layer.
    """
