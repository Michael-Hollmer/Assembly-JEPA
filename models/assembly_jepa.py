import torch.nn as nn

from models.action_predictor import DeltaJepaPredictor
from models.encoder import EncoderCNN
from models.predictor import TransformerPredictorAdaLN


class EncoderPredictor(nn.Module):
    """Assembly-JEPA architecture container (Section VI-A, Fig. 3).

    Bundles the three trainable modules:
      - `delta_jepa`: Linear inverse action prediction head
      - `encoder`: Patch-based ResNet-18 encoder
      - `predictor`: Action-conditioned AdaLN Transformer predictor

    Submodule names and initialization order are kept fixed to preserve exact
    random seed reproducibility and `state_dict` compatibility with saved checkpoints.
    """

    def __init__(self, num_actions: int = 7):
        super().__init__()
        self.delta_jepa = DeltaJepaPredictor(num_actions=num_actions)
        self.encoder = EncoderCNN()
        self.predictor = TransformerPredictorAdaLN(num_actions=num_actions)
