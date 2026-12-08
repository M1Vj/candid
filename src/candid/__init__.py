"""CANDID: option-generating decision model.

One forward pass emits K candidate options plus a calibrated distribution
over those options plus an explicit none/abstain (noul) channel.

Modules
-------
backbone     Tiny / wrapper encoder with a linear head.
queries      Learned option queries (DETR-style) emitting K option vectors.
decoding     Phrase-table retrieval decoder + learned classifier decoder.
distribution Scorer over the K options plus the abstain logit.
conformal    Split-conformal abstention on top of calibrated probs.
metrics      Preregistered estimators (debias ECE, Brier+Murphy, selective
             risk at fixed FPR, coverage, AUROC, AUPRC).
losses       Bipartite (Hungarian) set loss + proper-scoring term.
model        One-call CandidModel tying it all together.
"""

from .backbone import TinyBackbone, DecisionBackbone, TemperatureScaler
from .queries import OptionQueryModule
from .decoding import RetrievalDecoder, LearnedClassifierDecoder
from .distribution import OptionDistributionHead
from .conformal import SplitConformalAbstainer
from . import metrics
from .losses import hungarian_assignment, set_loss
from .model import CandidModel, CandidOutput

__all__ = [
    "TinyBackbone",
    "DecisionBackbone",
    "TemperatureScaler",
    "OptionQueryModule",
    "RetrievalDecoder",
    "LearnedClassifierDecoder",
    "OptionDistributionHead",
    "SplitConformalAbstainer",
    "metrics",
    "hungarian_assignment",
    "set_loss",
    "CandidModel",
    "CandidOutput",
]
