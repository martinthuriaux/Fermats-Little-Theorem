"""Does a small transformer trained on a^k mod p learn Fermat's little theorem?"""
from .data import TaskData, TaskSpec, digit_weights, fermat_residue, make_dataset, order
from .model import HookPoint, ModelConfig, Transformer

__version__ = "0.1.0"
__all__ = [
    "HookPoint",
    "ModelConfig",
    "TaskData",
    "TaskSpec",
    "Transformer",
    "digit_weights",
    "fermat_residue",
    "make_dataset",
    "order",
]
