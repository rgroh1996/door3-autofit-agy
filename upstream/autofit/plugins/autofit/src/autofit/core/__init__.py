"""Autofit: an autonomous ML experiment iteration framework.

Runs on the TabPFN API with Claude Code as the agent.
"""

from autofit.core.autofit import Autofit
from autofit.core.data import load_table
from autofit.core.evaluate import evaluate
from autofit.core.experiment import new_experiment
from autofit.core.models import get_model
from autofit.core.report import save_report
from autofit.core.transforms import ExtraTablesTransformer
from autofit.core.unlabeled import unlabeled_rows

__all__ = [
    "Autofit",
    "ExtraTablesTransformer",
    "evaluate",
    "get_model",
    "load_table",
    "new_experiment",
    "save_report",
    "unlabeled_rows",
]
