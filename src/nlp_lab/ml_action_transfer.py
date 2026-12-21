"""NLP-07P: source-bound procedural action features for ML_Lab.

Exports use the existing Shared typed matrix exchange. Publication and activation
remain the responsibility of the receiving application.
"""
from .action_matrix import ActionMatrixConfig
from .feature_transfer import MLFeatureTransfer, _build_ml_feature_transfer
from .corpus import TextCorpus
from .ml_transfer import MLMatrixTransfer


def build_ml_action_feature_transfer(source: MLMatrixTransfer, corpus: TextCorpus,
                                     matrix: dict, procedural: dict,
                                     config: ActionMatrixConfig = ActionMatrixConfig(), *,
                                     text_column_id: str, feature_prefix: str = 'nlp_action',
                                     format: str = 'tsv',
                                     max_materialized_cells: int | None = None) -> MLFeatureTransfer:
    """Join validated action features to the original ML_Lab rows by ID.

    Observed zeros are numeric zeros. Missing or unknown results become null;
    unselected rows have absent feature cells. Explicit partial policies retain
    their partial state in the transfer audit.
    """
    return _build_ml_feature_transfer(source, corpus, matrix, text_column_id=text_column_id,
        feature_prefix=feature_prefix, feature_labels=None,
        format=format, max_materialized_cells=max_materialized_cells,
        action_context=(procedural, config))
