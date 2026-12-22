"""Explicit project, dataset and scientific context bindings for NLP artifacts.

The host supplies identities. This adapter validates consistency against an
opened corpus without reading project directories or changing scientific data.
"""
from dataclasses import asdict, dataclass, field
import json

from .contracts import ContractError, MatrixTextBinding, _digest, _id, _ids, _json, _json_digest
from .corpus_workspace import CorpusView

SCHEMA = 'nlp-lab.scientific-context@1'
RECEIPT = 'nlp-lab.scientific-context-binding@1'
ROLES = ('predictor', 'outcome', 'group', 'time', 'identifier', 'covariate', 'other')


def _object(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ContractError(f'{label} requires exactly {", ".join(keys)}')
    return value


@dataclass(frozen=True)
class ScientificContext:
    """Immutable canonical declaration. IDs are caller-declared, not authenticated."""
    _json_data: str = field(repr=False)

    def __post_init__(self):
        try:
            value = json.loads(self._json_data)
        except (ValueError, TypeError, RecursionError) as exc:
            raise ContractError('Invalid scientific context JSON') from exc
        _validate(value)
        if _json(value) != self._json_data:
            raise ContractError('Scientific context must use canonical JSON')

    def to_dict(self):
        return json.loads(self._json_data)

    @property
    def sha256(self):
        return _json_digest(self.to_dict())


def _validate(value):
    _object(value, ('schema','project','dataset','science'), 'Scientific context')
    if value['schema'] != SCHEMA:
        raise ContractError('Unsupported scientific context schema')
    project = _object(value['project'], ('id','label'), 'Project')
    _id(project['id'], 'project ID')
    _id(project['label'], 'project label')
    dataset = value['dataset']
    if dataset is not None:
        _object(dataset, ('id','revision','corpus_sha256','selection_sha256','matrix_binding'), 'Dataset')
        _id(dataset['id'], 'dataset ID')
        _id(dataset['revision'], 'dataset revision')
        _digest(dataset['corpus_sha256'], 'corpus_sha256')
        if dataset['selection_sha256'] is not None:
            _digest(dataset['selection_sha256'], 'selection_sha256')
        if dataset['matrix_binding'] is not None:
            binding = _object(dataset['matrix_binding'],
                ('owner','artifact_id','revision','text_sha256','manifest_sha256'), 'Matrix binding')
            MatrixTextBinding(**binding)
    science = _object(value['science'], ('study_id','objectives','variables'), 'Scientific context')
    _id(science['study_id'], 'study ID')
    _ids(science['objectives'], 'objectives', allow_empty=True)
    variables = science['variables']
    if not isinstance(variables, list):
        raise ContractError('Scientific variables must be a list')
    ids = []
    for variable in variables:
        _object(variable, ('id','role','description'), 'Scientific variable')
        ids.append(_id(variable['id'], 'variable ID'))
        if variable['role'] not in ROLES or not isinstance(variable['description'], str):
            raise ContractError('Invalid scientific variable role or description')
    _ids(ids, 'variable IDs', allow_empty=True)


def parse_scientific_context(value=None):
    if value is None or isinstance(value, ScientificContext):
        return value
    _validate(value)
    return ScientificContext(_json(value))


def parse_context_json(text):
    from .experiment_archive import _parse
    value = _parse(text)
    if value is None:
        raise ContractError('Scientific context must be an object')
    return parse_scientific_context(value)


def context_status(context, view=None):
    context = parse_scientific_context(context)
    if context is None:
        return {'status':'unconfigured', 'context_sha256':None}
    value = context.to_dict()
    base = {'context_sha256':context.sha256, 'project':value['project'],
            'dataset_id':value['dataset']['id'] if value['dataset'] else None,
            'study_id':value['science']['study_id']}
    if value['dataset'] is None:
        return {**base, 'status':'project_only'}
    if view is None:
        return {**base, 'status':'corpus_required'}
    if not isinstance(view, CorpusView):
        raise ContractError('Expected an explicit corpus view')
    dataset = value['dataset']
    selection = view.corpus.selection
    actual = {'corpus_sha256':view.corpus.corpus_sha256,
              'selection_sha256':selection.selection_sha256 if selection else None,
              'matrix_binding':asdict(selection.binding) if selection else None}
    mismatches = [key for key, pin in actual.items() if dataset[key] != pin]
    return {**base, 'status':'mismatch' if mismatches else 'matched', 'mismatches':mismatches}


def _artifact_pin(artifact, corpus_sha256):
    from .experiment_archive import validate_artifact, KEYS
    if not isinstance(artifact, dict):
        raise ContractError('Expected a source-bound artifact')
    schema = artifact.get('schema')
    if schema in ('nlp-lab.model-evaluation-predictions@1', 'nlp-lab.ml-exchange@1',
                  'nlp-lab.reference-dataset@1'):
        if artifact.get('result_sha256') != _json_digest(
                {k:v for k,v in artifact.items() if k != 'result_sha256'}):
            raise ContractError('Artifact checksum mismatch')
        if schema == 'nlp-lab.ml-exchange@1':
            from .ml_exchange import validate_exchange
            validate_exchange(artifact)
            source = artifact.get('source', {}).get('corpus_sha256')
        else:
            source = artifact.get('corpus_sha256')
        if source != corpus_sha256:
            raise ContractError('Artifact is not bound to the selected corpus')
        return {'schema':schema, 'sha256':artifact['result_sha256'],
                'content_sha256':_json_digest(artifact)}
    validate_artifact(artifact)
    schema = artifact['schema']
    if schema == 'nlp-lab.experiment-plan@1':
        source = artifact.get('inputs', {}).get('corpus_sha256')
    elif schema in ('nlp-lab.experiment-run@1', 'nlp-lab.guarded-modeling@1'):
        _artifact_pin(artifact.get('result'), corpus_sha256)
        source = corpus_sha256
        if 'corpus_sha256' in artifact and artifact['corpus_sha256'] != source:
            raise ContractError('Artifact corpus differs from context')
    else:
        source = artifact.get('corpus_sha256')
    if source != corpus_sha256:
        raise ContractError('Artifact is not bound to the selected corpus')
    return {'schema':schema, 'sha256':artifact[KEYS[schema]],
            'content_sha256':_json_digest(artifact)}


def bind_scientific_artifact(context, view, artifact):
    """Create a detached provenance receipt for a supported source-bound artifact."""
    context = parse_scientific_context(context)
    if context_status(context, view)['status'] != 'matched':
        raise ContractError('Scientific context does not match the active corpus')
    if isinstance(artifact, dict) and artifact.get('schema') == 'nlp-lab.reference-dataset@1':
        from .reference_datasets import validate_reference_dataset
        validate_reference_dataset(artifact, view.corpus)
    elif isinstance(artifact, dict) and artifact.get('schema') == 'nlp-lab.model-evaluation-predictions@1':
        from .model_evaluation import validate_evaluation_predictions
        validate_evaluation_predictions(artifact, view.corpus)
    pin = _artifact_pin(artifact, view.corpus.corpus_sha256)
    body = {'schema':RECEIPT, 'context':context.to_dict(), 'context_sha256':context.sha256,
            'workspace_pins':view.workspace.source_pins(), 'projection_sha256':view.recipe_sha256,
            'corpus_sha256':view.corpus.corpus_sha256, 'artifact':pin}
    return {**body, 'result_sha256':_json_digest(body)}


def validate_scientific_binding(receipt, context, view, artifact):
    expected = bind_scientific_artifact(context, view, artifact)
    if receipt != expected:
        raise ContractError('Scientific binding differs from context, source or artifact')
    return receipt
