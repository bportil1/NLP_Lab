"""NLP-05G: source-bound text and structured predictor classification."""
from dataclasses import asdict, dataclass
from math import isfinite

from .classification_targets import build_target_annotations
from .contracts import ContractError, NativeTextRef, TextCellRef, _id, _json_digest
from .corpus import TextCorpus, TextRecord
from .feature_transfer import _numeric_features
from .ingestion import _decode_matrix_payload
from .ml_transfer import MLMatrixTransfer
from .ml_supervised import SupervisedOptions
from .structured_classification import classify_targets
from .text_classification import TextClassificationConfig
from .count_vectorization import CountVectorizerConfig, fit_count_vectorizer, transform_count_corpus
from .tfidf import TfidfConfig, fit_tfidf, transform_tfidf


@dataclass(frozen=True)
class PredictorColumns:
    numeric: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    excluded_targets: tuple[str, ...] = ()
    missing: str = 'error'

    def __post_init__(self):
        groups = (self.numeric, self.categorical, self.excluded_targets)
        if any(not isinstance(g, tuple) for g in groups):
            raise ContractError('Column selections must be tuples')
        for g in groups:
            for col in g:
                _id(col, 'column ID')
        all_ids = self.numeric + self.categorical + self.excluded_targets
        if (len(set(all_ids)) != len(all_ids) or not self.numeric + self.categorical
                or self.missing not in ('error', 'indicator')):
            raise ContractError('Predictor and target columns must be distinct')


def _number(value):
    return (type(value) in (int, float)
            and (type(value) is not int or abs(value) <= 2**53 - 1) and isfinite(value))


def _fit_columns(rows, train_ids, config):
    features = []
    for col in config.numeric:
        observed = []
        for rid in train_ids:
            value = rows[rid].get(col)
            if value is None:
                if config.missing == 'error':
                    raise ContractError('Missing numeric training predictor')
            elif not _number(value):
                raise ContractError('Numeric predictor must be a finite representable number')
            else:
                observed.append(value)
        if not observed:
            raise ContractError('Numeric predictor has no observed training values')
        mean = sum(v / len(observed) for v in observed)
        if not isfinite(mean):
            raise ContractError('Numeric training mean overflow')
        features.append({'column_id': col, 'kind': 'numeric', 'mean': mean})
    for col in config.categorical:
        observed = set()
        for rid in train_ids:
            value = rows[rid].get(col)
            if value is None:
                if config.missing == 'error':
                    raise ContractError('Missing categorical training predictor')
            elif type(value) is not str:
                raise ContractError('Categorical predictor must be text')
            else:
                observed.add(value)
        features.append({'column_id': col, 'kind': 'categorical', 'levels': sorted(observed)})
    return features


def _encode(values, features, missing):
    entries, offset = [], 0
    for feature in features:
        value = values.get(feature['column_id'])
        absent = value is None
        if absent and missing == 'error':
            raise ContractError('Missing structured predictor')
        if feature['kind'] == 'numeric':
            if not absent and not _number(value):
                raise ContractError('Numeric predictor must be a finite representable number')
            number = feature['mean'] if absent else value
            if number:
                entries.append([offset, number])
            offset += 1
            if missing == 'indicator':
                if absent:
                    entries.append([offset, 1])
                offset += 1
        else:
            if not absent and type(value) is not str:
                raise ContractError('Categorical predictor must be text')
            levels = feature['levels']
            if absent:
                entries.append([offset + len(levels), 1])
            elif value in levels:
                entries.append([offset + levels.index(value), 1])
            else:
                entries.append([offset + len(levels) + 1, 1])
            offset += len(levels) + 2
    return entries, offset


def prepare_combined_features(source, corpus, options, *, predictors,
                              text_column_id, text_config=TextClassificationConfig()):
    """Fit text and structured encoders using explicit training record IDs."""
    if (not isinstance(source, MLMatrixTransfer) or not isinstance(corpus, TextCorpus)
            or corpus.selection is None or source.binding != corpus.selection.binding
            or not isinstance(predictors, PredictorColumns) or not isinstance(options, SupervisedOptions)
            or not isinstance(text_config, TextClassificationConfig)):
        raise ContractError('Expected matching matrix source and explicit classification options')
    if corpus.selection.column_ids != (text_column_id,):
        raise ContractError('Select exactly one text column for combined classification')
    cols = predictors.numeric + predictors.categorical
    if set(cols + predictors.excluded_targets) & {text_column_id}:
        raise ContractError('Text column cannot also be a structured predictor or target')
    expected = source.workspace.materialize(
        {'source': source.workspace.profile()['source'], 'column_ids': [text_column_id]},
        corpus_id=corpus.corpus_id, row_ids=list(corpus.selection.row_ids))
    if expected.records != corpus.records:
        raise ContractError('Corpus differs from original matrix values')
    decoded = _decode_matrix_payload(source.payload())
    columns = {c['id']: c for c in decoded['columns']}
    if set(cols + predictors.excluded_targets) - columns.keys():
        raise ContractError('Unknown structured or excluded target column')
    rows = {r['id']: r['values'] for r in decoded['rows']}
    records = {r.record_id: r for r in corpus.records}
    selected = options.train_ids + options.test_ids
    if any(r not in records or records[r].original_text is None for r in selected):
        raise ContractError('Selected text record is missing or unknown')
    def row_id(rid):
        ref = records[rid].reference
        if not isinstance(ref, TextCellRef) or ref.column_id != text_column_id or ref.row_id not in rows:
            raise ContractError('Text record lacks original matrix row')
        return ref.row_id
    train_rows = [row_id(r) for r in options.train_ids]
    features = _fit_columns(rows, train_rows, predictors)
    train = TextCorpus.create('combined-training', [
        TextRecord.from_text(NativeTextRef('combined-training', corpus.corpus_sha256, rid),
                             records[rid].original_text) for rid in options.train_ids])
    if text_config.representation == 'count':
        model = fit_count_vectorizer(train, CountVectorizerConfig(
            min_document_frequency=text_config.min_document_frequency))
        text_vectors = transform_count_corpus(corpus, model)
    else:
        model = fit_tfidf(train, TfidfConfig(min_document_frequency=text_config.min_document_frequency))
        text_vectors = transform_tfidf(corpus, model)
    text_width, entries_for = _numeric_features(text_vectors)
    structured_width = sum(1 + (predictors.missing == 'indicator') if f['kind'] == 'numeric'
                           else len(f['levels']) + 2 for f in features)
    combined_rows = []
    for record, text_row in zip(corpus.records, text_vectors['rows']):
        rid = record.record_id
        raw, _ = entries_for(text_row)
        if raw is None:
            combined_rows.append({'record_id': rid, 'status': record.status.value,
                                  'text_sha256': record.text_sha256, 'entries': None})
            continue
        structured, width = _encode(rows[row_id(rid)], features, predictors.missing)
        if width != structured_width:
            raise ContractError('Structured feature width mismatch')
        combined_rows.append({'record_id': rid, 'status': record.status.value,
            'text_sha256': record.text_sha256,
            'entries': [[i, v] for i, v in raw if v != 0] +
                       [[text_width + i, v] for i, v in structured]})
    vectors = {'schema': 'nlp-lab.numeric-sparse@1', 'corpus_id': corpus.corpus_id,
               'corpus_sha256': corpus.corpus_sha256, 'selection_sha256': corpus.selection.selection_sha256,
               'shape': [len(combined_rows), text_width + structured_width], 'rows': combined_rows}
    vectors['result_sha256'] = _json_digest(vectors)
    body = {'schema': 'nlp-lab.combined-features@1', 'corpus_sha256': corpus.corpus_sha256,
            'source_manifest_sha256': source.binding.manifest_sha256,
            'text_column_id': text_column_id, 'predictors': asdict(predictors),
            'text_config': asdict(text_config), 'training_corpus_sha256': train.corpus_sha256,
            'text_model': model, 'structured_features': features, 'text_width': text_width,
            'structured_width': structured_width, 'vectors': vectors}
    # Convert tuple-valued configuration to JSON arrays for the artifact.
    import json
    body['predictors'] = json.loads(json.dumps(body['predictors']))
    return {**body, 'result_sha256': _json_digest(body)}


def classify_combined(source, corpus, spec, decisions, options, *, predictors,
                      text_column_id, parameter_grid, text_config=TextClassificationConfig(),
                      include_ancestors=False):
    """Classify a single selected text column plus explicit matrix predictors."""
    if type(include_ancestors) is not bool:
        raise ContractError('include_ancestors must be boolean')
    prepared = prepare_combined_features(source, corpus, options, predictors=predictors,
                                         text_column_id=text_column_id, text_config=text_config)
    annotations = build_target_annotations(corpus, spec, decisions)
    result = classify_targets(corpus, prepared['vectors'], annotations, spec, decisions, options,
                              parameter_grid=parameter_grid, include_ancestors=include_ancestors)
    body = {k: v for k, v in prepared.items() if k != 'result_sha256'}
    body.update(schema='nlp-lab.combined-classification@1', classification=result)
    return {**body, 'result_sha256': _json_digest(body)}
