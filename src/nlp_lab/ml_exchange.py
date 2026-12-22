"""Explicit, portable NLP/ML matrix exchange and source-bound return predictions.

Shared owns the typed matrix format. ML_Lab can decode the export read-only.
Publication into an ML_Lab project remains a separate owner operation.
"""
from dataclasses import dataclass, field
import json
from hashlib import sha256
from pathlib import Path

from .contracts import ContractError, _id, _ids, _json, _json_digest
from .corpus import TextCorpus
from .feature_transfer import _numeric_features
from .ingestion import _decode_matrix_payload
from .model_evaluation import build_evaluation_predictions, import_ml_predictions

SCHEMA = 'nlp-lab.ml-exchange@1'


@dataclass(frozen=True)
class MLExchange:
    _json_data: str = field(repr=False)

    def bundle(self):
        return json.loads(self._json_data)

    def payload(self):
        return self.bundle()['exchange']

    def verify(self):
        return validate_exchange(self.bundle())


def _row_id(record_id):
    return 'nlp-row:' + _json_digest(record_id)


def build_ml_exchange(corpus, *, representation=None, feature_labels=None,
                      include_text=False, format='tsv', max_materialized_cells=None):
    """Project one row per NLP record, including explicit missing input states.

    Text is excluded unless requested. Sparse absent entries are numeric zero.
    This is a detached exchange, never an owner registration or source mutation.
    """
    if not isinstance(corpus, TextCorpus) or type(include_text) is not bool or format not in ('csv','tsv'):
        raise ContractError('Expected corpus, boolean include_text and csv/tsv format')
    if max_materialized_cells is not None and (type(max_materialized_cells) is not int or max_materialized_cells < 0):
        raise ContractError('Invalid materialization budget')
    width, entries, features = 0, None, []
    by_id = {}
    if representation is not None:
        width, entries = _numeric_features(representation)
        if (representation.get('corpus_sha256') != corpus.corpus_sha256
                or representation.get('selection_sha256') != (
                    corpus.selection.selection_sha256 if corpus.selection else None)
                or representation.get('corpus_id', corpus.corpus_id) != corpus.corpus_id):
            raise ContractError('Representation belongs to a different corpus')
        by_id = {r['record_id']:r for r in representation['rows']}
        if len(by_id) != len(corpus.records) or set(by_id) != {r.record_id for r in corpus.records}:
            raise ContractError('Representation record identities differ')
    if feature_labels is None:
        labels = tuple(str(i) for i in range(width))
    else:
        labels = _ids(feature_labels, 'feature labels', allow_empty=True)
    if len(labels) != width:
        raise ContractError('Feature labels must match representation width')
    for i, label in enumerate(labels):
        features.append({'id':f'nlp-feature:{representation["result_sha256"]}:{i}',
                         'title':f'feature_{i}_{label}', 'kind':'number',
                         'visible':True, 'statistical_type':'continuous'})
    columns = [{'id':'record_id','title':'record_id','kind':'text','visible':True},
               {'id':'input_state','title':'input_state','kind':'text','visible':True}]
    if include_text:
        columns.append({'id':'original_text','title':'original_text','kind':'text','visible':True})
    columns += features
    if max_materialized_cells is not None and len(corpus.records)*len(columns) > max_materialized_cells:
        raise ContractError('Exchange exceeds caller-selected materialization budget')
    rows, lineage = [], []
    for record in corpus.records:
        rid = _row_id(record.record_id)
        values = {'record_id':record.record_id, 'input_state':record.status.value}
        if include_text:
            values['original_text'] = record.original_text
        state = None
        if representation is not None:
            item = by_id[record.record_id]
            if item.get('text_sha256') != record.text_sha256 or item.get('status') != record.status.value:
                raise ContractError('Representation text or input state differs')
            sparse, state = entries(item)
            if sparse is None:
                values.update({c['id']:None for c in features})
            else:
                numbers = [0]*width
                for i, value in sparse:
                    numbers[i] = value
                values.update({c['id']:numbers[i] for i,c in enumerate(features)})
        rows.append({'id':rid, 'values':values})
        lineage.append({'row_id':rid, 'record_id':record.record_id, 'input_state':record.status.value,
                        'text_sha256':record.text_sha256, 'feature_state':state})
    pin = {'corpus_sha256':corpus.corpus_sha256,
           'representation_sha256':representation['result_sha256'] if representation else None,
           'include_text':include_text, 'columns':columns, 'format':format}
    try:
        from pah_shared import (validate_snapshot, preview_matrix_transformations,
                                matrix_workbench_export, MATRIX_NULL_ENCODING_SCHEMA, TableContractError)
    except ImportError as exc:
        raise ContractError('Compatible local PAH_Shared matrix APIs required') from exc
    fingerprint = _json_digest(pin)
    snapshot = {'schema_version':'1.0','data_scope':'complete',
        'source':{'owner':'nlp_lab','artifact_id':'nlp-exchange:'+fingerprint,
                  'revision':'sha256:'+fingerprint},
        'columns':columns,'rows':rows,
        'capabilities':{'edit':False,'select':True,'export':True,'transform':True}}
    try:
        snapshot = validate_snapshot(snapshot)
        preview = preview_matrix_transformations(snapshot, [])
        exchange = matrix_workbench_export(snapshot, {'source':snapshot['source'],
            'working_source':preview['snapshot']['source'], 'operations':[],
            'column_ids':[c['id'] for c in columns], 'row_ids':None, 'format':format},
            value_encoding=MATRIX_NULL_ENCODING_SCHEMA)
    except TableContractError as exc:
        raise ContractError(f'Shared rejected NLP exchange: {exc}') from exc
    body = {'schema':SCHEMA, 'source':pin, 'lineage':lineage, 'exchange':exchange,
            'exchange_sha256':_json_digest(exchange), 'registered_with_ml_lab':False}
    bundle = {**body, 'result_sha256':_json_digest(body)}
    result = MLExchange(_json(bundle))
    result.verify()
    return result


def validate_exchange(bundle, *, corpus=None, representation=None):
    if (not isinstance(bundle, dict) or bundle.get('schema') != SCHEMA
            or bundle.get('result_sha256') != _json_digest({k:v for k,v in bundle.items() if k != 'result_sha256'})):
        raise ContractError('NLP/ML exchange checksum or schema mismatch')
    exchange = bundle.get('exchange')
    if bundle.get('exchange_sha256') != _json_digest(exchange):
        raise ContractError('Matrix exchange checksum mismatch')
    try:
        from pah_shared import MATRIX_EXPORT_SCHEMA
        if (not isinstance(exchange, dict) or exchange.get('schema') != MATRIX_EXPORT_SCHEMA
                or not isinstance(exchange.get('text'), str)
                or sha256(exchange['text'].encode('utf-8')).hexdigest() != exchange['manifest'].get('sha256')):
            raise ContractError('Shared exchange schema or text checksum mismatch')
        decoded = _decode_matrix_payload(exchange)
        source, lineage = bundle['source'], bundle['lineage']
        if ([r['id'] for r in decoded['rows']] != [r['row_id'] for r in lineage]
                or decoded['columns'] != source['columns']
                or len({r['record_id'] for r in lineage}) != len(lineage)):
            raise ContractError('Exchange row or column identities differ')
        for row, entry in zip(decoded['rows'], lineage):
            if (row['id'] != _row_id(entry['record_id'])
                    or row['values'].get('record_id') != entry['record_id']
                    or row['values'].get('input_state') != entry['input_state']):
                raise ContractError('Exchange lineage differs from typed rows')
        if corpus is not None:
            expected = build_ml_exchange(corpus, representation=representation,
                feature_labels=[c['title'].split('_', 2)[2] for c in source['columns']
                                if c['id'].startswith('nlp-feature:')],
                include_text=source['include_text'], format=source['format']).bundle()
            if expected != bundle:
                raise ContractError('Exchange differs from original corpus or representation')
        return decoded
    except (KeyError, TypeError, IndexError) as exc:
        raise ContractError('Invalid NLP/ML exchange structure') from exc


def verify_ml_decoder(exchange):
    """Check against the actual optional ML_Lab decoder without registration."""
    if not isinstance(exchange, MLExchange):
        raise ContractError('Expected MLExchange')
    expected = exchange.verify()
    try:
        from ml_lab.data import decode_working_matrix_export
        actual = decode_working_matrix_export(exchange.payload())
    except (ImportError, ValueError, TypeError, KeyError) as exc:
        raise ContractError(f'Local ML_Lab decoder unavailable or rejected exchange: {exc}') from exc
    if actual['rows'] != expected['rows'] or actual['columns'] != expected['columns']:
        raise ContractError('ML_Lab and Shared decoded different matrices')
    return actual


def import_ml_result(corpus, result):
    """Import a source-bound NLP/ML projection, including guarded/workbench wrappers."""
    if not isinstance(result, dict):
        raise ContractError('Expected source-bound ML result')
    chain = []
    while result.get('schema') in ('nlp-lab.experiment-run@1', 'nlp-lab.guarded-modeling@1',
                                    'nlp-lab.modeling-workbench@1', 'nlp-lab.combined-classification@1'):
        if result.get('result_sha256') != _json_digest({k:v for k,v in result.items() if k != 'result_sha256'}):
            raise ContractError('ML wrapper checksum mismatch')
        if 'corpus_sha256' in result and result['corpus_sha256'] != corpus.corpus_sha256:
            raise ContractError('ML wrapper belongs to another corpus')
        chain.append({'schema':result['schema'], 'result_sha256':result['result_sha256']})
        key = {'nlp-lab.modeling-workbench@1':'report',
               'nlp-lab.combined-classification@1':'classification'}.get(result['schema'], 'result')
        result = result.get(key)
        if not isinstance(result, dict):
            raise ContractError('Missing ML result in wrapper')
    prediction = import_ml_predictions(corpus, result)
    if not chain:
        return prediction
    kind = prediction['kind']
    field = 'cluster' if kind == 'cluster' else 'labels'
    rows = [{'record_id':r['record_id'], field:r[field]} for r in prediction['rows']]
    return build_evaluation_predictions(corpus, kind, rows,
        provenance={'wrappers':chain, 'prediction_sha256':prediction['result_sha256']})


def write_ml_exchange(exchange, path):
    """Write a new local bundle, refusing to overwrite an existing file."""
    if not isinstance(exchange, MLExchange):
        raise ContractError('Expected MLExchange')
    exchange.verify()
    with Path(path).open('xb') as stream:
        stream.write((exchange._json_data + '\n').encode('ascii'))


def read_ml_exchange(path, *, corpus=None, representation=None):
    """Read an explicitly selected local bundle and optionally replay its source."""
    from .experiment_archive import _parse
    bundle = _parse(Path(path).read_bytes())
    validate_exchange(bundle, corpus=corpus, representation=representation)
    return MLExchange(_json(bundle))
