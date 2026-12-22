"""NLP-09H: controlled, local text preprocessing and representation comparisons."""
from dataclasses import asdict, fields

from .classification_targets import TargetDecision, build_target_annotations
from .contracts import ContractError, NativeTextRef, _id, _json_digest
from .corpus import TextCorpus, TextRecord
from .count_vectorization import CountVectorizerConfig, fit_count_vectorizer, transform_count_corpus
from .experiments import runtime_snapshot
from .ml_supervised import SupervisedOptions, run_ml_supervised
from .modeling_workbench import validate_modeling_configuration
from .morphology import MorphologyConfig, transform_tokens
from .normalization import NormalizationConfig, normalize_text
from .tfidf import TfidfConfig, fit_tfidf, transform_tfidf


def _config(cls, value):
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(cls)}:
        raise ContractError(f'Invalid {cls.__name__} options')
    try:
        return cls(**value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f'Invalid {cls.__name__}: {exc}') from exc


def parse_variant(value):
    if (not isinstance(value, dict) or set(value) != {
            'name', 'normalization', 'morphology', 'representation', 'vectorizer'}):
        raise ContractError('Invalid comparison variant fields')
    _id(value['name'], 'variant name')
    if value['representation'] not in ('count', 'tfidf'):
        raise ContractError('Choose count or tfidf representation')
    normal = _config(NormalizationConfig, value['normalization'])
    morph = None
    if value['morphology'] is not None:
        raw = value['morphology']
        if not isinstance(raw, dict):
            raise ContractError('Invalid morphology options')
        raw = dict(raw)
        for key in ('lemmas', 'stop_words'):
            if key in raw:
                if not isinstance(raw[key], list):
                    raise ContractError('Morphology lists must be arrays')
                if key == 'lemmas':
                    if any(not isinstance(v, list) or len(v) != 2 for v in raw[key]):
                        raise ContractError('Lemma entries must be pairs')
                    raw[key] = tuple(tuple(v) for v in raw[key])
                else:
                    raw[key] = tuple(raw[key])
        morph = _config(MorphologyConfig, raw)
    vector = _config(CountVectorizerConfig if value['representation'] == 'count' else TfidfConfig,
                     value['vectorizer'])
    return normal, morph, vector


def _project(corpus, name, normal, morph):
    records, links = [], []
    for record in corpus.records:
        ref = NativeTextRef('nlp-comparison', corpus.corpus_sha256, record.record_id)
        if record.original_text is None:
            derived = TextRecord(ref, record.status, None)
        else:
            text = normalize_text(record.original_text, normal)
            if morph is not None:
                text = ' '.join(t['derived'] for t in transform_tokens(text, morph))
            derived = TextRecord.from_text(ref, text)
        records.append(derived)
        links.append({'record_id': record.record_id, 'derived_id': derived.record_id,
                      'source_text_sha256': record.text_sha256, 'derived_text_sha256': derived.text_sha256})
    return TextCorpus.create('comparison-' + name, records), links


def run_comparative_experiment(corpus, modeling_config, variants):
    """Fit each vocabulary on the same training records and evaluate the fixed holdout.

    ML_Lab owns estimator search. Its internal CV operates on already fitted
    training vectors, so CV scores are not nested preprocessing estimates.
    """
    task, options, _, predictors, _, _, spec, decisions, _ = validate_modeling_configuration(
        corpus, None, modeling_config)
    if task != 'classification' or predictors is not None or spec.mode != 'single':
        raise ContractError('Comparisons require text-only single-label classification')
    if not isinstance(variants, list) or len(variants) < 2:
        raise ContractError('Provide at least two comparison variants')
    parsed = [parse_variant(v) for v in variants]
    if len({v['name'] for v in variants}) != len(variants):
        raise ContractError('Variant names must be unique')
    results = []
    for variant, (normal, morph, vector) in zip(variants, parsed):
        projected, links = _project(corpus, variant['name'], normal, morph)
        ids = {link['record_id']: link['derived_id'] for link in links}
        by_id = {r.record_id:r for r in projected.records}
        train = TextCorpus.create('comparison-training-' + variant['name'],
                                  [by_id[ids[rid]] for rid in options.train_ids])
        if variant['representation'] == 'count':
            model = fit_count_vectorizer(train, vector)
            vectors = transform_count_corpus(projected, model)
        else:
            model = fit_tfidf(train, vector)
            vectors = transform_tfidf(projected, model)
        if vectors['shape'][1] == 0:
            raise ContractError(f"{variant['name']}: empty training vocabulary")
        mapped = tuple(TargetDecision(ids[d.record_id], d.labels, d.reviewer, d.note) for d in decisions)
        annotations = build_target_annotations(projected, spec, mapped)
        split = SupervisedOptions(**{**asdict(options),
            'train_ids': tuple(ids[r] for r in options.train_ids),
            'test_ids': tuple(ids[r] for r in options.test_ids)})
        result = run_ml_supervised(projected, vectors, annotations, spec, mapped, split,
                                   parameter_grid=modeling_config['parameter_grid'])
        reverse = {v:k for k,v in ids.items()}
        predictions = [{'record_id':reverse[p['record_id']], 'label':p['label']}
                       for p in result['test_predictions']]
        test_ids = set(split.test_ids)
        selected = set(split.train_ids + split.test_ids)
        unknown = sum(r.get('unknown_token_count') or 0 for r in vectors['rows'] if r['record_id'] in selected)
        results.append({'name': variant['name'], 'variant_sha256': _json_digest(variant),
                        'projected_corpus_sha256': projected.corpus_sha256,
                        'training_corpus_sha256': train.corpus_sha256, 'model': model,
                        'vectors_sha256': vectors['result_sha256'], 'feature_count': vectors['shape'][1],
                        'selected_unknown_tokens': unknown,
                        'test_unknown_tokens': sum(r.get('unknown_token_count') or 0 for r in vectors['rows']
                                                   if r['record_id'] in test_ids),
                        'links': links,
                        'metrics': result['metrics'], 'predictions': predictions,
                        'classification': result})
    baseline = results[0]
    deltas = []
    for item in results:
        deltas.append({'name': item['name'], 'metrics': {
            k: v - baseline['metrics'][k] for k,v in item['metrics'].items()
            if type(v) in (int, float) and type(baseline['metrics'].get(k)) in (int, float)}})
    body = {'schema': 'nlp-lab.comparative-experiment@1', 'corpus_sha256': corpus.corpus_sha256,
            'modeling_config': modeling_config, 'variants': variants, 'runtime': runtime_snapshot(),
            'baseline': baseline['name'], 'results': results, 'deltas_from_baseline': deltas,
            'limitations': ['Training vocabulary and IDF are fitted on the training split only.',
                            'ML_Lab internal CV uses vectors fitted on the full training split.',
                            'Holdout differences are descriptive; no automatic winner is selected.']}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_comparative_experiment(report, corpus, modeling_config, variants):
    """Full validation reruns local model fitting explicitly."""
    if report != run_comparative_experiment(corpus, modeling_config, variants):
        raise ContractError('Comparative experiment differs from replay')
    return report
