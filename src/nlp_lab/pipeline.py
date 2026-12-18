"""NLP-02I: explicit, reproducible preprocessing pipelines over detached text views.

Offsets in stage outputs refer to the *stage input*, never silently to source
text after length-changing normalization. Source records are never modified.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .normalization import NormalizationConfig, normalize_text
from .tokenization import TokenizationConfig, tokenize_text
from .segmentation import SegmentationConfig, segment_text
from .morphology import MorphologyConfig, transform_tokens

PIPELINE_SCHEMA = 'nlp-lab.preprocessing-pipeline@1'
_CONFIGS = {
    'normalize': NormalizationConfig,
    'tokenize': TokenizationConfig,
    'segment': SegmentationConfig,
    'morphology': MorphologyConfig,
}


@dataclass(frozen=True)
class PipelineStep:
    name: str
    kind: str
    config: object

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ContractError('Pipeline step name must be nonempty')
        cls = _CONFIGS.get(self.kind)
        if cls is None or not isinstance(self.config, cls):
            raise ContractError('Unsupported step kind or incompatible configuration')


@dataclass(frozen=True)
class PipelineConfig:
    steps: tuple[PipelineStep, ...] = ()

    def __post_init__(self):
        if not isinstance(self.steps, tuple) or any(not isinstance(s, PipelineStep) for s in self.steps):
            raise ContractError('Pipeline steps must be a tuple of PipelineStep')
        names = [s.name for s in self.steps]
        if len(names) != len(set(names)):
            raise ContractError('Pipeline step names must be unique')


def _digest_text(value: str | None) -> str | None:
    return None if value is None else sha256(value.encode('utf-8')).hexdigest()


def _json_ready(value):
    if isinstance(value, tuple):
        return [_json_ready(v) for v in value]
    if isinstance(value, list):
        return [_json_ready(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    return value


def _step_spec(step: PipelineStep) -> dict:
    return {'name': step.name, 'kind': step.kind, 'config': _json_ready(asdict(step.config))}


def run_pipeline(corpus: TextCorpus, config: PipelineConfig) -> dict:
    """Run ordered steps, retaining per-record stage provenance.

    Tokenization/segmentation/morphology produce annotations on the current
    derived text. They do not rewrite text or feed tokens to subsequent steps.
    Missing source records retain their missing state and skip transformations.
    """
    if not isinstance(corpus, TextCorpus) or not isinstance(config, PipelineConfig):
        raise ContractError('Expected canonical TextCorpus and PipelineConfig')
    spec = [_step_spec(step) for step in config.steps]
    records = []
    for record in corpus.records:
        current = record.original_text
        stages = []
        source_aligned = True
        for step in config.steps:
            before = current
            before_hash = _digest_text(before)
            annotations = None
            if current is not None:
                if step.kind == 'normalize':
                    current = normalize_text(current, step.config)
                    if current != before:
                        # Even same-length changes invalidate exact original text slices.
                        source_aligned = False
                elif step.kind == 'tokenize':
                    annotations = tokenize_text(current, step.config)
                elif step.kind == 'segment':
                    annotations = segment_text(current, step.config)
                elif step.kind == 'morphology':
                    annotations = transform_tokens(current, step.config)
            stage = {
                'name': step.name, 'kind': step.kind,
                'input_text_sha256': before_hash,
                'output_text_sha256': _digest_text(current),
                'changed_text': before != current,
                'offset_reference': 'original_source' if source_aligned else 'derived_text',
                'annotations': annotations,
            }
            stage['stage_sha256'] = _json_digest(stage)
            stages.append(stage)
        records.append({
            'record_id': record.record_id,
            'source_status': record.status.value,
            'source_text_sha256': record.text_sha256,
            'derived_text': current,
            'derived_text_sha256': _digest_text(current),
            'source_aligned': source_aligned,
            'stages': stages,
        })
    result = {
        'schema': PIPELINE_SCHEMA,
        'corpus_sha256': corpus.corpus_sha256,
        'config': {'steps': spec},
        'config_sha256': _json_digest({'steps': spec}),
        'records': records,
    }
    result['result_sha256'] = _json_digest(result)
    return result
