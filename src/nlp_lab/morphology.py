"""NLP-02F: opt-in, deterministic token morphology and stop-word views.

English suffix stemming is intentionally conservative and heuristic, NOT Porter.
Lemmas are explicit caller-owned dictionaries; no silent language inference.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from hashlib import sha256
from .contracts import ContractError, _json_digest
from .corpus import TextCorpus
from .tokenization import TokenizationConfig, tokenize_text

MORPHOLOGY_SCHEMA = 'nlp-lab.morphology@1'

@dataclass(frozen=True)
class MorphologyConfig:
    mode: str = 'identity'  # identity | english_suffix | dictionary
    lemmas: tuple[tuple[str, str], ...] = ()
    stop_words: tuple[str, ...] = ()
    casefold_lookup: bool = True
    stop_word_policy: str = 'mark'  # mark | exclude

    def __post_init__(self):
        if self.mode not in ('identity', 'english_suffix', 'dictionary'):
            raise ContractError('Invalid morphology mode')
        if self.stop_word_policy not in ('mark', 'exclude'):
            raise ContractError('Invalid stop-word policy')
        if type(self.casefold_lookup) is not bool:
            raise ContractError('casefold_lookup must be boolean')
        if not isinstance(self.lemmas, tuple) or not isinstance(self.stop_words, tuple):
            raise ContractError('Dictionary and stop words must be tuples')
        if any(not isinstance(k, str) or not k or not isinstance(v, str) or not v for k,v in self.lemmas):
            raise ContractError('Lemma entries must be nonempty string pairs')
        if any(not isinstance(w, str) or not w for w in self.stop_words):
            raise ContractError('Stop words must be nonempty strings')
        keys = [k.casefold() if self.casefold_lookup else k for k,_ in self.lemmas]
        if len(set(keys)) != len(keys):
            raise ContractError('Ambiguous duplicate lemma keys')


def _stem_english(token: str) -> str:
    # Deliberately modest suffix heuristic. Avoid pretending this is linguistic lemmatization.
    low = token.casefold()
    if not low.isascii() or not low.isalpha():
        return low
    if len(low) > 5 and low.endswith('ies'):
        return low[:-3] + 'y'
    if len(low) > 5 and low.endswith('ing'):
        return low[:-3]
    if len(low) > 4 and low.endswith('ed'):
        return low[:-2]
    if len(low) > 4 and low.endswith('s') and not low.endswith(('ss','us','is')):
        return low[:-1]
    return low


def transform_tokens(text: str, config: MorphologyConfig = MorphologyConfig()) -> list[dict]:
    """Derived word-token view, always retaining exact original offsets and text."""
    if not isinstance(text, str) or not isinstance(config, MorphologyConfig):
        raise ContractError('Expected text and MorphologyConfig')
    lookup = (lambda x: x.casefold()) if config.casefold_lookup else (lambda x: x)
    dictionary = {lookup(k):v for k,v in config.lemmas}
    stop = {lookup(w) for w in config.stop_words}
    result = []
    for token in tokenize_text(text, TokenizationConfig(level='word')):
        original = token['text']; key = lookup(original)
        if config.mode == 'dictionary':
            derived = dictionary.get(key, original)
        elif config.mode == 'english_suffix':
            derived = _stem_english(original)
        else:
            derived = original
        is_stop = key in stop
        if is_stop and config.stop_word_policy == 'exclude':
            continue
        result.append({**token, 'derived':derived, 'is_stop_word':is_stop})
    return result


def transform_corpus(corpus: TextCorpus, config: MorphologyConfig = MorphologyConfig()) -> dict:
    if not isinstance(corpus, TextCorpus) or not isinstance(config, MorphologyConfig):
        raise ContractError('Expected TextCorpus and MorphologyConfig')
    records=[]
    for record in corpus.records:
        tokens=[] if record.original_text is None else transform_tokens(record.original_text,config)
        for token in tokens:
            span=record.span(token['start'],token['end'])
            assert record.extract(span)==token['text']
        records.append({'record_id':record.record_id,'source_status':record.status.value,
                        'source_text_sha256':record.text_sha256,'tokens':tokens})
    config_data={'mode':config.mode,'lemmas':[[k,v] for k,v in config.lemmas],
                 'stop_words':list(config.stop_words),'casefold_lookup':config.casefold_lookup,
                 'stop_word_policy':config.stop_word_policy}
    result={'schema':MORPHOLOGY_SCHEMA,'corpus_sha256':corpus.corpus_sha256,
            'config':config_data,'config_sha256':_json_digest(config_data),'records':records}
    result['result_sha256']=_json_digest(result)
    return result
