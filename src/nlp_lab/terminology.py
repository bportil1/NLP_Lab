"""NLP-02G: explicit, local terminology and abbreviation dictionaries.

No automatic ontology, language, or domain inference. Source text is immutable.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
from .contracts import ContractError, _json_digest
from .corpus import TextCorpus

TERMINOLOGY_SCHEMA = 'nlp-lab.terminology@1'

@dataclass(frozen=True)
class TermEntry:
    surface: str
    canonical: str
    category: str = 'term'  # term | abbreviation
    domain: str = ''

    def __post_init__(self):
        if not all(isinstance(v,str) for v in (self.surface,self.canonical,self.category,self.domain)):
            raise ContractError('Term entry fields must be strings')
        if not self.surface.strip() or not self.canonical.strip():
            raise ContractError('Term surface and canonical form must be nonblank')
        if self.category not in ('term','abbreviation'):
            raise ContractError('Term category must be term or abbreviation')
        if self.domain and not self.domain.strip():
            raise ContractError('Domain must not be whitespace-only')

@dataclass(frozen=True)
class TerminologyConfig:
    entries: tuple[TermEntry,...] = ()
    case_sensitive: bool = False
    whole_word: bool = True

    def __post_init__(self):
        if not isinstance(self.entries,tuple) or any(not isinstance(e,TermEntry) for e in self.entries):
            raise ContractError('entries must be a tuple of TermEntry')
        if type(self.case_sensitive) is not bool or type(self.whole_word) is not bool:
            raise ContractError('Terminology flags must be boolean')
        seen=set()
        for e in self.entries:
            key=e.surface if self.case_sensitive else e.surface.casefold()
            if key in seen:
                raise ContractError('Duplicate or ambiguous terminology surface: '+e.surface)
            seen.add(key)

def _pattern(surface: str, whole_word: bool) -> str:
    # Whitespace in caller-provided multiword terms matches any positive run of whitespace.
    pattern=r'\s+'.join(re.escape(s) for s in re.split(r'\s+',surface.strip()))
    if whole_word:
        if surface[0].isalnum() or surface[0]=='_': pattern=r'(?<!\w)'+pattern
        if surface[-1].isalnum() or surface[-1]=='_': pattern+=r'(?!\w)'
    return pattern

def annotate_terms(text: str, config: TerminologyConfig = TerminologyConfig()) -> list[dict]:
    """Nonoverlapping, longest-match-first source annotations; exact codepoint offsets."""
    if not isinstance(text,str) or not isinstance(config,TerminologyConfig):
        raise ContractError('Expected text and TerminologyConfig')
    flags=0 if config.case_sensitive else re.IGNORECASE
    candidates=[]
    for index,entry in enumerate(config.entries):
        for match in re.finditer(_pattern(entry.surface,config.whole_word),text,flags):
            candidates.append((match.start(),match.end(),index,entry))
    # Earlier offset first, longest match at that offset, dictionary order as final tie break.
    candidates.sort(key=lambda m:(m[0],-(m[1]-m[0]),m[2]))
    selected=[]; cursor=0
    for start,end,index,entry in candidates:
        if start<cursor:continue
        selected.append({'index':len(selected),'start':start,'end':end,'text':text[start:end],
                         'canonical':entry.canonical,'category':entry.category,'domain':entry.domain,
                         'entry_index':index})
        cursor=end
    return selected

def annotate_corpus(corpus: TextCorpus, config: TerminologyConfig = TerminologyConfig()) -> dict:
    if not isinstance(corpus,TextCorpus) or not isinstance(config,TerminologyConfig):
        raise ContractError('Expected TextCorpus and TerminologyConfig')
    records=[]
    for record in corpus.records:
        annotations=[] if record.original_text is None else annotate_terms(record.original_text,config)
        for item in annotations:
            assert record.extract(record.span(item['start'],item['end']))==item['text']
        records.append({'record_id':record.record_id,'source_status':record.status.value,
                        'source_text_sha256':record.text_sha256,'annotations':annotations})
    settings={'entries':[{'surface':e.surface,'canonical':e.canonical,'category':e.category,'domain':e.domain}
                         for e in config.entries], 'case_sensitive':config.case_sensitive,
              'whole_word':config.whole_word}
    result={'schema':TERMINOLOGY_SCHEMA,'corpus_sha256':corpus.corpus_sha256,
            'config':settings,'config_sha256':_json_digest(settings),'records':records}
    result['result_sha256']=_json_digest(result)
    return result
