"""NLP-06K: conditional probabilities of recorded action transitions."""
from .action_sequences import SequenceConfig, reconstruct_action_sequences
from .action_transitions import TransitionOptions, build_action_transitions
from .contracts import ContractError, _json_digest


def conditional_transitions(corpus, procedural, *, sequence_config=SequenceConfig(), basis='records'):
    """Compute record incidence or outgoing edge distributions.

    Record incidence includes terminal source actions in the denominator.
    Branching makes record probabilities nonexclusive. Outgoing distributions
    normalize observed action-edge occurrences and sum to one for active rows.
    """
    if basis not in ('records', 'outgoing'):
        raise ContractError('basis must be records or outgoing')
    transitions = build_action_transitions(corpus, procedural, sequence_config=sequence_config,
        options=TransitionOptions('records' if basis == 'records' else 'occurrences'))
    sequences = reconstruct_action_sequences(corpus, procedural, sequence_config)
    eligible = set(transitions['eligible'])
    source = {r['record_id']: r for r in procedural['records']}
    denominators = {label: 0 for label in transitions['labels']}
    if basis == 'records':
        for row in sequences['records']:
            if row['record_id'] not in eligible:
                continue
            actions = {a['id'] for a in row['actions']}
            labels = {a['canonical_id'] for a in source[row['record_id']]['actions']
                      if a['id'] in actions and a['canonical_id'] in denominators}
            for label in labels:
                denominators[label] += 1
    else:
        for edge in transitions['network']['edges']:
            denominators[edge['source']] += edge['count']
    edges = [{**edge, 'denominator': denominators[edge['source']],
              'probability': edge['count'] / denominators[edge['source']]}
             for edge in transitions['network']['edges']]
    index = {label:i for i,label in enumerate(transitions['labels'])}
    body = {'schema': 'nlp-lab.conditional-transitions@1', 'corpus_sha256': corpus.corpus_sha256,
            'transition_sha256': transitions['result_sha256'], 'basis': basis,
            'labels': transitions['labels'], 'denominators': denominators,
            'entries': [[index[e['source']], index[e['target']], e['probability']] for e in edges],
            'network': {'nodes': transitions['network']['nodes'], 'edges': edges},
            'eligible': transitions['eligible'], 'excluded': transitions['excluded']}
    return {**body, 'result_sha256': _json_digest(body)}


def validate_conditional_transitions(result, corpus, procedural, **settings):
    if result != conditional_transitions(corpus, procedural, **settings):
        raise ContractError('Conditional transitions differ from source or settings')
    return result
