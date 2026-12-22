"""NLP-owned state projection for the Shared Lab Workflow Rail.

Workbench navigation is freely selectable. Readiness describes the current
input and exposed native panel, never a completed scientific operation.
"""
from . import __version__

# UI support is distinct from the existence of headless scientific APIs.
PANEL_REQUIREMENTS = {
    'corpus':'navigation',
    'linguistic':'corpus',
    'procedural':'corpus',
    'modeling':'corpus',
    'experiments':'navigation',
}


def workflow_projection(workbenches, *, corpus_sha256=None, matrix_open=False):
    steps = []
    for key, label, description, sprint in workbenches:
        requirement = PANEL_REQUIREMENTS.get(key)
        if requirement is None:
            status, indicator = 'Panel planned', 'missing_capability'
            detail = 'Native workbench panel is not exposed yet.'
        elif requirement == 'corpus' and corpus_sha256 is None:
            status, indicator = 'Corpus required', 'blocked'
            detail = 'Open a corpus explicitly before running analysis.'
        else:
            status, indicator = 'Available', 'ready'
            detail = ('Open or inspect an explicitly selected corpus.' if key == 'corpus' else
                      'Select an operation and run it explicitly.')
        steps.append({'id':key, 'label':label, 'provider':'NLP_Lab', 'status':status,
                      'indicator':indicator, 'complete':False,
                      'tooltip':f'{label} · {status}. {detail} {description}',
                      'sprint':sprint})
    return {'schema':'nlp-lab.workflow-rail@1', 'version':__version__,
            'corpus_sha256':corpus_sha256, 'matrix_open':bool(matrix_open),
            'steps':steps}
