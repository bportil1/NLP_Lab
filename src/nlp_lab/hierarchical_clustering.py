"""NLP-06D: source-linked agglomerative text and procedure trees."""
from .contracts import ContractError, _json_digest
from .ml_clustering import _owner, prepare_clustering_input, ClusteringOptions
from .procedure_clustering import prepare_action_clustering


def build_cluster_tree(corpus, vectors, options, *, linkage='ward'):
    """Fit the ML_Lab agglomerative estimator and retain its full merge tree."""
    if not isinstance(options, ClusteringOptions) or options.estimator_id != 'agglomerative':
        raise ContractError('Choose the agglomerative estimator')
    if options.scaling != 'none':
        raise ContractError('Tree projection requires explicit unscaled input')
    if linkage not in ('ward', 'complete', 'average', 'single'):
        raise ContractError('Unsupported linkage')
    prepared = prepare_clustering_input(corpus, vectors, options)
    if len(prepared['rows']) < 2:
        raise ContractError('At least two retained records required')
    _, get_spec, _, _ = _owner()
    import numpy as np
    X = np.zeros((len(prepared['rows']), prepared['width']))
    for i, row in enumerate(prepared['rows']):
        for j, value in row['entries']:
            X[i, j] = value
    model = get_spec('agglomerative').factory(options.random_state)
    model.set_params(n_clusters=None, distance_threshold=0, compute_full_tree=True,
                     compute_distances=True, linkage=linkage)
    try:
        model.fit(X)
    except ValueError as exc:
        raise ContractError(f'Local hierarchical clustering failed: {exc}') from exc
    leaves = [r['record_id'] for r in prepared['rows']]
    n = len(leaves)
    nodes = [{'id': i, 'record_id': rid, 'children': [], 'size': 1, 'distance': 0.0}
             for i, rid in enumerate(leaves)]
    for i, (children, distance) in enumerate(zip(model.children_, model.distances_)):
        a, b = map(int, children)
        nodes.append({'id': n+i, 'record_id': None, 'children': [a, b],
                      'size': nodes[a]['size'] + nodes[b]['size'], 'distance': float(distance)})
    body = {'schema': 'nlp-lab.cluster-tree@1', 'corpus_sha256': corpus.corpus_sha256,
            'representation_sha256': vectors['result_sha256'], 'linkage': linkage,
            'leaves': leaves, 'nodes': nodes, 'root': len(nodes)-1, 'excluded': prepared['excluded']}
    return {**body, 'result_sha256': _json_digest(body)}


def cut_cluster_tree(tree, *, clusters):
    """Cut by merge count; cluster IDs are tree node IDs."""
    if (not isinstance(tree, dict) or tree.get('schema') != 'nlp-lab.cluster-tree@1'
            or tree.get('result_sha256') != _json_digest({k:v for k,v in tree.items() if k != 'result_sha256'})):
        raise ContractError('Invalid cluster tree checksum')
    n = len(tree['leaves'])
    if type(clusters) is not int or not 1 <= clusters <= n:
        raise ContractError('Cluster count must be between one and leaf count')
    nodes = tree['nodes']
    if len(nodes) != 2*n-1:
        raise ContractError('Invalid tree size')
    frontier = set(range(n))
    for i, node in enumerate(nodes):
        if node['id'] != i:
            raise ContractError('Invalid node identity')
        if i < n:
            if node['record_id'] != tree['leaves'][i] or node['children'] or node['size'] != 1:
                raise ContractError('Invalid leaf')
        else:
            children = node['children']
            if len(children) != 2 or len(set(children)) != 2 or not set(children) <= frontier:
                raise ContractError('Invalid merge')
            a, b = children
            if node['size'] != nodes[a]['size'] + nodes[b]['size']:
                raise ContractError('Invalid subtree size')
            frontier.difference_update(children)
            frontier.add(i)
    if frontier != {tree['root']}:
        raise ContractError('Invalid root')
    frontier = set(range(n))
    for i in range(n, 2*n-clusters):
        frontier.difference_update(nodes[i]['children'])
        frontier.add(i)
    assignments = {}
    for root in sorted(frontier):
        pending = [root]
        while pending:
            node = nodes[pending.pop()]
            if node['children']:
                pending.extend(node['children'])
            else:
                assignments[node['record_id']] = root
    return {'tree_sha256': tree['result_sha256'], 'clusters': clusters,
            'assignments': [{'record_id': rid, 'cluster': assignments[rid]} for rid in tree['leaves']]}


def build_procedure_cluster_tree(corpus, procedural, options, *, linkage='ward'):
    projected, vectors, links = prepare_action_clustering(corpus, procedural, unit='procedure')
    tree = build_cluster_tree(projected, vectors, options, linkage=linkage)
    return {'source_corpus_sha256': corpus.corpus_sha256,
            'procedural_sha256': procedural['result_sha256'], 'links': links, 'tree': tree}
