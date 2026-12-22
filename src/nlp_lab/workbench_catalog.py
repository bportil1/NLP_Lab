"""NLP-owned workbench catalog in default display order."""
# Domain configuration, not a reusable navigation implementation.
WORKBENCHES = (
    ('corpus', 'Data & Corpus', 'Import and inspect text, selected matrix columns and document collections.', 'NLP-01'),
    ('preprocessing', 'Preprocessing', 'Clean text, tokenize, segment irregular descriptions and review boundaries.', 'NLP-02'),
    ('representation', 'Representation', 'Text statistics, vocabulary, sparse vectors and embeddings.', 'NLP-03'),
    ('linguistic', 'Linguistic Analysis', 'Linguistic structure, entities and source-linked annotations.', 'NLP-04'),
    ('procedural', 'Procedural Analysis', 'Extract, normalize and review actions; analyze documented sequences.', 'NLP-07'),
    ('semantic', 'Semantic Analysis', 'Compare descriptions, actions and procedures; retrieve related text.', 'NLP-08'),
    ('modeling', 'Modeling', 'Topics, clustering, classification and associated dataset variables.', 'NLP-05 / NLP-06'),
    ('experiments', 'Experiments', 'Evaluate methods, reference annotations and reproducible pipelines.', 'NLP-09'),
)
