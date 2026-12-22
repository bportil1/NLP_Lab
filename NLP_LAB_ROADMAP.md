# NLP_Lab — Patch Roadmap

Approved December 16, 2026. Independent repository; current-work priority within the PAH ecosystem. This repository roadmap implements the NLP direction in the Universal Roadmap, not a replacement for it. Computation Lab is the shared composition of scientific applications, not an additional NLP engine. The separate Code Analyzer/ATLAS sprint collection, suspended Unified Analysis and deferred PAH setup repairs are outside this scope.

## Standing requirements

- PAH_Shared owns canonical reusable objects; NLP_Lab owns NLP-specific scientific functionality. PAH consumes shared objects and manages application lifecycle. Reuse compatible ML_Lab algorithms; do not create a circular required GUI dependency.
- Native standalone operation is required. Future HML and LLM_Lab are optional; missing shared or provider functionality must be diagnosed rather than silently substituted. Audit actual interfaces before claiming compatibility or implementing adapters.
- Preserve original text, stable record/column identities, source revision, character spans, transformation provenance and explicit missing/empty/failed/ambiguous states. Rejoin by stable identities, never row position alone. Preserve selection and column ordering in explicitly materialized artifacts; represent one-to-many action records separately.
- Support all current research aims: recurring terminology, semantic grouping, attribute extraction, quantitative predictors, and relationships with associated variables. Procedural data can contain multiple actions with inconsistent punctuation, delimiters, clauses and ordering. Never assume every comma splits an action or that mention order proves execution order. Retain repeated, conditional, attempted, planned, negated and unsuccessful actions; permit human review and user-defined/empirically derived taxonomies.
- No arbitrary dataset, vocabulary, record or sequence ceilings. Use sparse/file-backed/chunked representations where warranted; retain integrity and resource diagnostics. No silent truncation or automatic backend fallback.
- Non-destructive exploration, explicit artifact materialization; reproducible transformations, leakage prevention and appropriate scientific validation. Distinguish deterministic matches, predictions and unverified model interpretations; association is not causality.
- Local/private operation by default. No unauthorized external communication, acquisition, installation, hardware discovery or benchmarking. Optional providers and CPU/GPU choices require explicit configuration; preserve CPU-only operation. No external services required by the foundation.
- Every patch includes targeted tests and updates the progress ledger; distinguish implementation delivered, local validation, actual installation and live/scientific acceptance. Documentation is maintained at repository root; no licensing decision is introduced here.

The following 127 patch identifiers preserve the approved phase order (the earlier summary count of 122 was an arithmetic error). Testing, interoperability contracts and evaluation begin at foundation, rather than waiting for the closing phases. Consolidation requires explicit mapping of every covered patch ID and acceptance criterion; it must not drop scope. Prioritize the first complete text-column and procedural-feature round trip without requiring completion of unrelated future applications or deferred PAH infrastructure.

## Phase 0 — Foundation and architecture

- [x] **NLP-00A** — Repository initialization, package structure, Git exclusions, roadmap and progress ledger
- [x] **NLP-00B** — Existing ecosystem capability audit and scientific functionality ownership (actual ML_Lab 0.32.0 / PAH_Shared 0.4.1 snapshots audited; targeted matrix tests passed; installed interoperability remains open; see [capability audit](NLP_LAB_CAPABILITY_AUDIT.md))
- [x] **NLP-00C** — Shared data, artifact and provider contracts (NLP-specific boundary implementation; full decoding, corpus and runtime integration pending)
- [x] **NLP-00D** — Native application interface foundation using PAH_Shared objects (standalone read-only shell; LCF-01 rail/table reuse; no analytical engines or hosted acceptance yet)
- [x] **NLP-00E** — Local execution, dependency management and external communication restrictions (canonical Shared policy guards, explicit local diagnostics; actual provider-specific enforcement and hosted acceptance pending)

## Phase 1 — Data ingestion and corpus management

- [x] **NLP-01A** — Canonical text and corpus objects (immutable native/matrix records, original input states, source spans and ordered corpus pins; ingestion and transfer pending)
- [x] **NLP-01B** — CSV, TSV, JSON, plain-text and compatible matrix ingestion (explicit local APIs; original-text and revision pins; actual Shared full-export decoding; UI, transfer and persistence pending)
- [x] **NLP-01C** — PAH_Shared matrix integration and text-column selection (actual Shared full-export profile/inspector, ordered revision-bound text proposals and corpus materialization; live UI/transfer acceptance pending)
- [x] **NLP-01D** — ML_Lab data import and explicit artifact transfer (actual local owner replay, pinned Shared envelope, explicit optional ML owner publication with lineage and portable reopening; reverse transfer/hosted session integration pending)
- [x] **NLP-01E** — Document grouping, record identities and associated metadata (immutable ordered partitions, explicit typed associated column projection and caller-declared native context; source identities and text preserved; UI/persistence pending)
- [x] **NLP-01F** — Corpus inspection, text profiling and missing-value analysis (headless exact-state and Unicode statistics, source/row/document and metadata coverage, revision-pinned paged inspection; UI pending)
- [x] **NLP-01G** — Non-destructive corpus manipulation and export (ordered source-bound native/matrix projections, literal and metadata filters, exact replay, JSON/CSV/TSV record bundles with provenance; UI and reverse ML feature transfer pending)
- [x] **NLP-01H** — Initial standalone data and corpus workbench

## Phase 2 — Text preprocessing and segmentation

- [x] **NLP-02A** — Configurable text cleaning and normalization
- [x] **NLP-02B** — Word, sentence and paragraph tokenization
- [x] **NLP-02C** — Configurable delimiter and regular-expression segmentation
- [x] **NLP-02D** — Linguistic clause and action-boundary segmentation (explicit separators and opt-in verb-led conjunction candidates; heuristic, headless)
- [x] **NLP-02E** — Context-sensitive segmentation of irregularly formatted descriptions (opt-in quote/bracket/escape-aware candidates; headless)
- [x] **NLP-02F** — Stemming, lemmatization and stop-word management
- [x] **NLP-02G** — Custom terminology, abbreviations and domain dictionaries
- [x] **NLP-02H** — Segmentation inspection, manual correction and batch review
- [x] **NLP-02I** — Reusable preprocessing pipelines and transformation provenance

## Phase 3 — Text statistics and numerical representations

- [x] **NLP-03A** — Descriptive text statistics and lexical profiling
- [x] **NLP-03B** — Vocabulary construction and frequency analysis
- [x] **NLP-03C** — Word and character n-gram extraction
- [x] **NLP-03D** — Bag-of-words and count vectorization
- [x] **NLP-03E** — TF-IDF vectorization
- [x] **NLP-03F** — Sparse and dense representation contracts
- [x] **NLP-03G** — Fitted vocabulary persistence and reusable transformations
- [x] **NLP-03H** — Local word, sentence and document embedding providers
- [x] **NLP-03I** — Representation inspection and comparative visualization
- [x] **NLP-03J** — Source-bound feature export and read-only ML_Lab decoder reintegration (typed Shared matrix, exact source-row joins, local portable bundle; owner registration/activation and graphical transfer pending)

## Phase 4 — Linguistic analysis

- [x] **NLP-04A** — Replaceable local linguistic provider contracts, explicit registry, version-pinned request/result schemas and original-source-span validation (no installed linguistic model yet)
- [x] **NLP-04B** — Offline, conservative English rule/lexicon UPOS tagging via NLP-04A providers; explicit custom vocabulary, original Unicode spans, unknown X (not a trained POS model)
- [x] **NLP-04C** — Explicit local provider-based dependency parsing; conservative English candidate trees, source-bound UPOS nodes and validated rooted acyclic per-sentence graphs (not trained syntactic parsing)
- [x] **NLP-04D** — Offline heuristic S/NP/PP/VP phrase candidates from the pinned NLP-04C parser; original-source spans, explicit nearest-parent containment, preserved token dependency edges, strict structural validation (not a trained constituency model)
- [x] **NLP-04E** — Explicit offline NER provider with literal general-name gazetteers and structurally checked date/time/USD/percentage candidates, original-source offsets, missingness and pinned provenance (not a statistical NER model)
- [x] **NLP-04F** — Custom domain-specific entity recognition (caller-defined typed aliases, canonical identities and opt-in prefix/number code rules; offline candidate provider, source-bound annotations; headless and without trained inference)
- [x] **NLP-04G** — Offline, version-pinned English lexical cue recognition for negation, modality, conditional and temporal/contextual expressions, with caller-defined cue extensions and source-aligned candidates (no inferred scope or truth evaluation)
- [x] **NLP-04H** — Read-only local linguistic candidate graphs (POS, dependencies, phrases, NER and context) projected onto PAH_Shared graph-view@1 with explicit record selection and graph workbench controls; node metadata retains original source offsets (interactive annotation editing remains NLP-04I)
- [x] **NLP-04I** — Bidirectional source/Shared graph navigation, explicit node/relation review decisions, optional Unicode-span/label correction proposals, source-revision-pinned JSON review export; original candidate graphs and records remain unchanged (no automatic persistence or corpus-wide batch review)

## Phase 5 — Procedural analysis and information extraction

Primary current-research milestone.

- [x] **NLP-07A** — Canonical source-bound actions, typed source evidence slots and explicit relationships; independent semantic facets, complete missing/empty record coverage, validation and provenance (no extraction or automatic ordering)
- [x] **NLP-07B** — Explicit-vocabulary, local action candidates from NLP-02E quote/bracket-aware semicolon/newline/conjunction segmentation plus opt-in verb-led comma boundaries, list labels, source-aligned unmatched trace, strict-context option and deterministic NLP-07A artifacts (headless; no inferred execution order, truth, object extraction or context scope)
- [x] **NLP-07C** — Source-bound candidate object/target arguments using explicit per-verb rules, with ambiguous phrases retained for review
- [x] **NLP-07D** — Explicit cue-based parameter, quantity, condition and outcome candidates with source spans and review diagnostics
- [x] **NLP-07E** — Source-linked candidate execution facets for performed, attempted, planned, negated and unsuccessful actions
- [x] **NLP-07F** — Explicit action terminology aliases, canonical IDs and ambiguity inspection
- [x] **NLP-07G** — Explicit concept-weighted candidate links and groups with context and state gates
- [x] **NLP-07H** — Explicit flat action taxonomies and evidence-bound empirical category proposals with approval
- [x] **NLP-07I** — Versioned hierarchical action vocabularies, validated revisions and source-bound rollups
- [x] **NLP-07J** — Explicit source-bound action merges, splits and corrections with review ledger
- [x] **NLP-07K** — Source-bound batch review, portable correction rules and explicit proposal approvals
- [x] **NLP-07L** — Recorded precedence projection, partial-order layers and cycle diagnostics
- [x] **NLP-07M** — Recorded conditional, repeated, unordered, concurrent and alternative structures with ambiguity diagnostics
- [x] **NLP-07N** — Source-bound sparse action presence and frequency matrices with uncertainty policies
- [x] **NLP-07O** — Source-bound action, parameter, argument and relation tables with explicit links
- [x] **NLP-07P** — Source-bound procedural feature integration into ML_Lab (typed exchange; owner registration remains explicit)
- [x] **NLP-07Q** — Integrated local procedural workbench, review, inspection and explicit exports (live browser acceptance pending)

## Phase 6 — Similarity and semantic analysis

- [ ] **NLP-08A** — Lexical similarity and string-distance methods
- [ ] **NLP-08B** — Vector-based document similarity
- [ ] **NLP-08C** — Semantic similarity using local embedding providers
- [ ] **NLP-08D** — Action similarity and terminology equivalence analysis
- [ ] **NLP-08E** — Ordered and unordered procedure similarity
- [ ] **NLP-08F** — Sequence alignment and procedural distance metrics
- [ ] **NLP-08G** — Similarity matrices and relationship networks
- [ ] **NLP-08H** — Semantic search and similar-record retrieval
- [ ] **NLP-08I** — Duplicate and near-duplicate text detection
- [ ] **NLP-08J** — Comparative semantic analysis workbench

## Phase 7 — Unsupervised analysis and procedural pattern discovery

- [x] **NLP-06A** — Local ML_Lab clustering registry/search bridge with source-bound assignments and explicit dense budget
- [x] **NLP-06B** — Source-linked document clustering and paginated cluster inspection
- [x] **NLP-06C** — Source-linked action and procedure clustering
- [x] **NLP-06D** — Source-linked hierarchical clustering trees and cuts
- [x] **NLP-06E** — Local LDA and NMF topic discovery
- [x] **NLP-06F** — Local embedding-based topic discovery
- [x] **NLP-06G** — Statistical and embedding topic vocabulary inspection
- [x] **NLP-06H** — Source-bound frequent action combinations and co-occurrence analysis
- [x] **NLP-06I** — Source-bound frequent precedence path discovery
- [x] **NLP-06J** — Source-linked action transition matrices and networks
- [x] **NLP-06K** — Record incidence and outgoing transition probabilities
- [x] **NLP-06L** — Recorded procedural graph variants and process edges
- [x] **NLP-06M** — Source-linked unusual text and procedure review candidates
- [x] **NLP-06N** — Unsupervised graph projections and table exports

## Phase 8 — Supervised modeling

- [x] **NLP-05A** — Source-bound classification targets and annotation decisions
- [x] **NLP-05B** — Local ML_Lab single-label classification bridge
- [x] **NLP-05C** — Training-only count and TF-IDF text classification
- [x] **NLP-05D** — Multiclass, multilabel and hierarchical classification
- [x] **NLP-05E** — Sentiment and contextual classification
- [x] **NLP-05F** — Action and procedure classification
- [x] **NLP-05G** — Combined textual and non-textual predictor matrices
- [x] **NLP-05H** — Relationships between extracted actions, procedures and associated dataset variables
- [x] **NLP-05I** — Outcome and duration modeling using combined features
- [x] **NLP-05J** — Prediction interpretation and source-text attribution
- [x] **NLP-05K** — Classification and predictive-modeling workbench

## Phase 9 — Local models and optional providers

- [ ] **NLP-10A** — Optional pretrained model registry and provider discovery
- [ ] **NLP-10B** — Local model artifact import and validation
- [ ] **NLP-10C** — Configurable tokenizer and embedding backends
- [ ] **NLP-10D** — Optional local LLM inference adapter
- [ ] **NLP-10E** — Model-assisted structured information extraction
- [ ] **NLP-10F** — Model-assisted procedural decomposition and normalization
- [ ] **NLP-10G** — Structured output validation and malformed-response handling
- [ ] **NLP-10H** — Deterministic, statistical and language-model pipeline composition
- [ ] **NLP-10I** — Optional CPU/GPU execution and resource configuration
- [ ] **NLP-10J** — Future LLM_Lab and HML interoperability contracts

## Phase 10 — Experimental evaluation and scientific validation

- [x] **NLP-09A** — Reproducible experiment configuration
- [x] **NLP-09B** — Reference annotations and ground-truth dataset management
- [x] **NLP-09C** — Segmentation accuracy evaluation
- [x] **NLP-09D** — Entity and action extraction evaluation
- [x] **NLP-09E** — Normalization and semantic equivalence evaluation
- [x] **NLP-09F** — Procedure reconstruction and sequence evaluation
- [x] **NLP-09G** — Classification and clustering evaluation through ML_Lab
- [x] **NLP-09H** — Comparative preprocessing and representation experiments
- [x] **NLP-09I** — Conventional NLP versus neural and LLM-based method comparisons
- [x] **NLP-09J** — Training/test separation and data leakage prevention
- [x] **NLP-09K** — Computational performance and resource benchmarking
- [x] **NLP-09L** — Experiment comparison, persistence and reproducible exports (local bundles, integrity checks and descriptive comparisons; installed UI acceptance pending)

## Phase 11 — Computation Lab integration and acceptance

- [x] **NLP-11A** — Native application registration and capability descriptors (package entry points and local adapter validated; host installation pending)
- [x] **NLP-11B** — PAH_Shared Lab Workflow Rail compatibility (native state projection and refresh; hosted visual acceptance pending)
- [x] **NLP-11C** — Computation Lab configuration integration (NLP navigation configuration and adapter propagation; actual host composition acceptance pending)
- [x] **NLP-11D** — Bidirectional ML_Lab artifact interoperability (typed local exchanges and source-bound prediction import; project registration remains explicit)
- [x] **NLP-11E** — Shared project, dataset and scientific context integration (explicit context bindings and provenance receipts; host integration pending)
- [x] **NLP-11F** — Standalone and hosted application parity (common launch path and local parity tests; live PAH acceptance pending)
- [x] **NLP-11G** — Independent instances and workspace isolation (per-server scopes and request validation; hosted acceptance pending)
- [x] **NLP-11H** — Revision-bound ordered chunk processing and resumable cursors (streaming ingestion and parallel execution remain open)
- [x] **NLP-11I** — Isolated native offline smoke checks and optional dependency guards (representative paths only)
- [x] **NLP-11J** — Synthetic native end-to-end procedural acceptance (hosted and real-data validation pending)
- [x] **NLP-11K** — Root-level README, USER_MANUAL and INSTALL documentation
- [x] **NLP-11L** — Local release checks and regression validation (hosted and browser acceptance pending)

Checked entries denote delivered implementation, not user-machine acceptance. See the progress ledger for evidence and limitations.
