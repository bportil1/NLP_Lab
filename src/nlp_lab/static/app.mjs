// Native NLP domain configuration consumes Shared presentation components.
const byId = id => document.getElementById(id);
const status = byId('startup-status');
let instanceToken = null;
function localFetch(path, options={}) {
  const headers = new Headers(options.headers || {});
  if(instanceToken && options.method && options.method !== 'GET') headers.set('X-NLP-Instance-Token', instanceToken);
  return fetch(path, {...options, headers});
}
async function getState() {
  const response = await localFetch('api/shell', {cache: 'no-store'});
  if (!response.ok) throw new Error(`Shell status HTTP ${response.status}`);
  return response.json();
}
async function stylesheet(path) {
  const link = document.createElement('link');
  link.rel = 'stylesheet'; link.href = path;
  await new Promise((resolve, reject) => {
    link.onload = resolve; link.onerror = () => reject(new Error(`Missing stylesheet: ${path}`));
    document.head.append(link);
  });
}
async function start() {
  const state = await getState();
  instanceToken = state.instance_token;
  if(state.instance) byId('instance-context').textContent =
    `Workspace: ${state.instance.workspace_id} · Instance: ${state.instance.instance_id}`;
  byId('app-version').textContent = `Native workspace · ${state.version}`;
  byId('runtime-policy').textContent = state.policy.base_external_permitted
    ? 'External communication permitted by current policy; no external providers are implemented.'
    : 'External communication blocked. ' + state.policy.blockers.join(' ');
  if (!state.shared.ready) throw new Error(state.shared.message + ' Missing: ' + state.shared.missing.join(', '));
  await Promise.all([stylesheet('shared/lab_workflow_rail.css'), stylesheet('shared/table.css'), stylesheet('shared/interactive_graph_view.css')]);
  const [{mountLabWorkflowRail}, {mountTable}] = await Promise.all([
    import('../shared/lab_workflow_rail.mjs'), import('../shared/table_component.mjs')
  ]);
  let matrixReady = false;
  if (state.matrix_open) {
    try {
      await stylesheet('shared/matrix.css');
      const {mountMatrixColumnInspector} = await import('../shared/matrix_inspector.mjs');
      const response = await localFetch('api/matrix/profile', {cache: 'no-store'});
      if (!response.ok) throw new Error(`Matrix profile HTTP ${response.status}`);
      const {profile, binding} = await response.json();
      byId('matrix-source').textContent = `Source: ${binding.owner} / ${binding.artifact_id} · revision ${binding.revision}`;
      const result = byId('matrix-result');
      let generation = 0;
      mountMatrixColumnInspector(byId('matrix-inspector'), profile, {
        initialLayout: {order: profile.columns.map(c => c.column_id), selected: []},
        onApply(layout) {
          const current = ++generation;
          result.textContent = 'Validating proposed text corpus…';
          async function validate() {
            try {
              const response = await localFetch('api/matrix/selection', {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(layout), cache: 'no-store'
              });
              const data = await response.json();
              if (current !== generation) return;
              if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
              await refreshCorpus();
              result.textContent = `Last validated layout: ${data.column_ids.join(', ')} · ${data.row_count} rows · ${data.record_count} text units. Corpus SHA-256: ${data.corpus_sha256}. Not saved.`;
            } catch (error) {
              if (current === generation) result.textContent = `Selection rejected: ${error.message}`;
            }
          }
          void validate();
        }
      });
      matrixReady = true;
    } catch (error) {
      byId('matrix-result').textContent = `Matrix selection unavailable: ${error.message}`;
    }
  }
  async function refreshScientificContext() {
    const node=byId('scientific-context-status');
    try {
      const data=await jsonRequest('api/scientific-context');
      node.textContent=data.project
        ? `Project: ${data.project.label} · Study: ${data.study_id} · Dataset: ${data.dataset_id ?? 'none'} · ${data.status}`
        : 'Scientific context unconfigured.';
    } catch(error) {node.textContent='Scientific context unavailable: '+error.message;}
  }
  let workflowRail = null;
  let corpusLoaded = false;
  let sourceSha = null;
  let pageOffset = 0;
  let nextOffset = null;
  let activeCorpusSha = null;
  let corpusPageRecords = [];
  let linguisticGeneration = 0;
  let graphWorkbench = null;
  let reviewController = null;
  async function jsonRequest(path, options) {
    const response = await localFetch(path, {cache:'no-store', ...options});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    return data;
  }
  const {mountProceduralWorkbench} = await import('./procedural_workbench.mjs');
  const {mountModelingWorkbench} = await import('./modeling_workbench.mjs');
  const modelingUI = mountModelingWorkbench({byId, request:jsonRequest, corpusSha:()=>activeCorpusSha});
  const {mountExperimentWorkbench} = await import('./experiment_workbench.mjs');
  const experimentUI = mountExperimentWorkbench({byId, request:jsonRequest,
    corpusSha:()=>activeCorpusSha, modelingConfig:()=>modelingUI.getConfig()});
  const {mountReferenceWorkbench} = await import('./reference_workbench.mjs');
  const referenceUI = mountReferenceWorkbench({byId, request:jsonRequest, corpusSha:()=>activeCorpusSha});
  const proceduralUI = mountProceduralWorkbench({byId, request:jsonRequest, corpusSha:()=>activeCorpusSha});
  async function refreshCorpus() {
    try {
      const profile = await jsonRequest('api/corpus/profile');
      sourceSha = sourceSha || profile.corpus_sha256;
      if (activeCorpusSha !== profile.corpus_sha256) {
        activeCorpusSha = profile.corpus_sha256;
        proceduralUI.reset(); modelingUI.reset(); experimentUI.reset(); referenceUI.reset();
        ++linguisticGeneration; reviewController?.destroy(); reviewController = null; graphWorkbench?.destroy(); graphWorkbench = null;
        byId('linguistic-graph').replaceChildren();
        byId('linguistic-detail').textContent = 'Select a graph node to inspect its original source span.';
      }
      corpusLoaded = true;
      byId('corpus-summary').textContent = `Corpus profile: ${JSON.stringify(profile).slice(0, 1100)}`;
      const page = await jsonRequest(`api/corpus/records?offset=${pageOffset}&page_size=25`);
      nextOffset = page.next_offset;
      corpusPageRecords = page.records;
      const options = byId('linguistic-record');
      const previous = options.value; options.replaceChildren();
      for (const record of corpusPageRecords) {
        const opt = document.createElement('option'); opt.value = record.record_id;
        opt.textContent = `${record.status}: ${String(record.original_text ?? '(missing)').slice(0, 70)}`;
        options.append(opt);
      }
      if (corpusPageRecords.some(r => r.record_id === previous)) options.value = previous;
      if (options.value !== previous && graphWorkbench) clearLinguisticGraph();
      byId('corpus-records').replaceChildren();
      const table = document.createElement('table');
      const head = document.createElement('tr');
      for (const label of ['Record ID', 'State', 'Original text']) {
        const th = document.createElement('th'); th.textContent = label; head.append(th);
      }
      table.append(head);
      for (const record of page.records) {
        const tr = document.createElement('tr');
        for (const value of [record.record_id, record.status, record.original_text ?? '(null/absent)']) {
          const td = document.createElement('td'); td.textContent = value; tr.append(td);
        }
        table.append(tr);
      }
      byId('corpus-records').append(table);
      byId('corpus-message').textContent = `Showing ${page.records.length} of ${page.total_matched} records, offset ${pageOffset}.`;
      if (workflowRail) void workflowRail.refresh();
    } catch (error) {
      corpusLoaded = false;
      byId('corpus-message').textContent = error.message;
    } finally {
      await refreshScientificContext();
    }
  }
  byId('corpus-refresh').addEventListener('click', () => {pageOffset=0; void refreshCorpus();});
  byId('corpus-prev').addEventListener('click', () => {pageOffset=Math.max(0,pageOffset-25); void refreshCorpus();});
  byId('corpus-next').addEventListener('click', () => {if(nextOffset!==null){pageOffset=nextOffset; void refreshCorpus();}});
  byId('corpus-apply').addEventListener('click', async () => {
    try {
      await jsonRequest('api/corpus/project', {method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({source_sha256:sourceSha,contains:byId('corpus-filter').value})});
      pageOffset=0; await refreshCorpus();
    } catch(error) {byId('corpus-message').textContent=`Filter rejected: ${error.message}`;}
  });
  byId('corpus-export').addEventListener('click', async () => {
    try {
      const bundle = await jsonRequest('api/corpus/export?format=json');
      const blob = new Blob([JSON.stringify(bundle,null,2)],{type:'application/json'});
      const url=URL.createObjectURL(blob);
      const anchor=document.createElement('a'); anchor.href=url; anchor.download='nlp-corpus-export-bundle.json';
      anchor.click(); URL.revokeObjectURL(url);
      byId('corpus-export-status').textContent='Export bundle prepared locally; original corpus unchanged.';
    } catch(error) {byId('corpus-export-status').textContent=`Export failed: ${error.message}`;}
  });
  function clearLinguisticGraph() {
    ++linguisticGeneration;
    reviewController?.destroy(); reviewController = null; graphWorkbench?.destroy(); graphWorkbench = null;
    byId('linguistic-graph').replaceChildren();
    byId('linguistic-detail').textContent = 'Select a graph node to inspect its original source span.';
    byId('linguistic-message').textContent = 'The selection changed; run analysis explicitly to display the new record.';
    byId('linguistic-run').disabled = false;
  }
  byId('linguistic-record').addEventListener('change', clearLinguisticGraph);
  byId('linguistic-kind').addEventListener('change', clearLinguisticGraph);
  byId('linguistic-run').addEventListener('click', async () => {
    const generation = ++linguisticGeneration;
    const button = byId('linguistic-run');
    const message = byId('linguistic-message');
    button.disabled = true; message.textContent = 'Analyzing selected record locally…';
    reviewController?.destroy(); reviewController = null;
    graphWorkbench?.destroy(); graphWorkbench = null;
    byId('linguistic-graph').replaceChildren();
    try {
      if (!activeCorpusSha || !corpusPageRecords.some(r => r.record_id === byId('linguistic-record').value)) {
        throw new Error('Select a record from the current corpus page.');
      }
      const {mountInteractiveGraphWorkbench} = await import('../shared/interactive_graph_view.mjs');
      const projection = await jsonRequest('api/linguistic/graph', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({corpus_sha256:activeCorpusSha,
          record_id:byId('linguistic-record').value,analysis:byId('linguistic-kind').value})
      });
      if (generation !== linguisticGeneration || projection.view_corpus_sha256 !== activeCorpusSha) return;
      reviewController?.destroy(); reviewController = null;
      graphWorkbench?.destroy();
      graphWorkbench = mountInteractiveGraphWorkbench(byId('linguistic-graph'), projection.graph, {
        allowDetach:false, allowExport:true,
        onSelect(selection) {reviewController?.selectGraph(selection);},
        onError(error) {message.textContent=`Graph issue: ${error.message}`;}
      });
      const {mountLinguisticReview} = await import('./linguistic_review.mjs');
      if (generation !== linguisticGeneration) {graphWorkbench?.destroy(); graphWorkbench=null;return;}
      reviewController = mountLinguisticReview(projection,graphWorkbench, proposal => jsonRequest('api/linguistic/review', {
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(proposal)}));
      message.textContent = `Read-only ${projection.method.capability}: ${projection.graph.nodes.length} annotations, ${projection.graph.edges.length} relations. ${projection.analysis_status}.`;
    } catch(error) {
      if (generation === linguisticGeneration) message.textContent = `Analysis unavailable: ${error.message}`;
    } finally {if (generation === linguisticGeneration) button.disabled = false;}
  });
  await refreshCorpus();
  const workbenches = state.workbenches;
  const {mountNLPWorkflowRail} = await import('./workflow_rail.mjs');
  let selected = state.computation.initial_workbench;
  workflowRail = mountNLPWorkflowRail({root:byId('workbench-rail'), mountRail:mountLabWorkflowRail,
    initial:state.workflow, initialId:selected, request:jsonRequest,
    onSelect(id) { if (id && workbenches.some(w => w.id === id)) { selected = id; render(); } },
    onError(error) { byId('workbench-status').textContent = `Workflow status refresh failed: ${error.message}`; }
  });
  function render() {
    const item = workbenches.find(w => w.id === selected);
    if (!item) return;
    byId('matrix-selection').hidden = selected !== 'corpus' || !state.matrix_open;
    byId('corpus-tools').hidden = selected !== 'corpus';
    byId('linguistic-tools').hidden = selected !== 'linguistic';
    byId('procedural-tools').hidden = selected !== 'procedural';
    byId('modeling-tools').hidden = selected !== 'modeling';
    byId('experiment-tools').hidden = selected !== 'experiments';
    byId('reference-tools').hidden = selected !== 'experiments';
    byId('dataset-context').textContent = activeCorpusSha ? `Active corpus · ${activeCorpusSha}` : state.matrix_open
      ? 'Explicit matrix export opened for text-column selection; no dataset registered.'
      : 'No dataset loaded';
    byId('workbench-title').textContent = item.label;
    byId('workbench-description').textContent = item.description;
    byId('workbench-status').textContent = selected === 'corpus' && matrixReady
      ? 'Matrix text-column selection available; inspect the corpus after applying a layout.'
      : selected === 'corpus' ? (corpusLoaded ? 'Inspect the active corpus.' : 'Open a native corpus or explicitly select matrix text columns.')
      : selected === 'experiments' ? 'Prepare, validate and replay a local experiment plan.'
      : selected === 'modeling' ? 'Configure explicit targets, predictors and train/test splits.'
      : selected === 'procedural' ? 'Configure local rules and run the selected corpus explicitly.'
      : selected === 'linguistic' ? 'Choose a record from the current corpus page and explicitly run a local candidate analysis.'
      : `Planned (${item.sprint}). No analytical engine is available for this workbench yet.`;
  }
  mountTable(byId('inventory'), {schema_version:'1.0', source:{owner:'nlp_lab',artifact_id:'workbench-inventory',revision:state.version},
    columns:[{id:'name',title:'Workbench',kind:'text'},{id:'sprint',title:'Roadmap',kind:'text'},{id:'status',title:'Status',kind:'text'}],
    rows:workbenches.map(w=>({id:w.id,values:{name:w.label,sprint:w.sprint,status:w.status}})),
    capabilities:{export:true}}, {title:'Planned NLP workbenches',filename:'nlp-workbench-inventory'});
  render();
  byId('workspace').hidden = false; byId('workspace').classList.remove('hidden');
  status.hidden = true;
}
start().catch(error => { status.textContent = `Native shell unavailable: ${error.message}`; status.setAttribute('role','alert'); });
