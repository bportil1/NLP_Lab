// Native NLP domain configuration consumes Shared presentation components.
const byId = id => document.getElementById(id);
const status = byId('startup-status');
async function getState() {
  const response = await fetch('api/shell', {cache: 'no-store'});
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
  byId('app-version').textContent = `Native workspace · ${state.version}`;
  byId('runtime-policy').textContent = state.policy.base_external_permitted
    ? 'External communication permitted by current policy; no external providers are implemented.'
    : 'External communication blocked. ' + state.policy.blockers.join(' ');
  if (!state.shared.ready) throw new Error(state.shared.message + ' Missing: ' + state.shared.missing.join(', '));
  await Promise.all([stylesheet('shared/lab_workflow_rail.css'), stylesheet('shared/table.css')]);
  const [{mountLabWorkflowRail}, {mountTable}] = await Promise.all([
    import('../shared/lab_workflow_rail.mjs'), import('../shared/table_component.mjs')
  ]);
  let matrixReady = false;
  if (state.matrix_open) {
    try {
      await stylesheet('shared/matrix.css');
      const {mountMatrixColumnInspector} = await import('../shared/matrix_inspector.mjs');
      const response = await fetch('api/matrix/profile', {cache: 'no-store'});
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
              const response = await fetch('api/matrix/selection', {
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
  let corpusLoaded = false;
  let sourceSha = null;
  let pageOffset = 0;
  let nextOffset = null;
  async function jsonRequest(path, options) {
    const response = await fetch(path, {cache:'no-store', ...options});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    return data;
  }
  async function refreshCorpus() {
    try {
      const profile = await jsonRequest('api/corpus/profile');
      sourceSha = sourceSha || profile.corpus_sha256;
      corpusLoaded = true;
      byId('corpus-summary').textContent = `Corpus profile: ${JSON.stringify(profile).slice(0, 1100)}`;
      const page = await jsonRequest(`api/corpus/records?offset=${pageOffset}&page_size=25`);
      nextOffset = page.next_offset;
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
    } catch (error) {
      corpusLoaded = false;
      byId('corpus-message').textContent = error.message;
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
  await refreshCorpus();
  const workbenches = state.workbenches;
  let selected = workbenches[0].id;
  const rail = mountLabWorkflowRail(byId('workbench-rail'), {
    heading: 'NLP_LAB', title: 'Workbenches', navigationLabel: 'NLP workbenches',
    onSelect(id) { if (workbenches.some(w => w.id === id)) { selected = id; render(); } }
  });
  function render() {
    const item = workbenches.find(w => w.id === selected);
    rail.render({steps: workbenches.map(w => ({id: w.id, label: w.label, provider: 'NLP_Lab',
      status: w.id === 'corpus' && matrixReady ? 'Selection ready' : w.status,
      indicator: w.id === 'corpus' && matrixReady ? 'ready' : 'missing_capability', complete: false})), selectedId: selected});
    byId('matrix-selection').hidden = selected !== 'corpus' || !state.matrix_open;
    byId('corpus-tools').hidden = selected !== 'corpus';
    byId('dataset-context').textContent = state.matrix_open
      ? 'Explicit matrix export opened for text-column selection; no dataset registered.'
      : 'No dataset loaded';
    byId('workbench-title').textContent = item.label;
    byId('workbench-description').textContent = item.description;
    byId('workbench-status').textContent = selected === 'corpus' && matrixReady
      ? 'Matrix text-column selection available; inspect the corpus after applying a layout.'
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
