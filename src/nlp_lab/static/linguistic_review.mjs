/** NLP-04I: review state and source navigation owned by NLP, graph owned by Shared.
 * No source writes, auto-save, remote calls, or hidden provider invocation.
 */
const byId = id => document.getElementById(id);

// Python source offsets use Unicode codepoints, JS DOM positions use UTF-16.
export function codepointToUnit(text, index) {
  if (!Number.isSafeInteger(index) || index < 0) throw new Error('Invalid source offset');
  let units = 0, seen = 0;
  for (const char of text) {if (seen++ === index) return units; units += char.length;}
  if (seen === index) return units;
  throw new Error('Offset beyond original source');
}
export function unitToCodepoint(text, index) {
  if (!Number.isSafeInteger(index) || index < 0 || index > text.length) throw new Error('Invalid UTF-16 offset');
  return Array.from(text.slice(0,index)).length;
}
export function matchesAtPosition(sourceNodes, position) {
  if (!Number.isSafeInteger(position) || position < 0) return [];
  return Object.entries(sourceNodes)
    .filter(([, node]) => node.start <= position && position < node.end)
    .sort((a,b) => (a[1].end-a[1].start)-(b[1].end-b[1].start)
                  || a[1].start-b[1].start || a[0].localeCompare(b[0],undefined,{numeric:true}));
}

export function mountLinguisticReview(projection, graphWorkbench, requestReview) {
  if (typeof requestReview !== 'function') throw new Error('Review exporter must be explicitly supplied');
  const source = byId('linguistic-source'), matchSelect = byId('linguistic-source-matches');
  const review = byId('linguistic-review'), decision = byId('linguistic-decision');
  const correction = byId('linguistic-correction'), start = byId('linguistic-edit-start');
  const end = byId('linguistic-edit-end'), label = byId('linguistic-edit-label');
  const note = byId('linguistic-review-note'), reviewMessage = byId('linguistic-review-message');
  const exportButton = byId('linguistic-review-export'), discardButton = byId('linguistic-review-discard');
  const count = byId('linguistic-review-count');
  const text = projection.source_original_text;
  const decisions = new Map();
  const abort = new AbortController();
  let selected = null, disposed = false, exporting = false;
  source.textContent = text ?? '(null / absent source)';
  source.setAttribute('data-revision', projection.projection_sha256);
  function notify(message='') {
    count.textContent = `${decisions.size} of ${projection.graph.nodes.length + projection.graph.edges.length} candidate items reviewed. Nothing saved.`;
    discardButton.disabled = !decisions.size;
    exportButton.disabled = exporting || !decisions.size;
    reviewMessage.textContent = message;
  }
  function sourceHighlight(node) {
    source.replaceChildren();
    if (text === null || node === null) {
      source.textContent = text ?? '(null / absent source)';
      return;
    }
    const a = codepointToUnit(text,node.start), b = codepointToUnit(text,node.end);
    source.append(document.createTextNode(text.slice(0,a)));
    const mark = document.createElement('mark'); mark.textContent = text.slice(a,b);
    source.append(mark, document.createTextNode(text.slice(b)));
    mark.scrollIntoView({block:'nearest'});
  }
  function updateCorrection() {
    const enabled = selected?.kind === 'node' && decision.value === 'correct';
    correction.hidden = !enabled;
  }
  function selectGraph(selection) {
    const obj = selection?.kind === 'node' ? projection.source_nodes[selection.id]
              : selection?.kind === 'edge' ? projection.source_edges[selection.id] : null;
    selected = obj ? {kind:selection.kind,id:selection.id} : null;
    review.hidden = !selected;
    byId('linguistic-detail').textContent = obj ? JSON.stringify(obj,null,2)
      : 'Select a graph node or edge to inspect original evidence.';
    sourceHighlight(selected?.kind === 'node' ? obj : null);
    if (!selected) return;
    const prior = decisions.get(`${selected.kind}:${selected.id}`);
    decision.value = prior?.decision ?? 'needs_review';
    note.value = prior?.note ?? '';
    start.value = prior?.start ?? obj.start ?? '';
    end.value = prior?.end ?? obj.end ?? '';
    label.value = prior?.label ?? obj.label ?? '';
    // Shared records are always the source of truth. Edges cannot edit spans.
    const option = decision.querySelector('option[value="correct"]');
    option.disabled = selected.kind !== 'node';
    updateCorrection();
  }
  decision.addEventListener('change',updateCorrection,{signal:abort.signal});
  byId('linguistic-review-apply').addEventListener('click',()=>{
    if (!selected) return;
    const next = {kind:selected.kind,id:selected.id,decision:decision.value,note:note.value};
    if (decision.value === 'correct') {
      if (selected.kind !== 'node' || !/^\d+$/.test(start.value) || !/^\d+$/.test(end.value)) {
        notify('Correction requires a node and valid integer source offsets.');return;
      }
      next.start = Number(start.value);next.end = Number(end.value);next.label = label.value;
      const original = projection.source_nodes[selected.id];
      if (!Number.isSafeInteger(next.start) || !Number.isSafeInteger(next.end) ||
          next.start >= next.end || next.end > Array.from(text ?? '').length || !next.label.trim() ||
          (next.start===original.start && next.end===original.end && next.label===original.label)) {
        notify('Corrected span or label invalid or unchanged; nothing added to draft.');return;
      }
    }
    decisions.set(`${selected.kind}:${selected.id}`,next);
    notify(`Draft decision updated for ${selected.kind} ${selected.id}. Export explicitly to validate.`);
  },{signal:abort.signal});
  discardButton.addEventListener('click',()=>{
    decisions.clear(); selectGraph(selected); notify('All local review decisions discarded. Source and candidates remain unchanged.');
  },{signal:abort.signal});
  exportButton.addEventListener('click',async()=>{
    exporting=true;notify('Validating review against the pinned source and provider result…');
    try {
      const artifact = await requestReview({
        corpus_sha256:projection.view_corpus_sha256,record_id:projection.source_record_id,
        analysis:projection.analysis_kind,projection_sha256:projection.projection_sha256,
        decisions:[...decisions.values()]});
      if (disposed) return;
      const blob = new Blob([JSON.stringify(artifact,null,2)],{type:'application/json'});
      const url=URL.createObjectURL(blob);
      try {
        const a=document.createElement('a'); a.href=url; a.download='nlp-linguistic-review.json';a.click();
      } finally {URL.revokeObjectURL(url);}
      notify(`Validated review ${artifact.review_sha256}; JSON downloaded. No source changes or server persistence.`);
    } catch (error) {if (!disposed) notify(`Review export rejected: ${error.message}`);}
    finally {exporting=false;if (!disposed) exportButton.disabled = !decisions.size;}
  },{signal:abort.signal});
  function navigateToSourcePosition(position) {
    matchSelect.replaceChildren();
    const matching=matchesAtPosition(projection.source_nodes,position);
    if (!matching.length) {matchSelect.disabled=true;notify('No annotation at this original source position.');return;}
    matchSelect.disabled=false;
    const prompt = document.createElement('option');prompt.value='';
    prompt.textContent=matching.length>1?'Choose one of the overlapping annotations':'Select annotation';
    matchSelect.append(prompt);
    for (const [id, node] of matching) {
      const opt=document.createElement('option');opt.value=id;
      opt.textContent=`${node.label}: ${node.text} [${node.start},${node.end})`;
      matchSelect.append(opt);
    }
    if (matching.length===1) {
      matchSelect.value=matching[0][0];graphWorkbench.viewer.select('node', matching[0][0], {recenter:true});
    } else notify(`${matching.length} annotations overlap at this location; choose one explicitly.`);
  }
  matchSelect.addEventListener('change',()=>{
    if (matchSelect.value) graphWorkbench.viewer.select('node',matchSelect.value,{recenter:true});
  },{signal:abort.signal});
  source.addEventListener('click',event=>{
    if (text === null) return;
    // Firefox caretPositionFromPoint; Chromium/WebKit caretRangeFromPoint.
    const caret = document.caretPositionFromPoint?.(event.clientX,event.clientY);
    const legacy = caret ? null : document.caretRangeFromPoint?.(event.clientX,event.clientY);
    const node = caret?.offsetNode ?? legacy?.startContainer;
    const offset = caret?.offset ?? legacy?.startOffset;
    if (!node || !source.contains(node)) return;
    const range=document.createRange();range.selectNodeContents(source);
    range.setEnd(node,offset);
    navigateToSourcePosition(unitToCodepoint(source.textContent,range.toString().length));
  },{signal:abort.signal});
  notify();
  return {selectGraph,destroy(){disposed=true;abort.abort(); decisions.clear(); review.hidden=true;
    source.replaceChildren();matchSelect.replaceChildren();matchSelect.disabled=true;
    exportButton.disabled=true;discardButton.disabled=true;}};
}
