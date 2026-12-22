// Explicit local workbench controls. The server owns source and draft identity.
export function mountProceduralWorkbench({byId, request, corpusSha}) {
  let page = null, inspection = null, generation = 0, busy = false;
  const el = name => byId('procedure-' + name);
  const message = value => { el('message').textContent = value; };
  const post = (route, data) => request('api/procedural/' + route, {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)
  });
  function reset() {
    ++generation; page=null; inspection=null; busy=false;
    el('results').hidden=true; el('run').disabled=false;
    byId('procedural-tools').setAttribute('aria-busy','false');
    message('Run analysis for the current corpus and rules.');
  }
  function options(select, items) {
    select.replaceChildren();
    for (const [value, label] of items) {
      const option=document.createElement('option'); option.value=value; option.textContent=label; select.append(option);
    }
  }
  function showPage(data) {
    page=data; inspection=null; el('results').hidden=false;
    options(el('record'), data.records.map(r=>[r.record_id, `${r.source_status} · ${r.analysis_status} · ${r.record_id}`]));
    options(el('action'), []);
    el('source').textContent=''; el('actions').replaceChildren(); el('detail').textContent='';
    el('prev').disabled=data.offset===0; el('next').disabled=data.next_offset===null;
    message(`${data.total} records · ${data.feature_count} features · ${data.review_count} review batches. Draft only.`);
  }
  async function execute(fn) {
    if (busy) return;
    const token=++generation; busy=true; el('run').disabled=true;
    byId('procedural-tools').setAttribute('aria-busy','true'); message('Working locally…');
    try { await fn(()=>token===generation); }
    catch(error) { if(token===generation) message('Operation failed: '+error.message); }
    finally { if(token===generation) {busy=false; el('run').disabled=false; byId('procedural-tools').setAttribute('aria-busy','false');} }
  }
  function pinned() {
    if (!page) throw new Error('Run analysis first.');
    return page.workbench_sha256;
  }
  function showInspection(data) {
    inspection=data.inspection;
    const row=inspection.procedure;
    el('source').textContent=inspection.original_text ?? '(missing source text)';
    const table=document.createElement('table'), head=document.createElement('tr');
    for (const label of ['Source span','Canonical ID','Review','Facets']) {
      const th=document.createElement('th'); th.textContent=label; head.append(th);
    }
    table.append(head);
    for (const a of row.actions) {
      const tr=document.createElement('tr');
      for (const value of [`${a.text} [${a.start}, ${a.end})`, a.canonical_id ?? '(unmapped)', a.review_status, JSON.stringify(a.interpretation)]) {
        const td=document.createElement('td'); td.textContent=value; tr.append(td);
      }
      table.append(tr);
    }
    el('actions').replaceChildren(table);
    options(el('action'),row.actions.map(a=>[a.id,`${a.text} · ${a.review_status}`]));
    el('detail').textContent=JSON.stringify({procedure:row,sequence:inspection.sequence},null,2);
    message(`Inspected ${row.actions.length} action candidates. Source text remains unchanged.`);
  }
  el('run').addEventListener('click',()=>void execute(async current=>{
    const sha=corpusSha(); if(!sha) throw new Error('Open or select a corpus first.');
    const config=JSON.parse(el('config').value);
    const data=await post('run',{corpus_sha256:sha,config});
    if(current()) showPage(data);
  }));
  el('config').addEventListener('input',()=>{if(page || busy) {reset(); byId('procedural-tools').setAttribute('aria-busy','false');}});
  for (const [name,offset] of [['prev',()=>Math.max(0,page.offset-25)],['next',()=>page.next_offset]]) {
    el(name).addEventListener('click',()=>void execute(async current=>{
      const data=await post('inspect',{workbench_sha256:pinned(),offset:offset(),record_id:null});
      if(current()) showPage(data);
    }));
  }
  el('inspect').addEventListener('click',()=>void execute(async current=>{
    const data=await post('inspect',{workbench_sha256:pinned(),offset:page.offset,record_id:el('record').value});
    if(current()) showInspection(data);
  }));
  el('record').addEventListener('change',()=>{inspection=null; el('source').textContent=''; el('actions').replaceChildren(); options(el('action'),[]); el('detail').textContent='';});
  el('review').addEventListener('click',()=>void execute(async current=>{
    if (!inspection || inspection.record_id!==el('record').value || !el('action').value) throw new Error('Inspect an action first.');
    const data=await post('review',{workbench_sha256:pinned(),reviewer:el('reviewer').value,
      decisions:[{action_id:el('action').value,status:el('status').value,note:el('note').value}]});
    if(current()) {showPage(data); message('Review applied to a new draft. Inspect the record again.');}
  }));
  for (const format of ['bundle','procedural','tables','ml']) {
    el(format).addEventListener('click',()=>void execute(async current=>{
      const data=await post('export',{workbench_sha256:pinned(),format,text_column_id:format==='ml'?el('column').value:null});
      if(!current()) return;
      const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
      const link=document.createElement('a'); link.href=url; link.download='nlp-procedural-'+format+'.json';
      link.click(); URL.revokeObjectURL(url); message('Local export prepared.');
    }));
  }
  return {reset};
}
