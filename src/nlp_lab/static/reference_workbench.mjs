// Source-bound reference review. Drafts remain in browser memory.
export function mountReferenceWorkbench({byId, request, corpusSha}) {
  const el=name=>byId('reference-'+name);
  let dataset=null, detail=null, projection=null, evaluation=null, extraction=null, equivalence=null, procedure=null, modelEvaluation=null, offset=0, generation=0, busy=false;
  const message=s=>{el('message').textContent=s;};
  const post=(route,data)=>request('api/references/'+route,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)
  });
  function clearExtraction(){
    extraction=null; el('extraction-download').disabled=true; el('extraction-result').textContent='';
  }
  function clearEquivalence(){
    equivalence=null; el('equivalence-download').disabled=true; el('equivalence-result').textContent='';
  }
  function clearProcedure(){
    procedure=null; el('procedure-download').disabled=true; el('procedure-result').textContent='';
  }
  function clearModel(){
    modelEvaluation=null; el('model-download').disabled=true; el('model-result').textContent='';
  }
  function reset(){
    clearModel(); el('model-file').value='';
    clearProcedure(); clearEquivalence(); clearExtraction();
    el('procedure-gold').value=''; el('procedure-candidate').value='';
    ++generation; dataset=null; detail=null; projection=null; offset=0; busy=false;
    el('records').replaceChildren(); el('source').value=''; el('history').textContent='';
    el('download').disabled=true; el('project-download').disabled=true;
    evaluation=null; el('evaluation-download').disabled=true; el('evaluation-result').textContent='';
    el('prev').disabled=true; el('next').disabled=true;
    message('Create a dataset or load a local reference JSON.');
  }
  async function execute(fn){
    if(busy) return;
    const token=++generation; busy=true; message('Working locally…');
    try{await fn(()=>token===generation);}
    catch(error){if(token===generation) message('Operation failed: '+error.message);}
    finally{if(token===generation) busy=false;}
  }
  function sha(){const value=corpusSha(); if(!value) throw new Error('Open a corpus first.'); return value;}
  function save(value,name){
    const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
    const a=document.createElement('a'); a.href=url; a.download=name; a.click(); URL.revokeObjectURL(url);
  }
  async function inspect(current){
    if(!dataset || !el('records').value) return;
    const data=await post('inspect',{corpus_sha256:sha(),dataset,record_id:el('records').value});
    if(!current()) return;
    detail=data; el('source').value=data.original_text ?? '';
    el('history').textContent=JSON.stringify({row:data.row,events:data.events,
      current_annotator_events:data.current_annotator_events,latest_adjudication:data.latest_adjudication},null,2);
    message('Record status: '+data.row.status);
  }
  async function page(current, preferred=null){
    if(!dataset) return;
    clearExtraction(); clearEquivalence(); clearModel();
    const rows=dataset.rows;
    if(preferred){const index=rows.findIndex(r=>r.record_id===preferred); if(index>=0) offset=Math.floor(index/50)*50;}
    const select=el('records'); select.replaceChildren(); detail=null;
    for(const row of rows.slice(offset,offset+50)){
      const opt=document.createElement('option'); opt.value=row.record_id;
      opt.textContent=row.status+' · '+row.record_id; select.append(opt);
    }
    if(preferred) select.value=preferred;
    el('prev').disabled=offset===0; el('next').disabled=offset+50>=rows.length;
    el('download').disabled=false; el('project-download').disabled=true; projection=null;
    evaluation=null; el('evaluation-download').disabled=true; el('evaluation-result').textContent='';
    await inspect(current);
  }
  el('create').addEventListener('click',()=>void execute(async current=>{
    const spec=JSON.parse(el('spec').value), selection=JSON.parse(el('selection').value);
    const data=await post('create',{corpus_sha256:sha(),spec,record_ids:selection});
    if(!current()) return; dataset=data; offset=0; await page(current);
  }));
  el('file').addEventListener('change',()=>void execute(async current=>{
    const file=el('file').files[0]; if(!file) return;
    const data=JSON.parse(await file.text());
    await post('validate',{corpus_sha256:sha(),dataset:data});
    if(!current()) return; dataset=data; offset=0; await page(current);
  }));
  el('records').addEventListener('change',()=>void execute(inspect));
  for(const [name,step] of [['prev',-50],['next',50]]){
    el(name).addEventListener('click',()=>void execute(async current=>{
      offset=Math.max(0,offset+step); await page(current);
    }));
  }
  el('span').addEventListener('click',()=>{
    try{
      const source=el('source'), start=Array.from(source.value.slice(0,source.selectionStart)).length;
      const end=Array.from(source.value.slice(0,source.selectionEnd)).length;
      if(start===end) throw new Error('Select text in the source field first.');
      const spans=JSON.parse(el('value').value || '[]');
      spans.push({start,end,label:el('span-label').value}); el('value').value=JSON.stringify(spans);
    }catch(error){message(error.message);}
  });
  el('append').addEventListener('click',()=>void execute(async current=>{
    if(!dataset || !detail || detail.record_id!==el('records').value) throw new Error('Inspect a record first.');
    const role=el('role').value, reviewer=el('reviewer').value, state=el('state').value;
    const event={record_id:detail.record_id,reviewer,role,state,
      value:state==='unresolved'?null:JSON.parse(el('value').value),note:el('note').value,
      supersedes:role==='annotator'?(detail.current_annotator_events[reviewer]??null):detail.latest_adjudication,
      evidence_event_ids:role==='annotator'?[]:Object.values(detail.current_annotator_events)};
    const data=await post('append',{corpus_sha256:sha(),dataset,event});
    if(!current()) return; dataset=data; await page(current,event.record_id);
  }));
  el('download').addEventListener('click',()=>{if(dataset) save(dataset,'nlp-reference-dataset.json');});
  el('project').addEventListener('click',()=>void execute(async current=>{
    if(!dataset) throw new Error('Create or load a dataset first.');
    const data=await post('project',{corpus_sha256:sha(),dataset,require_complete:el('complete').checked});
    if(current()){projection=data; el('project-download').disabled=false; message('Reference projection prepared.');}
  }));
  el('project-download').addEventListener('click',()=>{if(projection) save(projection,'nlp-reference-projection.json');});
  el('evaluate').addEventListener('click',()=>void execute(async current=>{
    if(!dataset) throw new Error('Create or load a reference dataset first.');
    const settings=JSON.parse(el('evaluation').value);
    const data=await post('evaluate',{corpus_sha256:sha(),dataset,candidate:settings.candidate,options:settings.options});
    if(!current()) return;
    evaluation=data; el('evaluation-download').disabled=false;
    el('evaluation-result').textContent=JSON.stringify({micro:data.micro,excluded:data.excluded},null,2);
    message('Segmentation evaluation complete.');
  }));
  el('evaluation').addEventListener('input',()=>{evaluation=null; el('evaluation-download').disabled=true;});
  el('evaluation-download').addEventListener('click',()=>{if(evaluation) save(evaluation,'nlp-segmentation-evaluation.json');});
  el('extraction-run').addEventListener('click',()=>void execute(async current=>{
    clearExtraction();
    if(!dataset) throw new Error('Create or load a reference dataset first.');
    const settings=JSON.parse(el('extraction').value);
    const data=await post('evaluate-extraction',{corpus_sha256:sha(),dataset,
      candidate:settings.candidate,options:settings.options});
    if(!current()) return;
    extraction=data; el('extraction-download').disabled=false;
    el('extraction-result').textContent=JSON.stringify({micro:data.micro,per_label:data.per_label,excluded:data.excluded},null,2);
    message('Extraction evaluation complete.');
  }));
  el('extraction').addEventListener('input',clearExtraction);
  el('extraction-download').addEventListener('click',()=>{if(extraction) save(extraction,'nlp-extraction-evaluation.json');});
  for(const kind of ['normalization','equivalence']){
    el(kind+'-run').addEventListener('click',()=>void execute(async current=>{
      clearEquivalence();
      const settings=JSON.parse(el('equivalence').value), source=sha();
      if(kind==='normalization' && !dataset) throw new Error('Load a canonical-string reference dataset first.');
      const payload=kind==='normalization'
        ? {corpus_sha256:source,dataset,config:settings.normalization,incomplete:settings.incomplete}
        : {corpus_sha256:source,pairs:settings.pairs,config:settings.config,vectors:settings.vectors ?? null};
      const data=await post('evaluate-'+kind,payload);
      if(!current() || source!==corpusSha()) return;
      equivalence=data; el('equivalence-download').disabled=false;
      el('equivalence-result').textContent=JSON.stringify({metrics:data.metrics,excluded:data.excluded},null,2);
      message(kind+' evaluation complete.');
    }));
  }
  el('equivalence').addEventListener('input',clearEquivalence);
  el('equivalence-download').addEventListener('click',()=>{if(equivalence) save(equivalence,'nlp-equivalence-evaluation.json');});
  for(const name of ['procedure-gold','procedure-candidate','procedure-config']){
    el(name).addEventListener('input',clearProcedure);
    el(name).addEventListener('change',clearProcedure);
  }
  el('procedure-run').addEventListener('click',()=>void execute(async current=>{
    clearProcedure();
    const source=sha(), gold=el('procedure-gold').files[0], candidate=el('procedure-candidate').files[0];
    if(!gold || !candidate) throw new Error('Choose both procedural artifacts first.');
    const config=JSON.parse(el('procedure-config').value);
    const data=await post('evaluate-procedure',{corpus_sha256:source,
      reference:JSON.parse(await gold.text()),candidate:JSON.parse(await candidate.text()),config});
    if(!current() || source!==corpusSha()) return;
    procedure=data; el('procedure-download').disabled=false;
    el('procedure-result').textContent=JSON.stringify({micro:data.micro,graph_metrics:data.graph_metrics,
      excluded:data.excluded},null,2);
    message('Procedure evaluation complete.');
  }));
  el('procedure-download').addEventListener('click',()=>{if(procedure) save(procedure,'nlp-procedure-evaluation.json');});
  for(const name of ['model-file','model-config']){
    el(name).addEventListener('input',clearModel);
    el(name).addEventListener('change',clearModel);
  }
  el('model-run').addEventListener('click',()=>void execute(async current=>{
    clearModel();
    if(!dataset) throw new Error('Load a reviewed reference dataset first.');
    const file=el('model-file').files[0], source=sha();
    if(!file) throw new Error('Choose a local prediction JSON file.');
    const data=await post('evaluate-model',{corpus_sha256:source,dataset,
      predictions:JSON.parse(await file.text()),config:JSON.parse(el('model-config').value)});
    if(!current() || source!==corpusSha()) return;
    modelEvaluation=data; el('model-download').disabled=false;
    el('model-result').textContent=JSON.stringify({kind:data.kind,metrics:data.metrics,
      per_label:data.per_label,excluded:data.excluded},null,2);
    message('Model evaluation complete.');
  }));
  el('model-download').addEventListener('click',()=>{if(modelEvaluation) save(modelEvaluation,'nlp-model-evaluation.json');});
  reset(); return {reset};
}
