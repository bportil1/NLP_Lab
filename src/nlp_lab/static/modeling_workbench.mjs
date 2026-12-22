// Explicit local modeling runs. Draft configuration is editable JSON.
export function mountModelingWorkbench({byId, request, corpusSha}) {
  const el=name=>byId('model-'+name);
  let page=null, generation=0, busy=false, bundle=null;
  const message=s=>{el('message').textContent=s;};
  const post=(route,data)=>request('api/modeling/'+route,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)
  });
  const template=()=>({
    task:'classification',
    options:{estimator_id:'ridge',train_ids:[],test_ids:[],max_dense_cells:100000,
      cv_folds:2,random_state:42,n_jobs:1,scaling:'none'},
    text_config:{representation:'tfidf',min_document_frequency:1},
    predictors:null,text_column_id:null,
    target:{id:'category',mode:'single',labels:[
      {id:'A',name:'Class A',parents:[]},{id:'B',name:'Class B',parents:[]}
    ],decisions:{},reviewer:'local-reviewer'},
    parameter_grid:{alpha:[1]},interpret:false
  });
  function config(){return JSON.parse(el('config').value);}
  function reset(){
    ++generation; busy=false; page=null; bundle=null;
    el('context-file').value=''; el('context-status').textContent='';
    el('exchange-text').checked=false; el('exchange-file').value=''; el('exchange-status').textContent='';
    el('config').value=JSON.stringify(template(),null,2);
    el('records').replaceChildren(); el('result').textContent='';
    el('export').disabled=true; el('run').disabled=false;
    el('prev').disabled=true; el('next').disabled=true;
    message('Load the current corpus to choose records.');
  }
  async function execute(fn){
    if(busy) return;
    const token=++generation; busy=true; el('run').disabled=true; message('Working locally…');
    try {await fn(()=>token===generation);}
    catch(error){if(token===generation) message('Operation failed: '+error.message);}
    finally {if(token===generation){busy=false; el('run').disabled=false;}}
  }
  function saveConfig(value){el('config').value=JSON.stringify(value,null,2); bundle=null; el('export').disabled=true;}
  function renderPage(data){
    page=data;
    el('columns').textContent=data.matrix_columns.length
      ? 'Matrix columns · '+data.matrix_columns.map(c=>c.id+' ('+c.title+')').join(', ')
      : 'No matching ML_Lab matrix transfer. Text-only classification is available.';
    const table=document.createElement('table'), header=document.createElement('tr');
    for(const title of ['Source text','Record ID','Split','Class label']){
      const th=document.createElement('th'); th.textContent=title; header.append(th);
    }
    table.append(header);
    let cfg; try{cfg=config();}catch{cfg=null;}
    for(const row of data.records){
      const tr=document.createElement('tr');
      for(const value of [row.preview || '('+row.status+')',row.record_id]){
        const td=document.createElement('td'); td.textContent=value; tr.append(td);
      }
      const split=document.createElement('select');
      for(const [value,label] of [['','Unused'],['train','Train'],['test','Test']]){
        const opt=document.createElement('option'); opt.value=value; opt.textContent=label; split.append(opt);
      }
      split.value=cfg?.options?.train_ids?.includes(row.record_id)?'train':
        cfg?.options?.test_ids?.includes(row.record_id)?'test':'';
      split.addEventListener('change',()=>{try{
        const c=config(); for(const key of ['train_ids','test_ids'])
          c.options[key]=c.options[key].filter(id=>id!==row.record_id);
        if(split.value) c.options[split.value+'_ids'].push(row.record_id);
        saveConfig(c);
      }catch(error){message(error.message);}});
      const label=document.createElement('select');
      const empty=document.createElement('option'); empty.value=''; empty.textContent='Unassigned'; label.append(empty);
      for(const entry of cfg?.target?.labels ?? []){
        const opt=document.createElement('option'); opt.value=entry.id; opt.textContent=entry.name; label.append(opt);
      }
      label.value=cfg?.target?.decisions?.[row.record_id]?.[0] ?? '';
      label.addEventListener('change',()=>{try{
        const c=config(); if(c.task!=='classification' || c.target.mode!=='single')
          throw new Error('Use JSON for multilabel targets.');
        if(label.value) c.target.decisions[row.record_id]=[label.value];
        else delete c.target.decisions[row.record_id];
        saveConfig(c);
      }catch(error){message(error.message);}});
      for(const control of [split,label]){const td=document.createElement('td'); td.append(control); tr.append(td);}
      table.append(tr);
    }
    el('records').replaceChildren(table);
    el('prev').disabled=data.offset===0; el('next').disabled=data.next_offset===null;
    message('Records '+(data.offset+1)+'–'+(data.offset+data.records.length)+' of '+data.total+'.');
  }
  function load(offset=0){return execute(async current=>{
    const sha=corpusSha(); if(!sha) throw new Error('Open a corpus first.');
    const data=await post('catalog',{corpus_sha256:sha,offset});
    if(current() && sha===corpusSha()) renderPage(data);
  });}
  el('load').addEventListener('click',()=>void load(0));
  el('prev').addEventListener('click',()=>void load(Math.max(0,(page?.offset ?? 0)-50)));
  el('next').addEventListener('click',()=>void load(page?.next_offset ?? 0));
  el('config').addEventListener('input',()=>{bundle=null; el('export').disabled=true;});
  el('run').addEventListener('click',()=>void execute(async current=>{
    const sha=corpusSha(); if(!sha) throw new Error('Open a corpus first.');
    const snapshot=el('config').value, c=config();
    const data=await post('run',{corpus_sha256:sha,config:c});
    if(!current() || sha!==corpusSha()) return;
    if(snapshot!==el('config').value) {message('Configuration changed during the run. Run again to refresh results.'); return;}
    bundle=data.bundle; el('result').textContent=JSON.stringify(data.summary,null,2);
    el('export').disabled=false; message('Local run complete. Results are held in this browser session.');
  }));
  el('export').addEventListener('click',()=>{
    if(!bundle) return;
    const url=URL.createObjectURL(new Blob([JSON.stringify(bundle,null,2)],{type:'application/json'}));
    const link=document.createElement('a'); link.href=url; link.download='nlp-modeling-result.json';
    link.click(); URL.revokeObjectURL(url);
  });
  function downloadExchange(value, name) {
    const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
    const link=document.createElement('a'); link.href=url; link.download=name;
    link.click(); URL.revokeObjectURL(url);
  }
  const exchangeStatus=el('exchange-status');
  el('context-bind').addEventListener('click',()=>void execute(async current=>{
    const sha=corpusSha(), file=el('context-file').files[0], output=el('context-status');
    if(!sha || !file) {output.textContent='Open a corpus and select a JSON artifact.'; return;}
    try {
      const artifact=JSON.parse(await file.text());
      const receipt=await post('bind-context',{corpus_sha256:sha,artifact});
      if(!current() || sha!==corpusSha()) return;
      downloadExchange(receipt,'nlp-scientific-context-binding.json');
      output.textContent='Context receipt validated and downloaded.';
    } catch(error) {output.textContent=error.message; throw error;}
  }));
  for (const action of ['export','import']) {
    el('exchange-'+action).addEventListener('click',()=>void execute(async current=>{
      const sha=corpusSha();
      if (!sha) throw new Error('Open a corpus first.');
      exchangeStatus.textContent='Validating local exchange…';
      try {
        let data;
        if(action==='export') {
          data=await post('ml-exchange',{corpus_sha256:sha,include_text:el('exchange-text').checked});
        } else {
          const file=el('exchange-file').files[0];
          if(!file) throw new Error('Select a source-bound JSON result.');
          const result=JSON.parse(await file.text());
          data=await post('import-ml-result',{corpus_sha256:sha,result});
        }
        if(!current() || sha!==corpusSha()) return;
        downloadExchange(data,action==='export'?'nlp-ml-exchange.json':'nlp-imported-predictions.json');
        exchangeStatus.textContent='Local export prepared. No dataset was registered.';
      } catch(error) {
        exchangeStatus.textContent=error.message;
        throw error;
      }
    }));
  }
  reset(); return {reset, getConfig:config};
}
