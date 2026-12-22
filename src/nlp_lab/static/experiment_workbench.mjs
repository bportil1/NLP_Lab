// Explicit local plan preparation, validation and replay.
export function mountExperimentWorkbench({byId, request, corpusSha, modelingConfig}) {
  const el=name=>byId('experiment-'+name);
  let generation=0, busy=false, result=null;
  const message=s=>{el('message').textContent=s;};
  const post=(route,data)=>request('api/experiments/'+route,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)
  });
  function reset(){
    ++generation; busy=false; result=null; el('plan').value=''; el('output').textContent='';
    el('download-plan').disabled=true; el('download-result').disabled=true;
    message('Prepare a plan from the Modeling configuration or load a local plan.');
  }
  async function execute(fn){
    if(busy) return;
    const token=++generation; busy=true; message('Working locally…');
    try{await fn(()=>token===generation);}
    catch(error){if(token===generation) message('Operation failed: '+error.message);}
    finally{if(token===generation) busy=false;}
  }
  function sha(){const value=corpusSha(); if(!value) throw new Error('Open a corpus first.'); return value;}
  function download(value,name){
    const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
    const link=document.createElement('a'); link.href=url; link.download=name; link.click(); URL.revokeObjectURL(url);
  }
  el('prepare').addEventListener('click',()=>void execute(async current=>{
    const source=sha();
    const plan=await post('prepare',{corpus_sha256:source,experiment_id:el('id').value,
      description:el('description').value,config:modelingConfig()});
    if(!current() || source!==corpusSha()) return;
    el('plan').value=JSON.stringify(plan,null,2); result=null;
    el('download-plan').disabled=false; el('download-result').disabled=true;
    el('output').textContent=''; message('Plan prepared without training.');
  }));
  for(const action of ['validate','run']){
    el(action).addEventListener('click',()=>void execute(async current=>{
      const source=sha(), snapshot=el('plan').value, strict=!el('allow-drift').checked;
      const response=await post(action,{corpus_sha256:source,plan:JSON.parse(snapshot),strict_runtime:strict});
      if(!current() || source!==corpusSha() || snapshot!==el('plan').value) return;
      if(action==='run'){
        result=response; el('download-result').disabled=false;
        el('output').textContent=JSON.stringify({result_sha256:response.result_sha256,
          plan_sha256:response.plan_sha256,runtime_check:response.runtime_check},null,2);
      } else el('output').textContent=JSON.stringify(response,null,2);
      el('download-plan').disabled=false;
      message(action==='run'?'Experiment completed locally.':'Plan validated without training.');
    }));
  }
  el('file').addEventListener('change',()=>void execute(async current=>{
    const file=el('file').files[0]; if(!file) return;
    const text=await file.text(); JSON.parse(text);
    if(!current()) return;
    el('plan').value=text; result=null; el('download-result').disabled=true;
    el('download-plan').disabled=false; el('output').textContent='';
    message('Local plan loaded. Validate it against the current corpus.');
  }));
  el('plan').addEventListener('input',()=>{result=null; el('download-result').disabled=true;
    el('download-plan').disabled=!el('plan').value;});
  el('download-plan').addEventListener('click',()=>{try{download(JSON.parse(el('plan').value),'nlp-experiment-plan.json');}
    catch(error){message(error.message);}});
  el('download-result').addEventListener('click',()=>{if(result) download(result,'nlp-experiment-run.json');});
  reset(); return {reset};
}
