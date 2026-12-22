// Explicit local plan preparation, validation and replay.
export function mountExperimentWorkbench({byId, request, corpusSha, modelingConfig}) {
  const el=name=>byId('experiment-'+name);
  let generation=0, busy=false, result=null, comparison=null, comparisonSnapshot=null, llmRequest=null, methodResult=null;
  const message=s=>{el('message').textContent=s;};
  const post=(route,data)=>request('api/experiments/'+route,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)
  });
  function clearComparison(){
    comparison=null; comparisonSnapshot=null; el('download-comparison').disabled=true; el('comparison-output').textContent='';
  }
  function clearMethods(){
    llmRequest=null; methodResult=null;
    el('llm-download').disabled=true; el('method-download').disabled=true; el('method-output').textContent='';
  }
  function reset(){
    clearMethods(); el('llm-file').value='';
    clearComparison();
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
  el('variants').addEventListener('input',clearComparison);
  el('compare').addEventListener('click',()=>void execute(async current=>{
    clearComparison();
    const source=sha(), config=modelingConfig(), snapshot=el('variants').value;
    const data=await post('compare',{corpus_sha256:source,config,variants:JSON.parse(snapshot)});
    if(!current() || source!==corpusSha() || snapshot!==el('variants').value ||
       JSON.stringify(config)!==JSON.stringify(modelingConfig())) return;
    comparison=data; comparisonSnapshot=JSON.stringify(config); el('download-comparison').disabled=false;
    el('comparison-output').textContent=JSON.stringify({baseline:data.baseline,
      deltas_from_baseline:data.deltas_from_baseline,limitations:data.limitations},null,2);
    message('Comparison completed locally.');
  }));
  el('download-comparison').addEventListener('click',()=>{
    try{
      if(comparison && comparisonSnapshot!==JSON.stringify(modelingConfig())){
        clearComparison(); message('Modeling configuration changed. Run the comparison again.'); return;
      }
      if(comparison) download(comparison,'nlp-comparison.json');
    }catch(error){clearComparison(); message(error.message);}
  });
  for(const name of ['method-settings','llm-file']){
    el(name).addEventListener('input',clearMethods);
    el(name).addEventListener('change',clearMethods);
  }
  el('llm-prepare').addEventListener('click',()=>void execute(async current=>{
    clearMethods();
    const source=sha(), config=modelingConfig(), snapshot=el('method-settings').value, settings=JSON.parse(snapshot);
    const data=await post('llm-request',{corpus_sha256:source,config,example_ids:settings.example_ids});
    if(!current() || source!==corpusSha() || snapshot!==el('method-settings').value ||
       JSON.stringify(config)!==JSON.stringify(modelingConfig())) return;
    llmRequest=data; el('llm-download').disabled=false;
    message('Request prepared for an explicitly chosen local LLM adapter.');
  }));
  el('llm-download').addEventListener('click',()=>{if(llmRequest) download(llmRequest,'nlp-llm-request.json');});
  el('method-run').addEventListener('click',()=>void execute(async current=>{
    clearMethods();
    const source=sha(), config=modelingConfig(), snapshot=el('method-settings').value;
    const settings=JSON.parse(snapshot), file=el('llm-file').files[0];
    const response=file ? JSON.parse(await file.text()) : null;
    const data=await post('compare-methods',{corpus_sha256:source,config,neural:settings.neural,
      example_ids:settings.example_ids,unavailable:settings.unavailable,llm_response:response});
    if(!current() || source!==corpusSha() || snapshot!==el('method-settings').value ||
       JSON.stringify(config)!==JSON.stringify(modelingConfig())) return;
    methodResult=data; el('method-download').disabled=false;
    el('method-output').textContent=JSON.stringify({llm_status:data.llm_status,
      evaluated_ids:data.evaluated_ids,metrics:data.metrics,excluded:data.excluded},null,2);
    message('Method comparison completed locally.');
  }));
  el('method-download').addEventListener('click',()=>{if(methodResult) download(methodResult,'nlp-method-comparison.json');});
  reset(); return {reset};
}
