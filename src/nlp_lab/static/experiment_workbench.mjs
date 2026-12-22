// Explicit local plan preparation, validation and replay.
export function mountExperimentWorkbench({byId, request, corpusSha, modelingConfig}) {
  const el=name=>byId('experiment-'+name);
  let generation=0, busy=false, result=null, comparison=null, comparisonSnapshot=null, llmRequest=null, methodResult=null, splitAudit=null, guarded=null, splitSnapshot=null, foldResult=null, proposal=null, benchmark=null, archive=null, archiveReport=null, archiveEpoch=0;
  const message=s=>{el('message').textContent=s;};
  const post=(route,data)=>request('api/experiments/'+route,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)
  });
  function clearBenchmark(){
    benchmark=null; el('benchmark-download').disabled=true; el('benchmark-output').textContent='';
  }
  function clearArchive(){
    ++archiveEpoch; archive=null; archiveReport=null;
    for(const n of ['archive-compare','archive-download','archive-report']) el(n).disabled=true;
    el('archive-output').textContent='';
  }
  function clearComparison(){
    comparison=null; comparisonSnapshot=null; el('download-comparison').disabled=true; el('comparison-output').textContent='';
  }
  function clearMethods(){
    llmRequest=null; methodResult=null;
    el('llm-download').disabled=true; el('method-download').disabled=true; el('method-output').textContent='';
  }
  function clearSplit(){
    splitAudit=null; guarded=null; splitSnapshot=null; foldResult=null; proposal=null;
    for(const name of ['split-run','split-download','guarded-download','fold-run','fold-download','proposal-download']) el(name).disabled=true;
    el('split-output').textContent='';
  }
  function reset(){
    clearBenchmark(); clearArchive(); el('archive-files').value='';
    clearSplit();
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
  for(const name of ['train-fraction','validation-fraction','split-seed']){
    el(name).addEventListener('input',clearSplit);
  }
  el('split-propose').addEventListener('click',()=>void execute(async current=>{
    clearSplit();
    const source=sha(), snapshot=JSON.stringify(['split-settings','train-fraction','validation-fraction','split-seed'].map(n=>el(n).value));
    const settings=JSON.parse(el('split-settings').value);
    const data=await post('propose-split',{corpus_sha256:source,policy:settings.policy,groups:settings.groups,
      train_fraction:Number(el('train-fraction').value),validation_fraction:Number(el('validation-fraction').value),
      seed:Number(el('split-seed').value)});
    if(!current() || source!==corpusSha() || snapshot!==JSON.stringify(
      ['split-settings','train-fraction','validation-fraction','split-seed'].map(n=>el(n).value))) return;
    proposal=data; el('proposal-download').disabled=false;
    el('split-output').textContent=JSON.stringify({splits:data.splits,safe:data.safe,
      violations:data.violations},null,2);
    message('Proposal prepared. Copy the selected IDs into Modeling before auditing.');
  }));
  el('proposal-download').addEventListener('click',()=>{if(proposal) download(proposal,'nlp-split-proposal.json');});
  el('split-settings').addEventListener('input',clearSplit);
  el('split-audit').addEventListener('click',()=>void execute(async current=>{
    clearSplit();
    const source=sha(), config=modelingConfig(), snapshot=el('split-settings').value;
    const settings=JSON.parse(snapshot);
    const splits={train:config.options.train_ids,validation:settings.validation_ids,test:config.options.test_ids};
    const data=await post('audit-split',{corpus_sha256:source,splits,policy:settings.policy,
      groups:settings.groups,timestamps:settings.timestamps});
    if(!current() || source!==corpusSha() || snapshot!==el('split-settings').value ||
       JSON.stringify(config)!==JSON.stringify(modelingConfig())) return;
    splitAudit=data; splitSnapshot=JSON.stringify([source,config,snapshot]);
    el('split-download').disabled=false; el('split-run').disabled=!data.safe;
    el('fold-run').disabled=!data.safe || !Array.isArray(settings.folds) || settings.folds.length<2;
    el('split-output').textContent=JSON.stringify({safe:data.safe,counts:data.counts,
      violations:data.violations,warnings:data.warnings},null,2);
    message(data.safe?'Holdout audit passed.':'Holdout audit found violations.');
  }));
  el('split-run').addEventListener('click',()=>void execute(async current=>{
    const source=sha(), config=modelingConfig(), snapshot=el('split-settings').value;
    if(!splitAudit?.safe || splitSnapshot!==JSON.stringify([source,config,snapshot])){
      clearSplit(); throw new Error('Audit the current split first.');
    }
    const data=await post('run-guarded',{corpus_sha256:source,config,audit:splitAudit});
    if(!current() || splitSnapshot!==JSON.stringify([corpusSha(),modelingConfig(),el('split-settings').value])) return;
    guarded=data; el('guarded-download').disabled=false; message('Guarded modeling run completed.');
  }));
  el('split-download').addEventListener('click',()=>{if(splitAudit) download(splitAudit,'nlp-split-audit.json');});
  el('guarded-download').addEventListener('click',()=>{if(guarded) download(guarded,'nlp-guarded-run.json');});
  el('fold-run').addEventListener('click',()=>void execute(async current=>{
    const source=sha(), config=modelingConfig(), snapshot=el('split-settings').value;
    if(!splitAudit?.safe || splitSnapshot!==JSON.stringify([source,config,snapshot])){
      clearSplit(); throw new Error('Audit the current split first.');
    }
    const data=await post('run-folds',{corpus_sha256:source,config,audit:splitAudit,folds:JSON.parse(snapshot).folds});
    if(!current() || splitSnapshot!==JSON.stringify([corpusSha(),modelingConfig(),el('split-settings').value])) return;
    foldResult=data; el('fold-download').disabled=false;
    el('split-output').textContent=JSON.stringify({metrics:data.metrics,
      unvalidated_training_ids:data.unvalidated_training_ids,scope:data.scope},null,2);
    message('Isolated outer fold evaluation completed.');
  }));
  el('fold-download').addEventListener('click',()=>{if(foldResult) download(foldResult,'nlp-fold-evaluation.json');});
  el('benchmark-add-classification').addEventListener('click',()=>{
    try{
      const cases=JSON.parse(el('benchmark-cases').value);
      if(!Array.isArray(cases)) throw new Error('Benchmark cases must be an array.');
      const config=modelingConfig();
      if(config.task!=='classification' || config.predictors!==null || config.options.n_jobs!==1)
        throw new Error('Choose text-only classification with n_jobs=1 in Modeling.');
      let name='classification', i=2;
      while(cases.some(c=>c.name===name)) name='classification-'+i++;
      cases.push({name,task:'classification',config});
      el('benchmark-cases').value=JSON.stringify(cases,null,2); clearBenchmark();
      message('Classification case added. Run benchmarks when ready.');
    }catch(error){message(error.message);}
  });
  for(const name of ['benchmark-cases','benchmark-options']){
    el(name).addEventListener('input',clearBenchmark);
  }
  el('benchmark-run').addEventListener('click',()=>void execute(async current=>{
    clearBenchmark();
    const source=sha(), cases=el('benchmark-cases').value, options=el('benchmark-options').value;
    const data=await post('benchmark',{corpus_sha256:source,cases:JSON.parse(cases),options:JSON.parse(options)});
    if(!current() || source!==corpusSha() || cases!==el('benchmark-cases').value ||
       options!==el('benchmark-options').value) return;
    benchmark=data; el('benchmark-download').disabled=false;
    el('benchmark-output').textContent=JSON.stringify({results:data.results.map(r=>({
      name:r.name,status:r.status,summary:r.summary,error:r.error,speedup_vs_first:r.speedup_vs_first})),
      scope:data.scope},null,2);
    message('Local benchmark complete.');
  }));
  el('benchmark-download').addEventListener('click',()=>{if(benchmark) download(benchmark,'nlp-resource-benchmark.json');});
  el('archive-files').addEventListener('change',()=>{clearArchive();});
  for(const n of ['archive-baseline','archive-directions']){
    el(n).addEventListener('input',()=>{archiveReport=null; el('archive-report').disabled=true;});
  }
  el('archive-load').addEventListener('click',()=>void execute(async current=>{
    clearArchive();
    const epoch=archiveEpoch, files=Array.from(el('archive-files').files);
    if(!files.length) throw new Error('Select local JSON artifacts or one JSON bundle.');
    const values=await Promise.all(files.map(async f=>JSON.parse(await f.text())));
    let artifacts;
    if(values.length===1 && values[0].schema==='nlp-lab.experiment-bundle@1'){
      // The server rebuilds and verifies the bundle before comparison.
      artifacts=values[0].artifacts;
    } else {
      artifacts=Object.fromEntries(files.map((f,i)=>[f.name,values[i]]));
      if(Object.keys(artifacts).length!==files.length) throw new Error('Duplicate filenames.');
    }
    const data=values.length===1 && values[0].schema==='nlp-lab.experiment-bundle@1'
      ? await post('archive-validate',{bundle:values[0]}) : await post('archive-build',{artifacts});
    if(!current() || epoch!==archiveEpoch) return;
    archive=data; el('archive-compare').disabled=false; el('archive-download').disabled=false;
    el('archive-output').textContent=JSON.stringify(data.manifest,null,2);
    message('Local experiment artifacts loaded and pinned.');
  }));
  el('archive-compare').addEventListener('click',()=>void execute(async current=>{
    if(!archive) throw new Error('Load artifacts first.');
    const snapshot=archive, baseline=el('archive-baseline').value, directions=el('archive-directions').value;
    const data=await post('archive-compare',{bundle:snapshot,baseline:baseline.trim()?JSON.parse(baseline):null,
      directions:JSON.parse(directions)});
    if(!current() || archive!==snapshot || baseline!==el('archive-baseline').value ||
       directions!==el('archive-directions').value) return;
    archiveReport=data; el('archive-report').disabled=false;
    el('archive-output').textContent=JSON.stringify({baseline:data.baseline,rows:data.rows,scope:data.scope},null,2);
    message('Descriptive comparison complete.');
  }));
  el('archive-download').addEventListener('click',()=>{if(archive) download(archive,'nlp-experiment-bundle.json');});
  el('archive-report').addEventListener('click',()=>{if(archiveReport) download(archiveReport,'nlp-archive-comparison.json');});
  reset(); return {reset};
}
