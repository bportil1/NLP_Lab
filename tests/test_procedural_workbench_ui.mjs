import test from 'node:test';
import assert from 'node:assert/strict';
import {mountProceduralWorkbench} from '../src/nlp_lab/static/procedural_workbench.mjs';

class Element {
  constructor() { this.listeners={}; this.children=[]; this.value=''; }
  addEventListener(name, fn) { this.listeners[name]=fn; }
  replaceChildren(...children) { this.children=children; if (children.length) this.value=children[0].value; else this.value=''; }
  append(...children) { this.children.push(...children); if(this.children.length===1) this.value=children[0].value; }
  setAttribute(name, value) { this[name]=value; }
  click() { this.listeners.click?.(); }
}
test('procedural run, inspection, review and reset use pinned revisions', async () => {
  const elements=new Map(), requests=[];
  const byId=id=>{if(!elements.has(id)) elements.set(id,new Element()); return elements.get(id);};
  globalThis.document={createElement:()=>new Element()};
  const page={workbench_sha256:'pin1',total:1,offset:0,next_offset:null,feature_count:2,review_count:0,
    records:[{record_id:'r1',source_status:'observed',analysis_status:'ok'}]};
  const request=async (path, options)=>{
    const data=JSON.parse(options.body); requests.push([path,data]);
    if(path.endsWith('/inspect')) return {...page,inspection:{record_id:'r1',original_text:'inspect',
      procedure:{actions:[{id:'a1',text:'inspect',start:0,end:7,review_status:'candidate',interpretation:{}}]},sequence:{}}};
    return path.endsWith('/review') ? {...page,workbench_sha256:'pin2',review_count:1} : page;
  };
  const ui=mountProceduralWorkbench({byId,request,corpusSha:()=> 'corpus1'});
  byId('procedure-config').value='{}';
  const settle=()=>new Promise(resolve=>setImmediate(resolve));
  byId('procedure-run').click(); await settle();
  byId('procedure-inspect').click(); await settle();
  byId('procedure-reviewer').value='reviewer'; byId('procedure-status').value='accepted';
  byId('procedure-review').click(); await settle();
  assert.equal(requests[0][1].corpus_sha256,'corpus1');
  assert.equal(requests[1][1].workbench_sha256,'pin1');
  assert.equal(requests[2][1].decisions[0].action_id,'a1');
  assert.equal(byId('procedure-results').hidden,false);
  ui.reset(); assert.equal(byId('procedure-results').hidden,true);
  delete globalThis.document;
});
