import test from 'node:test';
import assert from 'node:assert/strict';
import {mountNLPWorkflowRail} from '../../src/nlp_lab/static/workflow_rail.mjs';

const projection = () => ({schema:'nlp-lab.workflow-rail@1',
  steps:[{id:'corpus'}, {id:'modeling'}]});

test('selection survives refresh and destroyed rails ignore updates', async () => {
  let options, last, destroyed = false, resolve;
  const rail = mountNLPWorkflowRail({root:{}, initial:projection(),
    mountRail(_root, callbacks) { options=callbacks; return {
      render(value) {last=value;}, destroy() {destroyed=true;}
    }; },
    request:()=>new Promise(r=>{resolve=r;})});
  options.onSelect('modeling');
  assert.equal(last.selectedId, 'modeling');
  const pending=rail.refresh();
  rail.destroy();
  resolve(projection());
  await pending;
  assert.equal(destroyed, true);
  assert.equal(rail.selected(), 'modeling');
});

test('invalid refresh preserves last valid projection and reports error', async () => {
  let last, error;
  const rail=mountNLPWorkflowRail({root:{}, initial:projection(),
    mountRail:()=>({render(v){last=v;}, destroy(){}}),
    request:async()=>({schema:'wrong'}), onError:e=>{error=e;}});
  await rail.refresh();
  assert.equal(last.steps.length, 2);
  assert.ok(error);
  rail.destroy();
});

test('configured initial workbench is selected', () => {
  let last;
  const rail=mountNLPWorkflowRail({root:{}, initial:projection(), initialId:'modeling',
    mountRail:()=>({render(v){last=v;}, destroy(){}}), request:async()=>projection()});
  assert.equal(last.selectedId, 'modeling');
  rail.destroy();
});
