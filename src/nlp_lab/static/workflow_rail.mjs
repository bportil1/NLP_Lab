// NLP-owned state and navigation; PAH_Shared owns the rail renderer.
export function mountNLPWorkflowRail({root, mountRail, initial, initialId, request, onSelect, onError}) {
  if (initial?.schema !== 'nlp-lab.workflow-rail@1') throw new Error('Unsupported NLP workflow projection');
  let projection = initial, selected = initial.steps.some(s => s.id === initialId)
    ? initialId : initial.steps[0]?.id ?? null;
  let generation = 0, disposed = false;
  const controller = mountRail(root, {
    heading:'NLP_LAB', title:'Workbenches', navigationLabel:'NLP workbenches',
    refreshLabel:'Refresh status',
    onSelect(id) {
      if (disposed || !projection.steps.some(step => step.id === id)) return;
      selected = id; render(); onSelect?.(id, projection);
    },
    onRefresh() { void refresh(); }
  });
  function render() {
    controller.render({steps:projection.steps, selectedId:selected});
  }
  async function refresh() {
    const token = ++generation;
    try {
      const next = await request('api/workflow/rail');
      if (disposed || token !== generation) return;
      if (next?.schema !== 'nlp-lab.workflow-rail@1' || !Array.isArray(next.steps) ||
          !next.steps.every(s => typeof s.id === 'string' && s.id.length) ||
          new Set(next.steps.map(s => s.id)).size !== next.steps.length) {
        throw new Error('Invalid NLP workflow projection');
      }
      projection = next;
      if (!projection.steps.some(s => s.id === selected)) selected = projection.steps[0]?.id ?? null;
      render(); onSelect?.(selected, projection);
    } catch (error) {
      if (!disposed && token === generation) onError?.(error);
    }
  }
  render();
  return {refresh, selected:()=>selected, destroy() {
    disposed = true; ++generation; controller.destroy();
  }};
}
