import unittest

from nlp_lab.web import WORKBENCHES, shell_state
from nlp_lab.workflow_rail import workflow_projection


class WorkflowRailTests(unittest.TestCase):
    def test_empty_workspace_distinguishes_navigation_and_inputs(self):
        projection = workflow_projection(WORKBENCHES)
        self.assertEqual(projection['schema'], 'nlp-lab.workflow-rail@1')
        steps = {s['id']:s for s in projection['steps']}
        self.assertEqual(steps['corpus']['indicator'], 'ready')
        self.assertEqual(steps['linguistic']['indicator'], 'blocked')
        self.assertEqual(steps['preprocessing']['indicator'], 'missing_capability')
        self.assertEqual(steps['experiments']['indicator'], 'ready')
        self.assertFalse(any(s['complete'] for s in steps.values()))
        self.assertEqual(len(steps), len(WORKBENCHES))

    def test_corpus_changes_readiness_without_completing_work(self):
        projection = workflow_projection(WORKBENCHES, corpus_sha256='a'*64, matrix_open=True)
        steps = {s['id']:s for s in projection['steps']}
        for key in ('linguistic', 'procedural', 'modeling'):
            self.assertEqual(steps[key]['indicator'], 'ready')
            self.assertFalse(steps[key]['complete'])
        self.assertEqual(steps['semantic']['indicator'], 'missing_capability')
        self.assertTrue(projection['matrix_open'])
        self.assertEqual(projection['corpus_sha256'], 'a'*64)

    def test_shell_includes_same_projection(self):
        self.assertEqual(shell_state()['workflow'], workflow_projection(WORKBENCHES))
