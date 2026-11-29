from pathlib import Path
import copy
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_full_bt_grid import configurations, EPOCHS, EVAL_STEPS, verify_report
from run_objective_comparison import build_command


class TestFullGrid(unittest.TestCase):
    def test_grid_covers_requested_cells_and_test_is_separate(self):
        grid=configurations()
        self.assertEqual(len(grid),24)
        self.assertEqual(len({tuple(c.values()) for c in grid}),24)
        self.assertEqual({c['seed'] for c in grid},{0,1,2})
        self.assertEqual({c['objective'] for c in grid},{'bt','weighted-bt'})
        self.assertEqual(EPOCHS,{500:10,1000:5,2000:3,4000:2})
        for c in grid:
            command=build_command(c,EPOCHS[c['budget']],Path('nonexistent_test_output'))
            self.assertIn('--validation-only',command)
            self.assertEqual(command[command.index('--learning-rate')+1],'0.0003')
            self.assertEqual('--alpha' in command,c['objective']=='weighted-bt')

    def test_reuse_rejects_different_selection_or_hyperparameters(self):
        import json
        original=Path('data/runs/objective_lr_comparison/budget500_bt_lr0.0003_seed0/metrics.json')
        if not original.exists():
            self.skipTest('Local baseline artifact required')
        report=json.loads(original.read_text())
        c=dict(budget=500,objective='bt',learning_rate=3e-4,seed=0,run_dir='extra cell metadata')
        hashes={str(Path(k)):v for k,v in report['source_sha256'].items()}
        verify_report(report,c,hashes)
        for key,value in [('learning_rate',1e-4),('epochs',20),('alpha',1),('selected_step',-1)]:
            bad=copy.deepcopy(report);bad[key]=value
            with self.assertRaises(ValueError):
                verify_report(bad,c,hashes)
