import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/perception'))
import run_frozen_test as workflow

class ColabWorkflowTests(unittest.TestCase):
    def test_evaluate_once_then_export_without_second_evaluation(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); results=root/'results'; results.mkdir()
            run=root/'runs/baseline'; (run/'weights').mkdir(parents=True)
            (run/'weights/best.pt').write_bytes(b'fake-checkpoint-not-loaded')
            (run/'training_progress.json').write_text(json.dumps({'complete':True,'completed_epochs':30}))
            (results/'evaluation_label_freeze.json').write_text('{}')
            with patch.multiple(workflow,ROOT=root,R=results,RUN=run), patch.object(workflow,'verify_frozen_labels'), patch.object(workflow.subprocess,'run') as execute:
                workflow.main(['--stage','evaluate','--device','0'])
                self.assertEqual(execute.call_count,1)
                command=execute.call_args.args[0]
                self.assertIn('code/perception/evaluate_detector.py',command)
                self.assertEqual(command[command.index('--device')+1],'0')
                with self.assertRaises(FileExistsError): workflow.main(['--stage','evaluate','--device','0'])
                self.assertEqual(execute.call_count,1)
                workflow.main(['--stage','export','--device','0'])
                self.assertEqual(execute.call_count,3)
                self.assertIn('code/perception/predict_detector.py',execute.call_args_list[1].args[0])
                self.assertIn('code/perception/summarize_baseline.py',execute.call_args_list[2].args[0])
                ledger=json.loads((results/'heldout_evaluation_attempt.json').read_text())
                self.assertEqual(ledger['status'],'evaluation_and_export_complete')
