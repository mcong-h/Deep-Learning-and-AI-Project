import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/perception'))
from evaluate_detector import per_class_rows

class MetricTests(unittest.TestCase):
    def test_absent_class_is_undefined_not_global_map(self):
        box=SimpleNamespace(ap_class_index=[0],class_result=lambda i:(.8,.5,.6,.4))
        rows=per_class_rows(box,['present','absent'],[3,0],[2,0])
        self.assertEqual(rows[0]['ap50'],.6)
        self.assertIsNone(rows[1]['ap50'])
        self.assertEqual(rows[1]['ground_truth_instances'],0)

    def test_ground_truth_with_no_predictions_is_zero(self):
        box=SimpleNamespace(ap_class_index=[],class_result=lambda i:None)
        rows=per_class_rows(box,['missed'],[3],[2])
        self.assertEqual(rows[0]['ap50'],0.)


class RuntimeGuardTests(unittest.TestCase):
    def test_nms_time_limit_cannot_silently_publish_missing_detections(self):
        import logging
        from runtime_utils import reject_incomplete_nms
        logger=logging.getLogger('perception_test')
        with self.assertRaises(RuntimeError):
            with reject_incomplete_nms(logger):
                logger.warning('NMS time limit 2.100s exceeded')
        self.assertEqual(logger.handlers,[])

if __name__=='__main__': unittest.main()
