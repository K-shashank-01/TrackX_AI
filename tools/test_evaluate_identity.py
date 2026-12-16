import unittest
from tools.evaluate_identity import evaluate


class IdentityMetricsTests(unittest.TestCase):
    def test_perfect_and_switched_ids(self):
        gt={0:{'g':(0,0,10,10)},1:{'g':(1,0,11,10)}}
        perfect={0:{'a':(0,0,10,10)},1:{'a':(1,0,11,10)}}
        self.assertEqual(evaluate(gt,perfect)['idf1'],1.0)
        switched={0:{'a':(0,0,10,10)},1:{'b':(1,0,11,10)}}
        result=evaluate(gt,switched)
        self.assertEqual(result['id_switches'],1)
        self.assertEqual(result['idf1'],.5)
