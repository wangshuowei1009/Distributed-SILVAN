import unittest
import numpy as np
from common.data import load_graph,load_truth
from experiment2_topk.topk import run_topk,evaluate_topk

class TestTopK(unittest.TestCase):
    def test_set_overlap(self):
        self.assertEqual(evaluate_topk(np.array([.9,.8,.7,.6]),np.array([1,0]),2),1.)
        self.assertEqual(evaluate_topk(np.array([.9,.8,.7,.6]),np.array([0,3]),2),.5)
    def test_qualified_connector_reproduction(self):
        name="CT_Path_n1200_h5_g811"
        g,_=load_graph(name)
        stops,last=run_topk(g,401,{"Top5":5},.92)
        self.assertEqual(stops["Top5"]["bags"],100)
        self.assertEqual(stops["Top5"]["messages"],4667605)
        self.assertEqual(evaluate_topk(load_truth(name),stops["Top5"]["candidates"],5),1.)
    def test_no_qualified_stop(self):
        g,_=load_graph("URV")
        s,last=run_topk(g,151,{"Top114":114},.92)
        self.assertNotIn("Top114",s)
        self.assertEqual(last["Top114"]["messages"],10220337)
