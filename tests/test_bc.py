import unittest
import numpy as np
from common.exact_bc import adjmat, exact_bc, direct_bc
from common.data import load_graph, load_truth
from experiment1_bc.silvan import run_full

class TestBC(unittest.TestCase):
    def test_star(self):
        edges={(0,i) for i in range(1,6)}
        b,d=exact_bc(adjmat(6,edges))
        np.testing.assert_allclose(b,[1,0,0,0,0,0])
        self.assertEqual(d,2)
        np.testing.assert_allclose(b,direct_bc(6,edges))
    def test_path(self):
        e={(0,1),(1,2),(2,3)}
        b,d=exact_bc(adjmat(4,e))
        np.testing.assert_allclose(b,[0,2/3,2/3,0])
        self.assertEqual(d,3)
    def test_urv_archived_reproduction(self):
        g,_=load_graph("URV")
        estimate,m,bags,checks,reason=run_full(g,31,.05)
        self.assertEqual((m,bags,checks,reason),(21217311,941,9,"dynamic_cap"))
        self.assertAlmostEqual(float(np.max(np.abs(estimate-load_truth("URV")))),.010160106331978,places=11)
