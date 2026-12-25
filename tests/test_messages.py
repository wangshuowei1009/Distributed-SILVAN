import unittest
from common.message_counter import pack, record_bits, distance_vector_messages, brandes_messages
from common.data import metadata

class TestMessageModel(unittest.TestCase):
    def test_blocks(self):
        self.assertEqual([pack(x) for x in (0,1,127,128,129,256,257)], [0,1,1,1,2,2,3])
    def test_record_bits(self):
        self.assertEqual(record_bits(4),141)
        self.assertEqual(record_bits(1133),158)
    def test_small_path(self):
        self.assertEqual(brandes_messages(4,3),18)
        self.assertEqual(distance_vector_messages(4,3,3),210)
    def test_urv_baselines(self):
        r=metadata()["URV"]
        self.assertEqual(brandes_messages(r["n"],r["m"]),12341064)
        self.assertEqual(distance_vector_messages(r["n"],r["m"],r["diameter"]),259282266)
