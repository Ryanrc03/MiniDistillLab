import unittest
from rewrite.evaluate import entities,resolve,summary,aligned
from rewrite.experiment import guard

class EvalTest(unittest.TestCase):
    def test_swap(self):
        self.assertEqual(resolve('A','B'),'A')
        self.assertEqual(resolve('A','A'),'?')
    def test_entity(self):
        self.assertEqual(entities("Asked $40 got $20","Asked $20 got $40"),(2,2,0,True))
        self.assertEqual(entities("I got $30","I got $20")[:3],(0,1,1))
    def test_bad(self):
        self.assertEqual(summary([0,1],[0,8])['accuracy'],.5)
        self.assertRaises(ValueError,aligned,[{'sample_id':0}]*2,2)
        self.assertRaises(ValueError,aligned,[],1)
        self.assertRaises(AssertionError,guard,'other')
