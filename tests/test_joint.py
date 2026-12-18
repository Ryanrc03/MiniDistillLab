import unittest
from rewrite.prepare import check
from rewrite.experiment import parse,target

class Test(unittest.TestCase):
    def test_resume(self):
        rows=[dict(sample_id=i,query=str(i),intent='x',version='v') for i in range(5)]
        check(rows,list('01234'),['x']*5,'v')
        for k,v in [('intent','y'),('sample_id',3),('version','z')]:
            self.assertRaises(ValueError,check,rows[:4]+[dict(rows[4],**{k:v})],list('01234'),['x']*5,'v')
    def test_json(self):
        self.assertFalse(parse('{"rewrite":"x","rewrite":"y"}','e2'))
        self.assertFalse(parse('{"rewrite":"x","intent":"other"}','e3'))
        self.assertEqual(list(parse(target(dict(rewrite='q',intent='transfer_fee_charged'),'e4'),'e3')),['rewrite','intent'])
