import unittest
import torch
from transformers import AutoTokenizer
from rewrite.experiment import BASE,pair,parse,target
from rewrite.evaluate import entities

class Loss(unittest.TestCase):
    def test_currency(self):
        self.assertEqual(entities('500£','£500'),(1,1,0,False))
    def test_loss(self):
        tok=AutoTokenizer.from_pretrained(BASE)
        row=dict(query='What?',intent='transfer_fee_charged',rewrite='Why was "it" charged?')
        for mode in ('e2','e3','e4','e1_gen'):
            x,y=pair(tok,row,mode)
            n=y.index(next(t for t in y if t!=-100))
            self.assertEqual(y[:n],[-100]*n)
            self.assertEqual(y[-1],tok.eos_token_id)
            self.assertEqual(tok.decode(y[n:-1]),target(row,mode))
            self.assertTrue(parse(target(row,mode),mode))
        z=torch.randn(3,5,7,requires_grad=True)
        y=torch.tensor([[-100,-100,2,3,1],[-100,4,0,-100,-100],[-100,-100,-100,6,4]])
        ce=torch.nn.functional.cross_entropy
        ce(z[:,:-1].reshape(-1,7),y[:,1:].reshape(-1)).backward()
        expected=z.grad.clone()
        z.grad=None
        for i in range(3):
            mask=y[i,1:]!=-100
            (ce(z[i,:-1][mask],y[i,1:][mask],reduction='sum')/7).backward()
        torch.testing.assert_close(expected,z.grad)
