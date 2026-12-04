"""Check AST-preserving native suffix reservation and eligibility clipping."""
from pathlib import Path
import unittest
import numpy as np
import sentencepiece as spm
from exp_code.positional_intervention.analyze import read_json
from exp_code.positional_intervention.run_batch import ROOT
from scripts.direction2_constructs_late import candidate, select
from scripts.direction2_constructs_ops import edited_canvas,ast_readout


class LateBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seq=read_json(ROOT/'configs/direction2_constructs.json')['sequence']
        cls.d=read_json(ROOT/'configs/direction2_constructs_late.json')
        cls.tok=spm.SentencePieceProcessor(model_file=str(Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'))
        cls.code=('```python\ndef check_value(d, target):\n'+cls.d['condition']+
                  '    for value in d.values():\n        if value != target:\n            return False\n    return True\n```')
    def canvas(self,code):
        ids=self.tok.encode(code)
        return np.array(ids+[0]*(256-len(ids)))
    def test_entire_donor_and_original_function_are_preserved(self):
        x=self.canvas(self.code)
        g,why=candidate(self.tok,x,x,np.ones(256,bool),self.d,self.seq)
        self.assertIsNone(why)
        self.assertEqual(self.tok.decode(g['block']),self.d['condition'])
        moved=edited_canvas(np.array(g['scaffold']),g,'block_and_declaration')
        self.assertTrue(ast_readout(self.tok.decode(moved.tolist()),dict(name='check_value',block=self.d['condition']),self.seq)['declaration_immediately_before'])
        s=g['start'];n=g['length']
        np.testing.assert_array_equal(moved[s+6:s+6+n],x[s:s+n])
        np.testing.assert_array_equal(x[s+n:-6],moved[s+n+6:])
        acc=np.ones(256,bool);acc[s+3]=False
        self.assertIsNone(candidate(self.tok,x,x,acc,self.d,self.seq)[0])
        dirty=self.canvas(self.code.replace('    return True','    dummy = target\n    return True'))
        self.assertIsNone(candidate(self.tok,dirty,dirty,np.ones(256,bool),self.d,self.seq)[0])

    def test_earliest_active_step_and_no_terminal_edit(self):
        x=self.canvas(self.code)
        after=np.tile(x,(17,4,1))
        active=np.ones((17,4),bool);stop=np.zeros_like(active);accept=np.zeros_like(after,dtype=bool)
        accept[11:]=True
        stop[12,1]=True
        ev=dict(step=np.arange(17),active=active,stop=stop,accepted=accept,after=after)
        choice,_=select(self.tok,after[-1],ev,self.d,self.seq)
        self.assertEqual(choice[0],12)
        stop[10,1]=True
        self.assertIsNone(select(self.tok,after[-1],ev,self.d,self.seq)[0])


if __name__=='__main__':
    unittest.main()
