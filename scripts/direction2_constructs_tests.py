"""Regression tests for construct selection, sequential control branches and restoration."""
import dataclasses
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jax
import numpy as np
import sentencepiece as spm
import test_canvas_debugger as tiny

from exp_code.positional_intervention.analyze import read_json
from exp_code.positional_intervention.position_math import probabilities
from exp_code.positional_intervention.run_batch import ROOT
from scripts.direction2_constructs_collect import run_unit
from scripts.direction2_constructs_ops import (ast_readout, geometry, edited_canvas, block_readout, natural_geometry,
    prepared_binding, centered_rows, balanced_reference, select_sites, allowed_for_fixture)


class Constructs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=read_json(ROOT/'configs/direction2_constructs.json')
        cls.spec=cls.plan['sequence']
        cls.extra=read_json(ROOT/'configs/direction2_constructs_secondary.json')
        model=Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'
        cls.tok=spm.SentencePieceProcessor(model_file=str(model))
        tiny.DebuggerTests.setUpClass()

    def test_atomic_complete_if_and_disjoint_controls(self):
        for fx in self.spec['fixtures']:
            g=geometry(self.tok,fx,self.spec)
            base=np.array([*g['scaffold'],21,22,23,24,25,26,27])
            s,n,k=g['start'],g['length'],g['width']
            outputs={a:edited_canvas(base,g,a) for a in self.spec['branches']}
            both=outputs['block_and_declaration']
            self.assertTrue(block_readout(both,g)['joint_exact'])
            self.assertTrue(ast_readout(self.tok.decode(both.tolist()),fx,self.spec)['declaration_immediately_before'])
            np.testing.assert_array_equal(both[s+k:s+k+n],base[s:s+n])
            np.testing.assert_array_equal(both[s+n+k:],base[s+n+k:])
            first,second=outputs['declaration_only'],outputs['block_only']
            self.assertFalse(np.any((first!=base)&(second!=base)))
            np.testing.assert_array_equal(np.where(first!=base,first,second),both)
            np.testing.assert_array_equal(outputs['self_copy'],base)
            np.testing.assert_array_equal(outputs['repeat_combined'],both)
            self.assertFalse(block_readout(outputs['keyword_and_declaration'],g)['joint_exact'])

    def test_real_tokenizer_natural_full_span_and_suffix_preserved(self):
        fx=self.spec['fixtures'][0]
        text=fx['prefix']+fx['block']+fx['suffix']
        x=np.array(self.tok.encode(text)+[107]*24)
        context,why=natural_geometry(self.tok,x,x,fx,self.spec)
        self.assertIsNone(why)
        g=context['geo']
        current=x.copy()
        current[:len(g['scaffold'])]=g['scaffold']
        moved=edited_canvas(current,g,'block_and_declaration')
        self.assertTrue(ast_readout(self.tok.decode(moved.tolist()),fx,self.spec)['declaration_immediately_before'])
        z=g['original_closing_fence_end']
        np.testing.assert_array_equal(x[g['start']+g['length']:z],moved[g['start']+g['length']+6:z+6])
        other=np.array(self.tok.encode(text.replace('if y < 0','if y > 0'))+[107]*24)
        self.assertIsNone(natural_geometry(self.tok,x,other,fx,self.spec)[0])
        self.assertFalse(allowed_for_fixture('def clip_low(x):\n    return eval(x)\n'))
        self.assertTrue(allowed_for_fixture(ast_readout(text,fx,self.spec)['source']))

    def test_centered_family_transfer_and_site_alignment(self):
        raw=np.array([61,61,62,-np.inf,62,60,55],np.float32)
        groups=[[0,1],[2,4]]
        ref=balanced_reference(raw,groups,.25)
        p=probabilities(ref.astype(np.float32))
        for idx in groups:
            self.assertAlmostEqual(p[idx].sum(),.25,places=3)
        rows,dose=centered_rows(ref.astype(np.float32),*groups,self.plan['identifier'])
        self.assertTrue(dose['eligible'])
        self.assertLess(dose['measured']['sham']['tv'],1e-10)
        self.assertTrue(np.isneginf(rows['toward_original'][3]))
        for spec in self.extra['controlled_identifier']['fixtures']:
            site=prepared_binding(self.tok,spec,0,2)['site']
            self.assertEqual(site['mirrors'],[2*site['binder']-p for p in site['uses']])

    def test_organic_screen_freezes_identity_and_step_on_repeat(self):
        cfg=dict(self.plan,cases=[{'id':'one'}])
        final=np.zeros((1,30),int)
        native=dict(step=np.arange(6),stop=np.zeros((6,1),bool),active=np.ones((6,1),bool))
        base=dict(function='one',name='n',alternative='x',binder=12,uses=[10,15],mirrors=[14,9],score=.2)
        with patch('scripts.direction2_constructs_ops.examine',return_value=dict(eligible=[base])), \
             patch('scripts.direction2_constructs_ops.normalize_role',return_value=('comprehension target','Name')):
            one=select_sites(self.tok,final,native,cfg)['selected']
            self.assertEqual(one[0]['step'],2)
            self.assertEqual(select_sites(self.tok,final,native,cfg,one)['selected'],one)
            self.assertFalse(select_sites(self.tok,final,native,cfg,[dict(one[0],alternative='v')])['selected'])
        native['stop'][0]=True
        self.assertFalse(select_sites(self.tok,final,native,cfg)['selected'])

    def test_tiny_native_loop_all_sequence_conditions_and_failure_restore(self):
        fx=self.spec['fixtures'][0]
        g=geometry(self.tok,fx,self.spec)
        all_ids=sorted(set(g['scaffold']+g['filler']))
        mapped={v:i for i,v in enumerate(all_ids)}
        tok=self.tok
        class ShortTokenizer:
            def decode(self,ids):
                return tok.decode([all_ids[i] if 0<=i<len(all_ids) else 107 for i in ids])
        geo={k:([mapped[t] for t in v] if isinstance(v,list) else v) for k,v in g.items()}
        eng=tiny.DebuggerTests().engine(dataclasses.replace(tiny.DebuggerTests.loop,canvas_length=len(g['scaffold'])+5))
        eng.until(1)
        state=eng.state
        ctx=dict(geo=geo,fixture=fx,spec=self.spec)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            noop=lambda *args:None
            out=run_unit(eng,0,root/'valid',self.plan,'sequence',ctx,{},ShortTokenizer(),noop,noop,noop)
            self.assertEqual(out['status'],'complete')
            self.assertTrue(all(out['checks'].values()))
            self.assertEqual(len(out['branches']),7)
            self.assertLessEqual(out['branches']['scaffold']['observed'],3)
            self.assertIs(eng.state,state)
            self.assertFalse(eng.snapshots)
            with patch.object(eng,'step',side_effect=RuntimeError('simulated interruption')),self.assertRaises(RuntimeError):
                run_unit(eng,0,root/'invalid',self.plan,'sequence',ctx,{},ShortTokenizer(),noop,noop,noop)
            self.assertIs(eng.state,state)
            self.assertFalse(eng.snapshots)
            self.assertEqual(read_json(root/'invalid/unit.json')['status'],'failed')

    def test_tiny_native_loop_single_binding_balanced_control(self):
        eng=tiny.DebuggerTests().engine(dataclasses.replace(tiny.DebuggerTests.loop,canvas_length=14))
        eng.until(1)
        state=eng.state
        context=dict(site=dict(binder=6,uses=[4,9],mirrors=[8,3]),families=[[1,2],[3,4]],
                     preparation='balanced_binding',reference_family_mass=.25,scaffold=[1]*12)
        class Tokenizer:
            def decode(self,ids):
                return str(list(ids))
        with tempfile.TemporaryDirectory() as temp:
            noop=lambda *args:None
            report=run_unit(eng,0,Path(temp)/'role',self.plan,'identifier',context,{},Tokenizer(),noop,noop,noop)
            self.assertEqual(report['status'],'complete')
            self.assertTrue(report['checks']['sham_qualified'])
            self.assertTrue(report['checks']['repeat_full_state_trace_observations_equal'])
            self.assertIs(eng.state,state)
            self.assertFalse(eng.snapshots)


if __name__=='__main__':
    unittest.main()
