"""CPU gates for prefix eligibility, atomic writes, native restoration and the decision."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from alignment import ROOT, fixture_geometry, layouts, paired_plan, policy
from exp_code.positional_intervention.analyze import read_json
from readout import common_canvas, decision, first_step, tokenizer
from scripts.direction2_constructs_collect import run_unit, set_canvas
from scripts.direction2_constructs_ops import edited_canvas
from scripts.direction2_constructs_report import verified_unit
import test_canvas_debugger as tiny


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = policy()
        cls.plan = paired_plan(read_json(ROOT/cls.p['parent']/'design.json'), cls.p)
        cls.tok = tokenizer()
        cls.fixture, cls.geo = fixture_geometry(cls.tok, cls.plan, cls.p)
        cls.native = np.array(cls.p['full_native_prefix'] + [1]*(256-cls.p['header_end_exclusive']))

    def test_requires_untreated_active_unique_exact_prefix_and_room(self):
        p, g, native = self.p, self.geo, self.native
        self.assertTrue(layouts(native, True, g, p)[0]['eligible'])
        for expected, active, canvas in (
                ('active_at_breakpoint', False, native),
                ('prefix_exact', True, np.roll(native, 1)),
                ('fits_both_layouts', True, native[:len(g['scaffold'])])):
            check,pair = layouts(canvas, active, g, p)
            self.assertIn(expected, check['reasons'])
            self.assertFalse(pair)
        doubled = native.copy()
        doubled[80:93] = native[4:17]
        self.assertIn('unique_fence_and_header', layouts(doubled,True,g,p)[0]['reasons'])

    def test_both_layouts_have_identical_code_and_relative_treatments(self):
        p, native = self.p, self.native
        _,pair=layouts(native,True,self.geo,p)
        outputs={}
        for name,g in pair.items():
            base=common_canvas(native,g)
            self.assertEqual(base[len(g['scaffold']):].tolist(),native[len(g['scaffold']):].tolist())
            start=g['start']
            offset=0 if name=='row_zero' else 4
            self.assertEqual((start,start+g['width'],g['length']),(18+offset,24+offset,12))
            outputs[name]={}
            for arm in self.plan['sequence']['branches']:
                actual=edited_canvas(base,g,arm)
                if name=='native_prefix':
                    np.testing.assert_array_equal(actual[:17],native[:17])
                outputs[name][arm]=actual[offset:len(g['scaffold'])].tolist()
                if arm in ('block_and_declaration','repeat_combined'):
                    self.assertEqual(actual[start:start+18].tolist(),g['filler']+g['block'])
            self.assertEqual(self.tok.decode(g['filler']),'    dummy = 0\n')
        self.assertEqual(outputs['row_zero'],outputs['native_prefix'])

    def test_decision_requires_two_paired_workers_and_layout_specificity(self):
        rows=[dict(worker=i,layout=name,meets_criterion=False) for i in (1,2)
              for name in ('row_zero','native_prefix')]
        self.assertEqual(decision(rows[:2]),'incomplete_or_ineligible')
        self.assertEqual(decision(rows),'no_aligned_retention')
        rows[1]['meets_criterion']=True
        self.assertEqual(decision(rows),'mixed_aligned_retention')
        rows[3]['meets_criterion']=True
        self.assertEqual(decision(rows),'replicated_alignment_specific_retention')
        rows[0]['meets_criterion']=True
        self.assertEqual(decision(rows),'retention_in_both_layouts')
        with self.assertRaises(ValueError): decision([rows[0],rows[0]])

    def test_native_tiny_loop_all_branches_and_restore_after_failure(self):
        tiny.DebuggerTests.setUpClass()
        p=self.p
        _,pair=layouts(self.native,True,self.geo,p)
        ids=sorted(set(pair['native_prefix']['scaffold']+self.geo['filler']+[1]))
        encode={v:i for i,v in enumerate(ids)}
        self.assertLessEqual(len(ids),32)
        tok=self.tok
        class Decoder:
            def decode(self,row):
                return tok.decode([ids[x] if 0<=x<len(ids) else 107 for x in row])
        eng=tiny.DebuggerTests().engine(replace(tiny.DebuggerTests.loop,canvas_length=64))
        eng.until(1)
        clean=np.array([encode[t] for t in self.native[:64]],dtype=np.int32)
        set_canvas(eng,0,clean,np.arange(len(clean)))
        root=eng.state
        noop=lambda *args:None
        with tempfile.TemporaryDirectory() as tmp:
            for name in p['worker_order']['1']:
                g={k:([encode[t] for t in v] if isinstance(v,list) else v) for k,v in pair[name].items()}
                ctx=dict(geo=g,fixture=self.fixture,spec=self.plan['sequence'],preparation=name)
                path=Path(tmp)/name
                u=run_unit(eng,0,path,self.plan,'sequence',ctx,{},Decoder(),noop,noop,noop)
                self.assertIs(eng.state,root)
                self.assertTrue(all(u['checks'].values()))
                records=verified_unit(path,u,self.plan)
                self.assertEqual(list(records),p['branches'])
                self.assertEqual(records['scaffold']['edit']['before']['canvas'],common_canvas(clean,g).tolist())
                self.assertEqual(len(first_step(path,u,g)),5*(12+6))
            with patch.object(eng,'step',side_effect=RuntimeError('forced failure')), self.assertRaises(RuntimeError):
                run_unit(eng,0,Path(tmp)/'broken',self.plan,'sequence',ctx,{},Decoder(),noop,noop,noop)
            self.assertIs(eng.state,root)
            self.assertFalse(eng.snapshots)
            self.assertEqual(read_json(Path(tmp)/'broken/unit.json')['status'],'failed')


if __name__=='__main__':
    unittest.main()
