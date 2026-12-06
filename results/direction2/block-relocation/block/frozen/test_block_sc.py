from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from block_sc import ROOT,eligibility,layout,protocol,prove,signature,write_rows
from collect_sc import run_unit
from exp_code.positional_intervention.analyze import read_json,write_json
from exp_code.positional_intervention.position_math import probabilities
from scripts.direction2_constructs_report import arrays
from score_sc import plot_cells,score_unit,structure
import test_canvas_debugger as tiny


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=protocol()
        cls.archive=arrays(ROOT/cls.p['parent']/'job-14257752/worker_1/custom_gate/native_events.npz')

    def test_screen_requires_real_conditional_and_matches_each_row(self):
        e,p=self.archive,self.p
        self.assertTrue(eligibility(e,p)['native_left'])
        for field in ('accepted','top_ids','top_probs','after','stop'):
            modified=dict(e);modified[field]=e[field].copy()
            if field=='stop': modified[field][2,3]=True
            elif field=='top_ids':modified[field][2,3,30,0]=123456
            elif field=='top_probs':modified[field][2,3,30,0]=0.1
            else: modified[field][2,3,30]=0
            self.assertFalse(eligibility(modified,p)['native_left'],field)
        modified=dict(e,after=e['after'].copy()); modified['after'][2,3,50]=123456
        self.assertTrue(eligibility(modified,p)['native_left'])
        self.assertFalse(eligibility(modified,p)['reserved_right'])

    def test_native_row_maps_preserve_suffix_and_block_semantics(self):
        p=self.p; native=self.archive['after'][2,3]
        for name,src,dst in [('native_left',28,22),('reserved_right',28,34)]:
            g=layout(p,name,46); common=native[g['prep']]; after=common[g['move']]
            self.assertEqual((g['conditional_source'],g['conditional_target']),(src,dst))
            np.testing.assert_array_equal(after[dst:dst+12],native[src:src+12])
            np.testing.assert_array_equal(after[g['start']:g['stop']],g['target'])
            outside=np.ones(256,bool);outside[g['start']:g['stop']]=False
            np.testing.assert_array_equal(after[outside],common[outside])
            if name=='native_left':
                np.testing.assert_array_equal(common,native)
            else:
                np.testing.assert_array_equal(common[40:46],native[17:23])
                np.testing.assert_array_equal(common[46:53],native[40:47])
                np.testing.assert_array_equal(native[47:53],[1]*6)

    def test_two_member_native_loop_and_independent_raw_replay(self):
        import jax
        from exp_code.common.canvas_debugger import CanvasDebugger
        from scripts.direction2_constructs_collect import set_canvas
        tiny.DebuggerTests.setUpClass()
        p=dict(self.p,member=1,canvas_length=64,step=1,horizon=3)
        labels=sorted(set(self.p['prefix']+sum(self.p['parts'].values(),[])+[1]))
        self.assertLess(len(labels),32)
        token_index={v:i for i,v in enumerate(labels)}
        p['parts']={k:[token_index[t] for t in row] for k,row in self.p['parts'].items()}
        p['end_tokens']=[]
        sampler=replace(tiny.DebuggerTests.loop,canvas_length=64)
        sampler=replace(sampler,sample_from_predictions=replace(sampler.sample_from_predictions,text_vocab_size=32))
        eng=CanvasDebugger(sampler=sampler,params=tiny.DebuggerTests.params,rng=jax.random.PRNGKey(19),batch_size=2)
        eng.until(1)
        source=np.array([token_index.get(int(t),0) for t in self.archive['after'][2,3,:64]],dtype=np.int32)
        set_canvas(eng,1,source,np.arange(64));root=eng.state; initial=signature(root)
        ids=set(sum(p['parts'].values(),[]))
        raw={i:{k:float(v[k]) for k in ids} for i,v in enumerate(probabilities(np.asarray(root.sc_logits[1],dtype=np.float32)))}
        class Tok:
            def decode(self,row):return ' '.join(map(str,row))
        eng.save('simulate')
        eng.run()
        native={k:np.stack([e[k] for e in eng.recorder.events]) for k in eng.recorder.events[0] if k!='position_offsets'}
        eng.restore('simulate')
        del eng.snapshots['simulate']
        first_carries=[]
        native_loop=eng._advance_native
        def observe_call(params,cache,mask,carry,stop_at):
            if int(carry.step)==p['step']:
                carried=np.asarray(carry.sc_embeddings)
                hashes=[[hashlib.sha256(row.tobytes()).hexdigest() for row in member] for member in carried]
                first_carries.append((np.asarray(carry.canvas).tolist(),hashes))
            return native_loop(params,cache,mask,carry,stop_at)
        eng._advance_native=observe_call
        noop=lambda *args:None
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);write_json(out/'step3_rows.json',initial)
            for name in ('native_left','reserved_right'):
                g=layout(p,name,46)
                first_carries.clear()
                unit=run_unit(eng,p,g,out/name,Tok(),noop,noop,noop,native)
                self.assertEqual(len(first_carries),len(p['arms']))
                for (actual_canvas,actual_embeddings),arm in zip(first_carries,p['arms'],strict=True):
                    applied=read_json(out/name/arm/'imposed_rows.json')
                    self.assertEqual(actual_canvas,applied['canvas'])
                    self.assertEqual(actual_embeddings,applied['sc_embeddings']['rows'])
                self.assertTrue(all(unit['checks'].values()))
                self.assertIs(eng.state,root)
                comp,steps,ends,pos=score_unit(out/name,1,p,g,initial,native,Tok(),(),raw)
                self.assertEqual(len(ends),7);self.assertEqual(len(pos),18*7)
                self.assertEqual(set(comp['cells']),{'neither','canvas_only','sc_only','both'})
                self.assertTrue(steps)
                control=read_json(out/name/'neither/imposed_rows.json')
                sc_only=read_json(out/name/'sc_only/imposed_rows.json')
                self.assertEqual(control['canvas'],sc_only['canvas'])
                self.assertNotEqual(control['sc_embeddings'],sc_only['sc_embeddings'])
                self.assertEqual(control['sc_logits']['rows'][0],sc_only['sc_logits']['rows'][0])
                ref=arrays(out/name/'neither/events.npz')
                shifted=arrays(out/name/'sc_only/events.npz')
                np.testing.assert_array_equal(ref['before'][p['step']],shifted['before'][p['step']])
                observed_changes=np.count_nonzero(ref['top_logits'][p['step'],1]!=shifted['top_logits'][p['step'],1])
                print('Tiny native first-step SC-only changed top-logit entries',name,int(observed_changes),
                      'of',ref['top_logits'][p['step'],1].size,flush=True)
                sc_only['sc_embeddings']['rows'][0][0]='unexpected'
                with self.assertRaises(ValueError):prove(control,sc_only,1,g['move'],False,True)
                broken=out/name/'repeat_both/terminal.json'
                broken.write_text('{}\n')
                with self.assertRaises(ValueError):score_unit(out/name,1,p,g,initial,native,Tok(),(),raw)
            with patch.object(eng,'step',side_effect=RuntimeError('forced')),self.assertRaises(RuntimeError):
                run_unit(eng,p,g,out/'interrupted',Tok(),noop,noop,noop,native)
            self.assertIs(eng.state,root);self.assertFalse(eng.snapshots)
            self.assertEqual(read_json(out/'interrupted/unit.json')['status'],'failed')
            with self.assertRaises(ValueError):write_rows(eng,1,list(range(64)),[4,4],True,True)

    def test_structural_endpoint_and_plot_keep_layouts_separate(self):
        fn='def clip_high(x, limit):\n    y = x\n    if x > limit:\n        y = limit\n    unused = 0\n    return y'
        self.assertTrue(structure(fn,'native_left')['intended_order'])
        self.assertFalse(structure(fn,'reserved_right')['intended_order'])
        self.assertFalse(structure('unparseable !','native_left')['conditional'])
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            cells={k:{'conditional':v} for k,v in zip(('neither','canvas_only','sc_only','both'),(1,3,5,12))}
            plot_cells(out,[dict(worker=1,layout='native_left',cells=cells)])
            self.assertGreater((out/'first-step-cells.png').stat().st_size,1000)


if __name__=='__main__':
    unittest.main()
