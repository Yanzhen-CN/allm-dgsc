import dataclasses
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jax
import numpy as np

from exp_code.common.canvas_debugger import CanvasDebugger
from exp_code.positional_intervention.analyze import read_json, write_json
from exp_code.positional_intervention.batch_gates import save_events
from exp_code.positional_intervention.position_math import probabilities
from exp_code.positional_intervention.resident_position import probe
from exp_code.positional_intervention.run_viability import check_device_doses, qualifying
from exp_code.positional_intervention.viability_analysis import validate_pair
from exp_code.positional_intervention.viability_device import CONFIG
from exp_code.positional_intervention.viability_math import calibrate, dose_metrics, paired_spatial, select_arm
from exp_code.positional_intervention.viability_representation import compare, stored_probs
import test_canvas_debugger as fixtures


class ViabilityTests(unittest.TestCase):
    def test_fit_requires_reversal_and_excludes_both_edit_rows(self):
        cfg = read_json(CONFIG)
        site = dict(left=42,token=99,neighbors=[11,12,13])
        grid = np.random.default_rng(2).uniform(.001,.15,(3,25))
        def pred(d):
            return dict(phase='next_model_prediction',completed_step=3,records=[
                dict(position=p,token_id=t,probability=float(grid[i,p-31-d]),active_at_last_step=True)
                for i,t in enumerate(site['neighbors']) for p in range(34,52)])
        b,r,l = pred(0),pred(1),pred(-1)
        good = paired_spatial(dict(baseline=b,right=r,left=l),site,cfg)
        self.assertTrue(good['coherent'])
        self.assertAlmostEqual(good['odd_gradient_cosine'],1)
        same = paired_spatial(dict(baseline=b,right=r,left=r),site,cfg)
        self.assertFalse(same['pooled_both'])
        self.assertEqual(same['odd_rms'],0)
        for obs in (b,r,l):
            for row in obs['records']:
                if row['position'] in (42,43):
                    row['probability']=999
        self.assertEqual(good,paired_spatial(dict(baseline=b,right=r,left=l),site,cfg))

    def test_baseline_word_selection_tie_and_special_pieces(self):
        cfg=read_json(CONFIG)
        values=np.zeros((14,12),np.float32)
        values[3:5,4:6]=4
        values[7:9,4:6]=4
        values[0,6:8]=2
        values[1,8:10]=2
        values[2,10:12]=1
        decode=lambda i:['','','','','hello','world','<special>','+','\n','    ','.',')'][i]
        site=select_arm(values,np.zeros(100),cfg,'lexical',decode)
        self.assertEqual((site['left'],site['token']),(39,4))
        self.assertNotIn(6,site['neighbors'])
        self.assertNotIn(4,site['neighbors'])
        self.assertFalse(select_arm(values,np.zeros(100),cfg,'lexical',lambda i:'!')['eligible'])

    def test_stored_rounding_and_control(self):
        cfg=read_json(CONFIG)
        rows=np.array([[64,64,63,62,-np.inf],[64,65,64,62,-np.inf]],np.float32)
        plan=calibrate(rows,0,'float32',cfg['dose'])
        self.assertTrue(plan['eligible'])
        self.assertFalse(dose_metrics([dict(loss=.11,gain=.09),dict(loss=.11,gain=.09)],.1,cfg['dose'])['eligible'])
        result=compare(rows,0,cfg['dose'])
        self.assertEqual(result['representations']['original']['zero_tv'],[0.,0.])
        self.assertTrue(result['representations']['centered']['passes'])
        self.assertFalse(result['representations']['original']['passes'])
        self.assertTrue(np.all(stored_probs(rows,True)[:,-1]==0))

    def test_holdouts_require_two_eligible_coherent_workers(self):
        yes=dict(status='complete',arms={'quote':dict(status='complete',coherent=True),'lexical':dict(status='skipped')})
        arms=['quote','lexical']
        self.assertEqual(qualifying([yes,yes],arms),['quote'])
        self.assertEqual(qualifying([yes],arms),[])
        self.assertEqual(qualifying([yes,{'status':'failed'}],arms),[])
        no=dict(status='complete',arms={'quote':dict(status='complete',coherent=False),'lexical':dict(status='skipped')})
        self.assertEqual(qualifying([yes,no],arms),[])

    def test_paired_pipeline_real_tiny_model_and_device_failure_restoration(self):
        fixtures.DebuggerTests.setUpClass()
        loop=dataclasses.replace(fixtures.DebuggerTests.loop,canvas_length=18)
        def fresh():
            return CanvasDebugger(sampler=loop,params=fixtures.DebuggerTests.params,rng=jax.random.PRNGKey(11),batch_size=1)
        class Tokenizer:
            def decode(self,ids):
                return str(np.asarray(ids).tolist())
        cfg={**read_json(CONFIG),'step':1,'horizon':2}
        engine=fresh()
        engine.until(1)
        base=engine.state
        rows=np.array(base.sc_logits[0,8:10],dtype=np.float32)
        token=int(np.argmax(probabilities(rows).min(axis=0)))
        plan=calibrate(rows,token,str(base.sc_logits.dtype),cfg['dose'])
        self.assertTrue(plan['eligible'])
        site=dict(token=token,left=8,right=9,neighbors=[k for k in range(4) if k!=token][:3])
        chosen=dict(site=site,calibration=plan)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with patch('exp_code.positional_intervention.resident_position._isolation',side_effect=RuntimeError('injected')):
                with self.assertRaisesRegex(RuntimeError,'injected'):
                    check_device_doses(engine,folder,chosen,0,cfg)
            self.assertIs(engine.state,base)
            self.assertFalse(engine.snapshots)
            check_device_doses(engine,folder,chosen,0,cfg)
            native=folder/'native'
            native.mkdir()
            control=fresh()
            control.run()
            events=control.recorder.events
            save_events(native/'native_events.npz',events)
            write_json(native/'gate.json',dict(focus_stop_step=next((e['step']+1 for e in events if e['stop'][0]),None)))
            for direction,src,dst in [('right',8,9),('left',9,8)]:
                probe(engine,source=src,target=dst,token=token,fraction=plan[direction]['fraction'],horizon=2,batch=0,
                      case_id='tiny:1',seed=11,tokenizer=Tokenizer(),output=folder/direction,neighbors=site['neighbors'],
                      host_controls=True)
            with patch('exp_code.positional_intervention.analyze.plots'):
                result=validate_pair(folder,site,plan,cfg,native,0,11,'tiny:1')
            self.assertEqual(result['status'],'complete')
            self.assertTrue(result['dose']['eligible'])
            self.assertIs(engine.state,base)
