"""Independent checks of the raw-event analysis and terminal scoring."""
import dataclasses
from pathlib import Path
import tempfile
import unittest
import numpy as np
import sentencepiece as spm
import test_canvas_debugger as tiny

from exp_code.positional_intervention.analyze import read_json,write_json
from exp_code.positional_intervention.run_batch import ROOT
from scripts.direction2_constructs_collect import run_unit
from scripts.direction2_constructs_ops import geometry
from scripts.direction2_constructs_readout import first_step_positions, followup_decision
from scripts.direction2_constructs_report import decisions,functional,verified_unit,unit_analysis,late_function_score


class ReportTests(unittest.TestCase):
    def test_raw_reanalysis_and_detection_of_missing_observations(self):
        tiny.DebuggerTests.setUpClass()
        plan=read_json(ROOT/'configs/direction2_constructs.json')
        spec=plan['sequence'];fx=spec['fixtures'][0]
        tok=spm.SentencePieceProcessor(model_file=str(Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'))
        real=geometry(tok,fx,spec)
        lookup=sorted(set(real['scaffold']+real['filler']))
        fwd={t:i for i,t in enumerate(lookup)}
        g={k:([fwd[t] for t in v] if isinstance(v,list) else v) for k,v in real.items()}
        class Decoder:
            def decode(self,ids):
                return tok.decode([lookup[t] if t<len(lookup) else 107 for t in ids])
        # Match the analysis canvas width; the tiny transformer retains its 32-token vocabulary.
        loop=dataclasses.replace(tiny.DebuggerTests.loop,canvas_length=256)
        eng=tiny.DebuggerTests().engine(loop)
        eng.until(1)
        native=tiny.DebuggerTests().engine(loop)
        native.run()
        ev={k:np.stack([e[k] for e in native.recorder.events]) for k in native.recorder.events[0]}
        ctx=dict(geo=g,fixture=fx,spec=spec)
        cfg=dict(plan,cases=[{'id':fx['name']}])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sequence_clip_low'
            noop=lambda *args:None
            report=run_unit(eng,0,path,cfg,'sequence',ctx,ev,Decoder(),noop,noop,noop)
            u=unit_analysis(1,path,report,cfg,ev,Decoder())
            score=decisions([u],u['steps'])['fixed_scaffold']
            self.assertEqual(score['measured'],1)
            self.assertEqual(len(u['arms']),7)
            self.assertIsNone(score['across_both_processes_and_planned_cases'])
            rows = list(first_step_positions(path, 1, fx['name']))
            self.assertEqual(len(rows), 4 * (g['length'] + g['width']))
            full = [row for row in rows if row['arm'] == 'block_and_declaration']
            self.assertEqual([row['imposed_id'] for row in full], g['filler'] + g['block'])
            obs=path/'scaffold/observations.json'
            write_json(obs,read_json(obs)[:-1])
            with self.assertRaisesRegex(ValueError,'checksum'):
                verified_unit(path,report,cfg)

    def test_reverse_sign_decision_requires_all_four_verified_comparisons(self):
        summary = read_json(ROOT/'results/direction2/constructs/h100-14257752/summary.json')
        self.assertEqual(followup_decision(summary), 'not_triggered')
        prepared = summary['decisions']['fixed_scaffold']
        for row in prepared['instances']:
            row['case_criterion'] = True
        prepared.update(criterion_met=4, across_both_processes_and_planned_cases=True)
        self.assertEqual(followup_decision(summary), 'triggered')
        summary['workers']['2']['status'] = 'interrupted'
        self.assertEqual(followup_decision(summary), 'incomplete_primary')
        summary['workers']['2']['status'] = 'complete'
        prepared['instances'][0] = prepared['instances'][1]
        self.assertEqual(followup_decision(summary), 'incomplete_primary')

    def test_isolated_function_examples_and_unsupported_code(self):
        tests=('assert clip_low(-2)==0','assert clip_low(3)==3')
        self.assertEqual(functional('def clip_low(x):\n    if x < 0:\n        x=0\n    return x\n',tests),'passed')
        self.assertEqual(functional('def clip_low(x):\n    return x\n',tests),'failed')
        self.assertEqual(functional('def clip_low(x):\n    return eval(x)\n',tests),'outside AST allowlist')
        self.assertEqual(functional(None,tests),'no complete target function')

    def test_registered_mbpp_function_uses_restricted_dictionary_harness(self):
        tests=read_json(ROOT/'configs/debugger_run.json')['plans']['mbpp']['cases'][1]['tests']
        source='def check_value(d, target):\n    if not d:\n        return False\n    for value in d.values():\n        if value != target:\n            return False\n    return True\n'
        self.assertEqual(late_function_score(source,tests),'passed')
        self.assertEqual(late_function_score(source.replace('.values()', '.clear()'),tests),'outside AST allowlist')


if __name__=='__main__':
    unittest.main()
