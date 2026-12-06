"""Replay the row-zero reference from job 14257752. These are prior results."""
from pathlib import Path
import sys

from alignment import ROOT, policy
from exp_code.positional_intervention.analyze import read_json, sha256, write_json
from gemma.gm.text._tokenizer import Gemma4Tokenizer
from readout import first_step, tokenizer, transport
from scripts.direction2_constructs_report import arrays, native_checks, unit_analysis


def historical_reference(out):
    p = policy()
    parent = ROOT/p['parent']
    plan = read_json(parent/'design.json')
    tok = tokenizer()
    st = Gemma4Tokenizer.special_tokens
    ends = tuple(int(i) for i in (st.EOS, st.END_OF_TURN, st.BEGIN_OF_TOOL_RESPONSE))
    workers = []
    for index in (1,2):
        folder = parent/f"job-{p['parent_job']}"/f'worker_{index}'
        transport(folder)
        checked = native_checks(folder,ends)
        unit_path = folder/'sequence_clip_high'
        unit = read_json(unit_path/'unit.json')
        geometry = read_json(unit_path/'geometry.json')['geometry']
        raw = arrays(folder/'custom_gate/native_events.npz')
        verified = unit_analysis(index,unit_path,unit,plan,raw,tok,ends)
        points = first_step(unit_path,unit,geometry)
        arms = []
        for arm in p['branches']:
            endpoint = next(x for x in verified['arms'] if x['arm']==arm)
            rows = [x for x in points if x['arm']==arm]
            counts = {region:{col:sum(x[col] for x in rows if x['region']==region)
                              for col in ('sampled_match','emitted_match','accepted')}
                      for region in ('destination','filler')}
            arms.append(dict(arm=arm,first_native_step=p['completed_step']+1,
                             first_joint=endpoint['first_joint'],counts=counts,
                             last_step=endpoint['last_step'],stop=endpoint['stop'],
                             final_text_equal=endpoint.get('final_text_equal')))
        workers.append(dict(worker=index,unit_sha256=sha256(unit_path/'unit.json'),raw_checks=unit['checks'],
                            gpu=checked['gpus'][0]['name'],checkpoint_sha256=checked['checkpoint_sha256'],arms=arms))
    write_json(out,dict(reference_job=p['parent_job'],case=p['case'],layout='archived original row-zero only',
                        fresh_layout_results=0,workers=workers))


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    if dest.exists():
        raise FileExistsError(dest)
    historical_reference(dest)
