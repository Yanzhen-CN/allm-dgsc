"""Plot the baseline-aligned role comparison and the previously documented rename."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.direction2_archive_paths import archived_output
from exp_code.positional_intervention.analyze import read_json, require, sha256, write_csv, write_json


def build(study, output):
    source = study/'positional_roles_aligned/summary.json'
    analysis = read_json(source)
    rows = analysis['comparisons']
    require(all(r['aligned'] for r in rows), 'Missing role alignment')
    selected = 'pilot_t2_return_half'
    example = next(r for r in rows if r['probe'] == selected and r['branch'] == 'forward')
    dataset = analysis['source_hashes'][selected]
    ids = {}
    for name in ('baseline', 'forward'):
        path = archived_output(dataset['source'])/name/'mbpp-277.npz'
        require(sha256(path) == dataset['branches'][name]['mbpp-277.npz'], 'Changed focus trace')
        with np.load(path, allow_pickle=False) as trace:
            ids[name] = {field:trace[field] for field in ('sampled', 'accepted', 'after')}
    roles = sorted(int(p) for p in example['baseline_role_tokens'])
    observations = []
    for step in range(example['first_followup'], min(example['baseline_endpoint_step'], example['edited_endpoint_step'])+1):
        obs = dict(completed_step=step)
        for field in ('sampled', 'accepted', 'after'):
            a, b = [ids[k][field][step-1] for k in ('baseline','forward')]
            changed = np.flatnonzero(a != b).tolist()
            obs['role_'+field] = [p for p in changed if p in roles]
            obs['changed_'+field+'_elsewhere'] = [p for p in changed if p not in roles]
        observations.append(obs)
    output.mkdir()
    write_json(output/'rename_trajectory.json',dict(comparison=selected,branch='forward',baseline='baseline',
            focus_sites=roles,first_followup=example['first_followup'],last_joint_step=observations[-1]['completed_step'],
            both_focus_stopped=example['terminal'],records=observations,source_sha256=sha256(source),
            plot_source_sha256=sha256(Path(__file__))))
    write_csv(output/'comparison.csv',[{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in rows])
    items = list(dict.fromkeys(r['probe'] for r in rows))
    labels={'manual_quote_half':'Manual · quote ½', 'pilot_t2_quote_half':'Pilot · step 2 quote ½',
            'pilot_t2_return_half':'Pilot · step 2 return ½', 'pilot_t4_return_half':'Pilot · step 4 return ½',
            'pilot_t2_quote_full':'Pilot · step 2 quote full', 'pilot_t2_return_full':'Pilot · step 2 return full'}
    for n in range(1,4):
        labels[f'prior_process_{n}'] = f'H100 repeat {n} · quote full'
    fig, (ax, trace_ax) = plt.subplots(1,2,figsize=(11,4.8),width_ratios=(1.55,1),constrained_layout=True)
    for side, color, marker, offset in [('forward','#17638a','o',-.12), ('reverse','#ab5623','s',.12)]:
        sub=[r for r in rows if r['branch']==side]
        lo=np.array([r['role_minus_mirror_low'] for r in sub])
        hi=np.array([r['role_minus_mirror_high'] for r in sub])
        center=(lo+hi)*.5
        y=np.array([items.index(r['probe']) for r in sub])+offset
        ax.errorbar(center,y,xerr=(hi-lo)*.5,fmt=marker,ms=5,capsize=2,color=color,label=side.capitalize())
    ax.axvline(0,linewidth=.9,color='#707780',zorder=-1)
    ax.set(yticks=range(len(items)),yticklabels=[labels[k] for k in items],
           xlabel='Change in short-name probability\nat role sites minus distance controls',
           title='First follow-up across nine probes')
    ax.invert_yaxis()
    ax.legend(loc='upper right',frameon=False)
    ax.grid(axis='x',alpha=.16)
    for field,label,color,symbol in [('sampled','Sampled token','#17638a','o'),('after','Canvas token','#81324a','s'),
                                     ('accepted','Acceptance','#a06528','^')]:
        trace_ax.plot([r['completed_step'] for r in observations],[len(r['role_'+field]) for r in observations],
                      marker=symbol,linewidth=1.6,color=color,label=label)
    trace_ax.set(xlabel='Completed denoising step',ylabel='Changed sites out of five',ylim=(-.22,5.3),
                 title='Step 2 half-return forward edit',yticks=range(6),xticks=[r['completed_step'] for r in observations])
    trace_ax.legend(loc='best',frameon=False)
    trace_ax.grid(axis='y',alpha=.16)
    fig.savefig(output/'role_response.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    build(args.study.resolve(),args.output.resolve())
