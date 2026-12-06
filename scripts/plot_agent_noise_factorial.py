"""Render the eight same-worker cells from archived measured agent outcomes."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    root=parser.parse_args().archive
    with (root/'branches.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    cells={};sources=set();records=[]
    for r in rows:
        if r['condition'].endswith('_repeat'):continue
        folder=root/r['archive_dir']
        b=json.loads((folder/'branch.json').read_text(encoding='utf-8'))
        s=b['semantic_score'];detail=s['details']
        key=(r['initial_context'],r['edit_kind']=='initial_noise',r['sc_policy'])
        assert key not in cells,key
        cells[key]=dict(route=s['answer'],passed=s['correct'],stop=r['focus_total_steps'])
        sources.add(b['edits'][0]['source_canvas_sha256'])
        records.append(dict(context=key[0],canvas_initial_noise=key[1],sc_policy=key[2],
            route=s['answer'],goal_valid=s['correct'],native_stop=r['focus_total_steps'],
            goal_delivered=detail.get('delivered',False),executed_cost=detail.get('executed_cost'),
            source_canvas_sha256=b['edits'][0]['source_canvas_sha256'],archive_dir=r['archive_dir']))
    assert len(cells)==8 and len(sources)==1,'Need all eight matched-source cells'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.5),sharey=True)
    for context,title,ax in zip(('old','new'),('Road remains open','A → G road closes'),axes,strict=True):
        ax.set(xlim=(-.5,1.5),ylim=(1.5,-.5),xticks=[0,1],
               xticklabels=['Keep SC','Clear SC once'],yticks=[0,1],
               yticklabels=['Keep canvas','Re-noise 2 sites'],title=title)
        for row,noise in enumerate((False,True)):
            for col,sc in enumerate(('reuse','reset')):
                c=cells[(context,noise,sc)]
                ax.add_patch(plt.Rectangle((col-.5,row-.5),1,1,facecolor='#dcefdc' if c['passed'] else '#f5dddd',edgecolor='white',lw=3))
                text=c['route'].replace('>',' → ')+'\n'+('Valid delivery' if c['passed'] else 'Blocked delivery')+f"\nNative stop: {c['stop']}"
                ax.text(col,row,text,ha='center',va='center',fontsize=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('Late environment update: local canvas noise and SC reset act jointly',fontsize=13)
    fig.text(.5,.025,'One prompt, seed and valid source plan at step3; all cells run in the SAME recovery worker.\n'
        'Only two old A tokens receive their original random noise; no B token is supplied. Native time/RNG/stopping remain active.',
        ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.11,1,.92))
    dest=root/'figures';dest.mkdir(exist_ok=True)
    fig.savefig(dest/'agent_joint_effect.png',dpi=190);plt.close(fig)
    with (root/'noise_factorial.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


if __name__=='__main__':main()
