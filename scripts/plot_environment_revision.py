"""Plot archived math cycles and the minimal agent case from measured CSV traces."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--scenario')
    args=parser.parse_args();root=args.archive
    dest=root/'figures';dest.mkdir(exist_ok=True)
    branches=csv_rows(root/'branches.csv')
    if args.scenario:branches=[r for r in branches if r['scenario']==args.scenario]
    file_prefix=args.scenario+'-' if args.scenario else ''
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    math={r['condition']:r for r in branches if r['source_case']=='gsm8k:480'}
    styles={'hold_new':('Keep updated facts','#333333'),
            'alternating_reuse':('Alternating facts, retain SC','#1672b8'),
            'alternating_reset':('Alternating facts, reset SC at switches','#d36b17')}
    if all(c in math for c in styles):
        fig,axes=plt.subplots(3,1,figsize=(10,8.5),sharex=True,
                             gridspec_kw={'height_ratios':[1.1,1,1]})
        for condition,(label,color) in styles.items():
            p=root/math[condition]['archive_dir']
            meta=json.loads((p/'branch.json').read_text(encoding='utf-8'))
            semantic=csv_rows(p/'semantic_steps.csv')
            axes[0].plot([int(r['completed_step']) for r in semantic],
                [float(json.loads(r['answer_json'])) if r['parseable']=='True' else float('nan') for r in semantic],
                marker='o',ms=2.8,color=color,label=label)
            with gzip.open(p/(meta['tokens_csv']+'.gz'),'rt',encoding='utf-8-sig',newline='') as f:
                tokens=[r for r in csv.DictReader(f) if int(r['canvas_position'])==101]
            categorical=[0 if r['accepted']=='False' else 1 if r['output_token']=='2' else 2 if r['output_token']=='4' else 3 for r in tokens]
            axes[1].step([int(r['step_number']) for r in tokens],categorical,where='post',color=color)
            steps=csv_rows(p/meta['steps_csv'])
            axes[2].plot([int(r['step_number']) for r in steps],
                         [float(r['mean_entropy']) for r in steps],color=color)
        for ax in axes:
            for x in (5.5,12.5,19.5):ax.axvline(x,color='#777777',ls='--',lw=.8)
            ax.grid(alpha=.18)
        axes[0].set(title='One ongoing generation follows repeated context updates',ylabel='Extracted answer')
        axes[0].legend(fontsize=8,loc='lower right')
        axes[1].set(ylabel='Position 101',yticks=[0,1,2,3],
                    yticklabels=['Re-noised','Accepted 2','Accepted 4','Other accepted'])
        axes[2].set(yscale='log',ylabel='Mean raw entropy (nats)',xlabel='Completed denoising step')
        fig.text(.5,.015,'Facts alternate after steps5/12/19; hold control changes only after5. Gaps are unparseable answers.\n'
            'The initial old answer need not be visible before step5. One prompt/seed; raw-canvas entropy is not reasoning quality.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.055,1,1));fig.savefig(dest/(file_prefix+'math_cycles.png'),dpi=180);plt.close(fig)
    agent={r['condition']:r for r in branches if r['source_case'].startswith('agent:')}
    if all(c in agent for c in ('late_unchanged','late_reuse','late_reset_once')):
        agent_series=[('late_unchanged','Road stays open','#333333'),
                      ('late_reuse','Road closes; retain SC','#1672b8'),
                      ('late_reset_once','Road closes; reset SC once','#d36b17')]
    elif all(c in agent for c in ('reuse_control','reset_once')):
        agent_series=[('reuse_control','Road closes; retain SC','#1672b8'),
                      ('reset_once','Road closes; reset SC once','#d36b17')]
    elif all(c in agent for c in ('unchanged_context','prefix_reuse')):
        agent_series=[('unchanged_context','Road stays open','#333333'),
                      ('prefix_reuse','Road closes; retain SC','#1672b8')]
    else:agent_series=[]
    if agent_series:
        fig,axes=plt.subplots(2,1,figsize=(9.5,5.7),sharex=True)
        for condition,label,color in agent_series:
            p=root/agent[condition]['archive_dir']
            meta=json.loads((p/'branch.json').read_text(encoding='utf-8'))
            semantic=csv_rows(p/'semantic_steps.csv')
            y=[]
            for r in semantic:
                answer=json.loads(r['answer_json'])
                y.append(0 if answer is None else 1 if answer=='S>A>G' else 2 if answer=='S>B>G' else 3)
            axes[0].step([int(r['completed_step']) for r in semantic],y,where='post',color=color,label=label)
            steps=csv_rows(p/meta['steps_csv'])
            axes[1].plot([int(r['step_number']) for r in steps],[float(r['mean_entropy']) for r in steps],color=color)
        for ax in axes:
            ax.axvline(int(agent[agent_series[0][0]]['breakpoint'])+.5,color='#9b3333',ls='--',lw=1);ax.grid(alpha=.18)
        axes[0].set(title='Delivery planning under an environment-state update',
                    yticks=[0,1,2,3],yticklabels=['No parsed route','S → A → G','S → B → G','Other route'])
        axes[0].legend(fontsize=8)
        axes[1].set(yscale='log',ylabel='Mean raw entropy (nats)',xlabel='Completed denoising step')
        boundary=agent[agent_series[0][0]]['breakpoint']
        fig.text(.5,.015,f'A→G closes after step{boundary}. Routes shown are parsed declarations; final action execution is checked separately.\n'
            'One synthetic planning task; actions execute on a sandbox state copy after generation.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.065,1,1));fig.savefig(dest/(file_prefix+'agent_rerouting.png'),dpi=180);plt.close(fig)


if __name__=='__main__':main()
