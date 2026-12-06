"""Plot the registered relocation screen for each archived resident process."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from exp_code.positional_intervention.analyze import read_json, require, sha256

def plot(h100, a6000, protocol_path, output):
    protocol = read_json(protocol_path)
    require(sha256(a6000) == protocol['spelling_source_sha256'], 'Earlier screen changed')
    current = read_json(h100)
    require(current['protocol_sha256'] == sha256(protocol_path), 'H100 screen used a different protocol')
    groups=[('One H100, job 14229213',[r['frozen_decisions'] for r in current['reports']]),
            ('Two A6000s, job 14234452',[r['screen'] for r in read_json(a6000)])]
    colors=['#eff1f4','#8ea6bb','#d69b64','#24755d']
    labels=['Native generation stopped','Terminal conditional absent','Current function unavailable','Eligible to move']
    fig, axes=plt.subplots(2,1,sharex=True,figsize=(9.4,4.6))
    for ax,(title,rows) in zip(axes,groups,strict=True):
        require(all([c['step'] for c in row]==list(range(9,33)) for row in rows),'Unexpected screen range')
        require(all(c['eligible'] or c['reason']=='native focus stopped' or c['reason'].startswith('terminal ')
                    or c['reason']=='current named function unavailable' for row in rows for c in row),
                'An eligibility reason requires a different legend')
        grid=[[3 if c['eligible'] else 0 if c['reason']=='native focus stopped' else
               1 if c['reason'].startswith('terminal ') else 2 for c in row] for row in rows]
        ax.imshow(grid,vmin=-0.5,vmax=3.5,cmap=ListedColormap(colors),aspect='auto',extent=(8.5,32.5,3.5,.5))
        ax.set_yticks([1,2,3],['Process 1','Process 2','Process 3'])
        ax.set_xticks(np.arange(8.5,33),minor=True)
        ax.set_yticks([1.5,2.5],minor=True)
        ax.grid(which='minor',color='white',linewidth=.5)
        ax.tick_params(which='both',length=0)
        ax.set_title(title,loc='left',fontsize=11)
        for spine in ax.spines.values(): spine.set_visible(False)
    axes[-1].set_xticks([9,12,16,20,23,26,29,32])
    axes[-1].set_xlabel('Completed native denoising step')
    fig.suptitle('Eligibility to move the MBPP464 conditional six tokens right',fontsize=14,x=.12,ha='left')
    fig.legend([Patch(color=c) for c in colors],labels,loc='lower center',frameon=False,ncol=2,fontsize=9)
    fig.subplots_adjust(left=.12,right=.985,top=.82,bottom=.26,hspace=.58)
    fig.savefig(output,dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    evidence = Path(__file__).resolve().parents[1] / 'results/direction2/constructs'
    parser.add_argument('--h100', type=Path, default=evidence / 'h100-screen/summary.json')
    parser.add_argument('--a6000', type=Path, default=evidence / 'archive-windows/late-eligibility.json')
    parser.add_argument('--protocol', type=Path, default=evidence / 'h100-screen/protocol.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot(args.h100, args.a6000, args.protocol, args.output)
