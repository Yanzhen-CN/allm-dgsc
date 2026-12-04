"""Plot archived support for each token in the proposed conditional relocation."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import sentencepiece as spm

from exp_code.positional_intervention.analyze import read_json


def plot(study, output):
    root = Path(__file__).resolve().parents[1]
    checkpoint = Path(read_json(root / 'configs/debugger_run.json')['checkpoint'])
    tok = spm.SentencePieceProcessor(model_file=str(checkpoint / 'tokenizer.model'))

    def piece(token):
        value = tok.decode([int(token)])
        if value == '\n':
            return 'newline'
        if value.isspace():
            return 'space' if len(value) == 1 else f'{len(value)} spaces'
        return repr(value)

    with (study / 'archive-support/rows.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream)
                if r['observed_step'] == r['breakpoint'] and r['span'] != 'original_block']
    rows.sort(key=lambda r: int(r['position']))
    assert len({r['process'] for r in rows}) == 1 and len({r['position'] for r in rows}) == len(rows)
    palette = {'filler': '#b05d0a', 'moved_block': '#00766b'}
    fig, ax = plt.subplots(figsize=(9.8, 6.8), layout='constrained')
    labels = []
    for y, row in enumerate(rows):
        known = bool(row['rank'])
        color = palette[row['span']]
        ax.plot(float(row['p_upper']), y, marker='o' if known else '<', ms=7, color=color,
                markerfacecolor=color if known else 'white', linestyle='none')
        labels.append(f"{row['position']:>3}   {piece(row['native_breakpoint_id']):>9}   →   {piece(row['target_id']):<9}")
    ax.axhline(sum(r['span'] == 'filler' for r in rows) - .5, color='#bec6c5', lw=.9)
    ax.set_yticks(range(len(rows)), labels, fontfamily='monospace')
    ax.set_xscale('log')
    ax.set_xlim(1.6e-14, 1.8)
    ax.set_xticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    ax.invert_yaxis()
    ax.grid(axis='x', color='#dddddd', lw=.7)
    ax.set_axisbelow(True)
    ax.set_xlabel('Native probability of the proposed token before any edit · logarithmic scale')
    ax.set_title('MBPP464 · Proposed six-slot move at completed step 23', loc='left', fontweight='bold', pad=12)
    handles = [Line2D([], [], marker='o', color='#444444', ls='none', label='Recorded probability'),
               Line2D([], [], marker='<', color='#444444', mfc='white', ls='none', label='Upper bound outside top 16'),
               Line2D([], [], color=palette['filler'], lw=3, label='Declaration at source'),
               Line2D([], [], color=palette['moved_block'], lw=3, label='Conditional at destination')]
    fig.legend(handles=handles, loc='outside lower center', ncol=2, frameon=False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    a = cli.parse_args()
    plot(a.study, a.out)
