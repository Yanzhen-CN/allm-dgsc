"""Render a concise Markdown table from a verified construct analysis."""
import argparse
import csv
from pathlib import Path
from exp_code.positional_intervention.analyze import read_json


def markdown(out):
    result=read_json(out/'summary.json')
    selections=read_json(out/'selection.json')
    with (out/'steps.csv').open() as fp:
        steps=list(csv.DictReader(fp))
    lines=['# Native construct measurements','',
           'Each row uses its own resident-process baseline. The two processes repeat the same four prompts. '
           'The primary sequence comparison scores the first new model step after a one-time edit.','',
           '## Conditional movement','',
           '| Process and case | Next emitted block tokens, whole / keyword / scaffold | Filler tokens, whole | Next target probability, whole / keyword / scaffold | End, whole / scaffold | Emitted function has filler before equivalent if |',
           '|---|---:|---:|---:|---|---|']
    for u in result['complete']:
        if u['study'] not in ('fixed_scaffold','native_suffix_reservation','late_native_mbpp464'):
            continue
        t={r['arm']:r for r in steps if r['unit']==u['unit'] and int(r['worker'])==u['worker'] and r['followup']=='1'}
        arms={a['arm']:a for a in u['arms']}
        order=('block_and_declaration','keyword_and_declaration','scaffold')
        c=arms[order[0]]
        label='prepared block' if u['study']=='fixed_scaffold' else 'native block'
        first=' / '.join(t[k]['destination_correct'] for k in order)
        n=t[order[0]]['block_tokens']
        probs=' / '.join(f"{float(t[k]['mean_destination_p']):.3f}" for k in order)
        stops=' / '.join(f"{arms[k]['last_step']} ({arms[k]['stop']})" for k in (order[0],order[2]))
        ast=c['emitted_ast_order']
        lines.append(f"| {u['worker']} · {u['case']} · {label} | {first} of {n} | {t[order[0]]['declaration_correct']} of 6 | {probs} | {stops} | {ast if ast is not None else 'censored'} |")
    lines+=['','## Single-binding edits','',
            '| Process and case | Starting state | Dose toward alternate, loss / gain | Dose toward original, loss / gain | Next role contrast toward alternate / original | Both uses beat their mirrored controls in both directions |',
            '|---|---|---:|---:|---:|---|']
    for u in result['complete']:
        if not u['roles']:
            continue
        d=u['roles']['dose']['measured']
        inst=next(a for a in result['decisions'][u['study']]['instances'] if a['worker']==u['worker'] and a['case']==u['case'])
        sides=[]
        for arm in ('toward_alternative','toward_original'):
            sides.append(f"{d[arm]['loss']:.5f} / {d[arm]['gain']:.5f}")
        lines.append(f"| {u['worker']} · {u['case']} | {u['study'].replace('_',' ')} | {sides[0]} | {sides[1]} | {inst['toward_alternative']:+.5g} / {inst['toward_original']:+.5g} | {inst['both_sites_correct']} |")
    lines+=['','## Native baseline screens','',
            '| Process | Organically eligible prompts out of four, before dose checks | Qualifying native block retained for treatment |',
            '|---|---|---|']
    for w,s in selections.items():
        roles=', '.join(f"{p['case']} at step {p['step']}" for p in s['identifiers']['selected']) or 'none'
        native=s['natural_sequence']['selected']
        n=(f"{native['name']} at step {native['step']}" if native else 'none')
        lines.append(f'| {w} | {roles} | {n} |')
    d=result['fresh_process_comparison']
    if d:
        lines+=['','## Between-process baselines','',
                f"The two workers used the same GPU UUIDs and tokenized batch. Full step-2 breakpoint equality was {d['full_breakpoint_identity_equal']}.",'',
                '| Case | Step-2 denoiser samples changed | Step-2 acceptance decisions changed | Native stops | Last native canvas tokens changed |',
                '|---|---:|---:|---|---:|']
        for c in d['cases']:
            lines.append(f"| {c['case']} | {c['step2_sampled_changes']} | {c['step2_accepted_changes']} | {c['native_stops']} | {c['terminal_token_changes']} |")
    lines+=['','The raw tables include the model samples, accepted and renoised positions, token probabilities, actual native stops and horizon-censored endpoints. The function results score only three fixed clipping examples on an allowlisted, complete function. [Step data](steps.csv) · [Endpoints](endpoints.csv) · [Machine-readable decisions and validation](summary.json) · [Unchanged baseline screens](selection.json)']
    (out/'MEASUREMENTS.md').write_text('\n'.join(lines)+'\n')



def publish(study,job,out,doc,state,worker_states=None):
    report=read_json(out/'summary.json')
    decisions=report['decisions']
    units=report['complete']
    rel='../'+str(out.relative_to(doc.resolve().parents[1]))
    states = worker_states if worker_states is not None else {k: v['status'] for k,v in report['workers'].items()}
    lines=['# Direction 2 construct results','',
           f"Slurm job **{job}** ended **{state}**. Post-run verification accepted **{len(units)} complete intervention units**. "
           f"Worker states were {', '.join(k+' '+v for k,v in states.items())}. "
           f"[Job accounting](../{study.relative_to(doc.resolve().parents[1])}/accounting-{job}.txt) · [Raw validation and denominators]({rel}/summary.json)",'']
    fixed=decisions['fixed_scaffold']
    if fixed['measured']:
        rows=fixed['instances']
        joint=sum(r['next_joint'] for r in rows)
        keywords=sum(r['next_joint_keyword'] for r in rows)
        finals=[r for r in rows if r['native_stop_joint'] is not None]
        lines+=['## Fresh native results','',
                f"The complete conditional and filler survived together at the requested positions on **{joint}/{len(rows)}** "
                f"first model responses to the whole-block edit. The keyword-plus-filler control did so on **{keywords}/{len(rows)}**. "
                f"At actual native endpoints, **{sum(r['native_stop_joint'] for r in finals)}/{len(finals)}** retained both token spans. "
                f"The planned denominator was four process–prompt units from two prepared functions. [Trajectories]({rel}/conditional_trajectories.png)",'']
    for key,label in [('unmodified_native','Organic bindings'),('balanced_binding','Deliberately ambiguous bindings')]:
        d=decisions[key]
        if d['measured']:
            msg=f"The prescribed opposite signs at untouched uses versus mirrored controls appeared in **{d['criterion_met']}/{d['measured']}** measured process–prompt units, covering {d['distinct_prompts']} distinct prompts."
        else:
            msg='No validated directional comparison was available.'
        lines+=['**'+label+'.** '+msg+'','']
    if units:
        lines+=[f"The per-process tables give measured doses, sample and acceptance changes, stopping, decoded code and isolated function checks. "
                f"[Measurements]({rel}/MEASUREMENTS.md) · [Stepwise comparisons]({rel}/steps.csv) · [Endpoints]({rel}/endpoints.csv)",'']
    if report['other_units']:
        rows=', '.join(f"process {r['worker']} {r['unit']} ({r['status']})" for r in report['other_units'])
        lines+=['Other registered unit outcomes were '+rows+'.','']
    lines+=['All comparisons use each worker’s own baseline. The two processes reuse the prompts and seed.','']
    prior=doc.read_text() if doc.is_file() else ''
    marker='## What has been measured'
    if marker not in prior:
        (out/'OVERVIEW.md').write_text('\n'.join(lines)+'\n')
        return
    background=prior[prior.index(marker):]
    final='\n'.join(lines)+background
    temp=doc.with_suffix('.md.pending')
    temp.write_text(final);temp.replace(doc)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    markdown(cli.parse_args().out)
