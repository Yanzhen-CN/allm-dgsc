"""Evaluate the frozen follow-up criterion from a closed, independently verified study."""
import argparse
import csv
from pathlib import Path

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json


def decide(rows, expected):
    observed={(r['process'],r['case']) for r in rows}
    require(len(observed)==len(rows) and observed<=expected,'Unknown or duplicated primary case')
    if not rows:
        return 'No validated prepared-conditional comparison. The intervention question remains open.'
    if observed!=expected:
        return 'Complete the missing prepared-conditional comparisons on the frozen design before expanding it.'
    if all(r['case_criterion'] for r in rows):
        return 'Compare the intact move with the registered grammatical sign-reversal control in a subsequent experiment.'
    if all(r['whole_stop']!='horizon' and r['whole_last_source_exact'] and not r['whole_last_joint'] for r in rows):
        return 'The complete original block returned to its source rows in every fresh unit at native stop. Stop expanding this relocation.'
    return 'The replicated criterion for an intact relocation was not met. Keep the sign-reversal follow-up on hold.'


def finish(study, destination):
    job=read_json(study/'submission.json')['job_id']
    closure=study/f'closure-{job}.json'
    require(closure.exists(),'Terminal raw verification has not finished')
    closed=read_json(closure)
    out=study/f'analysis-job-{job}'
    results=read_json(out/'summary.json')
    require(results['job']=='job-'+job and closed['validated_units']==len(results['complete']),
            'Closure and raw verification disagree')
    fixed=results['decisions']['fixed_scaffold']
    plan=read_json(study/'design.json')
    names=[plan['cases'][i]['id'] for i in plan['sequence']['members']]
    expected={(i,case) for i in range(1,plan['workers']+1) for case in names}
    steps=[]
    if (out/'steps.csv').exists():
        with (out/'steps.csv').open() as f:
            steps=list(csv.DictReader(f))
    rows=[]
    for instance in fixed['instances']:
        same=[s for s in steps if s['study']=='fixed_scaffold' and s['case']==instance['case']
              and int(s['worker'])==instance['worker']]
        first={s['arm']:s for s in same if s['followup']=='1'}
        whole=[s for s in same if s['arm']=='block_and_declaration']
        require(len(first)==7 and int(whole[-1]['step'])==instance['end_step'],'Incomplete primary raw summary')
        r=dict(process=instance['worker'],case=instance['case'],case_criterion=instance['case_criterion'],
               whole_next_joint=instance['next_joint'],keyword_next_joint=instance['next_joint_keyword'],
               scaffold_next_joint=instance['next_joint_scaffold'],whole_stop=instance['stop'],
               whole_end_step=instance['end_step'],whole_last_joint=instance['last_joint'],
               whole_last_source_exact=whole[-1]['source_exact']=='True',
               first_response={a:{k:first[a][k] for k in ('destination_correct','declaration_correct',
                     'sampled_destination_correct','mean_destination_p','after_outside','accepted_outside')}
                     for a in ('block_and_declaration','keyword_and_declaration','scaffold')})
        rows.append(r)
    require(len(rows)==fixed['measured'] and len(expected)==fixed['target_units'],'Decision denominators disagree')
    arc=read_json(study/'archive-screen/summary.json')
    output=dict(job=job,state=closed['state'],workers=closed['workers'],validated_units=closed['validated_units'],
                observed_branch_steps=closed['observed_branch_steps'],prepared_cases=rows,
                prepared_measured=len(rows),prepared_planned=len(expected),distinct_prepared_prompts=len(names),
                missing_prepared=sorted(expected-{(r['process'],r['case']) for r in rows}),
                decision=decide(rows,expected),archived_mbpp464_eligible=sum(r['first_eligible'] is not None for r in arc['reports']),
                archived_mbpp464_processes=arc['processes'],archive_summary_sha256=sha256(study/'archive-screen/summary.json'),
                summary_sha256=sha256(out/'summary.json'),closure_sha256=sha256(closure),source_sha256=sha256(__file__))
    write_json(destination,output)
    print(closed['state'],len(rows),'of',len(expected),'prepared comparisons.',output['decision'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    finish(args.study, args.output)
