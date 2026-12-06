"""Review actual context events; never count a later context's answer as an earlier repair."""
import argparse
import csv
import json
from pathlib import Path

from scripts.review_dynamic_revision import review, truth


def segment_readout(rows,after,through):
    observed=[r for r in rows if after<int(r['completed_step'])<=through]
    stable=next((int(r['completed_step']) for i,r in enumerate(observed)
                 if all(truth(x['correct']) for x in observed[i:])),None)
    return dict(observed_steps=len(observed),
        first_observed_stable_correct_step=stable,
        post_update_iterations_to_stable=None if stable is None else stable-after,
        last_answer_json=observed[-1]['answer_json'] if observed else None,
        last_correct=truth(observed[-1]['correct']) if observed else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    branches,summary=review(args.run)
    events=[]
    for branch in branches:
        folder=args.run/branch['branch']
        with (folder/'semantic_steps.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        validation=json.loads((folder/'validation.json').read_text(encoding='utf-8'))
        delivery=validation['delivery']
        schedule=[dict(after_completed_step=branch['breakpoint'],context=branch['initial_context'],kind='initial')]
        schedule.extend(dict(e,kind='scheduled') for e in delivery['applied_context_switches'])
        previous='old'
        for i,event in enumerate(schedule):
            at=event['after_completed_step']
            through=schedule[i+1]['after_completed_step'] if i+1<len(schedule) else branch['focus_total_steps']
            before=next((r for r in rows if int(r['completed_step'])==at),None)
            outcome=dict(scenario=branch['scenario'],source_case=branch['source_case'],
                condition=branch['condition'],event_index=i,event_kind=event['kind'],
                after_completed_step=at,previous_context=previous,active_context=event['context'],
                context_changed=event['context']!=previous,interval_through=through,
                pre_event_answer_json=before['answer_json'] if before else None,
                context_schedule_complete=delivery['context_schedule_complete'],
                requested_later_events=delivery['requested_context_switches'],
                delivered_later_events=len(delivery['applied_context_switches']),
                branch=branch['branch'],**segment_readout(rows,at,through))
            events.append(outcome)
            previous=event['context']
    args.output.mkdir(parents=True,exist_ok=True)
    if events:
        with (args.output/'context_events.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(events[0]));writer.writeheader();writer.writerows(events)
    (args.output/'context_event_scope.json').write_text(json.dumps(dict(
        validated_branch_records=summary['validated_branch_records'],events=len(events),
        limitation='Stability is observed only until the next context event or focal stop. Initial branching is not necessarily a context change. Pre-event answers may be absent. Configurations/events are not independent samples. Missed updates remain in delivery fields; no answer is imputed.'),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(validated_branches=len(branches),observed_events=len(events))))


if __name__=='__main__':main()
