"""Reuse verified GSM480/MBPP277 tasks without changing baseline format."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
import traceback
from types import SimpleNamespace

from exp_code.common.debug_config import resolve_batch
from exp_code.baselines.scoring import score_gsm8k
from .conditions import validate_conditions, advance_branch
from .budget import BudgetStop


def equivalence_check(condition,delivery,state_sha,reference_sha):
    """An undelivered rebind is an observation, not proof of rebind equivalence."""
    if not condition.get('equivalent_to'):
        return None
    if state_sha!=reference_sha:
        raise ValueError('Same-context scheduled rebind changed state/trace')
    return dict(status='verified_delivered' if delivery['context_schedule_complete'] else 'not_fully_delivered',
                reference_condition=condition['equivalent_to'],state_trace_equal=True,
                note='Rebinding equivalence is established only when all requested switches were delivered.')


def validate_plan(plan):
    if plan['protocol'] != 'existing-context-updates-v1':
        raise ValueError('Unknown existing-case protocol')
    if (plan['canvas_length'], plan['max_denoising_steps'], plan['cache_length'],
            plan['max_new_tokens']) != (256, 48, 4096, 1024):
        raise ValueError('Preserve original sampler dimensions')
    config_bytes = Path(plan['source_run_config']).read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != plan['source_run_config_sha256']:
        raise ValueError('Original prompt/batch configuration changed')
    config = json.loads(config_bytes)
    ids = [case['id'] for case in plan['cases']]
    if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', i) for i in ids):
        raise ValueError('Case IDs must be nonempty and unique')
    for case in plan['cases']:
        batch, focus, seed = resolve_batch(config, case['source_case'])
        if ([row['id'] for row in batch], focus, seed) != (case['expected_batch'], case['focus'], case['seed']):
            raise ValueError('Original batch/seed/focus changed')
        if case['updated_prompt'] == batch[focus]['prompt']:
            raise ValueError('Updated context must differ')
        if not 0 < len(case['update_steps']) <= 2 or case['update_steps'] != sorted(set(case['update_steps'])):
            raise ValueError('Use one or two ascending breakpoints')
        if any(type(t) is not int or not 1 <= t < 48 for t in case['update_steps']):
            raise ValueError('Breakpoint outside original schedule')
        if case['old_target']['kind'] != case['new_target']['kind']:
            raise ValueError('Scoring kind changed within case')
        for target in (case['old_target'], case['new_target']):
            if target['kind'] == 'gsm_final':
                if type(target['value']) is not int:
                    raise ValueError('Numeric target required')
            elif target['kind'] == 'filter_function':
                if target['predicate'] not in ('ge', 'gt'):
                    raise ValueError('Unknown filter predicate')
            elif target['kind'] == 'duplicate_function':
                if type(target['unique']) is not bool:
                    raise ValueError('Duplicate oracle requires a Boolean contract')
            elif target['kind'] == 'delivery_agent':
                from .agent_world import validate_world
                validate_world(target['world'])
            else:
                raise ValueError('Unknown scoring kind')
        if case.get('final_anchor'):
            anchor = case['final_anchor']
            if not 0 <= anchor['position'] < 256:
                raise ValueError('Anchor outside canvas')
            if any(str(t) not in case['breakpoint_rules'] for t in case['update_steps']):
                raise ValueError('Missing breakpoint rule')
        validate_conditions(case)
    if plan.get('execution_order') and (len(plan['execution_order']) != len(ids) or set(plan['execution_order']) != set(ids)):
        raise ValueError('Execution order must cover each profile exactly once')
    return plan


def case_prompts(plan, case):
    config = json.loads(Path(plan['source_run_config']).read_text(encoding='utf-8'))
    batch, _, _ = resolve_batch(config, case['source_case'])
    original = [row['prompt'] for row in batch]
    updated = list(original)
    updated[case['focus']] = case['updated_prompt']
    return original, updated


def score(text, target, previous_target=None):
    if target['kind'] == 'gsm_final':
        result = score_gsm8k(text, '#### '+str(target['value']))
        answer, parseable = result['prediction'], result['status'] == 'ok'
        correct, details = result['passed'], result
    elif target['kind'] == 'filter_function':
        from scripts.review_filter_operator import function_tests
        result = function_tests(text, predicate=target['predicate'])
        status = result['function_only_status']
        parseable = status == 'tested' or status.startswith('runtime_failure:')
        correct = parseable and result['tests_passed'] == result['tests_total']
        answer, details = None, result
    elif target['kind'] == 'delivery_agent':
        from .agent_world import evaluate
        result=evaluate(text,target['world'])
        correct,parseable=result['correct'],result['parseable']
        answer,details=result['answer'],result
    else:
        from .duplicate_score import evaluate
        result = evaluate(text, unique=target['unique'])
        correct, parseable = result['correct'], result['parseable']
        answer, details = None, result
    return dict(correct=bool(correct), parseable=parseable, answer=answer,
                required_field_accuracy=result.get('required_field_accuracy'),
                unaffected_field_accuracy=result.get('unaffected_field_accuracy'),
                details=details, note=('Actions executed in a deterministic sandbox state copy; not a real deployed agent.'
                    if target['kind']=='delivery_agent' else
                    'Final-number or extracted-function score; reasoning and preservation require separate audit.'))


def plan_summary(plan):
    validate_plan(plan)
    return dict(status='config_validated_only', model_executed=False,
        protocol=plan['protocol'], cases=[{key: case[key] for key in (
            'id','source_case','seed','focus','update_steps','old_target','new_target')}
            for case in plan['cases']],
        distinct_prompts=len({c['source_case'] for c in plan['cases']}),
        branch_requests=sum(len(c.get('conditions',[]))*len(c['update_steps']) for c in plan['cases']),
        execution_order=plan.get('execution_order',[]),
        scope='Original batch4; active updates only. Profiles/configurations are not independent prompts.')


def breakpoint_check(case, source, snapshot):
    focus = case['focus']
    state, events = source.snapshots[snapshot][:2]
    if bool(state.done[focus]):
        return dict(eligible=False, reason='focus_already_stopped')
    replay=case.get('noise_replay')
    if replay:
        if (state.step!=replay['source_step'] or not events or
            engine_signature(source)!=replay['source_state_trace_sha256']):
            return dict(eligible=False,reason='noise_replay_source_identity_mismatch')
        for site in replay['sites']:
            pos=site['position']
            if (int(state.canvas[focus,pos])!=site['old_token_id'] or
                int(events[0]['before'][focus,pos])!=site['noise_token_id'] or
                (replay.get('require_accepted',True) and not bool(events[-1]['accepted'][focus,pos]))):
                return dict(eligible=False,reason='noise_replay_site_or_initial_noise_mismatch',position=pos)
        return dict(eligible=True,reason='exact_source_and_initial_noise_matched',sites=replay['sites'])
    anchor = case.get('final_anchor')
    if not anchor:
        return dict(eligible=True, reason='fixed_clock; no semantic acceptance claim')
    pos = anchor['position']
    if int(source.state.canvas[focus, pos]) != anchor['token_id']:
        return dict(eligible=False, reason='final_anchor_moved; re-alignment needs a new design')
    rule = case['breakpoint_rules'][str(state.step)]
    accepted = bool(events[-1]['accepted'][focus, pos])
    token = int(state.canvas[focus, pos])
    eligible = accepted == rule['accepted'] and ('token_id' not in rule or token == rule['token_id'])
    return dict(eligible=eligible, reason='matched' if eligible else 'acceptance_rule_not_met',
                position=pos, actual_token_id=token, accepted=accepted)


from .run import ResearchSession, native_gate, engine_signature, write_json


class KnownCaseSession(ResearchSession):
    """Coverage then mechanism profiles, one model and at most one cached source."""
    def __init__(self, chat, plan, output, budget=None):
        super().__init__(chat, plan, output, budget)
        from .journal import ResultJournal
        from .protocol import digest
        self.journal = ResultJournal(output)
        self.case_outcomes = {}
        self.deferred = self.blocked = False
        self.source_cache = None
        self.todo = {c['id']:[dict(step=t,condition=k['id']) for t in c['update_steps']
                             for k in self._conditions(c)] for c in self.cases.values()}
        session = output/'session.json'
        self.run_identity = digest(json.loads(session.read_text(encoding='utf-8')) if session.exists() else plan)
        self.reference_gates={}
        self.prior_signatures={}

    def resume_from(self,root):
        """Keep verified prior results; regenerate and validate all live states."""
        from .protocol import digest
        from .journal import file_hash
        root=Path(root).resolve()
        previous=json.loads((root/'session.json').read_text(encoding='utf-8'))
        current=json.loads((self.output/'session.json').read_text(encoding='utf-8'))
        for key in ('declared_checkpoint_sha256','dependencies','nvidia_smi'):
            if previous[key]!=current[key]:
                raise ValueError('Resume requires matching checkpoint, dependencies and physical GPU: '+key)
        old_plan=json.loads((root/'active_plan.json').read_text(encoding='utf-8')) if (root/'active_plan.json').exists() else previous['plan']
        old_cases={c['id']:c for c in old_plan['cases']}
        if any(cid in old_cases and digest(case)!=digest(old_cases[cid]) for cid,case in self.cases.items()):
            raise ValueError('Resume case definitions differ')
        queue=json.loads((root/'queue_state.json').read_text(encoding='utf-8'))
        complete=set()
        chain=[];cursor=root
        while cursor is not None:
            if cursor in chain or len(chain)>=8:
                raise ValueError('Invalid recovery chain')
            chain.append(cursor)
            history=json.loads((cursor/'session.json').read_text(encoding='utf-8'))
            if any(history[k]!=current[k] for k in ('declared_checkpoint_sha256','dependencies','nvidia_smi')):
                raise ValueError('Recovery-chain hardware/checkpoint mismatch')
            parent=history.get('resume_from')
            cursor=Path(parent).resolve() if parent else None
        entries=[]
        for base in reversed(chain):
            journal_path=base/'completed_conditions.json'
            journal=json.loads(journal_path.read_text(encoding='utf-8')) if journal_path.exists() else {}
            entries.extend((base,entry) for entry in journal.values())
        for base,entry in entries:
            for relative,expected in entry['artifacts'].items():
                path=(base/relative).resolve()
                if not path.is_relative_to(base) or not path.is_file() or file_hash(path)!=expected:
                    raise ValueError('Prior branch artifact mismatch')
            record=entry['record']
            validation=json.loads((base/record['branch']/'validation.json').read_text(encoding='utf-8'))
            if not validation.get('complete') or validation.get('status')!='passed' or validation.get('state_sha256')!=entry['state_sha256']:
                raise ValueError('Prior branch is not a complete validated state')
            cid=Path(record['branch']).parts[0].rsplit('-attempt-',1)[0]
            complete.add((cid,record['step'],record['condition']))
            self.prior_signatures[(cid,record['step'],record['condition'])]=entry['state_sha256']
        for cid,tasks in self.todo.items():
            pending=queue['pending'].get(cid,tasks)
            for task in tasks:
                if task not in pending and (cid,task['step'],task['condition']) not in complete:
                    if queue.get('outcomes',{}).get(cid) not in ('source_ineligible','fresh_target_ineligible','no_eligible_breakpoint'):
                        raise ValueError('Missing validated evidence for a retired request')
            self.todo[cid]=pending
            references=[]
            for attempt in sorted(root.glob(cid+'-attempt-*')):
                gate=attempt/'original_gate.json';context=attempt/'original_context.json'
                if gate.exists() and context.exists():
                    data=json.loads(gate.read_text(encoding='utf-8'))
                    if data.get('status')=='passed':
                        references.append(dict(gate=data,context=json.loads(context.read_text(encoding='utf-8'))))
            if references:self.reference_gates[cid]=references[-1]
        self.case_outcomes=dict(queue.get('outcomes',{}))
        write_json(self.output/'resume_verified.json',dict(parent=str(root),verified_completed_requests=len(complete),
            inherited_pending=sum(map(len,self.todo.values())),
            policy='Weights reloaded after process death. States regenerated; native gates and available prior state/trace identity are checked.'))
        self._save_queue()
        print('RESUME_EVIDENCE_VERIFIED',len(complete),'pending',sum(map(len,self.todo.values())),flush=True)

    @staticmethod
    def _conditions(case):
        return case.get('conditions') or [dict(id='unchanged_context',context='old',sc='reuse'),
            dict(id='prefix_reuse',context='new',sc='reuse'),dict(id='prefix_reset',context='new',sc='reset')]

    def _save_queue(self):
        write_json(self.output/'queue_state.json',dict(outcomes=self.case_outcomes,pending=self.todo,
            blocked=self.blocked,deferred=self.deferred,budget=self.budget.metadata() if self.budget else None))

    def _finished_task(self,case_id,step,name=None):
        self.todo[case_id]=[r for r in self.todo[case_id]
            if not(r['step']==step and (name is None or r['condition']==name))]
        self._save_queue()

    def _check(self, phase, estimate):
        if self.budget:
            self.budget.check(phase, estimate)

    def _observe(self, phase, started):
        if self.budget:
            self.budget.observe(phase, time.perf_counter()-started)

    def _original(self, case, prompts):
        from .protocol import digest
        from .context import prepare_context
        key = digest(dict(prompts=prompts, seed=case['seed']))
        if self.source_cache and self.source_cache[0] == key:
            print('REUSE_VERIFIED_SOURCE_CONTEXT',case['source_case'],flush=True)
            return self.source_cache[1:]
        steps = sorted({t for c in self.cases.values()
                        if c['seed']==case['seed'] and case_prompts(self.plan,c)[0]==prompts
                        for t in c['update_steps']})
        if len(steps)>2:
            raise ValueError('Cached source permits at most two declared breakpoints')
        self._check('source_gate',600)
        # Retire a different source before allocating the replacement prefix.
        self.source_cache=None
        self.last_engine=None
        import gc
        gc.collect()
        started=time.perf_counter()
        context=prepare_context(self.chat,prompts,case['seed'])
        self.last_engine=context.engine
        context.engine.recorder.progress_label=case['source_case']+':original'
        gate=native_gate(self.chat,context,steps,self.budget)
        reference=self.reference_gates.get(case['id'])
        if reference and (reference['context']['prefix_kv_sha256']!=context.metadata['prefix_kv_sha256'] or
                          reference['gate']['state_trace_sha256']!=gate['state_trace_sha256']):
            raise ValueError('Regenerated source differs from prior validated state/trace')
        self._observe('source_gate',started)
        self.source_cache=(key,context,gate)
        return context,gate

    def run_case(self, case_id):
        from .context import prepare_context, fork_context, export_branch, park_context, activate_context
        from .protocol import digest
        if case_id not in self.cases:
            raise ValueError('Unknown case')
        if not self.todo.get(case_id):
            print('RETAINED_COMPLETED_REQUESTS',case_id,flush=True)
            return True
        case=self.cases[case_id]
        count=self.attempts.get(case_id,0)+1
        self.attempts[case_id]=count
        folder=self.output/f'{case_id}-attempt-{count:02d}'
        folder.mkdir(exist_ok=False)
        records=[]
        focus,seed=case['focus'],case['seed']
        def export(engine,label,target):
            return export_branch(engine,folder/label,case_id=case['source_case'],seed=seed,
                tokenizer=self.chat.tokenizer,target=target,previous_target=case['old_target'],
                focus=focus,scorer=score,targets_by_context={'old':case['old_target'],'new':case['new_target']})
        try:
            self._check('case',240)
            original_prompts,updated_prompts=case_prompts(self.plan,case)
            print('KNOWN_BASELINE_PREFILL',case_id,'original batch/seed',seed,flush=True)
            original,gate=self._original(case,original_prompts)
            write_json(folder/'original_context.json',original.metadata)
            write_json(folder/'original_gate.json',gate)
            old=export(original.engine,'original',case['old_target'])
            if not bool(original.engine.state.done[focus]) or not old['semantic_score']['correct']:
                self.case_outcomes[case_id]='source_ineligible'
                write_json(folder/'summary.json',dict(status='source_ineligible',source=old))
                self.todo[case_id]=[]
                self._save_queue()
                return True
            self._check('target_gate',600)
            started=time.perf_counter()
            print('UPDATED_PREFIX_PREFILL',case_id,flush=True)
            park_context(original)
            updated=prepare_context(self.chat,updated_prompts,seed)
            self.last_engine=updated.engine
            updated.engine.recorder.progress_label=case_id+':fresh-target'
            write_json(folder/'updated_context.json',updated.metadata)
            write_json(folder/'updated_gate.json',native_gate(self.chat,updated,[],self.budget))
            self._observe('target_gate',started)
            fresh=export(updated.engine,'fresh_target',case['new_target'])
            if not bool(updated.engine.state.done[focus]) or not fresh['semantic_score']['correct']:
                self.case_outcomes[case_id]='fresh_target_ineligible'
                write_json(folder/'summary.json',dict(status='fresh_target_ineligible',fresh=fresh))
                self.todo[case_id]=[]
                self._save_queue()
                return True
            conditions=self._conditions(case)
            signatures={(t,name):value for (cid,t,name),value in getattr(self,'prior_signatures',{}).items() if cid==case_id}
            for step in case['update_steps']:
                if not any(task['step']==step for task in self.todo[case_id]):
                    continue
                snapshot='t'+str(step)
                if snapshot not in original.engine.snapshots:
                    records.append(dict(step=step,status='breakpoint_not_reached'))
                    self._finished_task(case_id,step)
                    continue
                eligibility=breakpoint_check(case,original.engine,snapshot)
                write_json(folder/f'eligibility-{step}.json',eligibility)
                if not eligibility['eligible']:
                    records.append(dict(step=step,status='breakpoint_ineligible',details=eligibility))
                    self._finished_task(case_id,step)
                    continue
                saved=original.engine.snapshots[snapshot]
                fingerprint=engine_signature(SimpleNamespace(state=saved[0],recorder=SimpleNamespace(events=saved[1])))
                for condition in conditions:
                    name=condition['id']
                    if dict(step=step,condition=name) not in self.todo[case_id]:
                        continue
                    context=original if condition['context']=='old' else updated
                    identity=dict(run=self.run_identity,scenario=digest(case),step=step,
                        condition=condition,source_snapshot=fingerprint,prefix_KV=context.metadata['prefix_kv_sha256'])
                    complete=self.journal.lookup(identity)
                    if complete:
                        records.append(dict(complete['record'],status='reused_valid'))
                        signatures[(step,name)]=complete['state_sha256']
                        write_json(folder/'progress.json',records)
                        self._finished_task(case_id,step,name)
                        continue
                    self._check('branch',120)
                    label=f'after-{step}-{name}'
                    for other in (original,updated):
                        if other is not context:
                            park_context(other)
                    activate_context(context)
                    engine=fork_context(original.engine,context,mode='active',policy=condition['sc'],
                                        snapshot=snapshot,focus=focus)
                    self.last_engine=engine
                    engine.edits[-1]['context_label']=condition['context']
                    engine.recorder.progress_label=label
                    started=time.perf_counter()
                    try:
                        from .run import canvas_stop_view
                        engine,delivery=advance_branch(engine,case,condition,focus,self.budget,
                            contexts={'old':original,'new':updated},
                            on_engine=lambda e:setattr(self,'last_engine',e),
                            readout=lambda e,label:score(self.chat.tokenizer.decode(
                                canvas_stop_view(e.state.canvas,e.sampler.end_tokens)[focus]),
                                case['old_target'] if label=='old' else case['new_target']),
                            stop_on_focus=case.get('stop_on_focus',False) and not (
                                condition['context']=='old' and condition['sc']=='reuse' and
                                not condition.get('edit') and not condition.get('context_schedule')))
                    except BudgetStop:
                        engine=self.last_engine
                        export(engine,label,case['new_target'])
                        write_json(folder/label/'validation.json',dict(status='partial_budget',complete=False))
                        raise
                    active_target=case['old_target'] if delivery['final_context']=='old' else case['new_target']
                    result=export(engine,label,active_target)
                    state_sha=engine_signature(engine)
                    if condition['context']=='old' and condition['sc']=='reuse' and not condition.get('edit') and not condition.get('context_schedule'):
                        if state_sha != engine_signature(original.engine):
                            raise ValueError('Unchanged-context fork drifted; invalidate attempt')
                    if condition.get('repeat_of') and state_sha != signatures[(step,condition['repeat_of'])]:
                        raise ValueError('Repeated intervention state/trace differs; invalidate attempt')
                    equivalent=equivalence_check(condition,delivery,state_sha,
                        signatures[(step,condition['equivalent_to'])] if condition.get('equivalent_to') else None)
                    write_json(folder/label/'validation.json',dict(status='passed',complete=True,
                        state_sha256=state_sha,delivery=delivery,same_context_equivalence=equivalent))
                    events=[e for e in engine.recorder.events if e['active'][focus]]
                    focus_steps=events[-1]['step']+1
                    record=dict(step=step,condition=name,status='complete',branch=str((folder/label).relative_to(self.output)),
                        focus_total_steps=focus_steps,focus_continuation_steps=focus_steps-step,
                        batch_total_steps=engine.state.step,instrumented_seconds=time.perf_counter()-started,
                        delivery=delivery,active_requirement_score=result['semantic_score'],
                        new_requirement_score=score(result['decoded_canvas'],case['new_target']),
                        old_requirement_score=score(result['decoded_canvas'],case['old_target']))
                    records.append(record)
                    signatures[(step,name)]=state_sha
                    self.journal.remember(identity,folder/label,record,state_sha)
                    self._finished_task(case_id,step,name)
                    self._observe('branch',started)
                    write_json(folder/'progress.json',records)
                    print('KNOWN_REVISION_COMPLETE',case_id,label,result['semantic_score']['correct'],flush=True)
                    # Every branch has been persisted and hashed. Release its
                    # callback cycle before allocating the next branch engine.
                    self.last_engine=original.engine
                    del engine
                    import gc
                    gc.collect()
            executed=sum(r['status'] in ('complete','reused_valid') for r in records)
            status='completed' if executed else 'no_eligible_breakpoint'
            self.case_outcomes[case_id]=status
            write_json(folder/'summary.json',dict(status=status,case=case_id,records=records,
                scope='Paired active canvas0; profiles are not independent prompts; inspect actual delivery and scores.'))
            self._save_queue()
        except BudgetStop as error:
            self.deferred=True
            self.case_outcomes[case_id]='deferred_budget'
            write_json(folder/'summary.json',dict(status='deferred_budget',reason=str(error),records=records))
            self._save_queue()
            return False
        except (Exception,KeyboardInterrupt):
            self.blocked=True
            self.source_cache=None
            self.case_outcomes[case_id]='failed'
            write_json(folder/'failure.json',dict(status='failed',traceback=traceback.format_exc(),model_retained=True,completed=records))
            print(traceback.format_exc(),flush=True)
            print('CASE_FAILED_MODEL_RETAINED',case_id,flush=True)
            self._save_queue()
            return False
        return True

    def do_run(self,arg):
        self.blocked=self.deferred=False
        if arg.strip()=='pending':
            for case_id in self.plan.get('execution_order',self.cases):
                if self.todo.get(case_id):
                    self.run_case(case_id)
                if self.blocked or self.deferred:
                    break
                if self.pause_requested():
                    break
            return
        super().do_run(arg)

    def pause_requested(self):
        flag=self.output/'pause_after_case'
        if not flag.exists():return False
        flag.rename(self.output/f'pause-handled-{time.time_ns()}')
        print('PAUSED_AT_CASE_BOUNDARY; weights retained; resident commands available.',flush=True)
        return True

    def do_status(self,arg):
        self._save_queue()
        print(json.dumps(dict(outcomes=self.case_outcomes,
            pending_counts={k:len(v) for k,v in self.todo.items()},
            budget=self.budget.metadata() if self.budget else None)),flush=True)

    def do_plan(self,arg):
        """plan REPO_JSON: apply a validated idle plan without reloading weights."""
        from .protocol import digest
        path=Path(arg.strip()).resolve()
        if not path.is_relative_to(Path.cwd().resolve()):
            raise ValueError('Plan must be inside the execution checkout')
        plan=validate_plan(json.loads(path.read_text(encoding='utf-8')))
        if plan['cache_length']!=self.plan['cache_length']:
            raise ValueError('Idle plan changes cannot resize the sampler')
        pending={}
        for case in plan['cases']:
            cid=case['id']
            if cid in self.cases and digest(case)==digest(self.cases[cid]):
                pending[cid]=self.todo[cid]
            else:
                pending[cid]=[dict(step=t,condition=c['id']) for t in case['update_steps']
                              for c in self._conditions(case)]
        write_json(self.output/f'plan-update-{time.time_ns()}.json',dict(
            path=str(path),plan=plan,plan_sha256=digest(plan),weights_retained=True,
            note='Applied only at resident command boundary. Existing evidence retained.'))
        write_json(self.output/'active_plan.json',plan)
        self.plan,self.cases,self.todo=plan,{c['id']:c for c in plan['cases']},pending
        self.blocked=self.deferred=False
        self._save_queue()
        print('IDLE_PLAN_APPLIED',plan_summary(plan),flush=True)

    def do_reload(self,arg):
        """Restricted idle recovery: retain weights; invalidate source snapshots."""
        import importlib,sys
        from .protocol import digest
        before=self.chat
        if self.last_engine is not None:
            failed=[cid for cid,status in self.case_outcomes.items() if status=='failed']
            if failed and self.last_engine.recorder.events:
                case=self.cases[failed[-1]]
                folder=self.output/f'pre-reload-invalid-{time.time_ns()}'
                self.last_engine.recorder.export(folder,case['focus'],case['source_case'],case['seed'],self.chat.tokenizer)
                write_json(folder/'validation.json',dict(status='invalid_failed_gate',
                    diagnostic=getattr(self.last_engine,'native_gate_diagnostic',None),
                    note='Recovery evidence only; not an accepted experiment result.'))
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path('exp_code').rglob('*.py'))}
        write_json(self.output/f'reload-{time.time_ns()}.json',dict(source_files_sha256=hashes,
            original_identity=self.run_identity,model_retained=True,snapshots_invalidated=True))
        if 'exp_code.common.canvas_debugger' in sys.modules:
            importlib.reload(sys.modules['exp_code.common.canvas_debugger'])
        for name in ('protocol','budget','rules','conditions','context','duplicate_score','journal','run','known_cases'):
            importlib.reload(importlib.import_module('exp_code.dynamic_revision.'+name))
        revised=importlib.import_module('exp_code.dynamic_revision.known_cases')
        self.__class__=revised.KnownCaseSession
        if self.budget:
            self.budget.__class__=importlib.import_module('exp_code.dynamic_revision.budget').RuntimeBudget
        self.journal.__class__=importlib.import_module('exp_code.dynamic_revision.journal').ResultJournal
        self.run_identity=digest(dict(previous=self.run_identity,updated_sources=hashes))
        self.source_cache=None
        self.last_engine=None
        self.blocked=self.deferred=False
        assert self.chat is before
        self._save_queue()
        print('RELOADED_IDLE; weights retained; rerun native gates before further branches.',flush=True)
