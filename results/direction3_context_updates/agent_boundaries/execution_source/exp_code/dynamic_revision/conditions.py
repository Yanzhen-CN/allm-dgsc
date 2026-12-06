"""Fixed-rule interventions. Region, dose and pulse count are design factors."""
import re
import time
from .rules import apply_sc_recipe


def validate_conditions(case):
    conditions = case.get('conditions', [])
    if not conditions:
        return
    seen = {}
    for condition in conditions:
        cid = condition['id']
        if not re.fullmatch(r'[a-z0-9_]+',cid) or cid in seen or condition['context'] not in ('old','new') or condition['sc'] not in ('reuse','reset'):
            raise ValueError('Invalid or duplicate condition')
        edit = condition.get('edit')
        if edit:
            site = case.get('edit_site')
            if not site or not 0 <= site['position'] < 256 or site['old_token'] == site['new_token']:
                raise ValueError('A declared, distinct candidate pair is required')
            if condition['sc'] != 'reuse':
                raise ValueError('Do not combine reset with a logit-based recipe')
            if edit['kind'] not in ('zero','swap','mix','canvas','joint'):
                raise ValueError('Unsupported operator; no implicit suffix or shift adapter')
            if edit.get('scope','target') not in ('target','window','distant'):
                raise ValueError('Unknown support region')
            if not 1 <= edit.get('pulses',1) <= 2:
                raise ValueError('Initial protocol permits one or two pulses')
            if edit['kind'] in ('mix','joint') and not 0 < edit['alpha'] <= 1:
                raise ValueError('Mixture alpha must be in (0,1]')
            if edit.get('toward','new') not in ('old','new'):
                raise ValueError('Unknown mixture content')
            if any(not 0 <= site[k] < 262144 for k in ('old_token','new_token')):
                raise ValueError('Candidate outside model vocabulary')
        schedule = condition.get('context_schedule', [])
        if schedule:
            if edit or len(schedule) > 2:
                raise ValueError('Initial context cycles are separate from SC content edits')
            times = [e['after_active_steps'] for e in schedule]
            if times != sorted(set(times)) or any(type(t) is not int or not 1 <= t < 48 for t in times):
                raise ValueError('Declare ascending context-switch times within the native schedule')
            if any(start+t>=48 for start in case['update_steps'] for t in times):
                raise ValueError('Context switch exceeds the remaining native schedule')
            if any(e['context'] not in ('old','new') or e['sc'] not in ('reuse','reset') for e in schedule):
                raise ValueError('Invalid scheduled context/SC policy')
            if any(type(e.get('when_current_correct',False)) is not bool for e in schedule):
                raise ValueError('Correctness trigger must be Boolean')
        if condition.get('equivalent_to'):
            previous=seen.get(condition['equivalent_to'])
            if (not previous or any(condition[k]!=previous[k] for k in ('context','sc')) or edit or
                previous.get('edit') or previous.get('context_schedule') or not schedule or
                any(e['context']!=condition['context'] or e['sc']!='reuse' for e in schedule)):
                raise ValueError('Equivalence is reserved for same-context, SC-preserving rebind controls')
        if condition.get('repeat_of'):
            previous = seen.get(condition['repeat_of'])
            if not previous or any(condition.get(k) != previous.get(k) for k in ('context','sc','edit','context_schedule')):
                raise ValueError('Repeat must duplicate a preceding condition exactly')
        seen[cid] = condition


def positions(site, scope):
    if scope == 'target':
        return [site['position']]
    if scope == 'window':
        return list(range(max(0,site['position']-2),min(256,site['position']+3)))
    if scope == 'distant':
        return list(range(200,205))
    raise ValueError('Unknown region')


def apply_condition_edit(engine, case, condition, focus):
    edit = condition.get('edit')
    if not edit:
        return []
    site = case['edit_site']
    position = site['position']
    before, edits = engine.state, list(engine.edits)
    try:
        kind = edit['kind']
        if kind == 'zero':
            apply_sc_recipe(engine, dict(kind='zero_region', rows=[dict(position=p)
                for p in positions(site,edit.get('scope','target'))]), focus)
        elif kind == 'swap':
            apply_sc_recipe(engine, dict(kind='swap_region', rows=[dict(position=position,
                source_token_id=site['old_token'],target_token_id=site['new_token'])]), focus)
        elif kind in ('mix','joint'):
            token = site['old_token'] if edit.get('toward','new') == 'old' else site['new_token']
            apply_sc_recipe(engine, dict(kind='mix_region', alpha=edit['alpha'],
                rows=[dict(position=position,weights={token:1.})]), focus)
        if kind in ('canvas','joint'):
            engine.change_canvas(position=position,token=site['new_token'],batch=focus)
    except Exception:
        engine.state, engine.edits = before, edits
        raise
    return engine.edits[len(edits):]


def advance_branch(engine, case, condition, focus, budget=None, contexts=None, on_engine=None, readout=None, stop_on_focus=False):
    applied, requested = 0, condition.get('edit',{}).get('pulses',1)
    base_step = engine.state.step
    schedule = condition.get('context_schedule', [])
    switches = []
    current_context = condition['context']
    if schedule and contexts is None:
        raise ValueError('Scheduled switches require prepared context caches')
    if any(e.get('when_current_correct') for e in schedule) and readout is None:
        raise ValueError('Correctness-gated context switches require an explicit readout')
    while not engine.finished:
        if stop_on_focus and bool(engine.state.done[focus]):
            break
        if budget:
            budget.check('step', 10)
        if len(switches) < len(schedule):
            event = schedule[len(switches)]
            if engine.state.step-base_step >= event['after_active_steps'] and not bool(engine.state.done[focus]):
                preceding=readout(engine,current_context) if event.get('when_current_correct') else None
                ready=preceding is None or preceding['correct']
            else:
                ready=False
            if ready:
                from .context import fork_context, park_context, activate_context
                name='__context_cycle'
                engine.save(name)
                park_context(contexts[current_context],branch=engine)
                activate_context(contexts[event['context']])
                engine=fork_context(engine,contexts[event['context']],mode='active',
                    policy=event['sc'],snapshot=name,focus=focus)
                current_context=event['context']
                engine.edits[-1]['context_label']=current_context
                switches.append(dict(after_completed_step=engine.state.step,context=current_context,sc=event['sc'],
                    preceding_requirement_score=preceding,
                    rule='not_before_declared_delay_and_current_correct' if event.get('when_current_correct') else 'declared_delay'))
                if on_engine:
                    on_engine(engine)
        started = time.perf_counter()
        if applied < requested and not bool(engine.state.done[focus]) and condition.get('edit'):
            apply_condition_edit(engine,case,condition,focus)
            applied += 1
        engine.step()
        if budget:
            budget.observe('step',time.perf_counter()-started)
    return engine,dict(requested_pulses=requested if condition.get('edit') else 0,
                applied_pulses=applied,
                final_context=current_context,requested_context_switches=len(schedule),
                applied_context_switches=switches,context_schedule_complete=len(switches)==len(schedule),
                continuation_scope='focus_adaptive_stop' if stop_on_focus else 'whole_batch',
                alignment='Fixed physical coordinates; later semantic shifts are not silently tracked.')
