"""Declared event triggers and transactional SC recipes for context updates.

These hooks do not introduce a new sampling backend or assert GPU validation.
Position shifts and forced suffixes must use separately validated adapters.
"""
from .protocol import trigger_matches


def wait_for_trigger(engine, rule, focus=0):
    """Observe after each completed step; never bypass a native stop."""
    while True:
        state = engine.state
        if engine.recorder.events:
            event = engine.recorder.events[-1]
            matches = trigger_matches(rule, step=state.step,
                canvas=state.canvas[focus], accepted=event['accepted'][focus],
                focus_active=bool(event['active'][focus]))
            if matches:
                return dict(status='event_at_stop' if bool(state.done[focus]) else 'triggered',
                            completed_step=state.step, rule=rule)
        if bool(state.done[focus]) or engine.finished or state.step >= rule['max_step']:
            return dict(status='not_triggered_while_active', completed_step=state.step, rule=rule)
        engine.step()


def apply_sc_recipe(engine, recipe, focus=0):
    """One declared operator family; every failure restores state/edit log."""
    kind = recipe['kind']
    if kind not in ('zero_region', 'mix_region', 'swap_region'):
        raise ValueError('Unsupported recipe; position moves and suffix clamping are not validated here')
    rows = recipe['rows']
    positions = [row['position'] for row in rows]
    if not positions or len(set(positions)) != len(positions):
        raise ValueError('Use nonempty unique positions')
    before, edits = engine.state, list(engine.edits)
    try:
        for row in rows:
            if kind == 'zero_region':
                engine.zero_sc(position=row['position'], batch=focus)
            elif kind == 'mix_region':
                engine.mix(position=row['position'], batch=focus,
                           weights={int(k): v for k, v in row['weights'].items()}, alpha=recipe['alpha'])
            else:
                engine.swap(position=row['position'], batch=focus,
                            source=row['source_token_id'], target=row['target_token_id'])
        for field in ('canvas', 'rng', 'done'):
            if getattr(before, field) is not getattr(engine.state, field):
                raise ValueError('SC recipe changed '+field)
        if before.step != engine.state.step:
            raise ValueError('SC recipe changed time')
    except Exception:
        engine.state, engine.edits = before, edits
        raise
    return engine.edits[len(edits):]
