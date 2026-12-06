"""Native collection and the preregistered geometry for the clip_high comparison."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json


def policy():
    path = STUDY / 'protocol.json'
    require(sha256(path) == (STUDY / 'protocol.sha256').read_text().split()[0], 'Protocol digest changed')
    return read_json(path)


def paired_plan(parent, p):
    plan = deepcopy(parent)
    require([case['id'] for case in plan['cases']] == p['batch']
            and plan['cases'][p['member']]['id'] == p['case']
            and (plan['seed'], plan['sequence']['step'], plan['horizon'])
            == (p['seed'], p['completed_step'], p['horizon']), 'Foreign experiment settings')
    plan['sequence']['branches'] = p['branches']
    return plan


def layouts(canvas, active, geometry, p):
    """Make both layouts from the untreated canvas, or skip the paired comparison."""
    canvas = np.asarray(canvas).tolist()
    offset, end = p['offset'], p['header_end_exclusive']
    expected = p['full_native_prefix']
    header = geometry['prefix'][:end-offset]  # Includes the opening fence, def and newline.
    require(expected[offset:] == header and geometry['width'] == p['shift'], 'Fixture or tokenizer changed')
    hits = [i for i in range(len(canvas)-len(header)+1) if canvas[i:i+len(header)] == header]
    checks = dict(active_at_breakpoint=bool(active), prefix_exact=canvas[:end] == expected,
                  unique_fence_and_header=hits == [p['fence_row']],
                  fits_both_layouts=len(geometry['scaffold']) + offset <= len(canvas))
    record = dict(eligible=all(checks.values()), checks=checks, prefix=canvas[:end], fence_rows=hits,
                  reasons=[key for key, passed in checks.items() if not passed])
    if not record['eligible']:
        return record, {}
    aligned = dict(geometry, prefix=canvas[:offset] + geometry['prefix'],
                   scaffold=canvas[:offset] + geometry['scaffold'],
                   start=offset + geometry['start'], common_write_start=end)
    require(aligned['scaffold'][:end] == canvas[:end], 'Aligned preparation overwrote the native header')
    return record, {'row_zero': geometry, 'native_prefix': aligned}


def fixture_geometry(tokenizer, plan, p):
    from scripts.direction2_constructs_ops import geometry
    fixture, = [fx for fx in plan['sequence']['fixtures'] if fx['name'] == p['case']]
    return fixture, geometry(tokenizer, fixture, plan['sequence'])


def collect(chat, old, original_plan, prompts, registration, run, folder, index, status, save, guard, memory):
    import sentencepiece as spm
    from exp_code.positional_intervention.batch_gates import breakpoint_identity
    from exp_code.positional_intervention.memory_audit import release_engine
    from exp_code.semantic_intervention.debug_console import prepare_canvas
    from scripts.direction2_constructs_collect import native_prefix, run_unit

    p = policy()
    plan = paired_plan(original_plan, p)
    member, step = p['member'], p['completed_step']
    tok = spm.SentencePieceProcessor(model_file=str(Path(old['checkpoint'])/'tokenizer.model'))
    fx, original_geo = fixture_geometry(tok, plan, p)
    old_worker = ROOT/p['parent']/f"job-{p['parent_job']}"/f'worker_{index}'
    require(read_json(folder/'cases.json') == read_json(old_worker/'cases.json'), 'Rendered or tokenized batch changed')
    gate = folder/'custom_gate'
    with np.load(gate/'native_events.npz', allow_pickle=False) as events:
        native = {key: events[key] for key in events.files}
    guard('fresh native breakpoint for both layouts', 220)
    engine, initial = prepare_canvas(chat, prompts, plan['seed'])
    try:
        engine.until(step)
        ident = breakpoint_identity(engine, initial)
        write_json(folder/'third_breakpoint.json', ident)
        require(ident == read_json(gate/'prefill_1_full_identity.json') == read_json(gate/'prefill_2_full_identity.json'),
                'Fresh breakpoint differs from the two validated prefills')
        native_prefix(engine, native)
        root = engine.state
        require(root.step == step and np.array_equal(root.canvas[member], native['after'][step-1, member]),
                'Incorrect breakpoint for the focus')
        active = bool(native['active'][step-1, member]) and not bool(root.done[member])
        selection, pair = layouts(root.canvas[member], active, original_geo, p)
        write_json(folder/'eligibility.json', selection)
        order = p['worker_order'][str(index)]
        status.update(layout_order=order, eligibility=selection, protocol_sha256=sha256(STUDY/'protocol.json'))
        save('baseline_eligibility_saved')
        if not selection['eligible']:
            for name in order:
                status['units'][name] = dict(status='skipped_eligibility', reasons=selection['reasons'])
            return
        engine.save('alignment_root')
        for name in order:
            engine.restore('alignment_root')
            native_prefix(engine, native)
            require(engine.state is root, 'Different breakpoint between layouts')
            ctx = dict(geo=pair[name], fixture=fx, spec=plan['sequence'], preparation=name)
            result = run_unit(engine, member, folder/name, plan, 'sequence', ctx, native, tok, save, guard, memory)
            require(result['status'] == 'complete' and all(result['checks'].values())
                    and engine.state is root, 'Invalid unit or failed root restoration')
            status['units'][name] = dict(status=result['status'], file=name+'/unit.json', checks=result['checks'])
            save('validated_'+name)
    finally:
        release_engine(engine)


def worker(registration, run, index):
    # Install the collection callback after loading and the native generation smoke.
    # Importing collection dependencies earlier can change the recorded loader environment.
    from scripts import direction2_constructs_worker as gated
    native_manager = gated.diagnosed_native

    @contextmanager
    def paired_native(*args, **kwargs):
        with native_manager(*args, **kwargs) as resident:
            from scripts import direction2_constructs_collect as core
            with patch.object(core, 'collect', collect):
                yield resident

    with patch.object(gated, 'diagnosed_native', paired_native):
        gated.worker(registration, run, index, 1)
