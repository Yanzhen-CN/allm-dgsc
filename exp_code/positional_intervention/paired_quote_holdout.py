"""Two preselected prompts, conditional on the primary within-process comparisons."""

import gc
import os
from pathlib import Path

import dialog
import numpy as np

from exp_code.baselines.model_loading import load_model
from exp_code.common.debug_config import resolve_batch
from exp_code.common.sc_sampler import SCSampler
from exp_code.semantic_intervention.debug_console import prepare_canvas, verify_checkpoint
from .analyze import read_json, require, sha256, write_json
from .batch_gates import breakpoint_identity, compare_events, tree_identity, verify_mbpp
from .hardware_recovery import verify_assigned_gpu
from .memory_audit import MemoryAudit, release_engine
from .paired_quote import decision, paired_measurements
from .resident_position import probe
from .run_batch import TimeLimit, checkpoint_identity, eligibility, preflight_gpu
from .run_paired_quote import ITEM, check_loading, ensure_time, utc, validate_eligibility, verified_freeze


def collect(root):
    frozen = verified_freeze(root)
    job_id = os.environ['SLURM_JOB_ID']
    run = root / ('job-' + job_id)
    primary = read_json(run/'status.json')
    require(primary['job_id'] == job_id and primary['decision'] == decision(list(primary['primary'].values())) == 'recurred'
            and primary['stage'] == 'conditional_prompts', 'Conditional collection was not triggered')
    output = run/'holdout'
    output.mkdir()
    previous, design, config = frozen['run_config'], frozen['pilot'], frozen['config']
    policy, batch = config['holdout'], frozen['conditional_cases']
    run_config = {**previous, 'plans': {**previous['plans'], 'mbpp': {
        **previous['plans']['mbpp'], 'cases': batch, 'batch_index_offset': policy['batch_index']}}}
    item = next(i for i in design['items'] if i['id'] == ITEM)
    state = dict(status='running', started_utc=utc(), job_id=job_id, weight_loads=0,
                 cases={batch[i]['id']: {'status': 'pending'} for i in policy['focus_indices']})
    def save():
        write_json(output/'worker.json', state)
    save()
    memory = MemoryAudit(output/'memory.jsonl', enabled=True)
    case_id = None
    try:
        loading = check_loading(run, frozen, job_id)
        verify_assigned_gpu({'assigned_nvidia_smi': primary['hardware']})
        hw = preflight_gpu()
        require(hw['effective_jax_config'] == loading['hardware']['effective_jax_config'], 'Conditional runtime changed')
        ckpt = Path(previous['checkpoint'])
        require(checkpoint_identity(ckpt) == loading['checkpoint_identity'], 'Conditional checkpoint changed')
        state.update(hardware=hw, weight_loads=1)
        save()
        model, params, tokenizer, _ = load_model(ckpt, 1)
        chat = SCSampler(model=model, params=params, tokenizer=tokenizer, cache_length=previous['cache_length'],
                         max_out_length=previous['max_new_tokens'], canvas_length=design['canvas_length'],
                         max_denoising_steps=design['max_denoising_steps'])
        prompts = [dialog.Conversation(dialog.User(c['prompt'])).as_text(format=tokenizer.FORMAT) for c in batch]
        inputs = chat._get_inputs(prompt=prompts, images=None, add_bos=True, has_batch_dim=True, sharding=None)
        write_json(output/'batch.json', dict(cases=batch, rendered_prompts=prompts, tokenized=tree_identity(inputs),
                   seed=policy['seed'], tokens={t: tokenizer.decode([t]) for t in design['neighbors']}))
        del inputs
        (output/'native_gate').mkdir()
        ensure_time('native checkpoint gate', 720)
        native = verify_checkpoint(chat, previous, output/'native_gate')
        release_engine(native[0])
        del native
        gc.collect()
        require(read_json(output/'native_gate/checkpoint_gate.json')['passed'], 'Native gate failed')
        for focus in policy['focus_indices']:
            case_id = batch[focus]['id']
            record = state['cases'][case_id]
            record.update(status='running', focus=focus, seed=policy['seed'])
            save()
            folder = output/case_id.replace(':', '-')
            folder.mkdir()
            require(resolve_batch(run_config, case_id) == (batch, focus, policy['seed']), 'Changed conditional inputs')
            gates = folder/'mbpp_gate'
            gate = verify_mbpp(chat, prompts, policy['seed'], focus, gates, ensure_time, memory=memory, cleanup=True)
            require(gate['status'] == 'passed' and all(gate['checks'].values()), 'Matched conditional gate failed')
            ensure_time('conditional fresh breakpoint and five branches', 450)
            engine, initial = prepare_canvas(chat, prompts, policy['seed'])
            try:
                engine.until(item['step'])
                identity = breakpoint_identity(engine, initial)
                write_json(folder/'breakpoint.json', identity)
                require(identity == read_json(gates/'prefill_2_full_identity.json'), 'Conditional breakpoint changed')
                with np.load(gates/'native_events.npz', allow_pickle=False) as events:
                    prefix = [{k: events[k][i] for k in events.files} for i in range(engine.state.step)]
                require(not compare_events(prefix, engine.recorder.events), 'Conditional native prefix differs')
                eligible = eligibility(engine, design, item, focus)
                write_json(folder/'eligibility.json', eligible)
                validate_eligibility(eligible, gates, focus)
                record.update(eligibility=eligible, native_focus_stop=gate['focus_stop_step'])
                if eligible['eligible']:
                    probe(engine, source=design['source'], target=design['target'], token=item['token'],
                          fraction=item['fraction'], horizon=design['horizon'], batch=focus, case_id=case_id,
                          seed=policy['seed'], tokenizer=tokenizer, output=folder/'probe', neighbors=design['neighbors'],
                          memory=memory, host_controls=True)
                    record.update(paired_measurements(folder/'probe', gates, folder/'paired', config['primary_measurement']))
                else:
                    record['status'] = 'skipped'
                record['evidence_sha256'] = {str(p.relative_to(folder)): sha256(p)
                                             for p in sorted(folder.rglob('*')) if p.is_file()}
                save()
            finally:
                release_engine(engine)
                del engine, initial
                gc.collect()
            case_id = None
        state['status'] = 'complete'
    except BaseException as error:
        state.update(status='walltime_deferred' if isinstance(error, TimeLimit) else 'failed', error=repr(error))
        if case_id is not None:
            state['cases'][case_id]['status'] = state['status']
        raise
    finally:
        state['ended_utc'] = utc()
        save()
