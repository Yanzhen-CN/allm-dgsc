"""Development runner for controlled prefix updates; load weights only once.

Validate without JAX/GPU: python -m exp_code.dynamic_revision.run --validate-only
GPU execution requires --checkpoint. Default keeps a resident command prompt
after the planned cases, including after ordinary case errors. --batch opts out.
"""
from __future__ import annotations

import argparse
import cmd
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from .protocol import digest, expected, prompt, score, validate_plan


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                         encoding='utf-8', newline='\n')
    temporary.replace(path)


def plan_summary(plan):
    return dict(status='config_validated_only', protocol=plan['protocol'],
        plan_sha256=digest(plan), model_executed=False,
        cases=[dict(id=c['id'], expected=[expected(c, s) for s in c['snapshots']])
               for c in plan['cases']],
        conditions=['fresh_target', 'unchanged_context', 'prefix_reuse', 'prefix_reset'],
        active_update_steps=[2, 4], reopen=True,
        scope='Paired adjacent snapshot transitions, not yet a continuously carried multi-update chain.')


def engine_signature(engine):
    import jax
    import numpy as np
    hashed = hashlib.sha256()
    state = engine.state
    for value in (state.canvas, state.sc_embeddings, state.sc_logits,
                  state.done, jax.random.key_data(state.rng)):
        array = np.asarray(value)
        hashed.update(str((array.shape, array.dtype)).encode())
        hashed.update(array.tobytes())
    hashed.update(str(state.step).encode())
    for event in engine.recorder.events:
        for key in sorted(event):
            array = np.asarray(event[key])
            hashed.update(str((key, array.shape, array.dtype)).encode())
            hashed.update(array.tobytes())
    return hashed.hexdigest()


def canvas_stop_view(canvas, end_tokens):
    """Match upstream output masking after the first EOS, retaining EOS itself.

    Breakpoint states keep the raw canvas. Only the final native-output view
    is normalized; all tokens through the first stop must still match exactly.
    """
    import numpy as np
    canvas=np.asarray(canvas)
    stop=np.isin(canvas,tuple(end_tokens))
    keep=np.cumsum(stop,axis=-1)-stop==0
    return np.where(keep,canvas,0)


def native_gate(chat, context, update_steps, budget=None):
    """Actual native parity AND restored full-state/trace identity, or fail."""
    import jax
    import numpy as np

    engine = context.engine
    def advance(stop):
        while engine.state.step < stop and not engine.finished:
            if budget:
                budget.check('step', 10)
            engine.step()
    engine.save('start')
    for step in update_steps:
        advance(step)
        if not engine.finished:
            engine.save('t'+str(step))
    advance(engine.sampler.max_denoising_steps)
    engine.save('end')
    if budget:
        budget.check('native_call', 120)
    native = chat.sample(context.metadata['rendered_prompts'],
                         rng=context.metadata['seed'], max_new_tokens=engine.sampler.canvas_length,
                         return_state=True, sharding=getattr(chat,'context_sharding',None))
    jax.block_until_ready(native.tokens)
    actual=np.asarray(native.tokens)[:, :engine.sampler.canvas_length]
    raw=np.asarray(engine.state.canvas)
    normalized=canvas_stop_view(raw,engine.sampler.end_tokens)
    engine.native_gate_diagnostic=dict(
        raw_difference_per_batch=np.count_nonzero(actual!=raw,axis=-1).tolist(),
        output_difference_per_batch=np.count_nonzero(actual!=normalized,axis=-1).tolist(),
        comparison='Exact first-canvas native output after upstream EOS masking; raw debugger state is preserved.')
    print('NATIVE_OUTPUT_GATE',engine.native_gate_diagnostic,flush=True)
    if not np.array_equal(actual,normalized):
        raise ValueError('Native fresh-canvas parity failed; no revision branches permitted')
    del native
    # Native outputs contain another full KV cache. Release it before replay;
    # debugger/JIT callbacks can create Python cycles retaining GPU buffers.
    import gc
    gc.collect()
    original = engine_signature(engine)
    engine.restore('start')
    try:
        advance(engine.sampler.max_denoising_steps)
        repeated = engine_signature(engine)
    finally:
        engine.restore('end')
    if original != repeated:
        raise ValueError('Same-process restore/state/trace replay failed')
    return dict(native_canvas_equal=True, restored_state_and_trace_equal=True,
                state_trace_sha256=original, status='passed',
                output_view=engine.native_gate_diagnostic)


class ResearchSession(cmd.Cmd):
    prompt = '(revision model resident) '

    def __init__(self, chat, plan, output, budget=None):
        super().__init__()
        self.chat, self.plan, self.output = chat, plan, output
        self.cases = {case['id']: case for case in plan['cases']}
        self.attempts = {}
        self.last_engine = None
        self.budget = budget

    def run_case(self, case_id):
        from .context import prepare_context, fork_context, export_branch

        if case_id not in self.cases:
            raise ValueError('Unknown case: '+case_id)
        count = self.attempts.get(case_id, 0) + 1
        self.attempts[case_id] = count
        folder = self.output / f'{case_id}-attempt-{count:02d}'
        folder.mkdir(exist_ok=False)
        case = self.cases[case_id]
        records = []
        seed = self.plan['seed'] + list(self.cases).index(case_id)
        try:
            source_context = None
            for index, snapshot in enumerate(case['snapshots']):
                print('PREFIX_PREFILL_START', case_id, index, flush=True)
                target_context = prepare_context(self.chat, [prompt(case, snapshot)], seed)
                target_context.engine.recorder.progress_label = f'{case_id}:fresh-context-{index}'
                self.last_engine = target_context.engine
                target = expected(case, snapshot)
                write_json(folder/f'context-{index}.json', dict(
                    **target_context.metadata, snapshot=snapshot, oracle=target))
                print('NATIVE_AND_REPLAY_GATE_START', case_id, index, flush=True)
                gate = native_gate(self.chat, target_context, [2, 4])
                write_json(folder/f'gate-{index}.json', gate)
                fresh = export_branch(target_context.engine, folder/f'fresh-{index}',
                    case_id=case_id, seed=seed, tokenizer=self.chat.tokenizer, target=target)
                print('FRESH_COMPLETE', case_id, index, fresh['stop_reason'],
                      fresh['semantic_score']['correct'], flush=True)
                if source_context is not None:
                    old_target = expected(case, case['snapshots'][index-1])
                    source = source_context.engine
                    source_score = score(self.chat.tokenizer.decode(source.state.canvas[0]), old_target)
                    if not bool(source.state.done[0]) or not source_score['correct']:
                        records.append(dict(update=index, status='source_ineligible',
                            reason='Fresh previous-snapshot source did not naturally stop with correct fields'))
                    else:
                        for mode, snapshot_name in [('active', 't2'), ('active', 't4'), ('reopen', None)]:
                            if mode == 'active' and snapshot_name not in source.snapshots:
                                records.append(dict(update=index, mode=mode, snapshot=snapshot_name,
                                                    status='trigger_not_reached_before_stop'))
                                continue
                            for condition, context, policy in [
                                ('unchanged_context', source_context, 'reuse'),
                                ('prefix_reuse', target_context, 'reuse'),
                                ('prefix_reset', target_context, 'reset')]:
                                label = f'update-{index}-{mode}-{snapshot_name or "end"}-{condition}'
                                branch = fork_context(source, context, mode=mode, policy=policy,
                                                      snapshot=snapshot_name)
                                branch.recorder.progress_label = label
                                self.last_engine = branch
                                started = time.perf_counter()
                                branch.run()
                                elapsed = time.perf_counter() - started
                                result = export_branch(branch, folder/label, case_id=case_id,
                                    seed=seed, tokenizer=self.chat.tokenizer, target=target,
                                    previous_target=old_target)
                                if mode == 'active' and condition == 'unchanged_context':
                                    equal = engine_signature(branch) == engine_signature(source)
                                    write_json(folder/label/'fork_gate.json', dict(
                                        full_state_and_trace_equal=equal,
                                        status='passed' if equal else 'failed'))
                                    if not equal:
                                        raise ValueError('Unchanged-context fork diverged; invalidate this attempt')
                                records.append(dict(update=index, mode=mode, snapshot=snapshot_name,
                                    condition=condition, status='complete',
                                    total_completed_step=branch.state.step,
                                    continuation_steps=branch.state.step-(int(snapshot_name[1:]) if snapshot_name else 0),
                                    instrumented_seconds=elapsed, stop_reason=result['stop_reason'],
                                    semantic_score=result['semantic_score']))
                                write_json(folder/'progress.json', records)
                                print('REVISION_COMPLETE', label, branch.state.step,
                                      result['semantic_score']['correct'], flush=True)
                # Every adjacent transition has the SAME fresh previous-context
                # source for reuse/reset. This is not a recursively carried chain.
                source_context = target_context
            write_json(folder/'summary.json', dict(status='completed', records=records,
                no_claim='No full-answer/latency/generalization claims; paired development cases.'))
        except (Exception, KeyboardInterrupt):
            write_json(folder/'failure.json', dict(status='failed', traceback=traceback.format_exc(),
                model_retained=True, completed=records))
            print(traceback.format_exc(), flush=True)
            print('CASE_FAILED_MODEL_RETAINED', case_id, 'Use run '+case_id+' to retry after diagnosis.', flush=True)
            return False
        return True

    def do_run(self, arg):
        """run CASE_ID: new attempt, same loaded weights; never overwrite old results."""
        try:
            self.run_case(arg.strip())
        except Exception as error:
            print(type(error).__name__ + ': ' + str(error), flush=True)

    def do_status(self, arg):
        print(json.dumps(dict(cases=list(self.cases), attempts=self.attempts,
                              latest_step=self.last_engine.state.step if self.last_engine else None)), flush=True)

    def do_collect(self,arg):
        """Idle OOM recovery: collect dead buffers/executables, retaining weights."""
        import gc,jax
        params=self.chat.params
        effect_error=None
        try:
            jax.effects_barrier()
        except jax.errors.JaxRuntimeError as error:
            if 'RESOURCE_EXHAUSTED' not in str(error):
                raise
            # JAX0.11.2 leaves its ordered-callback token set populated when
            # block_until_ready raises. Subsequent calls inherit the same OOM
            # even after dead buffers have been freed. Reset only at this idle,
            # explicitly requested recovery boundary, after surfacing the error.
            from jax._src import dispatch
            effect_error=str(error)
            dispatch.runtime_tokens.clear()
        gc.collect()
        jax.clear_caches()
        gc.collect()
        assert self.chat.params is params
        jax.block_until_ready(params)
        metadata=dict(weights_retained=True,parameter_object_id=id(params),
            cleared_failed_ordered_effect=effect_error,
            devices=[dict(device=str(d),stats=d.memory_stats()) for d in jax.devices()])
        write_json(self.output/f'memory-recovery-{time.time_ns()}.json',metadata)
        print('IDLE_MEMORY_RECOVERY',metadata,flush=True)

    def do_quit(self, arg):
        return True

    def do_EOF(self, arg):
        return True


def serve_resident(resident):
    """A bad idle command must not discard the resident model object."""
    while True:
        try:
            resident.cmdloop('Weights retained. Commands: status, run CASE_ID, quit. Slurm expiry still applies.')
            return
        except KeyboardInterrupt:
            print('Interrupted command; model remains loaded.',flush=True)
        except Exception:
            resident.blocked=True
            error=traceback.format_exc()
            write_json(resident.output/f'command-failure-{time.time_ns()}.json',dict(
                status='command_failed_model_retained',traceback=error,model_retained=True))
            print(error,flush=True)
            print('COMMAND_FAILED_MODEL_RETAINED; fix or reload at this idle boundary.',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/dynamic_revision.json'))
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--model-shards', type=int, choices=(1,2), default=1,
                        help='Shard model weights across one or two GPUs on the same node')
    parser.add_argument('--resume-from',type=Path,help='Verify completed evidence and inherit pending requests from an earlier resident run')
    parser.add_argument('--case', action='append', help='Run only these case IDs; repeat flag to select more')
    parser.add_argument('--output', type=Path, default=Path('outputs/dynamic-revision-development'))
    parser.add_argument('--batch', action='store_true', help='Explicitly exit after planned cases instead of retaining the model')
    args = parser.parse_args()
    raw_plan = json.loads(args.plan.read_text(encoding='utf-8'))
    session_class = ResearchSession
    if raw_plan.get('protocol') == 'existing-context-updates-v1':
        from .known_cases import KnownCaseSession, validate_plan as validate_known, plan_summary as known_summary
        plan, summary = validate_known(raw_plan), known_summary(raw_plan)
        session_class = KnownCaseSession
    else:
        plan = validate_plan(raw_plan)
        summary = plan_summary(plan)
    if args.validate_only:
        print(json.dumps(summary, indent=2))
        return
    if args.checkpoint is None:
        parser.error('--checkpoint required for GPU execution; use --validate-only for configuration checks')
    selected = args.case or plan.get('execution_order', [plan['cases'][0]['id']])
    if len(set(selected)) != len(selected) or not set(selected) <= {c['id'] for c in plan['cases']}:
        parser.error('Unknown or duplicate case IDs')
    import jax
    if jax.default_backend() != 'gpu' or len(jax.devices()) != args.model_shards or jax.process_count()!=1:
        raise ValueError('Requires the declared GPU count on one host; this script never requests a job')
    from exp_code.baselines.model_loading import load_model
    from exp_code.common.sc_sampler import SCSampler
    args.output.mkdir(parents=True, exist_ok=False)
    source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                     for directory in ('exp_code', 'dg/gemma') for p in sorted(Path(directory).rglob('*.py'))}
    manifest = json.loads((args.checkpoint/'verified-manifest.json').read_text(encoding='utf-8'))
    if digest_manifest_files(manifest['files']) != manifest['sha256']:
        raise ValueError('Checkpoint manifest digest mismatch')
    from .budget import RuntimeBudget
    budget = RuntimeBudget.from_settings(plan['runtime_budget']) if plan.get('runtime_budget') else None
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total',
        '--format=csv,noheader'], capture_output=True, text=True, timeout=15, check=True).stdout.strip()
    write_json(args.output/'session.json', dict(protocol=summary, plan=plan,
        execution_status='initializing; no results yet', selected=selected,
        checkpoint=str(args.checkpoint), declared_checkpoint_sha256=manifest['sha256'],
        resume_from=str(args.resume_from.resolve()) if args.resume_from else None,
        checkpoint_verification='Manifest self-consistency only; payload hashes not recomputed by this script',
        source_files_sha256=source_hashes, python=sys.version,
        dependencies={k: importlib.metadata.version(k) for k in ('jax','jaxlib','flax','numpy')},
        devices=[dict(name=d.device_kind, device=str(d)) for d in jax.devices()],
        model_shards=args.model_shards, cache_sharding='replicated' if args.model_shards>1 else 'single_device',
        budget=budget.metadata() if budget else None,
        nvidia_smi=gpu, slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        environment={key: os.environ.get(key) for key in (
            'CUDA_VISIBLE_DEVICES','JAX_PLATFORMS','XLA_FLAGS','XLA_PYTHON_CLIENT_PREALLOCATE',
            'XLA_PYTHON_CLIENT_MEM_FRACTION','JAX_COMPILATION_CACHE_DIR')},
        timing='Diagnostics, cache hashing, compilation and tracing are not clean throughput measurements'))
    print('SINGLE_WEIGHT_LOAD_START; checkpoint generation has not started.', flush=True)
    model, params, tokenizer, sampling_sharding = load_model(args.checkpoint, args.model_shards)
    chat = SCSampler(model=model, params=params, tokenizer=tokenizer,
        cache_length=plan['cache_length'], max_out_length=plan.get('max_new_tokens', 256), canvas_length=256,
        max_denoising_steps=48, context_sharding=sampling_sharding)
    resident = session_class(chat, plan, args.output, budget=budget)
    if args.resume_from:
        if not hasattr(resident,'resume_from'):
            raise ValueError('Resume is supported only for registered known-case plans')
        try:
            resident.resume_from(args.resume_from)
        except Exception:
            resident.blocked=True
            write_json(args.output/'resume_failure.json',dict(traceback=traceback.format_exc(),model_retained=True))
            print('RESUME_REJECTED_MODEL_RETAINED',traceback.format_exc(),flush=True)
    successful = []
    for case_id in selected:
        if getattr(resident,'blocked',False):
            break
        successful.append(resident.run_case(case_id))
        if getattr(resident, 'deferred', False) or getattr(resident, 'blocked', False):
            break
        if hasattr(resident,'pause_requested') and resident.pause_requested():
            break
    pending = selected[len(successful):]
    write_json(args.output/'execution_status.json', dict(
        status='deferred' if pending or getattr(resident,'deferred',False) else 'planned_cases_finished' if all(successful) else 'case_errors_model_retained',
        case_status=dict(zip(selected, successful)), pending=pending,
        pending_conditions=getattr(resident,'todo',{}),
        outcomes=getattr(resident,'case_outcomes',{}), model_executed=True,
        interpretation='Inspect each eligibility record; finished is not successful revision.'))
    if args.batch and (pending or not all(successful)):
        raise SystemExit(1)
    if not args.batch:
        serve_resident(resident)


def digest_manifest_files(files):
    # Match the downloader's canonical JSON, which differs from protocol.digest.
    return hashlib.sha256(json.dumps(files, sort_keys=True, ensure_ascii=False,
        separators=(',', ':')).encode()).hexdigest()


if __name__ == '__main__':
    main()
