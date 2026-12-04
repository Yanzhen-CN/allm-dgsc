"""Run one fresh, gated construct experiment worker inside the assigned allocation."""
import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import faulthandler
import gc
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch

import numpy as np

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json
from exp_code.positional_intervention.run_batch import ROOT, TimeLimit, scheduler


def utc():
    return datetime.now(timezone.utc).isoformat()


def verify_files(table):
    for name, expected in table.items():
        require(sha256(ROOT/name) == expected, 'Source identity differs: ' + name)


@contextmanager
def trace_native_startup(folder, interval):
    if not interval:
        yield
        return
    with (folder/'native_startup_stacks.log').open('x') as stream:
        print('Native startup entered', utc(), file=stream, flush=True)
        faulthandler.dump_traceback_later(interval, repeat=True, file=stream)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()
            print('Native startup exited', utc(), file=stream, flush=True)


@contextmanager
def diagnosed_native(folder, devices, interval):
    from contextlib import ExitStack
    from exp_code.positional_intervention import viability_device
    with ExitStack() as stack:
        with trace_native_startup(folder, interval):
            resident = stack.enter_context(viability_device.native_model(folder/'loading', devices))
        yield resident


def worker(study, run, index, devices):
    from exp_code.positional_intervention import viability_device
    folder = run / f'worker_{index}'
    folder.mkdir()
    plan = read_json(study/'design.json')
    launch = read_json(study/'launch_freeze.json')
    execution = plan
    transport = nullcontext()
    if 'execution_sha256' in launch:
        path = study/'execution.json'
        require(sha256(path) == launch['execution_sha256'], 'Recovery execution window changed')
        execution = read_json(path)
        from scripts.direction2_constructs_decode import install_after_restore
        transport = install_after_restore(folder/'decode_transport')
    status = dict(worker=index, pid=os.getpid(), started=utc(), gates={}, units={}, status='starting')
    def save(stage):
        status.update(status=stage, updated=utc())
        write_json(folder/'worker.json', status)
        print('CONSTRUCTS', index, stage, flush=True)
    def guard(label, estimate):
        remaining = min(scheduler()['remaining_seconds'],
                        datetime.fromisoformat(execution['gpu_deadline']).timestamp()-time.time())
        if remaining < estimate + 45:
            raise TimeLimit(f'{label} needs {estimate}s and save margin; {remaining:.0f}s remain')
        return remaining
    save('starting')
    try:
        verify_files(launch['sources'])
        require(sha256(study/'design.json') == launch['design_sha256'], 'Study design changed')
        prev = ROOT/launch['previous_native_freeze']
        require(sha256(prev) == launch['previous_native_sha256'], 'Native reference changed')
        verify_files(read_json(prev)['identity']['source'])
        verify_files(read_json(prev)['identity']['files'])
        with transport, patch.object(viability_device, 'guard', guard), diagnosed_native(
                folder, devices, execution.get('native_stack_interval_seconds')) as (chat, old, pilot, loading):
            import dialog
            from exp_code.semantic_intervention.debug_console import verify_checkpoint
            from exp_code.positional_intervention.batch_gates import verify_mbpp, tree_identity
            from exp_code.positional_intervention.memory_audit import MemoryAudit, release_engine
            from exp_code.positional_intervention.viability_tracing import trace_transport
            with trace_transport(devices):
                memory = MemoryAudit(folder/'memory.jsonl')
                status['gates']['load_and_original_generation'] = loading['status']
                save('native_checkpoint_gate')
                guard('native checkpoint gate', 450)
                path = folder/'gsm_gate'
                path.mkdir()
                gate = verify_checkpoint(chat, old, path)
                require(read_json(path/'checkpoint_gate.json')['passed'], 'GSM checkpoint gate failed')
                release_engine(gate[0])
                del gate
                gc.collect()
                status['gates']['gsm'] = 'passed'
                save('original_mbpp_gate')
                native = folder/'original_mbpp_gate'
                verify_mbpp(chat,loading['rendered_prompts'],loading['seed'],loading['focus'],native,guard,
                            memory=memory,cleanup=True)
                require(np.array_equal(np.load(folder/'loading/native_tokens.npy'), np.load(native/'native_tokens.npy')),
                        'Smoke and matched MBPP generations differ')
                status['gates']['original_mbpp'] = 'passed'
                gc.collect()
                save('custom_batch_gate')
                prompts = [dialog.Conversation(dialog.User(c['prompt'])).as_text(format=chat.tokenizer.FORMAT)
                           for c in plan['cases']]
                inputs = chat._get_inputs(prompt=prompts, images=None, add_bos=True, has_batch_dim=True, sharding=None)
                write_json(folder/'cases.json',dict(cases=plan['cases'],rendered_prompts=prompts,seed=plan['seed'],
                                                     tokenized_identity=tree_identity(inputs)))
                del inputs
                verify_mbpp(chat,prompts,plan['seed'],0,folder/'custom_gate',guard,memory=memory,cleanup=True)
                status['gates']['custom_batch'] = 'passed'
                gc.collect()
                save('awaiting_collection_source')
                # If the allocation begins immediately, run the independent native gates during CPU validation.
                until = time.monotonic()+300
                while not (study/'collection_freeze.json').exists() and time.monotonic()<until:
                    guard('collection source',90)
                    time.sleep(5)
                frozen = read_json(study/'collection_freeze.json')
                require(frozen['design_sha256']==launch['design_sha256'] and frozen['tests_passed'],
                        'No matching CPU-validated collection freeze')
                verify_files(frozen['sources'])
                status['collection_freeze_sha256']=sha256(study/'collection_freeze.json')
                from scripts.direction2_constructs_collect import collect
                collect(chat,old,plan,prompts,study,run,folder,index,status,save,guard,memory)
                save('complete')
    except BaseException as exc:
        status.update(error=repr(exc), traceback=traceback.format_exc())
        save('walltime_deferred' if isinstance(exc,TimeLimit) else 'failed')
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('study','run'):
        parser.add_argument('--'+key,required=True,type=Path)
    for key in ('worker','devices'):
        parser.add_argument('--'+key,required=True,type=int,choices=(1,2))
    a=parser.parse_args()
    worker(a.study.resolve(),a.run.resolve(),a.worker,a.devices)
