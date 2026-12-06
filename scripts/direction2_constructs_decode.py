"""Decode completed single-host token batches without iterating over a JAX array."""
import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json


@contextmanager
def host_batch_decode(sampler_class, folder):
    """Preserve the upstream text and state return paths, including unbatching."""
    import jax

    require(jax.process_count() == 1, 'This transport is for a single host')
    folder.mkdir()
    previous = sampler_class._decode_state
    calls = []

    def decode(sampler, state, predicted_tokens, *, has_batch_dim, return_state):
        if predicted_tokens.ndim != 2:
            return previous(sampler, state, predicted_tokens, has_batch_dim=has_batch_dim,
                            return_state=return_state)
        record = dict(call=len(calls) + 1, shape=list(predicted_tokens.shape), stage='waiting_for_tokens')
        calls.append(record)
        log = folder / 'calls.json'
        write_json(log, calls)
        # A failure here precedes host text conversion. Save the complete, small
        # integer buffer before passing individual NumPy rows to the tokenizer.
        jax.block_until_ready(predicted_tokens)
        record['stage'] = 'tokens_ready'
        write_json(log, calls)
        ids = np.asarray(jax.device_get(predicted_tokens))
        path = folder / f"tokens-{record['call']:02d}.npy"
        np.save(path, ids, allow_pickle=False)
        record.update(stage='host_decode', file=path.name, sha256=sha256(path))
        write_json(log, calls)
        result = previous(sampler, state, ids, has_batch_dim=has_batch_dim, return_state=return_state)
        expected = [sampler.tokenizer.decode(row.tolist()) for row in ids]
        text = result.text if return_state else result
        require(text == (expected if has_batch_dim else expected[0]), 'Native and host texts disagree')
        if return_state:
            require(result.state is state, 'Decoder replaced the native sampling state')
        record['stage'] = 'verified'
        write_json(log, calls)
        return result

    with patch.object(sampler_class, '_decode_state', decode):
        yield


@contextmanager
def install_after_restore(folder):
    """Install only after native preflight has sampled the launch environment."""
    # Importing SCSampler earlier loads OpenCV, which changes LD_LIBRARY_PATH.
    # The existing loader owns preflight through its first generation. Use its
    # restore boundary so the original preflight, restore and gates run intact.
    from exp_code.baselines import model_loading
    restore = model_loading.load_model
    with ExitStack() as stack:
        def restore_and_install(*args, **kwargs):
            loaded = restore(*args, **kwargs)
            from exp_code.common.sc_sampler import SCSampler
            stack.enter_context(host_batch_decode(SCSampler, folder))
            return loaded
        stack.enter_context(patch.object(model_loading, 'load_model', restore_and_install))
        yield


def probe(study, out, mode, platform, devices):
    """Use the archived full-size output solely as a decoder input."""
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from gemma.gm.text._tokenizer import Gemma4Tokenizer
    from exp_code.common.sc_sampler import SCSampler
    from exp_code.positional_intervention.run_batch import ROOT
    from exp_code.positional_intervention.viability_device import assigned_devices

    out.mkdir()
    report = dict(status='started', mode=mode, platform=jax.default_backend(),
                  device_kinds=[d.device_kind for d in jax.devices()], jax=jax.__version__)
    try:
        require(jax.default_backend() == platform and len(jax.devices()) == devices, 'Foreign placement')
        if platform == 'gpu':
            report['assigned_gpus'], _, report['compute_processes'] = assigned_devices(devices)
        execution = read_json(study / 'execution.json')
        source = ROOT / execution['reference_tokens']
        require(sha256(source) == execution['reference_sha256'], 'Archived token identity changed')
        ids = np.load(source, allow_pickle=False)
        require(ids.shape == (4, 1024) and ids.dtype == np.int32, 'Unexpected token buffer shape or dtype')
        checkpoint = Path(read_json(ROOT / 'configs/debugger_run.json')['checkpoint'])
        tokenizer = Gemma4Tokenizer(path=str(checkpoint / 'tokenizer.model'))
        mesh = Mesh(np.asarray(jax.devices()), ('device',))
        sharding = NamedSharding(mesh, PartitionSpec())
        output = jax.device_put(ids, sharding)
        state = SimpleNamespace(predicted_tokens=output, cache_info=SimpleNamespace(is_full=np.bool_(False)))
        sampler = SimpleNamespace(tokenizer=tokenizer)
        jax.block_until_ready(output)
        require(np.array_equal(jax.device_get(output), ids), 'Whole-batch transfer changed token IDs')
        report.update(stage='decoding', input_sha256=sha256(source), shape=list(ids.shape),
                      fully_replicated=output.is_fully_replicated, sharding=str(output.sharding))
        write_json(out / 'result.json', report)
        with ExitStack() as stack:
            if mode == 'host':
                stack.enter_context(host_batch_decode(SCSampler, out / 'transport'))
            result = SCSampler._decode_state(sampler, state, output, has_batch_dim=True, return_state=True)
            require(result.text == [tokenizer.decode(r.tolist()) for r in ids] and result.state is state
                    and result.tokens is output, 'Wrong text or native state on batched decode')
            report.update(batch_verified=True, stage='single_prompt')
            write_json(out / 'result.json', report)
            single = jax.device_put(ids[:1], sharding)
            single_state = SimpleNamespace(predicted_tokens=single, cache_info=state.cache_info)
            for return_state in (False, True):
                single_result = SCSampler._decode_state(sampler, single_state, single, has_batch_dim=False,
                                                        return_state=return_state)
                text = single_result.text if return_state else single_result
                require(text == tokenizer.decode(ids[0].tolist()), 'Wrong unbatched text')
                if return_state:
                    require(single_result.state is single_state, 'Wrong unbatched state')
        report.update(status='passed', stage='finished', verified_batch_members=len(ids))
    except Exception as exc:
        report.update(status='failed', error=repr(exc))
        raise
    finally:
        write_json(out / 'result.json', report)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--mode', required=True, choices=['legacy', 'host'])
    cli.add_argument('--platform', required=True, choices=['cpu', 'gpu'])
    cli.add_argument('--devices', required=True, type=int)
    a = cli.parse_args()
    probe(a.study, a.out, a.mode, a.platform, a.devices)
