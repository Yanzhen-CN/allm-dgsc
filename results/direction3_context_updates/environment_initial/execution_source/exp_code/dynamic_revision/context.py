"""Fresh prefix prefill + explicit active/reopen state transitions.

Uses CanvasDebugger's native while-loop backend. No old fixed-step runner.
Model/checkpoint validation is still required before scientific use.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time

from .protocol import active_context_state, reopen_state


def array_hash(value):
    import numpy as np
    array = np.asarray(value)
    return hashlib.sha256(str((array.shape, array.dtype)).encode() + array.tobytes()).hexdigest()


@dataclasses.dataclass
class Context:
    engine: object
    canvas_rng: object
    metadata: dict
    cache_on_host: bool = False
    cache_shardings: object = None


def park_context(context, branch=None):
    """Copy an inactive KV cache to CPU bitwise; never move model weights."""
    import jax
    import numpy as np
    if not context.cache_on_host:
        cache=context.engine.cache
        context.cache_shardings=jax.tree.map(lambda x:x.sharding,cache)
        context.engine.cache=jax.tree.map(lambda x:np.array(x,copy=True),cache)
        context.cache_on_host=True
        print('PREFIX_CACHE_PARKED',context.metadata['prefix_kv_sha256'],flush=True)
    if branch is not None:
        branch.cache=context.engine.cache


def activate_context(context):
    """Restore the identical KV values and original placement before a step."""
    import jax
    if context.cache_on_host:
        context.engine.cache=jax.device_put(context.engine.cache,context.cache_shardings)
        jax.block_until_ready(context.engine.cache)
        context.cache_on_host=False
        print('PREFIX_CACHE_ACTIVATED',context.metadata['prefix_kv_sha256'],flush=True)


def prepare_context(chat, prompts, seed):
    """Recompute the complete prefix with last_state=None; no stale KV reuse."""
    import jax
    import dialog
    from gemma.gm.text import _prefill, _sampler
    from exp_code.common.canvas_debugger import CanvasDebugger
    sharding = getattr(chat, 'context_sharding', None)
    import gc
    gc.collect()

    rendered = [dialog.Conversation(dialog.User(p)).as_text(format=chat.tokenizer.FORMAT)
                for p in prompts]
    inputs = chat._get_inputs(prompt=rendered, images=None, add_bos=True,
                              has_batch_dim=True, sharding=sharding)
    started = time.perf_counter()
    initial = _prefill.prefill(model=chat.model, params=chat.params, input=inputs,
        last_state=None, cache_length=chat.cache_length, pad_length=chat.pad_length,
        rng=_sampler._normalize_rng(seed), sharding=sharding,
        max_out_length=chat.max_out_length)
    jax.block_until_ready(initial.cache)
    prefill_seconds = time.perf_counter() - started
    _, canvas_rng = jax.random.split(initial.rng)
    engine = CanvasDebugger(sampler=chat._initialize_sampler_loop(chat.sampling),
        params=chat.params, rng=canvas_rng, batch_size=len(prompts),
        cache=initial.cache, full_attention_mask=initial.full_attention_mask)
    # Hash cache leaves sequentially; avoid concatenating a full cache copy.
    cache_digest = hashlib.sha256()
    for leaf in jax.tree.leaves(initial.cache):
        cache_digest.update(array_hash(leaf).encode())
    metadata = dict(seed=seed, prompts=prompts, rendered_prompts=rendered,
        prompt_token_sha256=array_hash(inputs.text),
        prefix_kv_sha256=cache_digest.hexdigest(),
        canvas_start_positions=engine.positions[:, 0].tolist(),
        prefill_seconds=prefill_seconds,
        cache_logical_bytes=sum(x.size*x.dtype.itemsize for x in jax.tree.leaves(initial.cache)),
        cache_protocol='Full prefill with last_state=None; cache hashing excluded from prefill timer')
    return Context(engine, canvas_rng, metadata)


def new_engine(context):
    from exp_code.common.canvas_debugger import CanvasDebugger
    original = context.engine
    return CanvasDebugger(sampler=original.sampler, params=original.params,
        rng=context.canvas_rng, batch_size=original.batch_size,
        cache=original.cache, full_attention_mask=original.full_attention_mask)


def fork_context(source, target_context, *, mode, policy, snapshot=None, focus=0):
    """Return a separate engine bound to NEW prefix KV and matching positions.

    In active mode, copy trace prefixes and preserve step/RNG/done/canvas.
    In reopen mode, start a labelled new episode on the native step0 schedule.
    Source engine/cache/snapshots are never mutated.
    """
    import jax.numpy as jnp
    target = new_engine(target_context)
    if mode == 'active':
        if snapshot not in source.snapshots:
            raise ValueError('Missing complete source breakpoint')
        # Standard snapshots deliberately omit cache. This NEW engine already
        # owns the target context's cache, masks and positional offsets.
        target.snapshots['source'] = source.snapshots[snapshot]
        target.restore('source')
        target.state = active_context_state(target.state, policy, jnp, focus)
        if target.state.step >= target.sampler.max_denoising_steps:
            raise ValueError('No remaining native schedule')
    elif mode == 'reopen':
        if focus != 0 or source.batch_size != 1:
            raise ValueError('Initial reopen protocol is batch1; active mode supports original batch4')
        target.state = reopen_state(source.state, target.state, policy, jnp)
    else:
        raise ValueError('Unknown transition mode')
    target.edits.append(dict(kind='prefix_context_update', mode=mode, sc_policy=policy,
        after_source_step=source.snapshots[snapshot][0].step if mode == 'active' else source.state.step,
        first_affected_step=target.state.step + 1,
        source_canvas_sha256=array_hash(target.state.canvas),
        target_prefix_kv_sha256=target_context.metadata['prefix_kv_sha256'],
        positions=target_context.metadata['canvas_start_positions'],
        schedule='preserved original step/RNG' if mode == 'active' else 'new step0 episode, target-context RNG',
        note='Prefix rebuilt; canvas is not edited by the context update.'))
    return target


def export_branch(engine, folder, *, case_id, seed, tokenizer, target, previous_target=None, focus=0, scorer=None, targets_by_context=None):
    from pathlib import Path
    from .protocol import score
    import numpy as np
    from .run import canvas_stop_view

    if scorer is None:
        scorer = score

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    summary = engine.recorder.export(folder, focus, case_id, seed, tokenizer)
    text = tokenizer.decode(canvas_stop_view(engine.state.canvas,engine.sampler.end_tokens)[focus])
    stopped = bool(engine.state.done[focus])
    summary.update(decoded_canvas=text, scope='canvas0', edits=engine.edits,
        focus_adaptive_stop=stopped,
        stop_reason='adaptive' if stopped else 'cap' if engine.state.step >= engine.sampler.max_denoising_steps else 'paused',
        semantic_score=scorer(text, target, previous_target),
        semantic_output_view='Native EOS-masked view; raw canvas and token traces are preserved.')
    # Recorder's legacy summary calls a paused export step_cap. Override it.
    summary['stop_reasons'] = json.dumps([summary['stop_reason']])
    (folder/'branch.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                     encoding='utf-8', newline='\n')
    # Explicit one-row-per-completed-step outcome file, including unparseable steps.
    import csv
    with (folder/'semantic_steps.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['completed_step', 'parseable', 'correct',
            'required_field_accuracy', 'unaffected_field_accuracy', 'context_phase',
            'context_label','prefix_kv_sha256','answer_json'])
        writer.writeheader()
        for event in engine.recorder.events:
            if not event['active'][focus]:
                continue
            updates=[e for e in engine.edits if e['kind']=='prefix_context_update']
            applicable=[e for e in updates if e['first_affected_step'] <= event['step']+1]
            update=applicable[-1] if applicable else None
            label=update.get('context_label','current') if update else 'old' if updates else 'current'
            step_target=(targets_by_context or {}).get(label,target)
            visible=canvas_stop_view(np.asarray(event['after'][focus])[None,:],engine.sampler.end_tokens)[0]
            result = scorer(tokenizer.decode(visible), step_target, previous_target)
            writer.writerow(dict(completed_step=event['step']+1,
                **{k: result[k] for k in ('parseable', 'correct', 'required_field_accuracy', 'unaffected_field_accuracy')},
                context_phase='before_update' if updates and update is None else 'current_context',
                context_label=label,prefix_kv_sha256=update['target_prefix_kv_sha256'] if update else None,
                answer_json=json.dumps(result['answer'], ensure_ascii=False)))
    return summary
