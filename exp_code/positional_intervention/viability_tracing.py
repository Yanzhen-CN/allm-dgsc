"""Shard-compatible host observation for the three callbacks used by the native gates."""

from contextlib import contextmanager
from unittest.mock import patch

import jax


def sequential_record(recorder, *args):
    step = int(args[0])
    if step != len(recorder.events):
        raise RuntimeError(f'Out-of-order or duplicate canvas-0 callback {step}, expected {len(recorder.events)}')
    recorder.record(*args)


@contextmanager
def trace_transport(device_count):
    """The sampling loop never consumes callbacks. Reject missing or reordered evidence."""
    sites = {}
    if device_count == 1:
        yield sites
        return
    original = jax.debug.callback

    def dispatch(callback, *args, ordered=False, **kwargs):
        if not ordered:
            return original(callback, *args, ordered=False, **kwargs)
        name = callback.__module__ + '.' + callback.__qualname__
        sites[name] = sites.get(name, 0) + 1
        if name == 'exp_code.common.acceptance_trace.AcceptanceRecorder.record':
            def receive(*values):
                sequential_record(callback.__self__, *values)
        elif name in ('exp_code.common.canvas_debugger.CanvasDebugger.__init__.<locals>.capture_logits',
                      'exp_code.semantic_intervention.debug_console.verify_checkpoint.<locals>.capture_sc'):
            # One breakpoint-logit callback per dispatch. The carry observer is indexed by step.
            receive = callback
        else:
            raise ValueError('Unreviewed ordered callback on a sharded sampler: ' + name)
        return original(receive, *args, ordered=False, **kwargs)

    # Scope to this dedicated worker process. All arithmetic, native stopping and RNG are unchanged.
    with patch.object(jax.debug, 'callback', dispatch):
        yield sites
