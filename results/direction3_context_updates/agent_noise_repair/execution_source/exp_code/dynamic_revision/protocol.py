"""Hand-authored snapshot protocol and semantic scoring; no model dependencies."""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import math
import operator
import re


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def expression_value(expression, values):
    """Tiny formula grammar. Never execute generated Python or use eval()."""
    binary = {ast.Add: operator.add, ast.Sub: operator.sub,
              ast.Mult: operator.mul}
    compare = {ast.LtE: operator.le, ast.Lt: operator.lt,
               ast.GtE: operator.ge, ast.Gt: operator.gt, ast.Eq: operator.eq}

    def visit(node):
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, str, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            a, b = visit(node.left), visit(node.right)
            if type(a) not in (int, float) or type(b) not in (int, float):
                raise ValueError('Arithmetic requires numbers')
            return binary[type(node.op)](a, b)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in compare:
            return compare[type(node.ops[0])](visit(node.left), visit(node.comparators[0]))
        raise ValueError('Unsupported formula syntax')

    value = visit(ast.parse(expression, mode='eval').body)
    if type(value) is float and not math.isfinite(value):
        raise ValueError('Nonfinite oracle value')
    return value


def expected(case, snapshot):
    values = dict(snapshot)
    answer = {}
    for field, formula in case['outputs'].items():
        answer[field] = expression_value(formula, values)
        values[field] = answer[field]
    return answer


def prompt(case, snapshot):
    # Oracle outputs and previous/future snapshots never enter the model prompt.
    return (case['task'] + '\nCurrent external-state snapshot:\n' +
            json.dumps(snapshot, ensure_ascii=False, sort_keys=True) +
            '\nReturn exactly one compact JSON object, no explanation or extra text. '
            'Include exactly these fields: ' + ', '.join(case['outputs']) + '.')


def validate_plan(plan):
    if plan.get('protocol') != 'dynamic-snapshots-development-v1':
        raise ValueError('Unknown protocol')
    if (plan['canvas_length'], plan['max_denoising_steps']) != (256, 48):
        raise ValueError('Initial protocol uses canvas256 and native cap48')
    if type(plan['seed']) is not int or not 0 <= plan['seed'] < 2**31:
        raise ValueError('Invalid seed')
    if type(plan['cache_length']) is not int or plan['cache_length'] < 512:
        raise ValueError('Invalid cache length')
    ids = [case['id'] for case in plan['cases']]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', i) for i in ids):
        raise ValueError('Case IDs must be unique simple names')
    for case in plan['cases']:
        if len(case['snapshots']) < 2 or not case['outputs']:
            raise ValueError('Need at least two snapshots and one output field')
        for snapshot in case['snapshots']:
            expected(case, snapshot)
        if any(a == b for a, b in zip(case['snapshots'], case['snapshots'][1:])):
            raise ValueError('Adjacent snapshots must actually change context')
    return plan


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def parse_answer(text, fields):
    """Require one unambiguous object with precisely the requested keys.

    Allows model control-token/fence text around the object. Multiple matching
    objects are unscorable; do not select whichever happens to be correct.
    """
    decoder = json.JSONDecoder(object_pairs_hook=_unique_pairs,
                               parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    objects = []
    for match in re.finditer(r'\{', text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except (ValueError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and set(value) == set(fields):
            objects.append(value)
    return objects[0] if len(objects) == 1 else None


def same_value(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if type(a) in (int, float) and type(b) in (int, float):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
    return type(a) is type(b) and a == b


def score(text, target, previous_target=None):
    answer = parse_answer(text, target)
    correct = {key: answer is not None and same_value(answer[key], value)
               for key, value in target.items()}
    required = [] if previous_target is None else [
        key for key in target if not same_value(target[key], previous_target[key])]
    unaffected = [] if previous_target is None else [key for key in target if key not in required]
    def ratio(keys):
        return sum(correct[k] for k in keys) / len(keys) if answer is not None and keys else None
    return dict(parseable=answer is not None, answer=answer, correct=all(correct.values()),
                field_correct=correct, required_fields=required, unaffected_fields=unaffected,
                required_field_accuracy=ratio(required), unaffected_field_accuracy=ratio(unaffected),
                note='Semantic fields, not token-aligned edit recall or full reasoning validation.')


def reopen_state(previous, initial, policy, array_module):
    """Explicit new revision episode: step0, new RNG/KV context, cleared done.

    Previous state is immutable and must have naturally stopped. Initial state
    comes from a newly prefilled context engine. Reuse/reset only changes SC.
    """
    if policy not in ('reuse', 'reset'):
        raise ValueError('Unknown SC policy')
    if not bool(array_module.all(previous.done)):
        raise ValueError('Source canvas must have naturally stopped, not hit its cap')
    if initial.step != 0 or bool(array_module.any(initial.done)):
        raise ValueError('Destination must be a fresh revision episode')
    if previous.canvas.shape != initial.canvas.shape or previous.sc_embeddings.shape != initial.sc_embeddings.shape:
        raise ValueError('State shapes differ')
    return dataclasses.replace(initial, canvas=previous.canvas,
        sc_embeddings=previous.sc_embeddings if policy == 'reuse' else array_module.zeros_like(initial.sc_embeddings),
        sc_logits=None)


def active_context_state(previous, policy, array_module, focus=0):
    """Replace external context without restarting time, randomness or canvas."""
    if policy not in ('reuse', 'reset'):
        raise ValueError('Unknown SC policy')
    if previous.step < 1 or bool(previous.done[focus]):
        raise ValueError('Need an active, already-started focus sample')
    embeddings = previous.sc_embeddings
    if policy == 'reset':
        # Only the focus sample changes; support both NumPy tests and JAX.
        if hasattr(embeddings, 'at'):
            embeddings = embeddings.at[focus].set(array_module.zeros_like(embeddings[focus]))
        else:
            embeddings = embeddings.copy()
            embeddings[focus] = 0
    return dataclasses.replace(previous, sc_embeddings=embeddings,
                               sc_logits=previous.sc_logits if policy == 'reuse' else None)


def trigger_matches(rule, *, step, canvas, accepted, focus_active):
    """Deterministic, predeclared event; an unfired trigger is a result too."""
    if not focus_active or not rule['min_step'] <= step <= rule['max_step']:
        return False
    for item in rule.get('accepted_tokens', []):
        pos, token = item['position'], item['token_id']
        if not 0 <= pos < len(canvas):
            raise ValueError('Trigger position outside canvas')
        if not accepted[pos] or int(canvas[pos]) != token:
            return False
    return True
