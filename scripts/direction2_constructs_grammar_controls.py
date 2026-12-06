"""Evaluate equally wide, grammatical counterexamples to a meaningful block move."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import sentencepiece as spm
import tensorstore as ts

from exp_code.baselines.scoring import score_mbpp
from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json
from scripts.direction2_constructs_ops import allowed_for_fixture, ast_readout, edited_canvas, geometry


def run(study, out):
    root = Path(__file__).resolve().parents[1]
    plan = read_json(study / 'grammar_control_plan.json')
    dose = study / 'embedding-dose/result.json'
    require(sha256(dose) == plan['parent_lookup_sha256'], 'Prior lookup evidence changed')
    parent = read_json(dose)
    spec = read_json(study / 'design.json')['sequence']
    checkpoint = Path(read_json(root / 'configs/debugger_run.json')['checkpoint'])
    tokenizer = spm.SentencePieceProcessor(model_file=str(checkpoint / 'tokenizer.model'))
    store = ts.open({'driver': 'zarr', 'kvstore': {'driver': 'ocdbt', 'base': {
        'driver': 'file', 'path': str(checkpoint) + '/'}}, 'path': 'embedder.input_embedding'}, open=True).result()
    table = np.ascontiguousarray(store.read().result())
    table_hash = hashlib.sha256(memoryview(table.view(np.uint8))).hexdigest()
    require(table_hash == parent['verified_table_sha256'] and list(table.shape) == parent['table_shape']
            and str(table.dtype) == parent['dtype'], 'Checkpoint table identity changed')
    cases = {}
    for fx in spec['fixtures']:
        case = fx['name']
        g = geometry(tokenizer, fx, spec)
        base = np.array(g['scaffold'])
        whole = edited_canvas(base, g, 'block_and_declaration')
        dest = g['start'] + g['width']
        n = g['length']
        expected = parent['cases'][case]['arms']['block_and_declaration']
        candidates = {}
        union = slice(g['start'], dest + n)
        for name, block in {'whole': fx['block'], **plan['cases'][case]}.items():
            tokens = tokenizer.encode(block)
            require(tokenizer.decode(tokens) == block, 'Conditional failed token round trip')
            text = fx['prefix'] + spec['declaration'] + block + fx['suffix']
            full_ids = tokenizer.encode(text)
            syntax = ast_readout(tokenizer.decode(full_ids), dict(fx, block=block), spec)
            require(syntax['declaration_immediately_before'] and allowed_for_fixture(syntax['source']),
                    'Candidate is outside the controlled function geometry')
            tests = [score_mbpp(syntax['source'], [test])['status'] for test in fx['tests']]
            require(all(status in ('passed', 'failed') for status in tests), 'Incomplete functional check')
            compatible = full_ids == [*whole[:dest], *tokens, *whole[dest + n:]] and len(tokens) == n
            result = dict(block=block, tokens=tokens, block_width=len(tokens), same_layout=compatible,
                          same_token_multiset=Counter(tokens) == Counter(g['block']), examples=tests)
            if compatible:
                ids = np.array(full_ids)
                delta = table[ids[union]].astype(np.float64) - table[base[union]].astype(np.float64)
                norm = float(np.linalg.norm(delta))
                count = int(np.count_nonzero(ids != base))
                rel = (norm - expected['norm']) / expected['norm']
                same_rows = np.array_equal(ids != base, whole != base)
                function_ok = all(t == 'passed' for t in tests)
                result.update(changed_rows=count, same_changed_positions=same_rows, norm=norm,
                              signed_relative_norm_error=rel, differing_whole_positions=np.flatnonzero(ids != whole).tolist(),
                              qualified=(count == expected['changed_ids']
                                         and abs(rel) <= plan['criteria']['max_relative_norm_error']
                                         and (function_ok if name in ('equivalent', 'whole') else not function_ok)))
                if name == 'whole':
                    require(count == expected['changed_ids'] and abs(rel) < 1e-10
                            and result['qualified'], 'Prior whole-block measurements were not reproduced')
            else:
                result['qualified'] = False
            candidates[name] = result
        cases[case] = candidates
    out.mkdir()
    write_json(out / 'summary.json', dict(plan_sha256=sha256(study / 'grammar_control_plan.json'),
               code_sha256=sha256(Path(__file__)), table_sha256=table_hash, cases=cases,
               scope='Prepared inputs, native token embeddings and fixed functional examples.'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    run(args.study, args.out)
