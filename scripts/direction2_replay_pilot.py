"""Reanalyze the five completed frozen pilot probes from a copy of the raw archive."""
import argparse
from pathlib import Path

from exp_code.positional_intervention.analyze import analyze_probe, read_json, require, sha256
from scripts.direction2_archive_paths import archived_output


def check_published_measurements(item, summary, evidence, replay_dir):
    published = read_json(evidence / 'measurements.json')
    require(summary['report'] == published['probe_report'] and
            summary['saved_controls'] == published['control_checks'],
            f'{item} recorded edits, doses or controls differ')
    by_step = {(row['branch'], row['completed_step']): row for row in summary['canvas_changes']
               if row.get('region') == 'whole_canvas' or not row['comparable']}
    for arm in ('forward', 'reverse'):
        for step in published['branches'][arm]['paired_steps']:
            row = by_step.pop((arm, step['step']))
            require(row['comparable'] == step['comparable'], f'{item} {arm} censoring differs')
            if row['comparable']:
                require(row['accepted_changed_positions'] == step['accepted_changed_positions'] and
                        row['sampled_changed_positions'] == step['sampled_changed_positions'] and
                        row['after_changed_positions'] == step['canvas_changed_positions'],
                        f"{item} {arm} changed tokens or acceptance differ at step {step['step']}")
    require(not by_step, f'{item} replay contains additional paired steps')
    archived = read_json(evidence / 'decoded_canvases.json')
    decoded = read_json(replay_dir / 'decoded_canvases.json')
    require(decoded.keys() == archived.keys(), f'{item} decoded branch set differs')
    for branch, values in decoded.items():
        for field, text in values.items():
            require(text == archived[branch][field], f'{item} {branch} {field} text differs')


def replay(archive_root, output, tokenizer_path=None):
    root = Path(__file__).resolve().parents[1]
    evidence = root / 'results/direction2/pilot'
    analysis = read_json(evidence / 'analysis_manifest.json')
    expected = read_json(evidence / 'revalidation.json')
    design = read_json(root / 'configs/direction2_pilot.json')
    require(set(expected) == {item['id'] for item in design['items']}, 'Pilot grid differs')
    outputs = archive_root / 'outputs'
    tokenizer = None
    if tokenizer_path is not None:
        from gemma import gm
        require(sha256(tokenizer_path) == analysis['tokenizer_sha256'], 'Tokenizer differs')
        tokenizer = gm.text.Gemma4Tokenizer(path=str(tokenizer_path))
    output.mkdir(parents=True, exist_ok=False)
    for item, record in expected.items():
        if record['status'] == 'skipped':
            original = record['original_record']
            manifest = read_json(archived_output(original['source'], outputs) / 'manifest.json')
            saved = manifest['items'][item]
            require(saved['status'] == 'skipped' and saved['eligibility'] == original['eligibility'],
                    f'{item} eligibility record differs')
            print(item, 'skipped', saved['eligibility']['reasons'])
            continue
        require(record['status'] == 'complete' and record['revalidated'], f'{item} is incomplete')
        selected = analysis['items'][item]
        probe = archived_output(selected['probe'], outputs)
        require(sha256(probe / 'position_report.json') == record['probe_report_sha256'],
                f'{item} probe identity differs')
        summary = analyze_probe(probe, output / item, tokenizer)
        require(summary['saved_controls'] == record['checks'] == selected['controls'] and
                summary['branches'] == selected['branches'], f'{item} controls or stop records differ')
        check_published_measurements(item, summary, evidence / item, output / item)
        print(item, 'complete', {name: row['completed_step'] for name, row in summary['branches'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', type=Path, required=True, help='Directory containing outputs/')
    parser.add_argument('--output', type=Path, required=True, help='New analysis directory')
    parser.add_argument('--tokenizer', type=Path, help='Decode every step using the original tokenizer')
    args = parser.parse_args()
    replay(args.archive_root, args.output, args.tokenizer)
