"""Resolve Insomnia provenance paths against the copy being analyzed."""
from pathlib import Path


def archived_output(recorded, outputs=None):
    path = Path(recorded)
    output_root = Path(__file__).resolve().parents[1] / 'outputs' if outputs is None else Path(outputs)
    # Historical manifests store absolute paths. The output tree in the ZIP
    # retains each study's name and every path beneath it.
    for i, part in enumerate(path.parts[:-1]):
        if part == 'outputs' and path.parts[i + 1].startswith(('direction2-', 'position-')):
            return output_root.joinpath(*path.parts[i + 1:])
    return path
