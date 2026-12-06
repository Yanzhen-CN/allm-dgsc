"""Reuse complete, unchanged branch artifacts only under an exact identity."""
import hashlib
import json
from pathlib import Path

from .protocol import digest


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class ResultJournal:
    def __init__(self, output):
        self.output = Path(output).resolve()
        self.path = self.output/'completed_conditions.json'
        self.entries = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {}

    def lookup(self, identity):
        entry = self.entries.get(digest(identity))
        if not entry or not entry['artifacts']:
            return None
        for relative, expected in entry['artifacts'].items():
            path = (self.output/relative).resolve()
            if not path.is_relative_to(self.output) or not path.is_file() or file_hash(path) != expected:
                return None
        return entry

    def remember(self, identity, folder, record, state_sha256):
        folder = Path(folder).resolve()
        if not folder.is_relative_to(self.output):
            raise ValueError('Branch outside output directory')
        artifacts = {str(p.relative_to(self.output)):file_hash(p) for p in sorted(folder.rglob('*')) if p.is_file()}
        if not artifacts:
            raise ValueError('Cannot journal an empty branch')
        self.entries[digest(identity)] = dict(record=record, state_sha256=state_sha256, artifacts=artifacts)
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.entries,indent=2)+'\n',encoding='utf-8',newline='\n')
        temporary.replace(self.path)
