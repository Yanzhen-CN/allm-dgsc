"""Bound work by the actual allocation end; reserve time to save results."""
from datetime import datetime
import os
import shlex
import subprocess
import time


class BudgetStop(RuntimeError):
    pass


class RuntimeBudget:
    def __init__(self, seconds, reserve_seconds=180, *, allocation_end=None, clock=time.time):
        if seconds <= reserve_seconds or reserve_seconds < 0:
            raise ValueError('Budget must exceed its save reserve')
        self.clock = clock
        self.deadline = min(clock()+seconds, allocation_end or float('inf'))
        self.reserve = reserve_seconds
        self.estimates = {}

    @classmethod
    def from_settings(cls, settings):
        end = None
        if os.environ.get('SLURM_JOB_ID'):
            text = subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']], text=True)
            fields = dict(part.split('=',1) for part in shlex.split(text) if '=' in part)
            end = datetime.fromisoformat(fields['EndTime']).timestamp()
        return cls(settings['seconds'], settings['reserve_seconds'], allocation_end=end)

    def check(self, phase, estimate=None):
        estimate = self.estimates.get(phase, estimate or 0)
        if self.clock()+estimate+self.reserve >= self.deadline:
            raise BudgetStop('Insufficient allocation time for '+phase+' plus result saving')

    def observe(self, phase, seconds):
        self.estimates[phase] = max(self.estimates.get(phase,0.),5.,seconds*1.5)

    def metadata(self):
        return dict(deadline_epoch=self.deadline, reserve_seconds=self.reserve,
                    remaining_seconds=max(0.,self.deadline-self.clock()), estimates=self.estimates)
