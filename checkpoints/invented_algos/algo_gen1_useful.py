"""Useful-2.5 Self-Invented Learning Algorithm — Generation 1 (0/4 Useful-authored functions)."""
import math

def compute_lr(progress, pass_rate):
    return max(0.25, 1.2 - 0.5 * progress)

def sample_weight(passed, repaired):
    if passed == 0:
        return -0.15
    return 1.4 if repaired else 1.1

def branch_temp(idx, total):
    if idx == 0:
        return 0.0
    return 0.1 + 0.9 * (idx / max(1, total - 1))

def task_priority(level, fails):
    return 10.0 - level * 2.0 - fails * 0.5
