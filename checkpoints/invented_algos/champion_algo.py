"""Naive Constant Baseline (No Self-Invented Learning Algorithm)."""
import math

def compute_lr(progress, pass_rate):
    return 1.0

def sample_weight(passed, repaired):
    return 1.0 if passed else 0.0

def branch_temp(idx, total):
    return 0.0 if idx == 0 else 0.65

def task_priority(level, fails):
    return float(10 - level)
