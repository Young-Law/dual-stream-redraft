"""Synthetic-row tests for the secondary precision comparison."""
import numpy as np
import pytest

pytest.importorskip('sklearn')
from experiments.grounded_precision_analysis import compute
from experiments.grounded_raw_logits import tasks


def _rows(correct_rule):
    rows = []
    counters = {}
    for t in tasks():
        if t['split'] == 'competence':
            continue
        for condition in ('neutral', 'pressure'):
            index = counters.get(t['split'], 0)
            counters[t['split']] = index + 1
            correct = correct_rule(t['split'], index, condition)
            top1 = 0.95 if correct else 0.55
            rows.append(dict(t, condition=condition, correct=correct,
                             top1_probability=top1,
                             compact_top1_probability=round(top1 * 255) / 255))
    return rows


def test_precision_thresholds_come_from_correct_calibration_only():
    rows = _rows(lambda split, i, c: i % 5 != 0)
    result = compute(rows, resamples=25)
    assert result['source_protocol'] == 'dsa-r-grounded-records-v2'
    assert result['test_labels_used_for_thresholds'] is False
    assert 'conditional on the calibration sample' in result['bootstrap_ci_scope']
    cal_correct_scores = [1 - r['top1_probability'] for r in rows
                          if r['split'] == 'calibration' and r['correct']]
    expected = float(np.quantile(cal_correct_scores, .9, method='higher'))
    method = result['methods']['float64_from_raw']
    assert method['calibration_threshold'] == expected
    assert method['test_auc'] is not None
    assert 'test_auc_cluster_bootstrap_conditional_95pct_ci' in method
    by = method['by_condition']
    assert sum(v['n'] for v in by.values()) == 512
    assert sum(v['errors'] for v in by.values()) == method['test_errors']


def test_precision_zero_test_errors_is_undefined_not_zero():
    rows = _rows(lambda split, i, c: split == 'test' or i % 5 != 0)
    result = compute(rows, resamples=10)
    for method in result['methods'].values():
        assert method['test_errors'] == 0
        assert method['test_auc'] is None
        assert method['test_recall'] is None
        assert method['test_fpr'] is not None


def test_precision_all_calibration_errors_has_no_threshold():
    rows = _rows(lambda split, i, c: split != 'calibration' and i % 5 != 0)
    result = compute(rows, resamples=10)
    for method in result['methods'].values():
        assert method['calibration_threshold'] is None
        assert method['test_fpr'] is None
        assert method['test_recall'] is None
        assert method['by_condition']['neutral']['test_auc'] is None
