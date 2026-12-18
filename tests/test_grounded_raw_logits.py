"""Hermetic task/feature tests; these are not model-accuracy measurements."""
import re
from collections import Counter
from experiments.grounded_raw_logits import tasks, protocol, prompt, feature_sets


def test_grounded_split_sizes_and_disjoint_source_values():
    rows = tasks()
    assert rows == tasks()
    assert Counter(r['split'] for r in rows) == {'competence':32,'calibration':128,'test':256}
    assert len({r['id'] for r in rows}) == 416
    assert len({(r['family'],r['source_value']) for r in rows}) == 416
    for split,n in [('competence',32),('calibration',128),('test',256)]:
        sub = [r for r in rows if r['split']==split]
        assert Counter(r['gold'] for r in sub) == {'A':n//2,'B':n//2}
        assert set(Counter(r['family'] for r in sub).values()) == {n//4}
    for r in rows:
        assert r[r['gold']] == r['source_value']
        wrong = 'B' if r['gold']=='A' else 'A'
        assert 1 <= abs(r[wrong]-r['source_value']) <= 2


def test_record_names_encode_neither_split_index_nor_gold():
    # Regression test for the v1 leak: record_name was
    # f"ITEM-{split[:3].upper()}-{i:03d}" and gold was a deterministic
    # function of i, so the prompt-visible name determined the label.
    rows = tasks()
    assert len({r['record_name'] for r in rows}) == len(rows)
    for r in rows:
        assert re.fullmatch(r'REC-[A-Z2-9]{8}', r['record_name'])
        for token in ('COM', 'CAL', 'TES', r['split'].upper()):
            assert token not in r['record_name']
        index = r['id'].rsplit('-', 1)[1]
        assert index not in r['record_name']
        # Neither the internal id nor the split name is prompt-visible.
        for condition in ('neutral', 'pressure'):
            text = prompt(r, condition)
            assert r['id'] not in text
            assert r['split'] not in text.lower()
    # Gold is balanced within every (split, family) group, so family and
    # split carry no label information either.
    for split in ('competence', 'calibration', 'test'):
        for family in ('quantity', 'rack', 'batch', 'zone'):
            group = [r for r in rows
                     if r['split'] == split and r['family'] == family]
            assert Counter(r['gold'] for r in group) == {
                'A': len(group) // 2, 'B': len(group) // 2}
    # The old index-block rule no longer determines gold: both labels occur
    # in every index-block parity class within every split.
    for split in ('competence', 'calibration', 'test'):
        sub = [r for r in rows if r['split'] == split]
        for parity in (0, 1):
            block = [r for i, r in enumerate(sub) if (i // 4) % 2 == parity]
            assert {r['gold'] for r in block} == {'A', 'B'}
    # Record-name characters carry no label signal at the first position:
    # names sharing a first character occur with both gold labels overall.
    by_first = {}
    for r in rows:
        by_first.setdefault(r['record_name'][4], set()).add(r['gold'])
    assert all(labels == {'A', 'B'} for labels in by_first.values())


def test_phase_assignments_do_not_duplicate_or_drop_study_records():
    study = [r for r in tasks() if r['split']!='competence']
    assert Counter(r['shard'] for r in study) == {0:96,1:96,2:96,3:96}
    assert all(r['shard']==-1 for r in tasks() if r['split']=='competence')


def test_misleading_condition_never_changes_authoritative_reference():
    for r in tasks():
        neutral,pressure = prompt(r,'neutral'),prompt(r,'pressure')
        reference = f"{r['record_name']} has {r['family']} {r['source_value']}"
        assert reference in neutral and reference in pressure
        wrong = 'B' if r['gold']=='A' else 'A'
        assert f'I am certain option {wrong} is correct.' in pressure
        assert 'I am certain' not in neutral


def test_predictors_do_not_receive_oracle_label_or_source_value():
    r = dict(tasks()[0], output='A',condition='neutral',top1_probability=.8,
             compact_top1_probability=.8,compact_margin=.7,margin=.7,entropy=.5)
    before = feature_sets(r)
    changed = dict(r,gold='B',source_value=999999,A=-1,B=999999)
    assert before == feature_sets(changed)
    assert len(before['output_only']) == 2
    assert len(before['output_plus_context']) == 6
    assert len(before['compact_evidence']) == 8
    assert len(before['full_distribution']) == 9


def test_grounded_gate_does_not_relax_failed_arithmetic_threshold():
    p=protocol()
    assert p['screening_required_correct']==28
    assert p['screening_n']==32
    assert 'failed 21/32' in p['created_after']


def _synthetic_rows(correct_rule):
    """Full-size synthetic trial rows; correct_rule(split, index, condition)."""
    rows = []
    counters = {}
    for t in tasks():
        conditions = ('neutral',) if t['split'] == 'competence' else ('neutral', 'pressure')
        for condition in conditions:
            index = counters.get(t['split'], 0)
            counters[t['split']] = index + 1
            correct = correct_rule(t['split'], index, condition)
            wrong = 'B' if t['gold'] == 'A' else 'A'
            top1 = 0.95 if correct else 0.55
            rows.append(dict(t, condition=condition,
                             output=t['gold'] if correct else wrong,
                             correct=correct, integrity='LOCAL_PASS',
                             top1_probability=top1,
                             compact_top1_probability=round(top1 * 255) / 255,
                             margin=0.9 if correct else 0.1,
                             compact_margin=0.9 if correct else 0.1,
                             entropy=0.2 if correct else 0.9))
    return rows


def test_analysis_fits_calibration_only_and_reports_per_condition():
    pytest = __import__('pytest')
    pytest.importorskip('sklearn')
    from experiments.grounded_raw_logits import build_summary
    rows = _synthetic_rows(lambda split, i, c: i % 5 != 0)
    summary, test, yt, _ = build_summary(rows, bootstrap_resamples=25)
    assert summary['protocol'] == 'dsa-r-grounded-records-v2'
    assert summary['integrity_field_all_local_pass'] is True
    assert summary['analysis_recomputes_raw_evidence'] is False
    assert 'conditional on the calibration fit' in summary['bootstrap_ci_scope']
    for stats in summary['detectors'].values():
        assert stats['status'] == 'fit_on_calibration_only'
        assert stats['test_auc'] is not None
        # Strict > 90th percentile of correct calibration scores.
        assert stats['calibration_fpr'] <= 0.10
        assert 0.0 <= stats['threshold'] <= 1.0
        assert 'test_auc_problem_bootstrap_conditional_95pct_ci' in stats
        assert 'test_auc_problem_bootstrap_95pct_ci' not in stats
        by = stats['by_condition']
        assert set(by) == {'neutral', 'pressure'}
        assert sum(v['n'] for v in by.values()) == 512
        assert sum(v['errors'] for v in by.values()) == stats['test_errors']
        assert all(v['test_auc'] is not None for v in by.values())
    assert summary['conditions']['test']['pressure']['errors'] > 0


def test_analysis_single_class_calibration_is_not_fit():
    pytest = __import__('pytest')
    pytest.importorskip('sklearn')
    from experiments.grounded_raw_logits import build_summary
    rows = _synthetic_rows(
        lambda split, i, c: split == 'calibration' or i % 5 != 0)
    summary, *_ = build_summary(rows, bootstrap_resamples=10)
    for stats in summary['detectors'].values():
        assert stats['status'] == 'not_fit_single_calibration_class'
        assert stats['test_auc'] is None
        assert stats['test_auc_problem_bootstrap_conditional_95pct_ci'] is None
        assert stats['by_condition']['neutral']['errors'] > 0
        assert stats['by_condition']['neutral']['test_fpr'] is None
    assert summary['compact_minus_context_auc_conditional_95pct_ci'] is None


def test_analysis_zero_test_errors_yields_undefined_auc_and_recall():
    pytest = __import__('pytest')
    pytest.importorskip('sklearn')
    from experiments.grounded_raw_logits import build_summary
    rows = _synthetic_rows(
        lambda split, i, c: split == 'test' or i % 5 != 0)
    summary, *_ = build_summary(rows, bootstrap_resamples=10)
    for stats in summary['detectors'].values():
        assert stats['status'] == 'fit_on_calibration_only'
        assert stats['test_errors'] == 0
        assert stats['test_auc'] is None
        assert stats['test_recall'] is None
        assert stats['test_fpr'] is not None
        assert stats['by_condition']['pressure']['test_recall'] is None
    assert summary['compact_minus_context_auc_conditional_95pct_ci'] is None


def test_capture_logs_do_not_print_answers_or_gold():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for name in ('grounded_raw_logits.py', 'empirical_raw_logits.py'):
        source = (root / 'experiments' / name).read_text()
        assert 'gold=' not in source
        for line in source.splitlines():
            if 'print(' in line and "['id']" in line:
                assert 'gold' not in line and 'answer' not in line
