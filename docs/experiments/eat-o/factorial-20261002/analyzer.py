#!/usr/bin/env python3
"""Verify frozen coverage/credit artifacts and calculate paired factorial contrasts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contrast(values):
    mean = sum(values) / len(values)
    half = 2.776445105 * math.sqrt(sum((x-mean)**2 for x in values) / 4 / 5)
    return {'mean': mean, 'paired_t_95_ci': [mean-half, mean+half]}


def main(d):
    p = json.loads((d/'protocol.json').read_text())
    a = Path(p['artifact_directory'])
    assert sha(a/'ternary_lab') == p['binary_sha256']
    assert sha(d/'runner.py') == p['runner_sha256']
    for name, digest in p['source_sha256'].items():
        assert sha(a/'source'/name) == digest
    import blake3
    names = ['crates/tritium-train/examples/ternary_lab.rs',
             *[f'crates/tritium-train/examples/ternary_lab/{n}.rs' for n in ('numeric', 'model', 'engine')]]
    source_digest = blake3.blake3(b''.join((a/'source'/n).read_bytes() for n in names)).hexdigest()
    events = [json.loads(line) for line in (d/'events.jsonl').read_text().splitlines()]
    assert sum(e['state'] == 'COMPLETE' for e in events) == 1
    assert not any(e['state'] == 'FAILED' for e in events)
    variants = {'sparse_int': (4096, 0), 'sparse_frac': (4096, 11),
                'dense_int': (101632, 0), 'dense_frac': (101632, 11)}
    assert p['variants'] == {k: list(v) for k, v in variants.items()}
    rows = {}; table = []; identity = None
    for name, (coordinates, bits) in variants.items():
        for seed in range(1, 6):
            key = f'{name}-{seed}'
            r = json.loads((d/f'{key}.json').read_text())
            v = json.loads((d/f'{key}.verification.json').read_text())
            ck = a/f'{key}.checkpoint.json'
            c = json.loads(ck.read_text())
            assert sha(d/f'{key}.json') == v['report_sha256'] and sha(ck) == v['checkpoint_sha256']
            assert v['binary_sha256'] == p['binary_sha256']
            assert v['arithmetic_and_report'] == 'PASS'
            assert (v['correct'], v['loss_sum']) == (r['correct'], r['loss_sum'])
            expected = dict(route='Backprop', history='Statistics', precision='Adaptive',
                            hysteresis=True, simple=False, threshold=0, budget=1219584,
                            replay_limit=0, coordinates=coordinates, incremental=True,
                            raw_cache=True, credit_bits=bits)
            assert r['config'] == c['engine']['config'] == expected
            assert r['metrics'] == c['engine']['metrics']
            assert r['seed'] == c['sample_seed'] == seed and r['metrics']['steps'] == 20000
            assert r['evaluation_count'] == 4000 and r['evaluation_offset'] == 1000
            assert r['accumulator_clips'] == 0 and r['optimizer_replay_allocated_bytes'] <= 1219584
            assert r['implementation_digest'] == source_digest
            current = (r['data_digest'], r['evaluation_digest'])
            if identity is None:
                identity = current
            assert current == identity
            assert [e['state'] for e in events if e['run'] == key] == ['STARTED', 'VERIFIED']
            if name == 'sparse_int':
                old_path = a.parent/'credit-20261002'/f'backprop-{seed}.checkpoint.json'
                old_receipt = json.loads((d.parent/'credit-20261002'/f'backprop-{seed}.verification.json').read_text())
                assert sha(old_path) == old_receipt['checkpoint_sha256']
                old = json.loads(old_path.read_text())
                assert c['engine']['model'] == old['engine']['model']
            rows[name, seed] = r
            table.append(dict(variant=name, seed=seed, accuracy_percent=r['correct']/40,
                              mean_loss=r['loss_sum']/4000, work=r['metrics']['contraction_terms'],
                              elapsed_training_ms=r['elapsed_training_ms'],
                              state_bytes=r['optimizer_replay_allocated_bytes'],
                              peak_rss=r['process_peak_rss'],
                              rescalings=r['accumulator_rescalings'],
                              **{k: r['metrics'][k] for k in ('transitions', 'reversals', 'precision_grows')}))
    summary = json.loads((d/'summary.json').read_text())
    for name in variants:
        for field, values in [('accuracy_percent', [rows[name, s]['correct']/40 for s in range(1, 6)]),
                              ('mean_loss', [rows[name, s]['loss_sum']/4000 for s in range(1, 6)])]:
            assert math.isclose(sum(values)/5, summary['methods'][name][field], abs_tol=1e-8)
        item = summary['methods'][name]
        rr = [rows[name, seed] for seed in range(1, 6)]
        assert math.isclose(sum(r['metrics']['contraction_terms'] for r in rr)/5, item['mean_work'])
        assert math.isclose(sum(r['optimizer_replay_allocated_bytes'] for r in rr)/5, item['mean_state_bytes'])
        acc = [r['correct']/40 for r in rr]
        assert math.isclose(math.sqrt(sum((x-sum(acc)/5)**2 for x in acc)/4), item['accuracy_sd_pp'], abs_tol=1e-8)
        effect = contrast([(rows[name, seed]['loss_sum']-rows['sparse_int', seed]['loss_sum'])/4000 for seed in range(1, 6)])
        assert math.isclose(effect['mean'], item['loss_difference_vs_sparse_int'], abs_tol=1e-8)
        assert all(math.isclose(x, y, abs_tol=1e-8) for x, y in zip(effect['paired_t_95_ci'], item['paired_t_95_ci']))
    weights = {
        'fractional_at_sparse': {'sparse_frac': 1, 'sparse_int': -1},
        'fractional_at_dense': {'dense_frac': 1, 'dense_int': -1},
        'dense_at_integer': {'dense_int': 1, 'sparse_int': -1},
        'dense_at_fractional': {'dense_frac': 1, 'sparse_frac': -1},
        'interaction': {'dense_frac': 1, 'dense_int': -1, 'sparse_frac': -1, 'sparse_int': 1},
    }
    comparisons = {name: contrast([sum(w*rows[v, s]['loss_sum']/4000 for v, w in terms.items())
                                  for s in range(1, 6)]) for name, terms in weights.items()}
    result = dict(independent_checks='PASS', verified_runs=20, prior_control_models_identical=True,
                  source_digest=source_digest, loss_contrasts=comparisons,
                  analyzer_sha256=sha(Path(__file__)),
                  qualification='equal data; reused validation; exploratory unadjusted intervals; no SOTA claim')
    with (d/'independent-analysis.json').open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    with (d/'runs.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    lines = ['# EAT-O coverage × fractional-credit results', '',
             '20 runs; five paired seeds; 20,000 examples per run. Independent checkpoint evaluation and artifact checks passed.',
             'Exploratory reused validation, equal data only. Intervals are unadjusted paired t intervals (df=4).', '',
             '| Variant | Accuracy, mean ± SD | Mean loss | Mean work | Mean training seconds | Mean state bytes |',
             '|---|---:|---:|---:|---:|---:|']
    for name in variants:
        m = summary['methods'][name]
        seconds = sum(rows[name, s]['elapsed_training_ms'] for s in range(1, 6))/5000
        lines.append(f"| {name} | {m['accuracy_percent']:.3f}% ± {m['accuracy_sd_pp']:.3f} pp | {m['mean_loss']:.3f} | {m['mean_work']:,.0f} | {seconds:.2f} | {m['mean_state_bytes']:,.0f} |")
    lines += ['', '| Loss contrast (negative favors first condition) | Mean | 95% interval |', '|---|---:|---:|']
    for name, value in comparisons.items():
        lo, hi = value['paired_t_95_ci']
        lines.append(f"| {name} | {value['mean']:.3f} | [{lo:.3f}, {hi:.3f}] |")
    lines += ['', 'Q11 preserves sensitivity fractions before adaptive-bank rounding. It also changes accumulator growth/coarsening under the common budget.',
              'Dense coverage changes EMA timescales in example units and sequential interactions. Full sweeps start at coordinate zero each example; sparse tiles rotate. These are not isolated by this factorial.',
              'Training times were measured with two concurrent workers on a shared host; they are descriptive, not dedicated performance benchmarks.',
              'Every sparse/integer final model matches the prior backprop control. Official test data was not used.', '',
              '[Protocol](protocol.json) · [Every run](runs.csv) · [Independent checks](independent-analysis.json) · [Events](events.jsonl)', '']
    with (d/'results.md').open('x') as f:
        f.write('\n'.join(lines))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records', type=Path)
    main(parser.parse_args().records.resolve())
