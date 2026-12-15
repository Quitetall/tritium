#!/usr/bin/env python3
"""Read-only checkpoint gate audit; snapshot vetoes are not recorded training decisions."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(bank):
    maximum = (3**bank['digits']-1)//2 if bank['digits'] else 2**31-1
    width = (2*maximum).bit_length()
    raw = int.from_bytes(bytes(bank['packed']), 'little')
    values = [((raw >> (i*width)) & ((1 << width)-1))-maximum for i in range(bank['len'])]
    assert all(-maximum <= v <= maximum for v in values)
    rebuilt = sum((v+maximum) << (i*width) for i, v in enumerate(values))
    assert rebuilt == raw
    return [v*(1 << bank['exponent']) for v in values]


def main(records, output):
    protocol = json.loads((records/'protocol.json').read_text())
    artifacts = Path(protocol['artifact_directory'])
    rows = []
    for name in protocol['variants']:
        for seed in protocol['seeds']:
            key = f'{name}-{seed}'
            path = artifacts/f'{key}.checkpoint.json'
            receipt = json.loads((records/f'{key}.verification.json').read_text())
            assert sha(path) == receipt['checkpoint_sha256']
            assert receipt['arithmetic_and_report'] == 'PASS'
            e = json.loads(path.read_text())['engine']; cfg = e['config']; model = e['model']
            assert not cfg['simple'] and cfg['hysteresis'] and cfg['history'] == 'Statistics'
            banks = [decode(b['bank']) for b in e['blocks']]
            layers = {name: dict(legal=0, mature=0, positive_dual=0, noise_veto=0,
                                 reversal_penalty_veto=0, eligible=0) for name in ('input', 'output')}
            for i, q in enumerate(model['trits']):
                row = layers['input' if i < model['inputs']*model['hidden'] else 'output']
                for slot, direction in enumerate((-1, 1)):
                    if not -1 <= q+direction <= 1:
                        continue
                    row['legal'] += 1
                    if e['observations'][i] < 4 or e['age'][i] < 2:
                        continue
                    row['mature'] += 1
                    entry = (i % 128)*4 + slot*2
                    fast, slow = banks[i//128][entry:entry+2]
                    threshold = cfg['threshold']*(1 << cfg['credit_bits'])
                    if min(fast, slow) <= threshold:
                        continue
                    row['positive_dual'] += 1
                    threshold += e['blocks'][i//128]['noise']
                    if min(fast, slow) <= threshold:
                        row['noise_veto'] += 1
                        continue
                    if e['direction'][i] == -direction and e['age'][i] < 16:
                        threshold *= 2
                    if min(fast, slow) <= threshold:
                        row['reversal_penalty_veto'] += 1
                    else:
                        row['eligible'] += 1
            for layer in layers.values():
                assert layer['positive_dual'] == layer['noise_veto']+layer['reversal_penalty_veto']+layer['eligible']
            n = len(model['trits']); metrics = e['metrics']
            rows.append(dict(variant=name, seed=seed, checkpoint_sha256=sha(path), layers=layers,
                             transitions=metrics['transitions'], reversals=metrics['reversals'],
                             resets_per_weight=metrics['transitions']/n,
                             visits_per_weight=metrics['steps']*cfg['coordinates']/n,
                             evidence_observations_mean=sum(e['observations'])/n))
    result = dict(kind='final-checkpoint diagnostic; not causal training ablation', rows=rows,
                  input_protocol_sha256=sha(records/'protocol.json'), script_sha256=sha(Path(__file__)),
                  half_life_visits={str(d): math.log(0.5)/math.log(1-1/d) for d in (8,64)},
                  dense_equivalent_denominators={str(d): 1/(1-(1-1/d)**(4096/101632)) for d in (8,64)},
                  caveat='Shared noise may have changed since a coordinate was visited. These are snapshot gate predicates, not measured historical rejection rates. Positive evidence need not predict held-out improvement.')
    with output.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    for name in protocol['variants']:
        rr = [r for r in rows if r['variant']==name]
        for layer in ('input','output'):
            totals = {k:sum(r['layers'][layer][k] for r in rr) for k in rr[0]['layers'][layer]}
            print(name, layer, json.dumps(totals))
    print('Timing:', result['half_life_visits'], result['dense_equivalent_denominators'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('records',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();main(a.records.resolve(),a.output.resolve())
