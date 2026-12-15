"""Score route predictions on the SnookerBench test split.

    python -m snookerbench.eval.score predictions.jsonl --output report.json

Each prediction line holds ``id`` and either ``response`` (raw model text; any
reasoning before the final ``<answer>...</answer>`` block is removed) or
``prediction`` (``{"points": [...], "point_types": [...]}`` in 0-1000 units).
Missing ids count as invalid; the denominator is always the full test split.

Reported, as defined in the paper:
- P1/P2/Stop MAE (x/y absolute error, px) and Acc@r (P1/P2 at 20 px, stop at 80 px)
- Chamfer and discrete Fréchet on 64-point arc-length resampled routes (px)
- PhysicalFail = |F|/|V|: V valid routes with at least one decidable check, F those with a violation
- PredPass = |J|/|E| and Cond. Pass = |A|/|E| on E = {P2 error <= 20 px}; full-cohort pass |A|/N
"""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from snookerbench.eval import metrics, route_quality
from snookerbench.eval.acceptance import LIMITS, POLICY, classify, extract_feature, finite
from snookerbench.eval.joint_physics import decision as joint_decision
from snookerbench.eval.joint_physics import summarize as joint_summarize
from snookerbench.eval.protocol import parse_answer
from snookerbench.eval.screening import screening

DATA = Path(__file__).resolve().parents[2] / 'data/test'
P_ACC_PX = {'start': 20, 'first_contact': 20, 'stop': 80}


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def final_answer(text):
    """Keep only the last <answer> block, as the native reasoning parser did."""
    if not isinstance(text, str):
        return None
    blocks = re.findall(r'<answer>.*?</answer>', text, flags=re.DOTALL)
    return parse_answer(blocks[-1]) if blocks else None


def load_predictions(path):
    result = {}
    for line in read_jsonl(path):
        key = line['id']
        if key in result:
            raise ValueError(f'Duplicate prediction id {key}')
        value = line.get('prediction')
        if value is None:
            value = final_answer(line.get('response'))
        elif isinstance(value, dict):
            value = parse_answer('<answer>' + json.dumps(value) + '</answer>')
        if value is not None and metrics.valid_types(value):
            result[key] = value
    return result


def target_direction(context):
    """Unit direction of the recorded object-ball line Q1->Q2 on the rectified table."""
    line = context.get('target_line_table')
    if not context.get('calibration', {}).get('valid') or not line or context.get('target_line_validated') is False:
        return None
    d = route_quality.delta(line[1], line[0])
    n = math.hypot(*d)
    return [x / n for x in d] if n >= 1e-6 else None


def physical_fail(scores):
    decidable = failed = 0
    for s in scores:
        if not s['valid']:
            continue
        checks = [c for c in s['physics'].values() if c['applicable'] and c['passed'] in (True, False)]
        if checks:
            decidable += 1
            failed += any(c['passed'] is False for c in checks)
    return dict(decidable=decidable, failed=failed, rate=failed / decidable if decidable else None)


def score(rows, contexts, predictions):
    samples, scores, joint = [], [], []
    for row in rows:
        context, prediction = contexts[row['id']], predictions.get(row['id'])
        s = route_quality.score(row, prediction, context)
        s['collision_tangent'] = route_quality.collision_tangent(prediction, context, target_direction(context))
        screen = screening(s, prediction, context)
        reference = dict(points=[[x / 1.92, y / 1.08] for x, y in row['points_px']], point_types=row['point_types'])
        item = dict(prediction=prediction, screen=screen, physics=s['physics'], tangent=s['collision_tangent'],
                    p2_distance_px=s['legacy'].get('endpoints', {}).get('first_contact', {}).get('distance_px'))
        feature = extract_feature(row, item, context, route_quality.physical_checks(reference, context))
        accepted = classify(feature, POLICY)
        physics = joint_decision(dict(feature=feature, prediction=prediction))
        scores.append(s)
        joint.append(physics)
        samples.append(dict(id=row['id'], route_type=row['route_type'], valid=s['valid'], feature=feature,
                            condition=accepted, joint_physics=physics, chamfer_px=s['chamfer_px'],
                            frechet_px=s['legacy'].get('frechet_px')))
    return samples, scores, joint


def headline(rows, samples, scores, joint, legacy):
    n = len(rows)
    overall = legacy['overall']
    eligible = [s for s in samples if finite(s['feature'].get('p2_px')) and s['feature']['p2_px'] <= LIMITS['p2_px']]
    accepted = Counter(s['condition']['status'] for s in eligible)
    jp = joint_summarize(joint)
    quality = route_quality.summarize(rows, scores)
    endpoints = {}
    for name, radius in P_ACC_PX.items():
        e = overall['endpoints'][name]
        endpoints[name] = dict(mae_px=e['mae_xy_px'], acc_at_r=e['pass_rates'].get(str(radius)), r_px=radius)
    return dict(
        total=n, valid=overall['valid'], endpoints=endpoints,
        chamfer_px=quality['chamfer']['mean_px'], frechet_px=overall['frechet']['mean_px'],
        physical_fail=physical_fail(scores),
        contact_pass_rate=quality['physics']['first_contact']['pass_rate'],
        cushion_pass_rate=quality['physics']['cushion']['pass_rate'],
        p2_eligible=len(eligible),
        pred_pass=dict(passed=jp['passed'], failed=jp['failed'], unknown=jp['unknown'], rate=jp['conditional_rate']),
        condition_pass=dict(passed=accepted['pass'], review=accepted['review'], failed=accepted['fail'],
                            rate=accepted['pass'] / len(eligible) if eligible else None,
                            full_rate=accepted['pass'] / n if n else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--manifest', type=Path, default=DATA / 'manifest.jsonl')
    parser.add_argument('--contexts', type=Path, default=DATA / 'contexts.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rows = read_jsonl(args.manifest)
    contexts = json.loads(args.contexts.read_text())['contexts']
    missing = [r['id'] for r in rows if r['id'] not in contexts]
    if missing:
        raise ValueError(f'{len(missing)} test rows have no scoring context')
    predictions = load_predictions(args.predictions)
    unknown = set(predictions) - {r['id'] for r in rows}
    if unknown:
        raise ValueError(f'{len(unknown)} predictions do not belong to the test split')
    samples, scores, joint = score(rows, contexts, predictions)
    legacy = metrics.report(rows, predictions)
    summary = headline(rows, samples, scores, joint, legacy)
    by_route = {}
    for kind in sorted({r['route_type'] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r['route_type'] == kind]
        sub_rows = [rows[i] for i in idx]
        by_route[kind] = headline(sub_rows, [samples[i] for i in idx], [scores[i] for i in idx],
                                  [joint[i] for i in idx], metrics.report(sub_rows, predictions))
    report = dict(summary=summary, by_route_type=by_route, legacy_metrics=legacy,
                  acceptance_policy=POLICY, samples=samples)
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
