"""Adapt one completed detector job to the current semantic event exporter."""
import argparse
import gzip
import json
from pathlib import Path
from batch_checks import number
from batch_run import save


def validate_result(base, output):
    shots=json.loads((base/'delivery_fields/shots.json').read_text())
    routes=json.loads((output/'visit/routes.json').read_text())
    validation=json.loads((output/'validation.json').read_text())
    errors=list(validation['errors'])
    baseline_file=base/'repair_baseline.json'
    if baseline_file.exists():
        original={r['id']:r for r in json.loads(Path(json.loads(baseline_file.read_text())['routes']).read_text())}
        if set(original)!={r['id'] for r in routes}:errors.append('repair_shot_inventory_changed')
        for r in routes:
            old=original.get(r['id'])
            if old is None:continue
            if len(old['cue_points'])!=len(r['cue_points']):errors.append([r['id'],'repair_event_inventory_changed'])
            for a,b in zip(old['cue_points'],r['cue_points']):
                if a['pixel'] is not None and a!=b:errors.append([r['id'],a['name'],'known_event_changed'])
            if old['event_route']['source_observations']!=r['event_route']['source_observations']:
                errors.append([r['id'],'original_observations_changed'])
    if [s['id'] for s in shots] != [r['id'] for r in routes]: errors.append('shot_inventory_mismatch')
    unresolved=[]
    for r in routes:
        sid=r['id']; points=r['cue_points']
        if r.get('training_eligible') is not False: errors.append([sid,'unsafe_training_flag'])
        for p in points:
            xy=p.get('pixel')
            if xy is not None and (len(xy)!=2 or not all(number(v) for v in xy)
                                  or not 0<=xy[0]<1920 or not 0<=xy[1]<1080):
                errors.append([sid,'invalid_pixel'])
            if p.get('status')=='last_observation_fallback' and p.get('rest_confirmed') is not False:
                errors.append([sid,'false_physical_rest'])
        if r.get('input_image'):
            for name in ('input.jpg','before.jpg','after.jpg'):
                if not (output/'visit'/sid/name).is_file(): errors.append([sid,'missing_'+name])
            if not number(r.get('strike_time_s')) or not number(r.get('input_time_s')) or r['input_time_s']>=r['strike_time_s']:
                errors.append([sid,'noncausal_input'])
        if r['event_route']['blockers']:
            unresolved.append(dict(id=sid,blockers=r['event_route']['blockers']))
    quality=dict(passed=not errors,errors=errors,shots=len(routes),
                 p2_located=sum(len(r['cue_points'])>=2 and r['cue_points'][1]['pixel'] is not None for r in routes),
                 source_motion_recoveries=sum(bool(r.get('contact_recovery')) for r in routes),
                 requires_review=unresolved,training_eligible=False,
                 note='Successful execution is not independent geometric ground truth; sample-specific cross-view patches are not copied.')
    save(output/'batch_quality.json',quality)
    if errors: raise ValueError(errors)
    return quality


def main():
    p=argparse.ArgumentParser(); p.add_argument('--base',type=Path,required=True); a=p.parse_args(); base=a.base.resolve()
    config=json.loads((base/'routes/source_config.json').read_text())
    with (base/'recovered_v2/detections.jsonl').open() as stream:
        rows=[json.loads(line) for line in stream]
    if not rows or any(a['time_s']>=b['time_s'] for a,b in zip(rows,rows[1:])):
        raise ValueError('Detection cache is empty, duplicated or out of source-time order')
    cache=base/'event_cache.json.gz'
    with gzip.open(cache,'wt') as f: json.dump(dict(config=config,rows=rows),f)
    spec=dict(alias='visit',title=f"{config['player']} · 第 {config['frame']} 局 · {config['visit_id']}",
              routes=str(base/'routes/routes.json'),shots=str(base/'delivery_fields/shots.json'),
              cache=str(cache),recover_missing_contacts=True)
    if config.get('frame_end_evidence'): spec['frame_end_evidence']=config['frame_end_evidence']
    baseline=base/'repair_baseline.json'
    if baseline.exists():
        spec['repair_baseline']=json.loads(baseline.read_text())['routes']
        spec['comparison_routes']=spec['repair_baseline']
    manifest=base/'event_manifest.json'; save(manifest,[spec])
    from export_events import run
    run(manifest,base/'events')
    print(json.dumps(validate_result(base,base/'events'),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
