"""DINO supplement over cached source-time windows; no annotation writes."""
import json
from pathlib import Path
import sys
import numpy as np
from embeddings import atomic,scores,digest
from rules import proposal_windows,continuous_cores,decisions,merge


def analyze(job,snapshot,encoder,refs,ref_values,output,pilot=None,exclude_job=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    stat=Path(job['source']).stat()
    if (stat.st_size,stat.st_mtime_ns)!=(job['bytes'],job['mtime_ns']):raise ValueError('source changed before analysis')
    base=Path(job['output_dir']);rows=json.loads((base/'coarse_reads.json').read_text())
    frames=json.loads((base/'plan.json').read_text())['frames'];windows=proposal_windows(rows,job['duration'])
    selected=[r for i,r in enumerate(rows) if i%3==0 and any(w['start_seconds']<=r['seconds']<=w['end_seconds'] for w in windows)]
    cohort='qualifier' if 'qualif' in job['title'].lower() else 'main'
    # Reuse existing pilot diagnostic embeddings when timestamps align.
    seed={}
    if pilot and (Path(pilot)/(job['id']+'.scores.json')).is_file():
        previous=json.loads((Path(pilot)/(job['id']+'.scores.json')).read_text())
        values=np.load(Path(pilot)/(job['id']+'.npz'),allow_pickle=False)['embeddings']
        seed={r['image']:v for r,v in zip(previous,values)}
    values=encoder.encode(selected,output/'embeddings.npz',seed=seed) if selected else np.empty((0,384))
    sys.path.insert(0,str(Path(snapshot['root'])/'post_releases/v6/snooker_intermission'))
    from pause_rules import visual

    def classify(items,values):
        if not items:return []
        sc=scores(values,ref_values,refs,exclude_job=exclude_job)[cohort];result=[]
        for i,r in enumerate(items):
            p=float(sc['positive'][i]);margin=float(sc['margin'][i])
            stats=False
            if p<.85 and r.get('table_visible') is False:
                stats=visual(r['image'])['statistics_overlay']
            result.append(dict(seconds=r['seconds'],image=r['image'],positive=p,margin=margin,
                               statistics_overlay=stats,wide=p>=.85 and margin>=.10 or stats))
        return result
    records=classify(selected,values)
    # Only refine proposed edges; the full video was already decoded by the original scan.
    edges=[g[0]['seconds'] for g in continuous_cores(records)]+[g[-1]['seconds'] for g in continuous_cores(records)]
    seen={r['image'] for r in selected}
    extra=[r for r in rows if r['image'] not in seen and any(abs(r['seconds']-t)<=30 for t in edges)]
    if extra:
        extra_values=encoder.encode(extra,output/'edge_embeddings.npz',seed=seed)
        records+=classify(extra,extra_values);records.sort(key=lambda r:r['seconds'])
    feedback=[x for rev in snapshot['reviews'] if rev['job_id']==job['id'] for x in rev['items']]
    positive=[dict(start_seconds=x['start_seconds'],end_seconds=x['end_seconds']) for x in feedback if x['decision']=='rest']
    negative=[dict(start_seconds=x['start_seconds'],end_seconds=x['end_seconds']) for x in feedback if x['decision']=='not_rest']
    found=decisions(records,rows,frames,negative)
    for c in found:
        c['covered_by_human']=any(max(c['start_seconds'],h['start_seconds'])<min(c['end_seconds'],h['end_seconds']) for h in positive)
    # Preserve old unresolved evidence too; fixed-camera waiting is never called
    # arena merely because it resembles a racked table in one frame.
    old=json.loads((Path(job['post_output'])/'candidates.json').read_text())
    base_segments=json.loads((Path(job['post_output'])/'segments.json').read_text())
    inherited=[s for s in base_segments if s['kind']=='intermission']
    for c in found:
        c['already_removed']=any(max(0,min(c['end_seconds'],p['end_seconds'])-max(c['start_seconds'],p['start_seconds']))>=.5*min(c['end_seconds']-c['start_seconds'],p['end_seconds']-p['start_seconds']) for p in inherited)
    reviewed={x.get('candidate_id'):x for x in feedback if x['kind']=='candidate'}
    unresolved=[]
    for i,c in enumerate(old,1):
        if c.get('auto_eligible') or (reviewed.get(i) or {}).get('decision') in ('rest','not_rest'):continue
        if any(f['auto_eligible'] and max(c['start_seconds'],f['start_seconds'])<min(c['end_seconds'],f['end_seconds']) for f in found):continue
        unresolved.append(dict(start_seconds=c['start_seconds'],end_seconds=c['end_seconds'],origin='legacy_unresolved',
                               review_reasons=c['review_reasons'],samples=c.get('visual_samples',[]),auto_eligible=False))
    from intervals import subtract_games
    base_games=[s for s in base_segments if s['kind']=='game'];exclusions=merge(positive)
    # Preserve exact human boundaries. Unplayable automatic edge slivers need review.
    subtract_games(base_games,exclusions)
    for c in found:
        if not c['auto_eligible'] or c['covered_by_human'] or c['already_removed']:continue
        proposed=merge(exclusions+[dict(start_seconds=c['start_seconds'],end_seconds=c['end_seconds'])])
        try:subtract_games(base_games,proposed)
        except ValueError:
            c['auto_eligible']=False;c['review_reasons'].append('export_boundary_needs_review')
        else:exclusions=proposed
    games=subtract_games(base_games,exclusions)
    result=dict(job_id=job['id'],title=job['title'],cohort=cohort,windows=windows,sampled=len(records),exclude_reference_job=exclude_job,
                candidates=found,unresolved=unresolved,exclusions=exclusions,games=games,
                inherited_intermissions=[s for s in base_segments if s['kind']=='intermission'],
                human_intervals=positive,human_negative=negative,
                auto_accepted=sum(c['auto_eligible'] and not c['covered_by_human'] and not c['already_removed'] for c in found),
                human_revision=next((r['revision'] for r in snapshot['reviews'] if r['job_id']==job['id']),None),
                input_hashes={str(p):digest(p) for p in (base/'coarse_reads.json',base/'plan.json',Path(job['post_output'])/'segments.json',Path(job['post_output'])/'candidates.json')})
    atomic(output/'scores.json',records);atomic(output/'analysis.json',result)
    return result
