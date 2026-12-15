"""Strictly observed pause cores, with retained pre-break protection."""
import json
from pathlib import Path
import numpy as np
from embeddings import atomic,digest,scores
from rules import merge,proposal_windows,score_context
from stationary import inspect_layout,same_layout,fresh_rack_distance
from policy import V2_SETTINGS


def feedback_intervals(items):
    # Keep the raw audit untouched. Uncertain feedback never licenses deletion.
    positive=merge([dict(start_seconds=x['start_seconds'],end_seconds=x['end_seconds']) for x in items if x['decision']=='rest'])
    negative=merge([dict(start_seconds=x['start_seconds'],end_seconds=x['end_seconds']) for x in items if x['decision'] in ('not_rest','uncertain')])
    return positive,negative


def decide_groups(observations,rows,frames,positive,negative,settings=None):
    settings=dict(V2_SETTINGS if settings is None else settings)
    minimum=settings['min_safe_seconds'];head=settings['start_guard_seconds'];tail=settings['end_guard_seconds']
    groups=[];group=[]
    for r in observations:
        if not r['kind'] or group and r['seconds']-group[-1]['seconds']>7.5:
            if group:groups.append(group);group=[]
        if r['kind']:group.append(r)
    if group:groups.append(group)
    result=[]
    for group in groups:
        a,b=group[0]['seconds'],group[-1]['seconds']
        if b-a<60:continue
        start,end=a+head,b-tail;reasons=[]
        support=[h for h in positive if max(0,min(b,h['end_seconds'])-max(a,h['start_seconds']))>=.8*(b-a)]
        human=bool(support)
        if support and settings['respect_human_bounds']:
            # Human coarse timestamps can only shrink a visual proof, never extend it.
            h=max(support,key=lambda h:min(b,h['end_seconds'])-max(a,h['start_seconds']))
            start=max(start,h['start_seconds']+head);end=min(end,h['end_seconds']-tail)
        bracket=score_context(rows,a,b,frames)
        votes=[r for r in rows if a<=r['seconds']<=b and r.get('table_visible') is True and type(r.get('points_left')) is int and type(r.get('points_right')) is int]
        zero_fraction=sum(r['points_left']==0 and r['points_right']==0 for r in votes)/len(votes) if votes else None
        if end-start<minimum:reasons.append('below_minimum_safe_core')
        if not bracket['valid'] and not human:reasons.append('frame_score_change_not_confirmed')
        if any(r['kind']=='rack_wait' for r in group) and (zero_fraction is None or zero_fraction<.8):reasons.append('zero_points_not_stable')
        if b-a>2400:reasons.append('unusually_long_pause_needs_review')
        if any(max(start,n['start_seconds'])<min(end,n['end_seconds']) for n in negative):reasons.append('human_negative_conflict')
        returns=[r for r in observations if b<r['seconds']<=b+60 and r['kind'] is None]
        if len(returns)<2 and not human:reasons.append('return_not_confirmed')
        disposition='kept_short' if end-start<minimum else 'review' if reasons else 'removed'
        result.append(dict(start_seconds=start,end_seconds=end,observed_start=a,observed_end=b,
                           start_guard_seconds=head,end_guard_seconds=tail,min_safe_seconds=minimum,observations=len(group),
                           auto_eligible=not reasons,disposition=disposition,review_reasons=reasons,
                           score_context=bracket,human_supported=human,origin='conservative_pause',
                           zero_points_fraction=zero_fraction,
                           confirmed_return=len(returns)>=2,
                           camera_types=sorted(set(r['kind'] for r in group)),
                           samples=[group[round((len(group)-1)*f)] for f in (.1,.5,.9)],
                           covered_by_human=False,already_removed=False))
    return result


def fresh_reference_rows(snapshot,exclude_job=None):
    refs=[];seen=set()
    for case in snapshot['cases']:
        item=case['item']
        if case['job_id']==exclude_job or item['decision']!='rest' or item['end_seconds']-item['start_seconds']<300:continue
        for row in case['samples'][1:3]:
            if row['image'] in seen or row.get('points_left')!=0 or row.get('points_right')!=0 or (row.get('rack_score') or 0)<.7:continue
            seen.add(row['image']);layout=inspect_layout(row['image'])
            if layout['valid']:refs.append(layout)
    return refs


def make_observations(rows,records,fresh_refs):
    observations=[];anchor=None;last=None
    for row,record in zip(rows,records):
        item=dict(record,kind=None)
        if last is not None and row['seconds']-last>7.5:anchor=None
        last=row['seconds']
        # A large visible table cannot be called an arena merely because DINO
        # recognizes surrounding furniture. Missing/changed layout ends the core.
        if row.get('table_visible') is True:
            # Ball motion is checked on every image. OCR is aggregated over the
            # entire core below, so a single false 0->4 reading cannot invent motion.
            valid=(row.get('rack_score') or 0)>=.7
            layout=inspect_layout(row['image'],reference=anchor) if valid else dict(valid=False)
            fresh=fresh_rack_distance(layout,fresh_refs) if valid else 1.
            if layout['valid'] and fresh<=.03:
                comparison=same_layout(anchor,layout) if anchor else dict(stable=True)
                item['layout_comparison']=comparison;item['fresh_red_distance']=fresh
                if comparison['stable']:
                    item['kind']='rack_wait'
                anchor=anchor if anchor and comparison['stable'] else layout
            else:anchor=None
        else:
            anchor=None
            if record['wide']:item['kind']='wide'
        observations.append(item)
    return observations


def original_games(job):
    base=Path(job['output_dir']);frames=json.loads((base/'plan.json').read_text())['frames'];receipts=json.loads((base/'exports.json').read_text())
    if len(frames)!=len(receipts):raise ValueError('original game/receipt count mismatch')
    return [dict(kind='game',frame_number=f['frame_number'],frame_score=f.get('frame_score'),
                 start_seconds=f.get('actual_start_seconds',f['start_seconds']),end_seconds=f.get('actual_end_seconds',f['end_seconds']),
                 segment_id=f"frame-{f['frame_number']:04d}",part='',clip_path=r['clip_path'],thumbnail_path=r['thumbnail_path'],receipt=r)
            for f,r in zip(frames,receipts)]


def analyze(job,snapshot,encoder,refs,ref_values,output,pilot=None,exclude_job=None,reuse_roots=(),settings=None,reference_snapshot=None,policy="conservative_v2"):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);base=Path(job['output_dir'])
    st=Path(job['source']).stat()
    if (st.st_size,st.st_mtime_ns)!=(job['bytes'],job['mtime_ns']):raise ValueError('source changed')
    raw=json.loads((base/'coarse_reads.json').read_text());frames=json.loads((base/'plan.json').read_text())['frames']
    feedback=[x for rev in snapshot['reviews'] if rev['job_id']==job['id'] for x in rev['items']]
    positive,negative=feedback_intervals(feedback)
    old=json.loads((Path(job['post_output'])/'candidates.json').read_text())
    windows=merge(proposal_windows(raw,job['duration'],min_seconds=240,padding=60)+
                  [dict(start_seconds=max(0,p['start_seconds']-60),end_seconds=min(job['duration'],p['end_seconds']+60)) for p in old+positive if p['end_seconds']-p['start_seconds']>=240])
    rows=[r for r in raw if any(w['start_seconds']<=r['seconds']<=w['end_seconds'] for w in windows)]
    seed={}
    for root in reuse_roots:
        folder=Path(root)/'runs'/job['id']
        for name in ('embeddings.npz','edge_embeddings.npz'):
            if (folder/name).is_file():
                data=np.load(folder/name,allow_pickle=False)
                if 'ids' in data:seed.update(zip(data['ids'].tolist(),data['embeddings']))
    cohort='qualifier' if 'qualif' in job['title'].lower() else 'main'
    values=encoder.encode(rows,output/'embeddings.npz',seed=seed) if rows else np.empty((0,384))
    sc=scores(values,ref_values,refs,exclude_job=exclude_job)[cohort] if rows else None
    records=[dict(seconds=r['seconds'],image=r['image'],positive=float(sc['positive'][i]),margin=float(sc['margin'][i]),
                  wide=bool(sc['positive'][i]>=.90 and sc['margin'][i]>=.15)) for i,r in enumerate(rows)]
    observations=make_observations(rows,records,fresh_reference_rows(reference_snapshot or snapshot,exclude_job))
    found=decide_groups(observations,raw,frames,positive,negative,settings=settings)
    baseline=original_games(job);exclusions=[]
    from intervals import subtract_games
    for c in found:
        if not c['auto_eligible']:continue
        proposed=merge(exclusions+[dict(start_seconds=c['start_seconds'],end_seconds=c['end_seconds'])])
        try:subtract_games(baseline,proposed)
        except ValueError:c.update(auto_eligible=False,disposition='review');c['review_reasons'].append('export_boundary_needs_review')
        else:exclusions=proposed
    kept_short=sum(c['disposition']=='kept_short' for c in found)
    result=dict(policy=policy,conservative_settings=dict(settings or V2_SETTINGS),job_id=job['id'],title=job['title'],cohort=cohort,windows=windows,sampled=len(rows),
                candidates=found,unresolved=[],exclusions=exclusions,games=subtract_games(baseline,exclusions),baseline_games=baseline,
                inherited_intermissions=[],prior_intermissions=[s for s in json.loads((Path(job['post_output'])/'segments.json').read_text()) if s['kind']=='intermission'],
                human_intervals=positive,human_negative=negative,kept_short=kept_short,
                auto_accepted=sum(c['auto_eligible'] for c in found),
                human_revision=next((r['revision'] for r in snapshot['reviews'] if r['job_id']==job['id']),None),
                input_hashes={str(p):digest(p) for p in (base/'coarse_reads.json',base/'plan.json',base/'exports.json')})
    atomic(output/'scores.json',observations);atomic(output/'analysis.json',result)
    return result
