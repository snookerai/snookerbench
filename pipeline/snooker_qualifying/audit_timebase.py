"""Record the stream origin from its real header without changing timestamps."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
import av


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
    p.add_argument('--routes',required=True);a=p.parse_args();b=a.base;out=b/a.routes
    cfg=json.loads((out/'source_config.json').read_text())
    with av.open(cfg['source']) as container:
        stream=container.streams.video[0]
        metadata=dict(source_start_pts=stream.start_time or 0,time_base=str(stream.time_base),
            source_time_origin_s=float((stream.start_time or 0)*stream.time_base),
            source_fps=float(stream.base_rate or stream.guessed_rate),
            evidence='read_from_original_video_stream_header',
            time_convention='time_s = pts * time_base - source_time_origin_s')
    cfg['source_video_metadata']=metadata
    (out/'source_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    count=0
    def annotate(obj):
        nonlocal count
        if isinstance(obj,dict):
            if 'pts' in obj and 'time_base' in obj and 'time_s' in obj:
                assert abs(float(Fraction(obj['time_base']))*obj['pts']-metadata['source_time_origin_s']-obj['time_s'])<1e-6
                obj['source_time_origin_s']=metadata['source_time_origin_s'];count+=1
            for value in list(obj.values()):annotate(value)
        elif isinstance(obj,list):
            for value in obj:annotate(value)
    shots=json.loads((out/'routes.json').read_text());annotate(shots)
    (out/'routes.json').write_text(json.dumps(shots,ensure_ascii=False,indent=2))
    for s in shots:
        if (out/s['id']).exists():(out/s['id']/'route.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
    metadata['verified_pts_records']=count
    (out/'timebase_audit.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata))


if __name__=='__main__':main()
