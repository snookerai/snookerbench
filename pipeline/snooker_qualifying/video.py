"""Bounded PTS-preserving reads; real source pixels, no reconstruction."""
from pathlib import Path
import av


def frames(path,lo,hi,stride=1):
    with av.open(str(path)) as c:
        s=c.streams.video[0];s.thread_type='AUTO';s.codec_context.thread_count=4
        rate=float(s.base_rate or s.guessed_rate); origin=float((s.start_time or 0)*s.time_base)
        # Give the demuxer margin at GOP edges; some indexes seek one frame late.
        c.seek(int((max(0.,lo-1.)+origin)/float(s.time_base)),stream=s,backward=True,any_frame=False)
        previous=-1.
        for f in c.decode(s):
            if f.pts is None:raise ValueError('Missing source PTS')
            t=float(f.pts*f.time_base)-origin
            if t<lo-1e-6:continue
            if t>hi+1e-6:break
            if t<=previous:raise ValueError('Nonmonotonic source PTS')
            previous=t;idx=round(t*rate)
            if abs(t*rate-idx)>.001:raise ValueError('Unsupported nonuniform source frame grid')
            if idx%stride:continue
            yield f.to_ndarray(format='bgr24'),dict(time_s=t,frame_index=idx,pts=f.pts,
                time_base=str(f.time_base),source=str(path),source_pixels=True,
                source_time_origin_s=origin,source_start_pts=s.start_time or 0,source_fps=rate)


def frame_at(path,t):
    return next(frames(path,t-1e-5,t+.081))
