import json,sqlite3,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'snooker_frame_splitter'))
import media
from media_output import reuse_pool,export


class ReuseTests(unittest.TestCase):
    def test_identical_piece_from_completed_human_version_is_not_encoded_again(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);post=root/'post';post.mkdir();source=root/'source.mp4';source.write_bytes(b'source')
            old=root/'old.mp4';old.write_bytes(b'old');thumb=root/'thumb.jpg';thumb.write_bytes(b'jpg')
            receipt=dict(identity=dict(source_sha256='source-sha'),clip_path=str(old),thumbnail_path=str(thumb),output_video_first_pts=.08)
            original=dict(kind='game',frame_number=4,start_seconds=0,end_seconds=10,clip_path=str(old),thumbnail_path=str(thumb),receipt=receipt)
            (post/'segments.json').write_text(json.dumps([original]));(post/'run.json').write_text(json.dumps(dict(identity=dict(source_sha256='source-sha'))))
            previous=root/'pause_review_exports'/'prev';previous.mkdir(parents=True);revised=root/'human.mp4';revised.write_bytes(b'human')
            kept=dict(original,end_seconds=8,clip_path=str(revised),receipt=dict(receipt,clip_path=str(revised)))
            (previous/'segments.json').write_text(json.dumps([kept]));(previous/'run.json').write_text('{"status":"complete"}')
            with sqlite3.connect(root/'manual.sqlite') as c:
                c.execute('CREATE TABLE pause_exports(id TEXT,job_id TEXT,payload TEXT,status TEXT,created_at TEXT)')
                c.execute('INSERT INTO pause_exports VALUES(?,?,?,?,?)',('prev','match',json.dumps(dict(source=str(source),bytes=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns)),'complete','now'))
            job=dict(id='match',post_output=str(post),source=str(source),bytes=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns)
            analysis=dict(games=[dict(original,end_seconds=8,segment_id='frame-0004',part='')])
            with patch.object(media,'export_interval',side_effect=AssertionError('must reuse')):
                result=export(root,job,analysis,root/'new',Path(media.__file__).parent,1)
            self.assertEqual((result['encoded'],result['reused']),(0,1))
            rows=json.loads((root/'new/segments.json').read_text())
            self.assertEqual(rows[0]['clip_path'],str(revised))
            self.assertFalse((root/'new/clips').exists())
            self.assertEqual(revised.read_bytes(),b'human')
