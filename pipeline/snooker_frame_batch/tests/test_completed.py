from pathlib import Path
import json,sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from batch import verified_completions,file_hash

class CompletedTests(unittest.TestCase):
    def test_corrupt_export_is_rejected_not_skipped(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve();run=root/'run';run.mkdir();source=root/'source.mp4';source.write_bytes(b'input')
            clip=run/'clip.mp4';clip.write_bytes(b'video');thumb=run/'thumb.jpg';thumb.write_bytes(b'image')
            sha=file_hash(source)
            def write(path,data):path.write_text(json.dumps(data))
            write(run/'run.json',dict(status='complete',frames=1,source_sha256=sha,identity=dict(source=str(source),size=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns)))
            write(run/'score_history.json',dict(valid=True));write(run/'exports.json',[dict(clip_path=str(clip),thumbnail_path=str(thumb),clip_sha256=file_hash(clip),thumbnail_sha256=file_hash(thumb))])
            report=root/'report.json';write(report,dict(runs=[dict(run='run',source_sha256=sha)]))
            self.assertEqual(verified_completions(report),{str(source):str(run)})
            clip.write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):verified_completions(report)
