import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import finish


class CompletionTests(unittest.TestCase):
    def setup_run(self,root,status):
        (root/'config.json').write_text(json.dumps(dict(root=str(root),created_at='2026-10-31T00:00:00+00:00')))
        with sqlite3.connect(root/'queue.sqlite') as c:
            c.execute('CREATE TABLE jobs(id TEXT,status TEXT)');c.execute('INSERT INTO jobs VALUES(?,?)',('example',status))

    def test_final_verification_waits_for_exports_to_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.setup_run(root,'export_running:3')
            def complete(_):
                with sqlite3.connect(root/'queue.sqlite') as c:c.execute("UPDATE jobs SET status='complete'")
            def check(run,web=None):
                with sqlite3.connect(root/'queue.sqlite') as c:self.assertEqual(c.execute('SELECT status FROM jobs').fetchone()[0],'complete')
                result=dict(status='verified',human_rest_records=8,human_negative_records=1,post_snapshot_human_changes=[],cohorts={},errors=[],media_probes=[])
                (root/'verification.json').write_text(json.dumps(result))
            with patch.object(finish.time,'sleep',side_effect=complete) as sleep,patch.object(finish,'verify',side_effect=check) as verify:
                self.assertTrue(finish.finish(root,None));sleep.assert_called_once();verify.assert_called_once()
            report=json.loads((root/'final_report.json').read_text())
            self.assertEqual(report['state'],'verified');self.assertEqual(report['complete'],1)

    def test_verification_exception_is_visible_and_never_published_as_passed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.setup_run(root,'complete')
            with patch.object(finish,'verify',side_effect=OSError('<media unavailable>')):
                self.assertFalse(finish.finish(root,None))
            report=json.loads((root/'final_report.json').read_text())
            self.assertEqual(report['state'],'needs_attention')
            self.assertIn('<media unavailable>',report['verification']['verification_exception'])


if __name__=='__main__':unittest.main()
