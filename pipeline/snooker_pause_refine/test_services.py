import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from services import install


class ServiceInstallerTests(unittest.TestCase):
    def test_first_resume_tolerates_units_not_yet_loaded_and_installer_never_starts(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);run=root/'run';run.mkdir();runtime=root/'python';runtime.touch()
            calls=[]
            def call(cmd,**kwargs):calls.append(cmd)
            with patch('services.Path.home',return_value=root),patch('services.render',return_value={'snooker-test-finish.service':'[Service]\n'}),patch('services.subprocess.run',side_effect=call):
                install(run,runtime,'snooker-test',[0],'offline','http://example')
            self.assertEqual(calls,[['systemctl','--user','daemon-reload']])
            script=(run/'resume.sh').read_text()
            self.assertIn('reset-failed',script)
            self.assertIn('|| true',script)
            self.assertNotIn('enable',script)
            self.assertIn('systemctl --user start',script)

if __name__=='__main__':unittest.main()
