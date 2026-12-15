from pathlib import Path
import sys,tempfile,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'snooker_frame_splitter'))

class GPUExportTests(unittest.TestCase):
    def test_decoder_and_encoder_receive_same_explicit_device(self):
        import media
        with tempfile.TemporaryDirectory() as t:
            source=Path(t)/'source.mp4';source.write_bytes(b'input');captured=[]
            def capture(cmd,**kw):captured.append(cmd);raise RuntimeError('captured')
            with patch.object(media,'probe',return_value={'duration':10,'codec':'h264','audio_codecs':['aac']}),patch.object(media.subprocess,'run',side_effect=capture):
                with self.assertRaisesRegex(RuntimeError,'captured'):
                    media.export_interval(source,dict(frame_number=1,start_seconds=0,end_seconds=5),Path(t)/'out',encoder='h264_nvenc',source_sha='fixed',hardware_decode=True,gpu_index=3)
            cmd=captured[0];device_positions=[i for i,x in enumerate(cmd) if x=='-gpu']
            self.assertEqual([cmd[i+1] for i in device_positions],['3','3'])
            self.assertEqual(cmd[cmd.index('-hwaccel_device')+1],'3')
            self.assertLess(device_positions[0],cmd.index('-i'));self.assertGreater(device_positions[1],cmd.index('-i'))

    def test_gpu_assignment_does_not_change_algorithm_identity(self):
        from pipeline import effective_config
        self.assertEqual(effective_config(dict(profile='auto',gpu_index=0,resume=False)),effective_config(dict(profile='auto',gpu_index=3,resume=True)))
