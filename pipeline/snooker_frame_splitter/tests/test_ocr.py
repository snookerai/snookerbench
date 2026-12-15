import importlib
from pathlib import Path
import sys
import unittest
import os
import shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


class OCRTests(unittest.TestCase):
    def test_complete_counter_and_missing_brackets(self):
        parse=importlib.import_module('ocr').parse_counter
        self.assertEqual(parse('6 (19) 3'),(6,3,19))
        self.assertEqual(parse('18 (35) 17'),(18,17,35))
        self.assertIsNone(parse('6193'))
        self.assertIsNone(parse('19(19)3'))
        self.assertIsNone(parse('10(19)10'))
        self.assertIsNone(parse(''))

    def test_known_best_of_recovers_bracket_glyph_without_guessing_ambiguous_score(self):
        parse=importlib.import_module('ocr').parse_counter
        self.assertEqual(parse('219)5',19),(2,5,19))
        self.assertEqual(parse('2119)5',19),(2,5,19))
        self.assertIsNone(parse('1135)5',35))
        self.assertIsNone(parse('2195',19))
        self.assertIsNone(parse('2(35)5',19))

    def test_normalized_profile_rectangles_stay_in_image(self):
        api=importlib.import_module('ocr')
        for profile in api.PROFILES:
            for shape in ((1920,1080),(1280,720),(640,360)):
                x0,y0,x1,y1=api.pixel_rect(profile['counter'],shape)
                self.assertTrue(0<=x0<x1<=shape[0] and 0<=y0<y1<=shape[1])

    @unittest.skipUnless(os.environ.get('TEST_TESSERACT') or shutil.which('tesseract'),'local OCR required')
    def test_real_score_panels_read_match_and_zero_points(self):
        api=importlib.import_module('ocr');engine=api.DigitOCR(os.environ.get('TEST_TESSERACT') or shutil.which('tesseract'))
        for name,profile,pair in [('red',api.PROFILES[0],(6,3)),('yellow',api.PROFILES[1],(0,0)),('ben',api.PROFILES[0],(2,5))]:
            with self.subTest(name=name):
                row=engine.read(Path(__file__).with_name('fixtures')/(name+'-score.png'),0,profile)
                self.assertEqual((row['left'],row['right']),pair)
                self.assertEqual((row['points_left'],row['points_right']),(0,0))


if __name__=='__main__':unittest.main()

class RepairTests(unittest.TestCase):
    def test_repeated_fpe_recovers_with_bordered_same_segmentation_input(self):
        from ocr import DigitOCR
        from PIL import Image
        from unittest.mock import patch
        from subprocess import CompletedProcess
        import io
        engine=DigitOCR();bad=CompletedProcess([], -8,b'',b'');empty=CompletedProcess([],0,b'text\tconf\n',b'')
        with patch('ocr.subprocess.run',side_effect=[bad,bad,empty]) as run:
            self.assertEqual(engine.text(Image.new('RGB',(50,30),'gray'),binary=False),('',0.))
        original=Image.open(io.BytesIO(run.call_args_list[0].kwargs['input']));recovered=Image.open(io.BytesIO(run.call_args_list[2].kwargs['input']))
        self.assertEqual(recovered.size,(original.width+40,original.height+40));self.assertEqual(len(engine.recoveries),1)

    def test_fpe_recovery_is_bounded_and_preserves_input_diagnostics(self):
        from ocr import DigitOCR
        from PIL import Image
        from unittest.mock import patch
        from subprocess import CompletedProcess
        import tempfile,json
        bad=CompletedProcess([], -8,b'',b'')
        with tempfile.TemporaryDirectory() as t:
            engine=DigitOCR(diagnostics_dir=t)
            with patch('ocr.subprocess.run',side_effect=[bad,bad,bad]) as run:
                with self.assertRaisesRegex(RuntimeError,'exit=-8'):engine.text(Image.new('RGB',(50,30),'gray'))
            self.assertEqual(run.call_count,3);event=json.loads((Path(t)/'recoveries.jsonl').read_text())
            self.assertEqual(event['fallback_exit'],-8)
            self.assertEqual((Path(t)/(event['original_sha256']+'.original.png')).read_bytes(),run.call_args_list[0].kwargs['input'])
            self.assertEqual((Path(t)/(event['original_sha256']+'.bordered.png')).read_bytes(),run.call_args_list[2].kwargs['input'])

    @unittest.skipUnless(os.environ.get('TEST_TESSERACT') or shutil.which('tesseract'),'local OCR required')
    def test_real_camera_crop_is_handled_without_a_complete_counter(self):
        from ocr import DigitOCR,parse_counter
        from PIL import Image
        engine=DigitOCR(os.environ.get('TEST_TESSERACT') or shutil.which('tesseract'))
        with Image.open(Path(__file__).with_name('fixtures')/'ocr-fpe-no-score.png') as image:
            self.assertIsNone(parse_counter(engine.text(image,'0123456789()',binary=False)[0],25))
    def test_zero_score_with_misread_parenthesis_is_not_ambiguous_leading_zero(self):
        from ocr import parse_counter,infer_best_of
        self.assertEqual(parse_counter('0119)0',19),(0,0,19))
        self.assertEqual(infer_best_of('0119)0'),19)
        self.assertEqual(infer_best_of('2119)0'),19)
        self.assertIsNone(infer_best_of('3194'))
        self.assertIsNone(parse_counter('01(19)0'))
    def test_background_affinity_distinguishes_equal_count_main_and_qualifier(self):
        from ocr import profile_affinity,PROFILES
        from PIL import Image
        with __import__('tempfile').TemporaryDirectory() as d:
            path=Path(d)/'score.png'
            for color,winner,loser in (('#18a187','wst_yellow','wst_red'),('#d91939','wst_red','wst_yellow')):
                Image.new('RGB',(640,360),color).save(path)
                scores={p['name']:profile_affinity(path,p) for p in PROFILES}
                self.assertGreater(scores[winner],.9);self.assertLess(scores[loser],.1)
    def test_transient_local_process_failure_retries_once_and_reports_permanent_exit(self):
        from ocr import DigitOCR
        from PIL import Image
        from unittest.mock import patch
        from subprocess import CompletedProcess
        bad=CompletedProcess([], -11,b'',b'');good=CompletedProcess([],0,b'text\tconf\n19\t90\n',b'')
        with patch('ocr.subprocess.run',side_effect=[bad,good]):
            self.assertEqual(DigitOCR().text(Image.new('RGB',(50,30),'white'))[0],'19')
        with patch('ocr.subprocess.run',side_effect=[bad,bad]):
            with self.assertRaisesRegex(RuntimeError,'-11'):DigitOCR().text(Image.new('RGB',(50,30),'white'))
