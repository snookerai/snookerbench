import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def api():
    try:return importlib.import_module('label_mapping')
    except ModuleNotFoundError as error:raise AssertionError('label mapping is not implemented') from error


def old(start,end,label='c1',human=True,replay=False):
    return dict(scene=f'old-{start}',start_frame=start,end_frame=end,label=label,
                human_reviewed=human,has_replay=replay)


def new(start,end,kind='normal'):
    return dict(segment_id='segment-000001',kind=kind,source_start_frame=start,source_end_frame_exclusive=end)


class MappingTests(unittest.TestCase):
    def mapped(self,items,segment=None):
        return api().map_labels([segment or new(10,20)],items,{'c1':'标准俯瞰','c2':'球员特写'})[0]

    def test_only_human_full_coverage_can_be_inherited(self):
        row=self.mapped([old(0,100)])
        self.assertEqual(row['label'],'c1');self.assertEqual(row['mapping_status'],'inherited_human_label')
        self.assertFalse(row['human_reviewed'])
        self.assertEqual(self.mapped([old(0,100,human=False)])['label'],'')

    def test_conflicting_labels_or_uncovered_frames_remain_blank(self):
        for parts,reason in [([old(0,15),old(15,30,'c2')],'conflicting_human_labels'),
                             ([old(0,15),old(16,30)],'incomplete_human_coverage')]:
            with self.subTest(reason=reason):
                row=self.mapped(parts);self.assertEqual(row['label'],'');self.assertEqual(row['mapping_reason'],reason)

    def test_same_label_across_old_boundaries_is_consistent(self):
        row=self.mapped([old(0,15),old(15,30)])
        self.assertEqual(row['label'],'c1');self.assertEqual(len(row['legacy_overlaps']),2)

    def test_replay_contamination_does_not_propagate_primary_label(self):
        row=self.mapped([old(0,100,replay=True)])
        self.assertEqual(row['label'],'');self.assertEqual(row['mapping_reason'],'legacy_replay_contaminated')

    def test_replay_is_exclusive_and_algorithm_locked(self):
        row=self.mapped([old(0,100)],new(10,20,'replay'))
        self.assertEqual(row['label'],'回放');self.assertTrue(row['label_locked'])
        self.assertFalse(row['human_reviewed'])

    def test_unknown_primary_or_uncertain_segment_not_inherited(self):
        self.assertEqual(self.mapped([old(0,100,'missing')])['label'],'')
        self.assertEqual(self.mapped([old(0,100)],new(10,20,'uncertain'))['label'],'')

    def test_overlapping_legacy_records_rejected(self):
        with self.assertRaises(ValueError):self.mapped([old(0,20),old(10,30)])

    def test_csv_converts_one_based_starts_to_half_open_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'scenes.csv';p.write_text('Timecode List:,x\nScene Number,Start Frame,End Frame,Start Time (seconds),End Time (seconds)\n1,1,25,0.0,1.0\n2,26,50,1.0,2.0\n')
            result=api().read_scene_bounds(p,25.)
            self.assertEqual(result,{'scene-0001':(0,25),'scene-0002':(25,50)})

    def test_refined_children_use_evidence_offsets_and_missing_evidence_is_not_guessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);child=root/'replay_refinement'/'one';(child/'clips').mkdir(parents=True)
            (root/'scenes.csv').write_text('Timecode List:,x\nScene Number,Start Frame,End Frame,Start Time (seconds),End Time (seconds)\n1,1,100,0.0,4.0\n')
            state={'categories':[{'id':'c1','name':'标准俯瞰','scope':'primary','enabled':True}],
                   'scenes':{'scene-0001-a':{'human_label':'c1','last_source':'human','review_status':'human_labeled',
                    'clip_path':str(child/'clips'/'scene-0001-a.mp4'),'auxiliary_labels':[]}}}
            with self.assertRaisesRegex(ValueError,'refinement'):api().legacy_intervals(state,root,25.)
            (child/'refinement.json').write_text(json.dumps({'parent':'scene-0001','source':{'frame_count':100,'fps':25.},
                    'segments':[{'scene':'scene-0001-a','start_frame':10,'end_frame':90,'frame_count':80,
                        'clip_path':str(child/'clips/scene-0001-a.mp4'),'clip_sha256':api().sha256(root/'scenes.csv')}]}))
            (child/'clips/scene-0001-a.mp4').write_bytes((root/'scenes.csv').read_bytes())
            result=api().legacy_intervals(state,root,25.)
            self.assertEqual((result[0]['start_frame'],result[0]['end_frame']),(10,90))
            (child/'clips/scene-0001-a.mp4').write_bytes(b'wrong clip with the same name')
            with self.assertRaisesRegex(ValueError,'child.*hash'):api().legacy_intervals(state,root,25.)


if __name__=='__main__':unittest.main()
