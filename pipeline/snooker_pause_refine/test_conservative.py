import unittest,json,tempfile
from pathlib import Path
from conservative import decide_groups,original_games


class ConservativePolicyTests(unittest.TestCase):
    def samples(self,end):
        observations=[dict(seconds=t,kind='wide' if 100<=t<=end else None,image='sample.jpg') for t in range(0,1001,5)]
        rows=[dict(seconds=t,left=1 if t<100 else 2,right=0,points_left=0,points_right=0) for t in range(0,1001,5) if t<100 or t>end]
        return observations,rows,[dict(frame_score=[1,0]),dict(frame_score=[2,0])]

    def test_four_minute_pause_is_retained_even_with_clear_score_and_return(self):
        observations,rows,frames=self.samples(340)
        candidates=decide_groups(observations,rows,frames,[],[])
        self.assertFalse(any(c['auto_eligible'] for c in candidates))
        self.assertEqual(candidates[0]['disposition'],'kept_short')

    def test_long_pause_stops_well_before_first_return_and_never_uses_human_late_end(self):
        observations,rows,frames=self.samples(600)
        candidates=decide_groups(observations,rows,frames,[dict(start_seconds=100,end_seconds=640)],[])
        accepted=[c for c in candidates if c['auto_eligible']]
        self.assertEqual(len(accepted),1)
        self.assertLessEqual(accepted[0]['end_seconds'],575)
        self.assertGreaterEqual(accepted[0]['end_seconds']-accepted[0]['start_seconds'],300)

    def test_one_unknown_frame_splits_the_removal_instead_of_bridging_over_play(self):
        observations,rows,frames=self.samples(750)
        for r in observations:
            if r['seconds']==400:r['kind']=None
        candidates=decide_groups(observations,rows,frames,[],[])
        self.assertFalse(any(c['auto_eligible'] and c['start_seconds']<400<c['end_seconds'] for c in candidates))

    def test_explicit_human_non_pause_veto_survives_even_with_matching_wide_camera(self):
        observations,rows,frames=self.samples(600)
        candidates=decide_groups(observations,rows,frames,[],[dict(start_seconds=200,end_seconds=250)])
        self.assertFalse(any(c['auto_eligible'] for c in candidates))

    def test_original_game_baseline_restores_a_pause_deleted_by_an_old_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'plan.json').write_text(json.dumps(dict(frames=[dict(frame_number=1,start_seconds=0,end_seconds=1000)])))
            (root/'exports.json').write_text(json.dumps([dict(clip_path='original.mp4',thumbnail_path='original.jpg')]))
            post=root/'v6';post.mkdir();(post/'segments.json').write_text(json.dumps([dict(kind='game',start_seconds=0,end_seconds=700)]))
            games=original_games(dict(output_dir=str(root),post_output=str(post)))
            self.assertEqual([(g['start_seconds'],g['end_seconds']) for g in games],[(0,1000)])

    def test_missing_original_receipt_cannot_silently_drop_a_whole_game(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'plan.json').write_text(json.dumps(dict(frames=[dict(frame_number=1,start_seconds=0,end_seconds=1000)])))
            (root/'exports.json').write_text('[]')
            with self.assertRaises(ValueError):original_games(dict(output_dir=str(root)))

    def test_ten_seconds_of_late_human_overlap_cannot_license_removing_the_following_game(self):
        observations=[dict(seconds=t,kind='wide' if 600<=t<=1200 else None,image='sample.jpg') for t in range(0,1501,5)]
        rows=[dict(seconds=t,left=2,right=0,points_left=0,points_right=0) for t in range(0,1501,5)]
        candidates=decide_groups(observations,rows,[dict(frame_score=[2,0])],[dict(start_seconds=100,end_seconds=610)],[])
        self.assertFalse(any(c['auto_eligible'] for c in candidates))

    def test_confirmed_pause_can_stop_before_an_uncertain_camera_cut_without_deleting_the_cut(self):
        observations,rows,frames=self.samples(900)
        for r in observations:
            if r['seconds']==605:r['kind']=None
        candidates=decide_groups(observations,rows,frames,[dict(start_seconds=100,end_seconds=900)],[])
        first=candidates[0]
        self.assertTrue(first['auto_eligible'])
        self.assertLessEqual(first['end_seconds'],575)


if __name__=='__main__':unittest.main()
