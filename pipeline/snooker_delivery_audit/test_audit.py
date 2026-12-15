import csv,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from audit import audit_job,hash_file

class DeliveryTests(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.r=Path(self.t.name);self.base=self.r/'base';self.base.mkdir();self.post=self.r/'post';self.post.mkdir();self.source=self.r/'source';self.source.write_bytes(b'source')
  self.job=dict(id='match',source=str(self.source),bytes=6,mtime_ns=self.source.stat().st_mtime_ns,duration=100,status='complete',post_status='complete',output_dir=str(self.base),post_output=str(self.post))
  self.write(self.base/'run.json',dict(status='complete',frames=2,source_sha256='source-sha',media=dict(has_audio=True)))
  self.write(self.base/'plan.json',dict(frames=[dict(frame_number=1,frame_score=[0,0]),dict(frame_number=2,frame_score=[1,0])]))
  self.write(self.base/'score_history.json',dict(valid=True))
  self.reads=[dict(seconds=0,left=0,right=0,points_left=0,points_right=0),dict(seconds=50,left=1,right=0,points_left=4,points_right=0)];self.write(self.base/'all_reads.json',self.reads)
  self.games=[]
  for i,a,b in [(1,0,40),(2,60,100)]:
   clip=self.r/f'{i}.mp4';clip.write_bytes(b'clip');thumb=self.r/f'{i}.jpg';thumb.write_bytes(b'jpg')
   self.games.append(dict(kind='game',frame_number=i,frame_score=[i-1,0],start_seconds=a,end_seconds=b,clip_path=str(clip),thumbnail_path=str(thumb),receipt=dict(identity=dict(source_sha256='source-sha'),clip_path=str(clip),thumbnail_path=str(thumb),clip_sha256='hash',thumbnail_sha256='hash',media=dict(has_audio=True))))
  self.pause=dict(kind='intermission',frame_number=1,start_seconds=40,end_seconds=60,clip_path=None,thumbnail_path=None,timestamps_only=True,receipt=None)
  self.write(self.post/'segments.json',self.games+[self.pause]);self.write(self.post/'candidates.json',[])
  self.write(self.post/'run.json',dict(status='complete',games=2,separated=1,intermission_media_exported=False,identity=dict(size=6,mtime_ns=self.job['mtime_ns'],source_sha256='source-sha',score_source=str(self.base/'all_reads.json'),all_scores_sha256=hash_file(self.base/'all_reads.json'))))
  self.csv(self.post/'scoreboard.csv',['seconds','left','right','points_left','points_right'],self.reads)
  self.csv(self.post/'games.csv',['frame_number','start_seconds','end_seconds'],self.games)
  self.csv(self.post/'intermissions.csv',['frame_number','start_seconds','end_seconds'],[self.pause])
 def write(self,p,v):p.write_text(json.dumps(v))
 def csv(self,p,fields,rows):
  with p.open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
 def test_valid_package_includes_all_scores_and_timestamp_only_pause(self):
  result=audit_job(self.job);self.assertTrue(result['ok']);self.assertEqual((result['games'],result['score_observations'],result['intermissions']),(2,2,1))
 def test_a_missing_export_is_not_accepted(self):
  Path(self.games[1]['clip_path']).unlink();self.assertFalse(audit_job(self.job)['ok'])
 def test_lost_or_changed_score_rows_are_rejected(self):
  self.csv(self.post/'scoreboard.csv',['seconds','left','right','points_left','points_right'],[self.reads[0]])
  self.assertFalse(audit_job(self.job)['ok'])
 def test_csv_point_values_must_match_frozen_reads(self):
  self.csv(self.post/'scoreboard.csv',['seconds','left','right','points_left','points_right'],[self.reads[0],dict(self.reads[1],points_left=44)])
  self.assertFalse(audit_job(self.job)['ok'])
 def test_overlapping_games_or_pause_media_are_rejected(self):
  self.games[0]['end_seconds']=70;self.write(self.post/'segments.json',self.games+[self.pause]);self.assertFalse(audit_job(self.job)['ok'])
 def test_changed_source_or_failed_score_history_is_rejected(self):
  self.write(self.base/'score_history.json',dict(valid=False));self.assertFalse(audit_job(self.job)['ok'])
  self.write(self.base/'score_history.json',dict(valid=True));self.source.write_bytes(b'changed');self.assertFalse(audit_job(self.job)['ok'])
class PausePolicyTests(unittest.TestCase):
 setUp=DeliveryTests.setUp
 write=DeliveryTests.write
 csv=DeliveryTests.csv
 def test_pause_video_or_missing_timestamp_policy_is_rejected(self):
  self.pause.update(timestamps_only=False,clip_path=self.games[0]['clip_path']);self.write(self.post/'segments.json',self.games+[self.pause]);self.assertFalse(audit_job(self.job)['ok'])

class ArenaCorePolicyTests(unittest.TestCase):
 setUp=DeliveryTests.setUp
 write=DeliveryTests.write
 csv=DeliveryTests.csv
 def enable_core(self):
  self.job['require_arena_cores']=True
  self.coarse=[dict(seconds=t) for t in range(20,81,5)]
  self.core=dict(auto_eligible=True,start_seconds=20,end_seconds=80,arena_core_start_seconds=20,arena_core_end_seconds=80,arena_core_observations=13,previous_game_end_seconds=25,next_game_start_seconds=75)
  self.save_core()
  self.csv(self.post/'games.csv',['frame_number','frame_score','start_seconds','end_seconds'],self.games)
 def save_core(self):
  self.write(self.base/'coarse_reads.json',self.coarse)
  state=json.loads((self.post/'run.json').read_text());state['identity']['reads_sha256']=hash_file(self.base/'coarse_reads.json');state['identity']['plan_sha256']=hash_file(self.base/'plan.json');self.write(self.post/'run.json',state)
  self.write(self.post/'candidates.json',[self.core])
 def save_intervals(self):
  self.write(self.post/'segments.json',self.games+[self.pause])
  self.csv(self.post/'games.csv',['frame_number','frame_score','start_seconds','end_seconds'],self.games)
  self.csv(self.post/'intermissions.csv',['frame_number','start_seconds','end_seconds'],[self.pause])
 def test_supported_pause_inside_core_passes_full_metadata_checks(self):
  self.enable_core();self.assertTrue(audit_job(self.job)['ok'])
 def test_pause_cannot_start_before_observed_core(self):
  self.enable_core();self.games[0]['end_seconds']=10;self.pause['start_seconds']=10;self.save_intervals()
  self.assertFalse(audit_job(self.job)['ok'])
 def test_pause_cannot_extend_past_observed_core(self):
  self.enable_core();self.pause['end_seconds']=90;self.games[1]['start_seconds']=90;self.save_intervals()
  self.assertFalse(audit_job(self.job)['ok'])
 def test_missing_core_evidence_cannot_pass_required_policy(self):
  self.enable_core();self.write(self.post/'candidates.json',[]);self.assertFalse(audit_job(self.job)['ok'])
 def test_observation_gap_inside_core_cannot_pass(self):
  self.enable_core();self.coarse=[r for r in self.coarse if not 35<=r['seconds']<=60];self.core['arena_core_observations']=len(self.coarse);self.save_core()
  self.assertFalse(audit_job(self.job)['ok'])
 def test_changed_coarse_evidence_is_rejected(self):
  self.enable_core();self.write(self.base/'coarse_reads.json',self.coarse[:-1]);self.assertFalse(audit_job(self.job)['ok'])
 def test_changed_source_plan_cannot_keep_old_post_identity(self):
  self.enable_core();plan=json.loads((self.base/'plan.json').read_text());plan['frames'][0]['frame_score']=[9,9];self.write(self.base/'plan.json',plan);self.assertFalse(audit_job(self.job)['ok'])
 def test_exported_starting_score_must_match_source_game(self):
  self.enable_core();self.games[0]['frame_score']=[9,9];self.write(self.post/'segments.json',self.games+[self.pause]);self.assertFalse(audit_job(self.job)['ok'])
 def test_games_csv_must_preserve_starting_score(self):
  self.enable_core();self.csv(self.post/'games.csv',['frame_number','frame_score','start_seconds','end_seconds'],[dict(self.games[0],frame_score=[9,9]),self.games[1]]);self.assertFalse(audit_job(self.job)['ok'])

if __name__=='__main__':unittest.main()
