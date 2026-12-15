import importlib.util
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def api():
    path=Path(__file__).resolve().parents[1]/'run.py'
    if not path.exists():raise AssertionError('experiment runner is not implemented')
    spec=importlib.util.spec_from_file_location('scene_experiment_run',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class VerifiedCacheTests(unittest.TestCase):
    def cache(self,root):
        module=api();p=module.p
        source=root/'source';source.write_bytes(b'source');template=root/'template';template.write_bytes(b'template')
        parent=root/'parent';(parent/'scan').mkdir(parents=True)
        metadata={'frames':100,'fps':25.,'pts':[i/25 for i in range(100)],'terminal':4.}
        settings=dict(p.DEFAULTS)
        config={'source_sha256':p.digest(source),'templates':[{'sha256':p.digest(template)}],'settings':settings,
                'code':{name:p.digest(module.HERE/'core'/name) for name in ['pipeline.py','timeline.py']}}
        config['identity']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();identity=config['identity']
        p.atomic_json(parent/'config.json',config)
        p.atomic_json(parent/'summary.json',{'status':'complete','identity':identity,'frames':100,'preserved_output_frames':100})
        p.atomic_json(parent/'source_metadata.json',metadata)
        p.atomic_json(parent/'events.json',[])
        p.atomic_json(parent/'scan'/'chunk-00000.json',{'identity':identity,'chunk':{'index':0,'start_frame':0,'end_frame':100,'start_seconds':0.},
            'decoded_frames':100,'hits':[],'minimum_mse':1.,'best_frame':None})
        return module,parent,source,template

    def test_incomplete_parent_cannot_be_imported(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'summary.json').write_text(json.dumps({'status':'running'}))
            with self.assertRaisesRegex(ValueError,'complete'):api().verify_parent_scan(p,p/'source',[])

    def test_changed_source_is_rejected_before_using_cached_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);s=p/'source';s.write_bytes(b'changed')
            (p/'summary.json').write_text(json.dumps({'status':'complete','identity':'parent'}))
            (p/'config.json').write_text(json.dumps({'identity':'parent','source_sha256':'wrong'}))
            with self.assertRaisesRegex(ValueError,'source'):api().verify_parent_scan(p,s,[])

    def test_full_scan_validates_and_records_parent_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            module,parent,source,template=self.cache(Path(tmp))
            verified=module.verify_parent_scan(parent,source,[template])
            self.assertEqual(verified['metadata']['frames'],100)
            self.assertEqual(verified['provenance']['parent_identity'],json.loads((parent/'config.json').read_text())['identity'])
            self.assertTrue(verified['provenance']['reused_scan'])

    def test_gap_in_parent_scan_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            module,parent,source,template=self.cache(Path(tmp))
            file=parent/'scan'/'chunk-00000.json';d=json.loads(file.read_text());d['chunk']['start_frame']=1;file.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,'coverage'):module.verify_parent_scan(parent,source,[template])

    def test_changed_template_or_event_list_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            module,parent,source,template=self.cache(Path(tmp));template.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'template'):module.verify_parent_scan(parent,source,[template])
            template.write_bytes(b'template');(parent/'events.json').write_text('[{"peak_frame":3}]')
            with self.assertRaisesRegex(ValueError,'event'):module.verify_parent_scan(parent,source,[template])

    def test_edited_parent_configuration_cannot_keep_stale_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            module,parent,source,template=self.cache(Path(tmp))
            file=parent/'config.json';data=json.loads(file.read_text());data['settings']['workers']=3;file.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'fingerprint'):module.verify_parent_scan(parent,source,[template])

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe') and importlib.util.find_spec('scenedetect'),
                         'real FFmpeg and PySceneDetect required')
    def test_real_experiment_retains_source_frames_and_resumes_without_new_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);module=api();p=module.p;source=root/'source.mp4';template=root/'template.png'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=320x180:rate=10:duration=4',
                '-f','lavfi','-i','sine=frequency=440:duration=4','-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac',
                '-shortest',str(source)],check=True)
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=magenta:size=160x90','-frames:v','1',str(template)],check=True)
            parent=root/'parent';(parent/'scan').mkdir(parents=True);metadata=p.read_source(source)
            config=dict(source_sha256=p.digest(source),templates=[dict(sha256=p.digest(template))],settings=dict(p.DEFAULTS),
                code={name:p.digest(module.HERE/'core'/name) for name in ['pipeline.py','timeline.py']})
            config['identity']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();identity=config['identity']
            p.atomic_json(parent/'config.json',config)
            p.atomic_json(parent/'source_metadata.json',metadata)
            p.atomic_json(parent/'summary.json',dict(status='complete',identity=identity,frames=40,preserved_output_frames=40))
            p.atomic_json(parent/'events.json',[])
            p.atomic_json(parent/'scan/chunk-00000.json',dict(identity=identity,decoded_frames=40,hits=[],minimum_mse=1.,best_frame=None,
                chunk=dict(index=0,start_frame=0,end_frame=40,start_seconds=0.)))
            legacy=root/'legacy';state_dir=legacy/'view_classification/dinov3/manual_annotation';state_dir.mkdir(parents=True)
            (legacy/'scenes.csv').write_text('Timecode List:,x\nScene Number,Start Frame,End Frame,Start Time (seconds),End Time (seconds)\n1,1,40,0.0,4.0\n')
            p.atomic_json(state_dir/'annotation_state.json',dict(revision=1,categories=[dict(id='c1',name='标准俯瞰',scope='primary',enabled=True)],
                scenes={'scene-0001':dict(human_label='c1',final_label='c1',last_source='human',review_status='human_labeled')}))
            output=root/'experiment';result=module.execute(source,output,[template],legacy,parent,1,0)
            self.assertEqual(result['preserved_output_frames'],40)
            mapped=json.loads((output/'manifest.labels.json').read_text())
            self.assertEqual(mapped[0]['source_start_frame'],0);self.assertEqual(mapped[-1]['source_end_frame_exclusive'],40)
            self.assertTrue(all(r['label']=='c1' and not r['human_reviewed'] for r in mapped))
            before={r['clip_path']:(Path(r['clip_path']).stat().st_mtime_ns,p.digest(r['clip_path'])) for r in mapped}
            again=module.execute(source,output,[template],legacy,parent,1,0)
            self.assertEqual(again['experiment_status'],'complete')
            self.assertEqual(before,{path:(Path(path).stat().st_mtime_ns,p.digest(path)) for path in before})


if __name__=='__main__':unittest.main()
