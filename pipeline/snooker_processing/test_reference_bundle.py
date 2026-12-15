import json,tempfile,unittest
from pathlib import Path
from reference_bundle import export,resolve


class PortableReferenceTests(unittest.TestCase):
    def test_portable_references_resolve_after_moving_and_reject_changed_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source';source.mkdir();image=root/'one.jpg';image.write_bytes(b'sample-image')
            (source/'references.json').write_text(json.dumps([dict(image=str(image),role='wide',origin='human')]))
            (source/'human_snapshot.json').write_text(json.dumps(dict(cases=[dict(job_id='x',item=dict(decision='rest'),samples=[dict(image=str(image))])],jobs=['must-not-copy'])))
            (source/'reference_embeddings.npz').write_bytes(b'fixed-vectors')
            export(source,root/'portable');(root/'portable').rename(root/'moved')
            resolve(root/'moved',root/'resolved')
            refs=json.loads((root/'resolved/references.json').read_text())
            self.assertTrue(Path(refs[0]['image']).is_file())
            self.assertNotIn('jobs',json.loads((root/'resolved/fresh_snapshot.json').read_text()))
            Path(refs[0]['image']).write_bytes(b'changed')
            with self.assertRaises(ValueError):resolve(root/'moved',root/'unsafe')
            self.assertFalse((root/'unsafe').exists())

if __name__=='__main__':unittest.main()
