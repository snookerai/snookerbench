from pathlib import Path
import sys,tempfile,unittest
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
GiB=1024**3

class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        self.rows=[]
        for i in range(6):
            p=self.root/f'video{i}.mp4';p.write_bytes(b'input')
            self.rows.append(dict(source=str(p),title=p.stem,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,duration=12000))
        from store import Store
        self.store=Store.create(self.root/'batch',self.rows,dict(min_free_bytes=2*GiB))

    def test_concurrent_gpu_claims_never_duplicate_sources(self):
        def claim(i):
            self.store.register(f'GPU-{i}',f'owner{i}',123)
            return self.store.claim(f'GPU-{i}',f'owner{i}',100*GiB)[0]
        with ThreadPoolExecutor(4) as pool:jobs=list(pool.map(claim,range(4)))
        self.assertEqual(len({j['id'] for j in jobs}),4)
        self.assertEqual(self.store.counts()['running'],4)

    def test_disk_admission_accounts_for_other_running_reservations(self):
        self.store.register('GPU-0','one',1);self.store.register('GPU-1','two',2)
        self.assertIsNotNone(self.store.claim('GPU-0','one',10*GiB)[0])
        self.assertEqual(self.store.claim('GPU-1','two',10*GiB)[1],'waiting_disk')

    def test_source_mutation_fails_that_member_only(self):
        Path(self.rows[0]['source']).write_bytes(b'changed')
        self.store.register('GPU-0','one',1);job,_=self.store.claim('GPU-0','one',100*GiB)
        self.assertEqual(job['source'],self.rows[1]['source']);self.assertEqual(self.store.counts()['failed'],1)

    def test_restart_recovers_only_its_interrupted_jobs(self):
        self.store.register('GPU-0','old',1);job,_=self.store.claim('GPU-0','old',100*GiB)
        self.store.register('GPU-1','other',2);self.store.claim('GPU-1','other',100*GiB)
        self.store.register('GPU-0','new',3)
        self.assertEqual(self.store.counts()['running'],1)
        resumed,_=self.store.claim('GPU-0','new',100*GiB);self.assertEqual(job['id'],resumed['id']);self.assertEqual(resumed['attempts'],2)
        self.assertFalse(self.store.finish(job['id'],'old','complete'))
        self.assertTrue(self.store.finish(job['id'],'new','complete'))

    def test_failure_is_not_automatically_retried_and_pause_is_durable(self):
        self.store.register('GPU-0','one',1);job,_=self.store.claim('GPU-0','one',100*GiB)
        self.store.finish(job['id'],'one','failed','bad score continuity');self.store.pause(True)
        self.assertEqual(self.store.claim('GPU-0','one',100*GiB)[1],'paused')
        self.store.pause(False);new,_=self.store.claim('GPU-0','one',100*GiB);self.assertNotEqual(job['id'],new['id'])

    def test_only_explicit_verified_completions_are_skipped(self):
        from store import Store
        s=Store.create(self.root/'skip',self.rows,dict(min_free_bytes=2*GiB),completed={self.rows[0]['source']:'/verified/run'})
        self.assertEqual(s.counts()['already_complete'],1)
        s.register('GPU-0','one',1);job,_=s.claim('GPU-0','one',100*GiB)
        self.assertNotEqual(job['source'],self.rows[0]['source'])

    def test_single_gpu_global_lease_excludes_other_queue_worker(self):
        from gpu import gpu_lease
        with gpu_lease(self.root/'locks','GPU-test'):
            with self.assertRaises(BlockingIOError):
                with gpu_lease(self.root/'locks','GPU-test'):pass
        with gpu_lease(self.root/'locks','GPU-test'):pass

    def test_postprocess_reservation_blocks_main_claim_until_released(self):
        self.store.config['postprocess_enabled']=True
        self.store.register('GPU-0','one',1);job,_=self.store.claim('GPU-0','one',100*GiB);self.store.finish(job['id'],'one','complete')
        post=self.store.claim_post('post',free_bytes=10*GiB);self.assertIsNotNone(post)
        self.assertEqual(self.store.claim('GPU-0','one',10*GiB)[1],'waiting_disk')
        self.store.finish_post(post['id'],'post','complete')
        self.assertIsNotNone(self.store.claim('GPU-0','one',10*GiB)[0])

    def test_external_manual_budget_is_atomic_and_stale_owner_cannot_release(self):
        self.assertTrue(self.store.reserve_external('manual:one','owner',6*GiB,10*GiB))
        self.assertFalse(self.store.reserve_external('manual:two','other',6*GiB,10*GiB))
        self.store.register('GPU-0','gpu',1);self.assertEqual(self.store.claim('GPU-0','gpu',10*GiB)[1],'waiting_disk')
        self.assertFalse(self.store.release_external('manual:one','wrong'));self.assertTrue(self.store.release_external('manual:one','owner'))
        self.assertIsNotNone(self.store.claim('GPU-0','gpu',10*GiB)[0])
