from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from run_all_tasks import main,restore_tcformer,sha,TASKS,completed
from models.benchmark_registry import MODEL_NAMES


class AllTasksRunnerTests(unittest.TestCase):
    def configs(self,root):
        (root/'analysis').mkdir();(root/'analysis/zuco_three_tasks.py').write_text('# frozen\n')
        (root/'analysis/task_reader_network.py').write_text('# frozen trainer\n')
        cfgs={}
        for task in TASKS:
            output=root/'runs'/f'three_tasks_{task}_v1';output.mkdir(parents=True)
            cfg=dict(task=task,fs=500,length=250,count=2,common_keys=['a','b'],
                     preparer_sha256=sha(root/'analysis/zuco_three_tasks.py'))
            (output/'data_config.json').write_text(json.dumps(cfg));cfgs[task]=cfg
        graph=root/'map.csv';graph.write_text('verified graph\n')
        return cfgs,graph

    def test_not_ready_blocks_every_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();cfgs,graph=self.configs(root)
            readiness=pd.DataFrame(dict(model=MODEL_NAMES,status=['ready']*8+['not_ready'],reason=['']*8+['missing dependency']))
            with patch('run_all_tasks.find_graph',return_value=graph),patch('analysis.zuco_three_tasks.checked_graph',return_value={}),patch('models.benchmark_registry.preflight_models',return_value=readiness),patch('analysis.zuco_three_tasks.prepare_task') as prepare,patch('analysis.zuco_three_tasks.run_one') as train:
                self.assertEqual(main(['--project',str(root),'--run']),2)
                prepare.assert_not_called();train.assert_not_called()
            self.assertFalse((root/'runs/all_tasks_benchmark_plan.json').exists())

    def test_explicit_run_schedules_exactly_54_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();cfgs,graph=self.configs(root)
            readiness=pd.DataFrame(dict(model=MODEL_NAMES,status=['ready']*9,reason=['']*9))
            profiles=pd.DataFrame(dict(Subject=['S0','S1'],reading_wpm=[100.,200.]))
            calls=[]
            def train(signals,people,cfg,output,model,source,path):calls.append((cfg['task'],model,source))
            def prepare(project,task,output):return {'eeg':{},'noise':{}},profiles,cfgs[task]
            with patch('run_all_tasks.find_graph',return_value=graph),patch('analysis.zuco_three_tasks.checked_graph',return_value={}),patch('models.benchmark_registry.preflight_models',return_value=readiness),patch('analysis.zuco_three_tasks.prepare_task',side_effect=prepare),patch('analysis.zuco_three_tasks.run_one',side_effect=train),patch('analysis.benchmark_reporting.report'):
                self.assertEqual(main(['--project',str(root)]),0)
                self.assertEqual(calls,[])
                self.assertEqual(main(['--project',str(root),'--run']),0)
            self.assertEqual(len(calls),54)
            self.assertEqual(len(set(calls)),54)
            self.assertTrue((root/'runs/all_tasks_benchmark_plan.json').exists())

    def test_completed_job_is_reused_after_verified_layout_restoration(self):
        from analysis.task_reader_network import model_source_hashes
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();cfgs,_=self.configs(root)
            models=root/'models';models.mkdir()
            for name in ['model_single_fixation.py','benchmark_registry.py','tcformer.py']:
                (models/name).write_text('# original '+name+'\n')
            output=root/'runs/three_tasks_TSR_v1';folder=output/'EEGNet_eeg';folder.mkdir()
            cfg=dict(data_sha256=sha(output/'data_config.json'),runner_sha256=sha(root/'analysis/task_reader_network.py'),
                     registry_sha256=sha(models/'benchmark_registry.py'),model_sha256=sha(models/'model_single_fixation.py'),
                     helper_sha256={},model_sources=model_source_hashes(root),source='eeg',model='EEGNet',
                     seed=42,max_epochs=100,patience=15,inner_folds=3,batch=16,learning_rates=[.001,.0003],model_options={})
            (folder/'config.json').write_text(json.dumps(cfg));(folder/'status.json').write_text('{"state":"complete"}')
            profiles=pd.DataFrame(dict(Subject=['S0','S1','S2','S3'],reading_wpm=[100.,120.,200.,220.]))
            rows=[]
            for row in profiles.itertuples():
                other=profiles.loc[profiles.Subject.ne(row.Subject)]
                threshold=other.reading_wpm.median();label=int(row.reading_wpm>=threshold)
                rows.append(dict(model='EEGNet',Subject=row.Subject,reading_wpm=row.reading_wpm,threshold_wpm=threshold,
                                 y_true=label,pred_label=label,pred_prob=.8 if label else .2,train_subjects=';'.join(other.Subject)))
                (folder/f'EEGNet_heldout_{row.Subject}.pt').write_bytes(b'fixture checkpoint')
            pd.DataFrame(rows).to_csv(folder/'predictions_COMPLETE.csv',index=False)
            (folder/'metrics_COMPLETE.csv').write_text('accuracy\n1\n')
            self.assertTrue(completed(root,output,'EEGNet','eeg',profiles,cfgs['TSR']))
            method=root/'runs/nested_training_NR_test';method.mkdir()
            (method/'method.json').write_text(json.dumps({'source_sha256':{'tcformer/tcformer.py':sha(models/'tcformer.py')}}))
            restore_tcformer(root)
            self.assertTrue(completed(root,output,'EEGNet','eeg',profiles,cfgs['TSR']))
            (models/'model_single_fixation.py').write_text('# changed model\n')
            with self.assertRaises(ValueError):completed(root,output,'EEGNet','eeg',profiles,cfgs['TSR'])

    def test_tcformer_restore_requires_exact_recorded_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();models=root/'models';models.mkdir()
            source=models/'tcformer.py';source.write_text('# original model\n')
            method=root/'runs/nested_training_NR_test';method.mkdir(parents=True)
            (method/'method.json').write_text(json.dumps({'source_sha256':{'tcformer/tcformer.py':sha(source)}}))
            self.assertTrue(restore_tcformer(root))
            self.assertEqual((root/'tcformer/tcformer.py').read_bytes(),source.read_bytes())
            self.assertTrue(source.exists());self.assertFalse(restore_tcformer(root))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();(root/'models').mkdir();(root/'models/tcformer.py').write_text('# unknown version\n')
            (root/'runs').mkdir()
            with self.assertRaises(ValueError):restore_tcformer(root)
            self.assertFalse((root/'tcformer').exists())

if __name__=='__main__':unittest.main()
