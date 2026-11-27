import copy
import math

import numpy as np
import pytest
import torch
from PIL import Image

from src.rejection import classifier_scores, evidence_scores, decide, acceptance_score, validate_policy
from src.breed_classifier import ResNetBreedClassifier
from src.petvision_pipeline import PetVisionPipeline
from src.evaluation.rejection_benchmark import (
    validate_manifest, validate_cache, develop, evaluate, scored_rows, summarize, verify_image, write_new,
)


def policy():
    return {'version':1,'species':{'cat':{'min_msp':0.6},'dog':{'min_detector':0.5,'min_msp':0.6}}}


def test_scores_and_energy_shift():
    scores=classifier_scores([0,0,0])
    assert scores == pytest.approx({'msp':1/3,'margin':0,'entropy':1,'energy':-math.log(3)})
    shifted=classifier_scores([10000,10000,10000])
    assert shifted['energy']==pytest.approx(-10000-math.log(3))
    assert shifted['entropy']==pytest.approx(1)
    peaked=classifier_scores([10000,-10000,-20000])
    assert peaked==pytest.approx({'msp':1,'margin':1,'entropy':0,'energy':-10000})
    assert evidence_scores([0,0],0.25)['detector']==0.25


@pytest.mark.parametrize('z',[[float('nan'),0],[float('inf'),0],[],[1],[[1,2]]])
def test_invalid_logits(z):
    with pytest.raises(ValueError):classifier_scores(z)


def test_threshold_boundaries_and_separate_species():
    scores={'detector':0.4,'msp':0.6,'margin':0.2,'entropy':0.3,'energy':-4}
    assert decide(scores,'cat',policy())['state']=='accepted'
    assert decide(scores,'dog',policy())=={'state':'rejected','rejection_reasons':['min_detector']}
    assert acceptance_score(scores,'dog',policy())<0
    p=policy(); p['species']['cat']={'max_entropy':0.3,'max_energy':-4,'min_margin':0.2}
    assert decide(scores,'cat',p)['state']=='accepted'
    p['species']['cat']['max_energy']=-5
    assert decide(scores,'cat',p)['rejection_reasons']==['max_energy']


@pytest.mark.parametrize('rules',[{}, {'typo':0.5},{'min_msp':float('nan')},{'min_msp':50},{'min_msp':True}])
def test_invalid_policy(rules):
    p=policy();p['species']['cat']=rules
    with pytest.raises(ValueError):validate_policy(p)


def test_classifier_evidence_one_forward_and_legacy_parity():
    class FakeModel:
        calls=0
        def __call__(self,tensor):
            self.calls+=1
            return torch.tensor([[2.,1.,0.]])
    classifier=ResNetBreedClassifier.__new__(ResNetBreedClassifier)
    classifier.model=FakeModel();classifier.class_names=['A','B','C'];classifier.device='cpu'
    classifier.transform=lambda image:torch.zeros((3,8,8))
    evidence=classifier.predict_evidence(Image.new('RGB',(8,8)))
    assert classifier.model.calls==1
    assert evidence['logits']==[2,1,0]
    assert classifier(Image.new('RGB',(8,8)))==evidence['predictions']
    assert classifier.model.calls==2


class FakeDetector:
    def __init__(self,items):self.items=items
    def detect(self,image):return self.items


class FakeClassifier:
    def __init__(self):self.calls=0
    def __call__(self,image,top_k=3):
        self.calls+=1
        return [{'breed':x,'confidence':v} for x,v in [('A',50),('B',30),('C',20)]]
    def predict_evidence(self,image,top_k=3):
        return {'predictions':self(image,top_k),'logits':np.log([.5,.3,.2]).tolist()}


def test_pipeline_optional_compatibility_and_suppression(scene):
    classifier=FakeClassifier()
    detector=FakeDetector([{'species':'cat','confidence':.9,'bbox':[0,0,20,20]}])
    pipe=PetVisionPipeline(detector=detector,classifiers={'cat':classifier},adaptive_enhancement=False)
    off=pipe.predict(scene,measure_quality=False)
    assert 'state' not in off
    assert set(off['detections'][0])=={'species','detection_confidence','bbox','breed_predictions'}
    p=policy();pipe=PetVisionPipeline(detector=detector,classifiers={'cat':classifier},
                                     adaptive_enhancement=False,rejection_policy=p)
    p['species']['cat']['min_msp']=0  # pipeline owns a copy
    on=pipe.predict(scene,measure_quality=False)
    assert classifier.calls==2
    assert on['state']=='rejected'
    assert on['detections'][0]['breed_predictions']==[]
    assert len(on['detections'][0]['candidate_breed_predictions'])==3
    assert on['detections'][0]['rejection_reasons']==['min_msp']
    pipe.detector=FakeDetector([])
    assert pipe.predict(scene,measure_quality=False)['state']=='no_detection'
    pipe.detector=detector;pipe._classifiers={'cat':object()}
    assert pipe.predict(scene,measure_quality=False)['state']=='execution_error'
    pipe.detector=FakeDetector([{'species':'fox'}])
    assert pipe.predict(scene,measure_quality=False)['state']=='execution_error'


def fixture_data(tmp_path):
    samples=[];records=[]
    for species in ('cat','dog'):
        for known in (True,False):
            i=len(samples)+1
            samples.append(dict(id=str(i),path=str(tmp_path/f'{i}.png'),sha256=f'{i:064x}',
                pixel_sha256=f'{i+100:064x}',group_id=str(i),partition='development',known=known,
                species=species if known else None,breed='A' if known else None,
                category='pet' if known else 'toy',source='fixture',single_target=True))
            records.append({'id':str(i),'state':'scored','candidates':[{'species':species,'breed':'A',
                            'detector':.9,'logits':[4,0,0] if known else [0,0,0]}]})
    manifest={'version':1,'samples':samples}
    cache={'version':1,'partition':'development','manifest_sha256':'fixture',
           'context':{'class_names':{'cat':['A','B','C'],'dog':['A','B','C']}},'records':records}
    return manifest,cache


def test_partition_and_challenge_isolation(tmp_path):
    manifest,cache=fixture_data(tmp_path)
    validate_manifest(manifest)
    for key in ('group_id','sha256','pixel_sha256','path'):
        bad=copy.deepcopy(manifest);bad['samples'][1]['partition']='heldout'
        bad['samples'][1][key]=bad['samples'][0][key]
        with pytest.raises(ValueError,match='Cross-partition'):validate_manifest(bad)
    bad=copy.deepcopy(manifest);bad['samples'][0].update(partition='heldout',source='presentation_challenge')
    with pytest.raises(ValueError,match='challenges'):validate_manifest(bad)
    cache['partition']='heldout'
    # The score payload is deliberately malformed; partition rejection must happen first.
    cache['records'][0]['candidates'][0]['logits']=[float('nan')]
    with pytest.raises(ValueError,match='partition'):develop(cache,manifest,'fixture',rule='min_msp')


def test_development_selection_and_lineage(tmp_path):
    manifest,cache=fixture_data(tmp_path)
    p=develop(cache,manifest,'fixture',rule='min_msp',max_known_rejection=0,detector_floor=.5)
    assert p==develop(cache,manifest,'fixture',rule='min_msp',max_known_rejection=0,detector_floor=.5)
    assert summarize(scored_rows(cache,manifest),p)['unknown_rejection_rate']==1
    with pytest.raises(ValueError,match='partition'):evaluate(cache,manifest,'fixture',p)
    held=copy.deepcopy(manifest)
    for row in held['samples']:row['partition']='heldout'
    cache['partition']='heldout'
    assert evaluate(cache,held,'fixture',p)['metrics']['accepted_accuracy']==1
    p['context']={'wrong':'checkpoint'}
    with pytest.raises(ValueError,match='lineage'):evaluate(cache,held,'fixture',p)


def test_missing_cache_and_metric_denominators(tmp_path):
    manifest,cache=fixture_data(tmp_path)
    bad=copy.deepcopy(cache);bad['records'].pop()
    with pytest.raises(ValueError):validate_cache(bad,manifest,'fixture','development')
    rows=scored_rows(cache,manifest)
    rows.extend([dict(id='empty',state='no_detection',known=False,candidates=[]),
                 dict(id='error',state='execution_error',known=True,candidates=[])])
    metrics=summarize(rows,policy())
    assert metrics['coverage']==pytest.approx(2/6)
    assert metrics['unknown_rejection_rate']==1 # 2 rejected / 2 scored, NOT 3/3
    assert metrics['known_false_rejection_rate']==0 # execution error is not rejection
    assert metrics['accepted_accuracy']==1
    assert metrics['valid'] is False
    assert metrics['unknown_scene_denominator']==3
    assert metrics['auroc_unknown_positive_by_route']['cat']['msp']==1
    assert metrics['risk_coverage_known_scored_by_route']['cat'][-1]['coverage']==1
    assert metrics['risk_coverage_known_scored_by_route']['cat'][0]['risk'] is None
    strict={'version':1,'species':{'cat':{'min_msp':1},'dog':{'min_msp':1}}}
    assert summarize(rows,strict)['accepted_accuracy'] is None


def test_auroc_ties_and_secondary_unknown_candidate(tmp_path):
    manifest,cache=fixture_data(tmp_path)
    for r in cache['records']:r['candidates'][0]['logits']=[0,0,0]
    rows=scored_rows(cache,manifest)
    rows[1]['candidates'].append({'species':'cat','scores':evidence_scores([4,0,0],.9)})
    m=summarize(rows,policy())
    assert m['auroc_unknown_positive_by_route']['cat']['msp']==.5
    assert m['unknown_rejection_rate']==1
    assert m['unknown_scene_false_acceptance_rate']==.5


def test_actual_hash_checks_and_output_no_overwrite(tmp_path):
    import hashlib
    path=tmp_path/'image.png';Image.new('RGB',(8,8)).save(path)
    from src.evaluation.rejection_benchmark import digest
    row={'id':'1','path':str(path),'sha256':digest(path),
         'pixel_sha256':hashlib.sha256(str((8,8)).encode()+bytes(8*8*3)).hexdigest()}
    assert verify_image(row).size==(8,8)
    row['sha256']='0'*64
    with pytest.raises(ValueError,match='hash'):verify_image(row)
    out=tmp_path/'report.json';write_new(out,{'ok':True})
    with pytest.raises(FileExistsError):write_new(out,{'ok':False})


def test_disk_reserve_blocks_output(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import src.evaluation.rejection_benchmark as module
    monkeypatch.setattr(module.shutil,'disk_usage',lambda p:SimpleNamespace(free=2*2**30))
    with pytest.raises(RuntimeError,match='reserve'):write_new(tmp_path/'blocked.json',{'ok':True})
    assert not (tmp_path/'blocked.json').exists()


def test_pipeline_accepted_and_error_isolation(scene):
    cat=FakeClassifier(); dog=FakeClassifier()
    items=[{'species':'cat','confidence':.9,'bbox':[0,0,20,20]},
           {'species':'dog','confidence':.9,'bbox':[30,30,50,50]}]
    p={'version':1,'species':{'cat':{'min_msp':.4},'dog':{'min_msp':.4}}}
    pipe=PetVisionPipeline(detector=FakeDetector(items),classifiers={'cat':cat,'dog':dog},
                           rejection_policy=p,adaptive_enhancement=False)
    result=pipe.predict(scene,measure_quality=False)
    assert result['state']=='accepted'
    assert all(d['state']=='accepted' and len(d['breed_predictions'])==3 for d in result['detections'])
    assert cat.calls==dog.calls==1
    pipe._classifiers['dog']=object()
    result=pipe.predict(scene,measure_quality=False)
    assert result['state']=='execution_error'
    assert result['detections'][0]['state']=='accepted'
    assert result['detections'][1]['state']=='execution_error'


def test_policy_context_checks_without_loading_models(tmp_path,scene):
    from dataclasses import asdict
    from src.preprocessing.adaptive_enhancer import EnhancementThresholds
    from src.evaluation.rejection_benchmark import digest
    checkpoint=tmp_path/'detector.pt';checkpoint.write_bytes(b'fake')
    p=policy();p['context']={'detector_sha256':digest(checkpoint),'detector_confidence':.25,
        'adaptive':False,'detector_settings':{},'enhancement_thresholds':asdict(EnhancementThresholds()),
        'models':{'cat':{'checkpoint':'expected'}},'class_names':{'cat':['A','B','C']},
        'preprocessing':{'cat':{}}}
    detector=FakeDetector([{'species':'cat','confidence':.9,'bbox':[0,0,20,20]}]);detector.settings={}
    pipe=PetVisionPipeline(detector=detector,detector_model_path=checkpoint,
        classifiers={'cat':FakeClassifier()},rejection_policy=p,adaptive_enhancement=False)
    assert pipe.predict(scene,measure_quality=False)['state']=='execution_error'
    with pytest.raises(ValueError,match='enhancement'):
        pipe.predict(scene,adaptive_enhancement=True)
    p['context']['detector_sha256']='changed'
    with pytest.raises(ValueError,match='checkpoint'):
        PetVisionPipeline(detector=detector,detector_model_path=checkpoint,
                          rejection_policy=p,adaptive_enhancement=False)


def test_cli_develop_evaluate_synthetic_only(tmp_path,monkeypatch):
    import json
    import sys
    from scripts.rejection_benchmark import main
    from src.evaluation.rejection_benchmark import digest
    manifest,dev=fixture_data(tmp_path)
    held_records=[]
    for row,record in zip(list(manifest['samples']),dev['records']):
        held=copy.deepcopy(row);held.update(id='held-'+row['id'],partition='heldout',
            path=str(tmp_path/('held-'+row['id']+'.png')),group_id='held-'+row['id'],
            sha256=f'{int(row["id"])+200:064x}',pixel_sha256=f'{int(row["id"])+300:064x}')
        manifest['samples'].append(held)
        held_records.append(dict(copy.deepcopy(record),id=held['id']))
    mp=tmp_path/'manifest.json';mp.write_text(json.dumps(manifest))
    dev['manifest_sha256']=digest(mp)
    dp=tmp_path/'dev.json';dp.write_text(json.dumps(dev))
    pp=tmp_path/'policy.json'
    monkeypatch.setattr(sys,'argv',['benchmark','develop','--manifest',str(mp),'--scores',str(dp),
                                   '--rule','min_msp','--output',str(pp)])
    main()
    held=dict(dev,partition='heldout',records=held_records)
    hp=tmp_path/'held.json';hp.write_text(json.dumps(held));rp=tmp_path/'report.json'
    monkeypatch.setattr(sys,'argv',['benchmark','evaluate','--manifest',str(mp),'--scores',str(hp),
                                   '--policy',str(pp),'--output',str(rp)])
    main()
    report=json.loads(rp.read_text())
    assert report['metrics']['accepted_accuracy']==1
    assert report['metrics']['unknown_rejection_rate']==1
    assert report['partition']=='heldout'
    with pytest.raises(FileExistsError):main()


def test_missing_route_or_impossible_development_objective(tmp_path):
    manifest,cache=fixture_data(tmp_path)
    for record in cache['records']:record['candidates'][0]['species']='dog'
    with pytest.raises(ValueError,match='cat requires'):
        develop(cache,manifest,'fixture',rule='min_msp')
    manifest,cache=fixture_data(tmp_path)
    with pytest.raises(ValueError,match='No feasible'):
        develop(cache,manifest,'fixture',rule='min_msp',detector_floor=1,max_known_rejection=0)
