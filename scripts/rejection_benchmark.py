"""Explicit validate/collect/develop/evaluate commands; importing never loads models."""
import argparse
import importlib.metadata
import json
import shutil
from pathlib import Path

from src.evaluation.rejection_benchmark import (
    digest, load_manifest, verify_image, write_new, develop, evaluate,
)


def collect(manifest, manifest_hash, partition, model_root, *, adaptive, device):
    # This function is the ONLY operation here that performs model inference.
    from src.breed_classifier import ResNetBreedClassifier
    from src.detection.yolo_detector import YOLODetector
    from src.petvision_pipeline import PetVisionPipeline
    from src.preprocessing.adaptive_enhancer import EnhancementThresholds
    from dataclasses import asdict

    root = Path(model_root).resolve()
    source_rows = [r for r in manifest['samples'] if r['partition']==partition]
    if not source_rows:
        raise ValueError('Empty collection partition')
    # Verify every selected input before loading any model.
    for row in source_rows:
        verify_image(row)
    classifiers = {species: ResNetBreedClassifier(root/folder/'best_model.pth',
                    root/folder/'class_names.json', root/folder/'model_config.json', device=device)
                   for species,folder in [('cat','cats'),('dog','dogs')]}
    for row in source_rows:
        if row['known'] and row['breed'] not in classifiers[row['species']].class_names:
            raise ValueError('Known breed is not in the checkpoint mapping')
    detector = YOLODetector(root/'yolo11n.pt', confidence=0.25, device=device)
    # Evidence collection passes every scored candidate; no deployment threshold is fitted here.
    pass_through = {'version':1, 'species':{'cat':{'min_msp':0.0}, 'dog':{'min_msp':0.0}}}
    pipeline = PetVisionPipeline(detector=detector, classifiers=classifiers,
                                 rejection_policy=pass_through, adaptive_enhancement=adaptive)
    context = {'models':{s:c.metadata['sha256'] for s,c in classifiers.items()},
               'class_names':{s:c.class_names for s,c in classifiers.items()},
               'preprocessing':{s:c.config for s,c in classifiers.items()},
               'detector_sha256':digest(root/'yolo11n.pt'), 'detector_confidence':0.25,
               'detector_settings':detector.settings, 'adaptive':adaptive,
               'enhancement_thresholds':asdict(EnhancementThresholds()), 'device':device,
               'versions':{p:importlib.metadata.version(p) for p in ('torch','torchvision','ultralytics','numpy','Pillow')},
               'score_definition':'v1: normalized natural entropy; energy=-logsumexp(logits), T=1',
               'selection':'confidence desc, area desc, xyxy asc, species asc',
               'code_sha256':{p:digest(Path(__file__).resolve().parents[1]/p) for p in
                   ('src/rejection.py','src/breed_classifier.py','src/petvision_pipeline.py',
                    'src/detection/yolo_detector.py','src/preprocessing/adaptive_enhancer.py',
                    'src/evaluation/rejection_benchmark.py','scripts/rejection_benchmark.py')}}
    records = []
    for row in sorted(source_rows,key=lambda r:r['id']):
        if shutil.disk_usage(root).free < 2*2**30:
            raise RuntimeError('Disk reserve reached')
        record = {'id':row['id'], 'state':'execution_error', 'candidates':[]}
        try:
            result = pipeline.predict(verify_image(row), measure_quality=False)
            if result['state']=='execution_error':
                record['error'] = result.get('execution_error', 'Classifier execution error')
                record['errors'] = [d.get('classification_error') for d in result['detections']
                                    if d.get('classification_error')]
            else:
                detections = sorted(result['detections'],key=lambda d:(-d['detection_confidence'],
                    -(d['bbox'][2]-d['bbox'][0])*(d['bbox'][3]-d['bbox'][1]),tuple(d['bbox']),d['species']))
                record.update(state='scored' if detections else 'no_detection', candidates=[
                    {'species':d['species'], 'breed':d['candidate_breed_predictions'][0]['breed'],
                     'detector':d['detection_confidence'], 'bbox':d['bbox'],
                     'logits':d['evidence']['logits']} for d in detections])
        except Exception as exc:
            record['error'] = str(exc)
        records.append(record)
    return {'version':1, 'manifest_sha256':manifest_hash, 'partition':partition,
            'context':context, 'records':records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['validate','collect','develop','evaluate'])
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--output')
    parser.add_argument('--scores')
    parser.add_argument('--policy')
    parser.add_argument('--partition',choices=['development','heldout'])
    parser.add_argument('--model-root',help='Shared original PetVision/models; no copying')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--adaptive',action='store_true')
    parser.add_argument('--rule',choices=['min_detector','min_msp','min_margin','max_entropy','max_energy'])
    parser.add_argument('--max-known-rejection',type=float,default=0.05)
    parser.add_argument('--detector-floor',type=float)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    manifest_hash = digest(args.manifest)
    if args.operation=='validate':
        for row in manifest['samples']:
            verify_image(row)
        print(f"Validated {len(manifest['samples'])} original image references; no inference")
        return
    if not args.output:
        parser.error('--output is required')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    probe = output.parent
    while not probe.exists():
        probe = probe.parent
    if shutil.disk_usage(probe).free < 2*2**30 + 128*2**20:
        raise RuntimeError('Need 2 GiB reserve plus 128 MiB working allowance')
    if args.operation=='collect':
        if not args.partition or not args.model_root:
            parser.error('collect requires --partition and --model-root')
        result = collect(manifest,manifest_hash,args.partition,args.model_root,
                         adaptive=args.adaptive,device=args.device)
    else:
        if not args.scores:
            parser.error('--scores is required')
        cache = json.loads(Path(args.scores).read_text(encoding='utf-8'))
        if args.operation=='develop':
            if not args.rule:
                parser.error('develop requires a predeclared --rule')
            result = develop(cache,manifest,manifest_hash,rule=args.rule,
                             max_known_rejection=args.max_known_rejection,detector_floor=args.detector_floor)
            result['development_cache_sha256'] = digest(args.scores)
        else:
            if not args.policy:
                parser.error('evaluate requires --policy')
            policy = json.loads(Path(args.policy).read_text(encoding='utf-8'))
            result = evaluate(cache,manifest,manifest_hash,policy)
            result.update(policy_sha256=digest(args.policy),score_cache_sha256=digest(args.scores))
    write_new(output,result)
    print(f'Wrote {output}')


if __name__=='__main__':
    main()
