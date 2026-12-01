"""Synthetic cat fixtures; no model inference or real performance measurements."""
import csv
import json
import cv2
import numpy as np
import pytest

from src.breed_classifier import file_sha256
from src.evaluation.dataset_manifest import import_cat_splits, validate_manifest, ManifestError
from src.evaluation.protocols import CAT_DISJOINT, STRICT, OFFICIAL, DISJOINT, derive_protocol, fingerprint, select_pilot


def fixture(tmp_path, *, historical_split="train", tiny_test=False, corrupt=False):
    names={"cat":["Alpha","Beta","Gamma"]}
    specs=[("tiny",historical_split,1,1), ("train","train",12,2),
           ("traincopy","train",12,2), ("validation","validation",12,3),
           ("overlap","test",12,2), ("clean","test",12,4)]
    if tiny_test:specs.append(("tinytest","test",1,1))
    files={}; counts={}; rows=[]
    for name,split,size,value in specs:
        path=tmp_path/(name+".png")
        # Different PNG encodings create byte-distinct, pixel-identical files.
        cv2.imwrite(str(path),np.full((size,size,3),value,np.uint8),
                    [cv2.IMWRITE_PNG_COMPRESSION,9 if name in ("overlap","traincopy") else 0])
        if corrupt and name=="tiny":path.write_bytes(b"not an image")
        rows.append(dict(image_id=name,path=path.name,species="cat",breed="Alpha",sha256=file_sha256(path),split=split))
    for split in ("train","validation","test"):
        selected=[r for r in rows if r['split']==split];counts[split]=len(selected)
        p=tmp_path/(split+".csv");files[split]=p
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(selected)
    authority=tmp_path/'authority.json'
    authority.write_text(json.dumps(dict(dataset_id='synthetic',dataset_version='fixture',membership_authority='',checkpoint_sha256=['a'*64],expected_counts=counts)))
    meta,rows=import_cat_splits(tmp_path,files,authority)
    doc=dict(schema_version=1,approval_state='draft',protocol=CAT_DISJOINT,datasets={'cat':meta},images=rows)
    p=tmp_path/'manifest.json';p.write_text(json.dumps(doc))
    return p,doc,names


@pytest.mark.parametrize('historical_split',['train','validation'])
def test_historical_dimensions_preserved_and_cross_pixel_overlap_excluded(tmp_path,historical_split):
    p,doc,names=fixture(tmp_path,historical_split=historical_split)
    selected,audit=validate_manifest(p,names,draft=True)
    assert [r['image_id'] for r in selected]==['clean']
    assert audit['total_images_checked']==6
    assert audit['dimension_violations'][0]['split']==historical_split
    assert audit['dimension_violations'][0]['role']=='historical_quality'
    assert audit['protocol_audit']['excluded_unique_images']==1
    assert audit['protocol_audit']['test_decisions'][1]['exclusion_reasons']==['content_in_training_pool']
    assert len(audit['protocol_audit']['duplicate_groups'][0]['members'])==3
    with pytest.raises(ManifestError,match='Draft manifest'):validate_manifest(p,names)
    with pytest.raises(ManifestError,match='cannot authorize checkpoints'):validate_manifest(p,names,{'cat':'a'*64},draft=True)


def test_small_test_excluded_without_removing_historical_content(tmp_path):
    p,_,names=fixture(tmp_path,tiny_test=True)
    selected,audit=validate_manifest(p,names,draft=True)
    assert [r['image_id'] for r in selected]==['clean']
    d=next(r for r in audit['protocol_audit']['test_decisions'] if r['image_id']=='tinytest')
    assert set(d['exclusion_reasons'])=={'test_dimension_violation','content_in_training_pool'}
    assert audit['protocol_audit']['excluded_unique_images']==2


@pytest.mark.parametrize('protocol',[STRICT,OFFICIAL,DISJOINT])
def test_cat_exception_does_not_change_other_protocols(tmp_path,protocol):
    p,doc,names=fixture(tmp_path);doc['protocol']=protocol;p.write_text(json.dumps(doc))
    with pytest.raises(ManifestError,match='too-small|restricted'):validate_manifest(p,names,draft=True)


def test_undecodable_historical_image_still_rejected(tmp_path):
    p,_,names=fixture(tmp_path,corrupt=True)
    with pytest.raises(ManifestError,match='Undecodable'):validate_manifest(p,names,draft=True)


@pytest.mark.parametrize('change',['mixed','dog','format','hash','membership'])
def test_protocol_and_evidence_isolation(tmp_path,change):
    p,doc,names=fixture(tmp_path)
    if change=='mixed':doc['datasets']['dog']=doc['datasets']['cat']
    elif change=='dog':doc['datasets']={'dog':doc['datasets']['cat']}
    elif change=='format':doc['datasets']['cat']['source_format']='stanford_mat'
    elif change=='hash':doc['images'][0]['sha256']='b'*64
    else:doc['images'][-1]['breed']='Beta'
    p.write_text(json.dumps(doc))
    with pytest.raises(ManifestError,match='restricted|hash mismatch|authoritative split'):validate_manifest(p,names,draft=True)


def catrow(i,breed='Alpha',pixels=None,size=12):
    return dict(image_id=i,path=i+'.png',species='cat',breed=breed,split='test',sha256=i,pixel_sha256=pixels or i,shape=[size,size,3])


def test_groups_conflicts_representatives_and_fingerprints():
    rows=[catrow('z',pixels='same'),catrow('a',pixels='same'),catrow('b',pixels='same'),
          catrow('c',pixels='conflict'),catrow('d',breed='Beta',pixels='conflict'),catrow('tiny',size=1),catrow('clean')]
    chosen,audit=derive_protocol(rows,CAT_DISJOINT)
    assert [r['image_id'] for r in chosen]==['a','clean']
    assert audit['excluded_unique_images']==5
    assert derive_protocol(rows[::-1],CAT_DISJOINT)==(chosen,audit)
    assert fingerprint(chosen)==audit['eligible_fingerprint']
    assert fingerprint([dict(r,sha256='changed') for r in chosen])!=fingerprint(chosen)
    with pytest.raises(ValueError,match='restricted'):derive_protocol([dict(rows[0],species='dog')],CAT_DISJOINT)


def test_cat_pilot_fingerprints_bind_full_pool_and_selection():
    rows=[catrow(str(i),breed=['Alpha','Beta','Gamma'][i//5]) for i in range(15)]
    chosen=select_pilot(rows,42)
    assert len(chosen)==6 and chosen==select_pilot(rows[::-1],42)
    omitted=next(r for r in rows if r not in chosen)
    changed=[dict(r,pixel_sha256='different') if r is omitted else r for r in rows]
    assert fingerprint(changed)!=fingerprint(rows)
    assert fingerprint(select_pilot(changed,42))==fingerprint(chosen)


def test_original_runtime_csvs_preserve_source_binding_and_check_labels(tmp_path):
    p,doc,names=fixture(tmp_path)
    metadata=doc['datasets']['cat'];roles=metadata['source_roles']
    from pathlib import Path
    for split in ('train','validation','test'):
        selected=[r for r in doc['images'] if r['split']==split]
        # Runtime filenames start with their original breed directory.
        for r in selected:
            old=tmp_path/r['path'];folder=tmp_path/r['breed'];folder.mkdir(exist_ok=True)
            old.rename(folder/old.name);r['path']=r['breed']+'/'+old.name
        with Path(roles[split]).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['image_id','filename','label','breed','sha256']);w.writeheader()
            w.writerows(dict(image_id=r['image_id'],filename=r['path'],label=0,breed=r['breed'],sha256=r['sha256']) for r in selected)
    files={s:roles[s] for s in ('train','validation','test')}
    with pytest.raises(ManifestError,match='ordered class mapping'):import_cat_splits(tmp_path,files,roles['metadata'])
    meta,rows=import_cat_splits(tmp_path,files,roles['metadata'],names['cat'])
    doc.update(datasets={'cat':meta},images=rows);p.write_text(json.dumps(doc))
    assert len(validate_manifest(p,names,draft=True)[0])==1
    source=Path(files['test']);source.write_text(source.read_text().replace(',0,Alpha,',',1,Alpha,'))
    with pytest.raises(ManifestError,match='ordered mapping'):import_cat_splits(tmp_path,files,roles['metadata'],names['cat'])
    with pytest.raises(ManifestError,match='Changed provenance'):validate_manifest(p,names,draft=True)
