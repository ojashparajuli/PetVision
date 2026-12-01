"""Small image-level rejection benchmark. Never trains models or changes memberships."""
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.rejection import RULES, acceptance_score, decide, evidence_scores, validate_policy


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_new(path, value):
    path = Path(path)
    parent = path.parent
    probe = parent
    while not probe.exists():
        probe = probe.parent
    encoded = json.dumps(value, indent=2, allow_nan=False).encode('utf-8')
    if shutil.disk_usage(probe).free - len(encoded) < 2 * 2**30:
        raise RuntimeError('Writing would violate the 2 GiB disk reserve')
    parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encoded)


def validate_manifest(manifest):
    if manifest.get('version') != 1 or not isinstance(manifest.get('samples'), list) or not manifest['samples']:
        raise ValueError('Expected nonempty version-1 manifest')
    seen_ids = set()
    ownership = {}
    for row in manifest['samples']:
        required = {'id', 'path', 'sha256', 'pixel_sha256', 'group_id', 'partition',
                    'known', 'species', 'breed', 'category', 'source', 'single_target'}
        if not required <= row.keys():
            raise ValueError(f'Missing manifest fields: {sorted(required-row.keys())}')
        for key in ('id', 'path', 'group_id', 'category', 'source'):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f'Invalid {key}')
        if row['id'] in seen_ids:
            raise ValueError('Duplicate sample ID')
        seen_ids.add(row['id'])
        if row['partition'] not in ('development', 'heldout') or type(row['known']) is not bool:
            raise ValueError('Invalid partition or known flag')
        if row['single_target'] is not True:
            raise ValueError('This focused benchmark requires single-target images; mixed scenes need box annotations')
        if not Path(row['path']).is_absolute():
            raise ValueError('Use absolute paths referencing the original dataset')
        if row['known'] and (row['species'] not in ('cat', 'dog') or not isinstance(row['breed'], str) or not row['breed']):
            raise ValueError('Known samples require verified species and breed labels')
        if not row['known'] and (row['species'] is not None or row['breed'] is not None):
            raise ValueError('Unknown samples must not have invented species/breed truth')
        if row['partition'] == 'heldout' and ('challenge_samples' in row['path'].replace('\\', '/').lower()
                                             or row['source'] == 'presentation_challenge'):
            raise ValueError('Presentation challenges cannot be held-out evidence')
        for key in ('sha256', 'pixel_sha256'):
            h = row[key]
            if not isinstance(h, str) or len(h) != 64 or any(c not in '0123456789abcdef' for c in h):
                raise ValueError(f'Invalid {key}')
        for key in ('sha256', 'pixel_sha256', 'group_id', 'path'):
            value = str(Path(row[key]).resolve()).casefold() if key == 'path' else row[key]
            token = (key, value)
            if token in ownership and ownership[token] != row['partition']:
                raise ValueError(f'Cross-partition {key} overlap')
            ownership[token] = row['partition']
    return manifest


def load_manifest(path):
    return validate_manifest(json.loads(Path(path).read_text(encoding='utf-8')))


def verify_image(row):
    """Checks actual bytes and canonical PIL RGB pixels without writing copies."""
    from PIL import Image
    if digest(row['path']) != row['sha256']:
        raise ValueError(f"Image hash changed: {row['id']}")
    with Image.open(row['path']) as im:
        rgb = im.convert('RGB')
        rgb.load()
    if min(rgb.size) < 8:
        raise ValueError('Benchmark images must be at least 8 pixels per side')
    h = hashlib.sha256(str(rgb.size).encode('ascii') + rgb.tobytes()).hexdigest()
    if h != row['pixel_sha256']:
        raise ValueError(f"Pixel hash changed: {row['id']}")
    return rgb


def validate_cache(cache, manifest, manifest_sha256, partition):
    validate_manifest(manifest)
    if cache.get('version') != 1 or cache.get('partition') != partition:
        raise ValueError('Score cache partition mismatch')
    if cache.get('manifest_sha256') != manifest_sha256 or not cache.get('context'):
        raise ValueError('Missing or mismatched score provenance')
    expected = {r['id'] for r in manifest['samples'] if r['partition'] == partition}
    records = cache.get('records', [])
    if not expected or len(records) != len(expected) or {r['id'] for r in records} != expected:
        raise ValueError('Missing, duplicate or foreign score-cache records')
    for row in records:
        if row.get('state') not in ('scored', 'no_detection', 'execution_error'):
            raise ValueError('Invalid cache state')
        candidates = row.get('candidates', [])
        if row['state'] == 'scored' and not candidates:
            raise ValueError('Scored record has no candidates')
        if row['state'] != 'scored' and candidates:
            raise ValueError('Failed/empty records must not contain scored candidates')
        for candidate in candidates:
            species = candidate.get('species')
            names = cache['context'].get('class_names', {}).get(species, [])
            if species not in ('cat', 'dog') or candidate.get('breed') not in names \
                    or len(candidate.get('logits', [])) != len(names):
                raise ValueError('Invalid candidate class evidence')
            evidence_scores(candidate['logits'], candidate['detector'])
            index = int(np.argmax(candidate['logits']))
            if candidate['breed'] != names[index]:
                raise ValueError('Candidate breed disagrees with logits')
    return cache


def scored_rows(cache, manifest):
    truth = {r['id']: r for r in manifest['samples']}
    result = []
    for record in cache['records']:
        r = dict(truth[record['id']], state=record['state'])
        # Collector stores candidates in fixed detector-confidence/area/box order.
        candidates = [dict(c, scores=evidence_scores(c['logits'], c['detector']))
                      for c in record.get('candidates', [])]
        r['candidates'] = candidates
        if candidates:
            r.update(candidates[0])
            r['correct'] = r['known'] and r['species'] == truth[r['id']]['species'] \
                and r['breed'] == truth[r['id']]['breed']
        result.append(r)
    return result


def ratio(a, b):
    return a / b if b else None


def summarize(rows, policy):
    validate_policy(policy)
    scored = [r for r in rows if r['state'] == 'scored']
    accepted = [r for r in scored if decide(r['scores'], r['species'], policy)['state'] == 'accepted']
    known = [r for r in scored if r['known']]
    unknown = [r for r in scored if not r['known']]
    ak = [r for r in accepted if r['known']]
    au = [r for r in accepted if not r['known']]
    all_unknown = [r for r in rows if not r['known']]
    known_total = sum(r['known'] for r in rows)
    successful_unknown = [r for r in all_unknown if r['state'] != 'execution_error']
    scene_false_accepts = sum(any(decide(c['scores'], c['species'], policy)['state'] == 'accepted'
                                 for c in r['candidates']) for r in successful_unknown)
    aucs = {}
    for species in ('cat', 'dog'):
        subset = [r for r in scored if r['species'] == species]
        y = [not r['known'] for r in subset]
        aucs[species] = {}
        for key in ('detector', 'msp', 'margin', 'entropy', 'energy', 'combined'):
            values = [(-acceptance_score(r['scores'], species, policy) if key == 'combined' else
                       r['scores'][key] * (1 if key in ('entropy', 'energy') else -1)) for r in subset]
            aucs[species][key] = float(roc_auc_score(y, values)) if len(set(y)) == 2 else None
    # Threshold ties enter together. Curve is on scored KNOWN examples, per routed model.
    curves = {}
    for species in ('cat', 'dog'):
        subset = [r for r in known if r['species'] == species]
        values = [acceptance_score(r['scores'], species, policy) for r in subset]
        curve = [{'threshold': None, 'coverage': 0.0, 'accepted': 0, 'accuracy': None, 'risk': None}]
        for threshold in sorted(set(values), reverse=True):
            selected = [r for r, v in zip(subset, values) if v >= threshold]
            acc = sum(r['correct'] for r in selected) / len(selected)
            curve.append(dict(threshold=threshold, coverage=len(selected)/len(subset),
                              accepted=len(selected), accuracy=acc, risk=1-acc))
        curves[species] = curve
    errors = sum(r['state'] == 'execution_error' for r in rows)
    return dict(valid=errors == 0, counts=dict(total=len(rows), scored=len(scored), known_total=known_total,
                unknown_total=len(all_unknown), known_scored=len(known), unknown_scored=len(unknown),
                accepted=len(accepted), accepted_known=len(ak), accepted_unknown=len(au),
                execution_error=errors, no_detection=sum(r['state']=='no_detection' for r in rows)),
        unknown_rejection_rate=ratio(len(unknown)-len(au), len(unknown)),
        known_false_rejection_rate=ratio(len(known)-len(ak), len(known)),
        coverage=ratio(len(accepted), len(rows)), scored_coverage=ratio(len(accepted),len(scored)),
        known_coverage=ratio(len(ak),known_total), unknown_coverage=ratio(len(au),len(all_unknown)),
        accepted_accuracy=ratio(sum(r['correct'] for r in ak),len(ak)),
        accepted_mixture_accuracy=ratio(sum(r['correct'] for r in ak),len(accepted)),
        unknown_scene_false_acceptance_rate=ratio(scene_false_accepts,len(successful_unknown)),
        unknown_scene_false_accepts=scene_false_accepts,
        unknown_scene_denominator=len(successful_unknown),
        auroc_unknown_positive_by_route=aucs, risk_coverage_known_scored_by_route=curves)


def develop(cache, manifest, manifest_sha256, *, rule, max_known_rejection=0.05, detector_floor=None):
    # Reject held-out caches BEFORE inspecting any numerical scores.
    validate_cache(cache, manifest, manifest_sha256, 'development')
    if rule not in RULES or isinstance(max_known_rejection, bool) or not 0 <= max_known_rejection <= 1:
        raise ValueError('Invalid development objective')
    if detector_floor is not None and (not math.isfinite(detector_floor) or not 0 <= detector_floor <= 1):
        raise ValueError('Invalid detector floor')
    rows = scored_rows(cache, manifest)
    if any(r['state'] == 'execution_error' for r in rows):
        raise ValueError('Cannot select thresholds from a failed collection')
    policy = {'version': 1, 'species': {}, 'context': cache['context'],
              'manifest_sha256': manifest_sha256, 'development_partition': 'development',
              'selection': {'rule': rule, 'detector_floor': detector_floor,
                            'max_known_rejection': max_known_rejection}, 'development_counts': {}}
    key, direction = RULES[rule]
    for species in ('cat', 'dog'):
        subset = [r for r in rows if r['state']=='scored' and r['species']==species]
        known = [r for r in subset if r['known']]
        unknown = [r for r in subset if not r['known']]
        if not known or not unknown:
            raise ValueError(f'{species} requires scored known AND unknown development examples')
        best = None
        thresholds = {r['scores'][key] for r in subset}
        strict_endpoint = float(np.nextafter(max(thresholds) if direction == 1 else min(thresholds),
                                            math.inf if direction == 1 else -math.inf))
        if math.isfinite(strict_endpoint) and (key == 'energy' or 0 <= strict_endpoint <= 1):
            thresholds.add(strict_endpoint)
        for threshold in sorted(thresholds):
            rules = {rule: threshold}
            if detector_floor is not None:
                rules['min_detector'] = max(rules.get('min_detector', 0), detector_floor)
            trial = {'version': 1, 'species': {'cat': rules, 'dog': rules}}
            k_reject = sum(decide(r['scores'], species, trial)['state']=='rejected' for r in known)
            u_reject = sum(decide(r['scores'], species, trial)['state']=='rejected' for r in unknown)
            if k_reject/len(known) > max_known_rejection:
                continue
            # Maximize unknown rejection, then known retention, then less strict threshold.
            rank = (u_reject, -k_reject, -direction*threshold)
            if best is None or rank > best[0]:
                best = (rank, rules)
        if best is None:
            raise ValueError(f'No feasible {species} threshold; do not silently relax the objective')
        policy['species'][species] = best[1]
        policy['development_counts'][species] = {'known':len(known), 'unknown':len(unknown)}
    return validate_policy(policy)


def evaluate(cache, manifest, manifest_sha256, policy):
    validate_cache(cache, manifest, manifest_sha256, 'heldout')
    validate_policy(policy)
    if policy.get('development_partition') != 'development' or policy.get('context') != cache['context'] \
            or policy.get('manifest_sha256') != manifest_sha256:
        raise ValueError('Policy/collection lineage mismatch; freeze one manifest before development')
    rows = scored_rows(cache,manifest)
    return {'metrics': summarize(rows,policy), 'by_category': {
        category:summarize([r for r in rows if r['category']==category],policy)
        for category in sorted({r['category'] for r in rows})},
        'policy':policy, 'partition':'heldout', 'manifest_sha256':manifest_sha256,
        'warning':'Previously inspected challenges are development only. Curves are descriptive, not threshold selection. Image-level labels do not establish localization correctness.'}
