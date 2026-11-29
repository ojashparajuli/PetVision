"""Opt-in abstention; scores are evidence, not calibrated correctness probabilities."""
import math
import numpy as np

RULES = {
    'min_detector': ('detector', 1), 'min_msp': ('msp', 1),
    'min_margin': ('margin', 1), 'max_entropy': ('entropy', -1),
    'max_energy': ('energy', -1),
}


def classifier_scores(logits):
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError('Expected >=2 finite logits in a one-dimensional vector')
    # Shift before exponentiating. Underflow of negligible probabilities is safe.
    with np.errstate(over='ignore', under='ignore'):
        shifted = z - z.max()
        weights = np.exp(shifted)
    log_sum = math.log(float(weights.sum()))
    p = weights / weights.sum()
    positive = p > 0
    entropy = -float(np.sum(p[positive] * np.log(p[positive]))) / math.log(len(z))
    top = np.sort(p)[-2:]
    energy = -float(z.max() + log_sum)  # -logsumexp(z), T=1
    if not math.isfinite(energy):
        raise ValueError('Energy is outside the finite numeric range')
    return {'msp': float(top[-1]), 'margin': float(top[-1] - top[-2]),
            'entropy': min(1.0, max(0.0, entropy)), 'energy': energy}


def evidence_scores(logits, detection_confidence):
    if isinstance(detection_confidence, bool) or not isinstance(detection_confidence, (int, float)) \
            or not math.isfinite(detection_confidence) or not 0 <= detection_confidence <= 1:
        raise ValueError('Detector confidence must be finite and in [0,1]')
    return {'detector': float(detection_confidence), **classifier_scores(logits)}


def validate_policy(policy):
    if not isinstance(policy, dict) or policy.get('version') != 1 \
            or set(policy.get('species', {})) != {'cat', 'dog'}:
        raise ValueError('Policy version 1 requires separate cat and dog rules')
    for species, rules in policy['species'].items():
        if not isinstance(rules, dict) or not rules or set(rules) - RULES.keys():
            raise ValueError(f'Invalid or empty {species} rules')
        for key, value in rules.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Thresholds must be finite numbers')
            if key != 'max_energy' and not 0 <= value <= 1:
                raise ValueError('Probability/entropy thresholds must be in [0,1]')
    return policy


def decide(scores, species, policy):
    validate_policy(policy)
    if species not in policy['species']:
        raise ValueError('Unknown routed species')
    reasons = []
    for rule, threshold in policy['species'][species].items():
        key, direction = RULES[rule]
        value = scores[key]
        if not math.isfinite(value):
            raise ValueError('Nonfinite evidence score')
        if direction * value < direction * threshold:
            reasons.append(rule)
    return {'state': 'rejected' if reasons else 'accepted', 'rejection_reasons': sorted(reasons)}


def acceptance_score(scores, species, policy):
    """Minimum signed rule slack; >=0 exactly matches acceptance. Not a probability."""
    validate_policy(policy)
    return min(direction * (scores[key] - threshold)
               for rule, threshold in policy['species'][species].items()
               for key, direction in [RULES[rule]])
