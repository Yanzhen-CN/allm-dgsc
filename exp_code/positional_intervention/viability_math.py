"""Baseline-only selection and dose calibration, followed by paired spatial scoring."""

import ml_dtypes
import numpy as np

from .analyze import require
from .paired_quote import translation_scores
from .position_math import probabilities, relocate_rows


def select_arm(logits, canvas, config, arm, decode):
    low, high = config['lexical']['search_rows']
    require(logits.shape[0] == high-low+1, 'Unexpected selection window')
    p = probabilities(logits)
    opt = config[arm]
    if arm == 'quote':
        pos, token, neighbors = opt['source'], opt['token'], opt['neighbors']
    else:
        candidates = []
        for i in range(len(p)-1):
            support = np.minimum(p[i],p[i+1])
            for t in np.flatnonzero(support >= opt['min_anchor_probability']):
                word = decode(int(t)).strip()
                if word.isascii() and word.isidentifier() and len(word) >= opt['identifier_min_length']:
                    candidates.append((-float(support[t]), i+low, int(t)))
        if not candidates:
            return dict(eligible=False, reason='no adjacent ASCII identifier met baseline support')
        _, pos, token = min(candidates)
        variation = np.var(np.delete(p,[pos-low,pos-low+1],axis=0),axis=0)
        neighbors = []
        for t in np.argsort(-variation,kind='stable'):
            if variation[t] == 0:
                break
            if t == token:
                continue
            piece = decode(int(t))
            if piece and not (piece.strip().startswith('<') and piece.strip().endswith('>')):
                neighbors.append(int(t))
                if len(neighbors) == opt['neighbors']:
                    break
        if len(neighbors) != opt['neighbors']:
            return dict(eligible=False, reason='fewer than three varying local neighbor tokens')
    probs = p[pos-low:pos-low+2,token].tolist()
    eligible = min(probs) >= opt['min_anchor_probability'] and np.isfinite(logits[pos-low:pos-low+2,token]).all()
    return dict(eligible=bool(eligible), reason=None if eligible else 'baseline anchor support below threshold',
                left=pos, right=pos+1, token=token, piece=decode(token), neighbors=neighbors,
                neighbor_pieces=[decode(t) for t in neighbors], probabilities=probs,
                canvas_tokens=list(map(int,canvas[pos:pos+2])), anchor_on_canvas=bool(token in canvas[pos:pos+2]))


def dose_metrics(pair, nominal, policy):
    losses = [x['loss'] for x in pair]
    gains = [x['gain'] for x in pair]
    cross = max(abs(losses[0]-losses[1]), abs(gains[0]-gains[1]))
    imbalance = max(abs(x['loss']-x['gain']) for x in pair)
    target = max(abs(v-nominal) for v in [*losses,*gains])
    between_tol = max(policy['absolute_tolerance_floor'], nominal*policy['between_tolerance_fraction'])
    target_tol = max(policy['absolute_tolerance_floor'], nominal*policy['target_tolerance_fraction'])
    return dict(eligible=min(*losses,*gains)>0 and max(cross,imbalance)<=between_tol and target<=target_tol,
                cross_direction_gap=cross, mass_imbalance=imbalance, max_departure=target,
                between_tolerance=between_tol, target_tolerance=target_tol)


def calibrate(rows, token, stored_dtype, policy):
    """Evaluate only the immediate stored edit. No model calls or follow-up observations."""
    dtype = {'bfloat16':ml_dtypes.bfloat16, 'float32':np.float32}[str(stored_dtype)]
    capacities = [relocate_rows(r,token,1.)[1]['requested_delta'] for r in (rows,rows[::-1])]
    nominal = min(policy['ceiling'],policy['capacity_fraction']*min(capacities))
    if nominal <= 0:
        return dict(eligible=False,reason='no positive common dose',nominal=nominal)
    grids = []
    for ordered, cap in zip((rows,rows[::-1]),capacities):
        before = probabilities(ordered)[:,token]
        grid = []
        for request in np.unique(np.minimum(cap,nominal*np.linspace(policy['grid_min'],policy['grid_max'],policy['grid_size']))):
            fraction = float(request/cap)
            changed, logged = relocate_rows(ordered,token,fraction)
            cast = changed.astype(np.float32).astype(dtype).astype(np.float32)
            after = probabilities(cast)[:,token]
            grid.append(dict(fraction=fraction,request=logged['requested_delta'],
                             loss=float(before[0]-after[0]),gain=float(after[1]-before[1])))
        grids.append(grid)
    best = None
    for i, right in enumerate(grids[0]):
        for j, left in enumerate(grids[1]):
            metrics = dose_metrics([right,left],nominal,policy)
            rank = (not metrics['eligible'],metrics['cross_direction_gap'],metrics['max_departure'],metrics['mass_imbalance'],
                    abs(right['request']-nominal)+abs(left['request']-nominal),i,j)
            if best is None or rank < best[0]:
                best = (rank,metrics,right,left)
    _,metrics,right,left = best
    return dict(**metrics, nominal=nominal, capacities=capacities, right=right, left=left,
                candidate_counts=[len(g) for g in grids],stored_dtype=str(stored_dtype),
                reason=None if metrics['eligible'] else 'no pair met the prespecified stored-dose tolerances')


def paired_spatial(observations, site, config):
    """Score the next prediction using only unedited support in the shifted templates."""
    left = site['left']
    positions = [left+d for d in config['score']['center_offsets']]
    tokens = site['neighbors']
    tolerance = config['score']['tie_tolerance']
    require(len(tokens)==3 and site['token'] not in tokens and all(
        x-k not in (left,left+1) for x in positions for k in (-1,0,1)), 'Invalid neighbor support')
    def matrix(name, offset=0):
        obs = observations[name]
        require(obs['phase']=='next_model_prediction' and obs['completed_step']==config['step']+1,
                'Wrong model prediction')
        by_key = {(r['position'],r['token_id']):r for r in obs['records']}
        selected = [[by_key[x-offset,t] for x in positions] for t in tokens]
        require(all(r['active_at_last_step'] for group in selected for r in group),'Focus inactive at measurement')
        return np.array([[r['probability'] for r in group] for group in selected])
    templates = {k:matrix('baseline',k) for k in (-1,0,1)}
    profiles = {name:matrix(name) for name in ('right','left')}
    scores = {}
    for name, sign in [('right',1),('left',-1)]:
        obs = profiles[name]
        score = translation_scores(obs,templates,sign,tolerance)
        score['tokens'] = {str(t):translation_scores(obs[i:i+1],{k:m[i:i+1] for k,m in templates.items()},sign,tolerance)
                           for i,t in enumerate(tokens)}
        scores[name] = score
    def center(a):
        return a-a.mean(axis=1,keepdims=True)
    odd = center((profiles['right']-profiles['left'])/2)
    shared = center((profiles['right']+profiles['left'])/2-templates[0])
    gradient = center((templates[1]-templates[-1])/2)
    norm = np.linalg.norm(odd)*np.linalg.norm(gradient)
    pool = all(s['intended_wins'] for s in scores.values())
    flipped = [t for t in tokens if all(s['tokens'][str(t)]['intended_wins'] for s in scores.values())]
    return dict(scores=scores,positions=positions,pooled_both=pool,bidirectional_tokens=flipped,
                coherent=pool and len(flipped)>=2,odd_rms=float(np.sqrt(np.mean(odd**2))),
                shared_rms=float(np.sqrt(np.mean(shared**2))),
                odd_gradient_cosine=float(np.sum(odd*gradient)/norm) if norm else None)
