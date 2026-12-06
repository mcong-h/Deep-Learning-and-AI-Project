"""Apply locked planning rules to fixed held-out scenarios; no model fitting."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .final_scenarios import assign_metadata, baskets, panel_members, SEEDS

SYMBOLS = ('30C', '40C', 'DN_bleach', 'DN_wash', 'hand_wash')
RISK_METHODS = ('raw', 'calibrated', 'prevalence')
COUNT_FIELDS = ('baskets', 'presented', 'loads', 'washed', 'unsafe', 'deferred', 'safe',
                'unsafe_or_deferred', 'unsafe_loads', 'slots', 'operating_cost', 'preference_cost',
                'total_program_cost')
ENDPOINTS = {
    'violation_pct': ('unsafe', 'presented', 100),
    'loads_per_basket': ('loads', 'baskets', 1),
    'loads_per_100': ('loads', 'presented', 100),
    'manual_review_pct': ('deferred', 'presented', 100),
    'safe_completion_pct': ('safe', 'presented', 100),
    'unsafe_or_deferred_pct': ('unsafe_or_deferred', 'presented', 100),
    'violation_pct_washed': ('unsafe', 'washed', 100),
    'unsafe_load_pct': ('unsafe_loads', 'loads', 100),
    'utilization_pct': ('washed', 'slots', 100),
    'modeled_cost_per_100': ('total_program_cost', 'presented', 100),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_garments(table):
    from .garment_planner import Garment
    from .paper_reproduction import MATERIALS

    by_image = defaultdict(dict)
    groups = {}
    with table.open(newline='') as f:
        for r in csv.DictReader(f):
            i, c, group = r['image_id'], r['class_name'], r['allocation_group_id']
            if c in by_image[i] or groups.setdefault(i, group) != group:
                raise ValueError('Duplicate class key or conflicting allocation group')
            by_image[i][c] = r
    if len(by_image) != 809 or any(len(rows) != 49 for rows in by_image.values()):
        raise ValueError('Incomplete test image-class table')
    garments = {}
    for i, rows in by_image.items():
        garments[i] = Garment(garment_id=i, **assign_metadata(i, MATERIALS),
                              raw={c: float(rows[c]['score']) for c in SYMBOLS},
                              calibrated={c: float(rows[c]['selected_score']) for c in SYMBOLS},
                              truth=frozenset(c for c, r in rows.items() if int(r['y'])))
    return garments, groups


def evaluate_plan(garments, plan, capacity):
    from .garment_planner import preference_cost, program_cost, violation_symbols
    from .paper_reproduction import material_compatible
    from itertools import combinations

    items = {g.garment_id: g for g in garments}
    actions = {}
    counts = Counter(baskets=1, presented=len(items), loads=len(plan.loads), slots=len(plan.loads)*capacity)
    for number, load in enumerate(plan.loads, 1):
        ids = load.garment_ids
        members = [items[i] for i in ids]
        assert 0 < len(ids) <= capacity and len({g.color for g in members}) == 1
        assert all(material_compatible(a.material, b.material) for a, b in combinations(members, 2))
        counts['operating_cost'] += program_cost(load.program)
        load_unsafe = False
        for g in members:
            assert g.garment_id not in actions
            breaches = tuple(violation_symbols(g.truth, load.program))
            actions[g.garment_id] = dict(action='wash', load=number, temperature=load.program.temp,
                                         bleach=int(load.program.bleach), violation=int(bool(breaches)),
                                         breached_symbols='|'.join(sorted(breaches)), review_reason='')
            load_unsafe |= bool(breaches)
            counts['washed'] += 1
            counts['unsafe'] += bool(breaches)
            counts['preference_cost'] += preference_cost(g, load.program)
        counts['unsafe_loads'] += load_unsafe
    for i, reason in plan.deferred.items():
        assert i not in actions
        actions[i] = dict(action='review', load='', temperature='', bleach='', violation=0,
                          breached_symbols='', review_reason=reason)
    assert set(actions) == set(items)
    counts['deferred'] = len(plan.deferred)
    counts['safe'] = counts['washed'] - counts['unsafe']
    counts['unsafe_or_deferred'] = counts['unsafe'] + counts['deferred']
    counts['total_program_cost'] = counts['operating_cost'] + counts['preference_cost']
    return {k: counts[k] for k in COUNT_FIELDS}, actions


def run(table, settings, output):
    from .garment_planner import plan_basket, METHODS
    config = json.loads(settings.read_text())
    garments, groups = read_garments(table)
    panels = panel_members(groups)
    cases, decisions, manifest = [], [], []
    for seed in SEEDS:
        for panel, basket, ids in baskets(panels, seed):
            members = [garments[i] for i in ids]
            common = dict(panel=panel, seed=seed, basket=basket)
            for g in members:
                manifest.append(dict(**common, image_id=g.garment_id, allocation_group_id=groups[g.garment_id],
                                     material=g.material, color=g.color, preferred_temp=g.preferred_temp,
                                     prefer_bleach=int(g.prefer_bleach)))
            for method in METHODS:
                grid = config['tolerance_grid'] if method in RISK_METHODS else [config['main_tolerance']]
                for tau in grid:
                    plan = plan_basket(members, method, config, tolerance=tau)
                    count, actions = evaluate_plan(members, plan, 6)
                    if method == 'oracle' and count['unsafe']:
                        raise ValueError('Oracle scheduled an unsafe wash')
                    meta = dict(**common, method=method, tolerance=tau, main=int(tau == config['main_tolerance']))
                    cases.append(dict(**meta, **count))
                    if meta['main']:
                        decisions.extend(dict(**meta, image_id=i, **a) for i, a in actions.items())
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/'planning'
        stage.mkdir()
        write_rows(stage/'scenario_manifest.csv', manifest)
        write_rows(stage/'basket_results.csv', cases)
        write_rows(stage/'main_decisions.csv', decisions)
        info = dict(test_table_sha256=sha(table), frozen_config_sha256=sha(settings), seeds=SEEDS,
                    source_groups=len(set(groups.values())), panel_sizes=[len(b) for b in panels],
                    group_counts=[len({groups[i] for i in b}) for b in panels], distinct_images=len(garments),
                    baskets=len({r['basket'] for r in manifest}), garment_occurrences=len(manifest),
                    main_tolerance=config['main_tolerance'], capacity=6)
        (stage/'scenario_provenance.json').write_text(json.dumps(info, indent=2)+'\n')
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('test-table', 'config', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.test_table, args.config, args.output)
