"""Reconstruct the matched sensitivity fits using the repository trainer."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
from SIRS_PINN_v2.scripts import run_hong_kong_weather_capacity_controls as api
from SIRS_PINN_v2.training import multiple_shooting_aux as aux

SETTINGS = json.loads((HERE / 'refit.json').read_text())
TYPES = ('H1', 'H3', 'B')


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def inputs(path, design, length):
    with np.load(path, allow_pickle=False) as a:
        ix = (a['outcome_end'] >= '2014-02-01') & (a['outcome_end'] <= '2019-12-28')
        dates = a['outcome_end'][ix]
        keys = list(a['model_feature_names'])
        columns = [keys.index(k + '_mean') for k in a['model_variable_names']]
        x = np.ascontiguousarray(a['lag_week_summary_features_z'][ix][:, :, columns])
        y = np.ascontiguousarray(a['incidence_proportion_raw'][ix])
    cal = np.loadtxt(HERE / 'calendar.csv', delimiter=',', skiprows=1)
    if len(dates) != 309 or not np.allclose(api.core._annual_calendar_basis(dates), cal, atol=1e-14, rtol=0):
        raise ValueError('Expected 309 consecutive Saturday outcomes beginning on 2014-02-01.')
    if sha(cal) != SETTINGS['calendar_sha256']:
        raise ValueError('Calendar constants changed.')
    if sha(x) != SETTINGS['input_hashes']['raw_environment_sha256'] or sha(y) != SETTINGS['input_hashes']['target_sha256']:
        print('WARNING: numerical inputs differ from the archived run.', file=sys.stderr)
    if not np.array_equal(x[:-1, 1:], x[1:, :-1]):
        raise ValueError('Consecutive histories must share three weeks.')
    if design == 'grid':
        return x, y, cal, dates
    if design == 'short':
        return np.ascontiguousarray(x[:, -length:]), y, cal, dates
    stream = np.concatenate((x[0], x[1:, -1]))
    windows = np.stack([stream[i+8-length:i+8] for i in range(305)])
    return windows, y[4:].copy(), cal[4:].copy(), dates[4:]


def build(case, seed, arm, x, cal):
    with (HERE / 'results/grid.csv').open() as f:
        row = next(r for r in csv.DictReader(f) if int(r['cell']) == case)
    par = dict(SETTINGS['arms']['EC'.index(arm)], seed=seed, rho=float(row['rho']),
               gamma=1/int(row['d_days']), omega=1/int(row['w_days']))
    cfg = api.WeatherControlConfig(**par).validate()
    torch.manual_seed(seed)
    model = api._build_model(dict(_calendar_basis=cal, input_shape=x.shape), cfg)
    return cfg, model


def run(args):
    x, y, cal, dates = inputs(args.inputs, args.design, args.length)
    cfg, model = build(args.cell, args.seed, args.arm, x, cal)
    init = api.core._initial_state_from_first_observation(y, rho=cfg.rho, gamma=cfg.gamma)
    train = api.MultipleShootingReconstructionConfig(
        epochs=args.epochs, learning_rate=cfg.learning_rate, hidden_dim=cfg.hidden_dim,
        num_heads=cfg.num_heads, attention_dropout=cfg.attention_dropout, gamma=cfg.gamma,
        omega=cfg.omega, dynamics_variant='independent_sirs', competition_kappa=0.0,
        rho=cfg.rho, segment_weeks=cfg.segment_weeks, continuity_weight=cfg.continuity_weight,
        beta_smoothness_weight=cfg.beta_smoothness_weight, optimization_seed=cfg.seed,
        beta_output_contract=api.BETA_OUTPUT_CONTRACT_RAW_LOGIT, patience=cfg.patience)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(cell=args.cell, arm=args.arm, design=args.design, length=args.length,
                seed=args.seed, epochs=args.epochs, torch=str(torch.__version__),
                parameters=api._parameter_count(model), x=sha(x), y=sha(y), calendar=sha(cal),
                config=asdict(cfg), training=asdict(train))
    (out / 'run.json').write_text(json.dumps(meta, indent=2))
    def report(event):
        if event['epoch'] == 1 or event['epoch'] % 100 == 0:
            print(event['epoch'], event['history']['loss_reconstruction'], flush=True)
    original = aux.segment_boundaries
    if args.design == 'aligned':
        bounds = tuple((max(0, i-4), j-4) for i, j in original(309, 26))
        aux.segment_boundaries = lambda n_weeks, segment_weeks: bounds
    try:
        result = api.train_multiple_shooting_reconstruction(
            x, y, init, beta_net=model, config=train, device='cpu', verbose=False,
            epoch_callback=report)
        metrics = api.core._metrics(y, result.incidence.numpy(), result)
    finally:
        aux.segment_boundaries = original
    torch.save(result.model.state_dict(), out / 'model.pt')
    np.savez_compressed(out / 'fit.npz', dates=dates, fitted=result.incidence.numpy(),
                        beta=result.betas.numpy())
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(metrics['best_epoch'], [metrics['per_strain'][t]['r2'] for t in TYPES])


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--design', choices=['grid', 'reset', 'short', 'aligned'], default='grid')
    p.add_argument('--length', type=int, default=4)
    p.add_argument('--cell', type=int, default=1, choices=range(1, 64))
    p.add_argument('--seed', type=int, choices=range(5), default=0)
    p.add_argument('--arm', choices=['E', 'C'], required=True)
    p.add_argument('--epochs', type=int, default=1200)
    args = p.parse_args()
    lengths = dict(grid=[4], reset=[2, 4, 6, 8], short=[2, 3, 4], aligned=[4])
    if args.length not in lengths[args.design] or (args.design != 'grid' and args.cell != 1):
        p.error('Choose a valid design, length and reference setting.')
    run(args)
