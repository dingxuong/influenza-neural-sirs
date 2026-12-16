"""Construct the 2014–2019 study inputs from five provider CSVs."""
import argparse
import csv
import datetime as dt
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from refit import inputs, sha, SETTINGS
from SIRS_PINN_v2.data import daily_multiscale as dm


def build(raw):
    blocks = []
    def add(var, frame):
        blocks.append(dm.SourceBlock(var, dm._normalise_source_frame(frame, var), var))
    for var, filename in [('Temp','temp.csv'), ('RH','rh.csv'), ('UV_Index','uv.csv')]:
        add(var, dm._parse_hko_daily_value(raw / filename, var))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / '02_Raw_Influenza'
        folder.mkdir()
        with (raw / 'flux_data.csv').open(encoding='utf-8-sig') as f, (
                folder / 'flu_flux_data_raw.csv').open('w', newline='') as out:
            reader = csv.DictReader(f)
            writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if 2014 <= dt.datetime.strptime(row['To'], '%d/%m/%Y').year <= 2019:
                    writer.writerow(row)
        outcomes = dm.load_hong_kong_outcomes(tmp)
        if len(outcomes) != 313:
            raise ValueError('Expected all 313 weeks, including the first four weeks.')
        lines = (raw / 'air.csv').read_text(encoding='utf-8-sig').splitlines()
        lines[11] = lines[11].replace('DATE,', 'Date,')
        p = Path(tmp) / 'air.csv'
        p.write_text('\n'.join(lines)+'\n', encoding='utf-8')
        frame = pd.read_csv(p, skiprows=11)
        stations = set(frame.iloc[:,1].str.strip().str.upper())
        if stations not in ({'深水埗'}, {'SHAM SHUI PO'}):
            raise ValueError('Use only Sham Shui Po station.')
        air = dm._parse_air_daily(p)
        if len(frame) != 2191 or not pd.DatetimeIndex(air[dm.DATE_COLUMN]).equals(
                pd.date_range('2013-12-29', '2019-12-28')):
            raise ValueError('Request daily means for 29 Dec 2013 through 28 Dec 2019.')
        for var in ('SO2', 'NO2', 'RSP', 'O3'):
            print(var, 'missing days', int(air[var].isna().sum()))
            add(var, air[[dm.DATE_COLUMN, var]])
    result = dm.build_daily_multiscale(outcomes, blocks)
    keys = ('outcome_end', 'model_variable_names', 'model_feature_names',
            'lag_week_summary_features_z', 'incidence_proportion_raw')
    return {k: result.arrays[k] for k in keys}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    arrays = build(args.raw)
    with args.output.open('xb') as out:
        np.savez_compressed(out, **arrays)
    x, y, _, dates = inputs(args.output, 'grid', 4)
    print(len(dates), dates[0], dates[-1])
    for a, key in [(x, 'raw_environment_sha256'), (y, 'target_sha256')]:
        print(key, sha(a), 'exact match:', sha(a) == SETTINGS['input_hashes'][key])
