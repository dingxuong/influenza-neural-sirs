"""Fail-closed verifier for checkpoint-only PySR v3 stability artifacts."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import pandas as pd
from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import BetaInterpretationContractError
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr_v3 import ROUTES
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr_v2 import STRAINS
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr_v3_audit import _strict_bool_series
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr_v3 import _sha256

REQUIRED = {'manifest.json','SUCCESS.json','candidate_stability_metrics.csv','candidate_block_metrics.csv','stability_selection_summary.csv'}

def _load(path: Path) -> dict[str,Any]:
    try:
        value=json.loads(path.read_text(encoding='utf-8'))
    except Exception as error:
        raise BetaInterpretationContractError(f'invalid JSON: {path}: {error}') from error
    if not isinstance(value,dict):
        raise BetaInterpretationContractError(f'JSON object required: {path}')
    return value

def verify_stability_artifact(root: str|Path) -> dict[str,Any]:
    root=Path(root).resolve(strict=True)
    missing=sorted(name for name in REQUIRED if not (root/name).is_file())
    if missing: raise BetaInterpretationContractError(f'stability artifact missing files: {missing}')
    manifest=_load(root/'manifest.json'); success=_load(root/'SUCCESS.json')
    if manifest.get('schema')!='hong_kong_beta_pysr/v3_candidate_stability': raise BetaInterpretationContractError('unexpected stability schema')
    if success.get('schema')!='hong_kong_beta_pysr_success/v3_candidate_stability' or success.get('status')!='success': raise BetaInterpretationContractError('stability SUCCESS contract failed')
    if success.get('success_written_last') is not True: raise BetaInterpretationContractError('stability SUCCESS not marked written last')
    if manifest.get('fit_reexecuted') is not False or manifest.get('incidence_used_as_predictor') is not False or manifest.get('future_or_holdout_incidence_allowed') is not False: raise BetaInterpretationContractError('forbidden stability contract flag')
    inventory=success.get('artifact_inventory')
    if not isinstance(inventory,dict) or not inventory: raise BetaInterpretationContractError('missing stability inventory')
    for relative,record in inventory.items():
        path=root/relative
        if not path.is_file() or record.get('sha256')!=_sha256(path) or int(record.get('size_bytes',-1))!=path.stat().st_size: raise BetaInterpretationContractError(f'inventory mismatch: {relative}')
    cand=pd.read_csv(root/'candidate_stability_metrics.csv'); blocks=pd.read_csv(root/'candidate_block_metrics.csv'); sel=pd.read_csv(root/'stability_selection_summary.csv')
    pairs={(r,s) for r in ROUTES for s in STRAINS}
    if set(zip(cand.route,cand.strain))!=pairs: raise BetaInterpretationContractError('candidate stability coverage incomplete')
    if len(cand)!=152: raise BetaInterpretationContractError(f'unexpected candidate count: {len(cand)}')
    if set(zip(blocks.route,blocks.strain,blocks.equation_index)) != set(zip(cand.route,cand.strain,cand.equation_index)): raise BetaInterpretationContractError('block candidate coverage mismatch')
    if (blocks.groupby(['route','strain','equation_index']).size()!=3).any(): raise BetaInterpretationContractError('each candidate must have exactly three blocks')
    expected={(r,s,k) for r in ROUTES for s in STRAINS for k in ('full_best','stable_best','stable_complex')}
    observed={(r.route,r.strain,r.selection) for r in sel.itertuples()}
    if observed!=expected: raise BetaInterpretationContractError('stability selection coverage incomplete')
    _strict_bool_series(sel.available,name='stability_selection_summary.available')
    return {'status':'verified','output_dir':str(root),'candidate_rows':int(len(cand)),'selection_rows':int(len(sel))}
