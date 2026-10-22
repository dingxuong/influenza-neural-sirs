"""Build an immutable integrated Hong Kong real-data evidence package.

Consumes validated reconstruction, attribution and PySR artifacts only. It does
not retrain a model or rerun symbolic regression. All interpretation remains
association/surrogate evidence, never causal or forecasting evidence.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from SIRS_PINN_v2.analysis.hong_kong_beta_pysr_v2_audit import verify_pysr_v2_artifact
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr_v3_audit import verify_pysr_v3_artifact
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr_v3_stability_audit import verify_stability_artifact
from SIRS_PINN_v2.analysis.hong_kong_reconstruction_diagnostics import verify_reconstruction_diagnostics

STRAINS = ("H1", "H3", "B")
LAGS = (4, 3, 2, 1)
FEATURES = ("Temp_mean", "AH_mean", "SO2_mean", "NO2_mean", "RSP_mean", "O3_mean", "UV_Index_mean")
COLORS = {"H1":"#4C78A8", "H3":"#E45756", "B":"#54A24B"}
ROUTE_COLORS = {"weather_eta":"#777777", "calendar_eta":"#4C78A8"}
FIG_WIDTH_MM = 183.0
SINGLE_COLUMN_WIDTH_MM = 89.0
mpl.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","Helvetica","DejaVu Sans","sans-serif"], "svg.fonttype":"none", "pdf.fonttype":42, "font.size":7, "axes.spines.right":False, "axes.spines.top":False, "axes.linewidth":.8, "legend.frameon":False})

class IntegratedResultsError(RuntimeError): pass

def _json(path: Path) -> dict[str, Any]:
    try: value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e: raise IntegratedResultsError(f"cannot read {path}: {e}") from e
    if not isinstance(value, dict): raise IntegratedResultsError(f"expected JSON object: {path}")
    return value

def _csv(path: Path, required: tuple[str,...]) -> pd.DataFrame:
    try: value = pd.read_csv(path)
    except Exception as e: raise IntegratedResultsError(f"cannot read {path}: {e}") from e
    missing = set(required)-set(value.columns)
    if missing or value.empty: raise IntegratedResultsError(f"invalid CSV {path.name}; missing={sorted(missing)} empty={value.empty}")
    return value

def _hash(path: Path) -> str:
    h=sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()

def _panel(ax: plt.Axes, name: str) -> None:
    ax.text(-.12, 1.05, name, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")

def _save(fig: plt.Figure, root: Path, name: str) -> list[str]:
    """Export editable vectors plus 600-dpi archival raster derivatives."""
    names = [f"{name}{suffix}" for suffix in (".svg", ".pdf", ".tiff", ".png")]
    fig.savefig(root / names[0], bbox_inches="tight")
    fig.savefig(root / names[1], bbox_inches="tight")
    fig.savefig(root / names[2], dpi=600, bbox_inches="tight")
    fig.savefig(root / names[3], dpi=600, bbox_inches="tight")
    plt.close(fig)
    return names

def _check_success(root: Path, schema: str, run: Path) -> dict[str,Any]:
    m,s=_json(root/"manifest.json"),_json(root/"SUCCESS.json")
    if m.get("schema")!=schema or s.get("status")!="success" or s.get("success_written_last") is not True: raise IntegratedResultsError(f"failed artifact contract: {root}")
    if m.get("incidence_used_as_predictor") is not False or m.get("forecast_claim_authorized",False) is not False or m.get("causal_claim_authorized",False) is not False: raise IntegratedResultsError(f"claim boundary failed: {root}")
    if Path(str(m.get("source_run"))).resolve()!=run: raise IntegratedResultsError(f"source run mismatch: {root}")
    return m

def _load(run: Path, diag: Path, attr: Path, shap: Path, iaudit: Path, v2: Path, v3: Path, stability: Path) -> dict[str,Any]:
    run,diag,attr,shap,iaudit,v2,v3,stability=(x.resolve(strict=True) for x in (run,diag,attr,shap,iaudit,v2,v3,stability))
    verified=verify_reconstruction_diagnostics(diag)
    if Path(str(verified["source_run"])).resolve()!=run: raise IntegratedResultsError("diagnostic source mismatch")
    metrics=_json(run/"reconstruction_metrics.json")
    if metrics.get("reconstruction_physics_gate",{}).get("passed") is not True or metrics.get("single_shooting_physics_gate",{}).get("passed") is not True: raise IntegratedResultsError("Hard-RK4 physics-gate failure")
    am=_check_success(attr,"hong_kong_beta_weather_attribution/v1",run); sm=_check_success(shap,"hong_kong_beta_weather_shap_extended/v1",run)
    if am.get("source_handoff_sha256")!=sm.get("source_handoff_sha256"): raise IntegratedResultsError("IG/SHAP handoff mismatch")
    aim,ais=_json(iaudit/"audit_summary.json"),_json(iaudit/"SUCCESS.json")
    if aim.get("schema")!="hong_kong_beta_interpretation_audit/v2" or ais.get("status")!="success" or aim.get("incidence_used_as_predictor") is not False: raise IntegratedResultsError("IG/SHAP audit failure")
    audits={"reconstruction":verified,"pysr_v2":verify_pysr_v2_artifact(v2),"pysr_v3":verify_pysr_v3_artifact(v3),"stability":verify_stability_artifact(stability)}
    tr=_csv(run/"trajectory.csv",("date",)+tuple(f"{a}_{s}" for a in ("observed","fitted","beta") for s in STRAINS))
    dates=pd.to_datetime(tr.date,errors="raise").to_numpy(dtype="datetime64[D]")
    if len(tr)!=309 or not np.all(np.diff(dates).astype("timedelta64[D]").astype(int)==7): raise IntegratedResultsError("expected locked 309-week weekly series")
    return {"run":run,"diag":_json(diag/"reconstruction_diagnostics.json"),"metrics":metrics,"tr":tr,"dates":dates,"att":_csv(attr/"attention_summary.csv",("strain","lag_week","mean_attention")),"rank":_csv(shap/"global_ranking.csv",("strain","label","global_share")),"agree":_csv(iaudit/"global_method_consistency.csv",("strain","spearman_abs_attribution","top5_overlap_fraction","ig_peak_lag","shap_peak_lag")),"v2":_csv(v2/"best_equations.csv",("route","strain","r2_full","complexity","equation")),"stable":_csv(stability/"stability_selection_summary.csv",("route","strain","selection","available","r2_full","complexity","block_r2_min","equation")),"sources":{"run":str(run),"diagnostic":str(diag),"attribution":str(attr),"shap_extended":str(shap),"interpretation_audit":str(iaudit),"pysr_v2":str(v2),"pysr_v3":str(v3),"stability":str(stability)},"audits":audits}

def _fig_reconstruction(d: dict[str,Any], out: Path, strain: str) -> list[str]:
    """One full-series observed-versus-segmented reconstruction panel."""
    dates=d["dates"].astype("datetime64[D]").astype(object); tr=d["tr"]
    fig,ax=plt.subplots(figsize=(FIG_WIDTH_MM/25.4,2.45))
    ax.plot(dates,tr[f"observed_{strain}"],color="#252525",lw=1.15,label="Observed incidence")
    ax.plot(dates,tr[f"fitted_{strain}"],color=COLORS[strain],lw=1.45,label="Segmented reconstruction")
    ax.set(title=f"{strain} | Observed weekly incidence and segmented reconstruction",ylabel="Weekly incidence\n(proportion)",xlabel="Calendar year")
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left",fontsize=6.2)
    if strain=="H1":
        n=int(np.argmax(tr.observed_H1.to_numpy(float)))
        ax.annotate("2019 H1 peak\nunder-reconstructed",xy=(dates[n],tr.loc[n,"observed_H1"]),xytext=(-48,-31),textcoords="offset points",fontsize=6.0,arrowprops={"arrowstyle":"-","lw":.65,"color":"#555"})
    fig.tight_layout()
    return _save(fig,out,f"reconstruction_{strain}")

def _fig_latent_beta(d: dict[str,Any], out: Path) -> list[str]:
    dates=d["dates"].astype("datetime64[D]").astype(object); tr=d["tr"]
    fig,ax=plt.subplots(figsize=(FIG_WIDTH_MM/25.4,2.45))
    for strain in STRAINS: ax.plot(dates,tr[f"beta_{strain}"],color=COLORS[strain],lw=1.2,label=strain)
    ax.set(title=r"Checkpoint-replayed latent daily transmission rate $\beta(t)$",ylabel=r"Daily $\beta(t)$",xlabel="Calendar year")
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y")); ax.legend(ncol=3,fontsize=6.2,loc="upper right")
    fig.tight_layout()
    return _save(fig,out,"latent_daily_beta")

def _fig_attention(d: dict[str,Any], out: Path) -> list[str]:
    fig,ax=plt.subplots(figsize=(SINGLE_COLUMN_WIDTH_MM/25.4,2.55)); x=np.arange(4); width=.23
    for i,strain in enumerate(STRAINS):
        values=d["att"].loc[d["att"]["strain"].astype(str).eq(strain)].set_index("lag_week").reindex(LAGS).mean_attention
        ax.bar(x+(i-1)*width,values,width,color=COLORS[strain],label=strain)
    ax.set(xticks=x,xticklabels=[f"L{z}" for z in LAGS],ylim=(0,.41),ylabel="Mean attention weight",xlabel="Weather lag (weeks)",title="Descriptive weather-lag attention summary")
    ax.legend(fontsize=6.0,ncol=3,loc="upper right")
    fig.tight_layout()
    return _save(fig,out,"attention_lag_summary")

def _fig_reconstruction_r2(d: dict[str,Any], out: Path) -> list[str]:
    diag=d["diag"]; seg,glob=diag["segmented_objective_fit"],diag["global_single_shooting_diagnostic_fit"]
    fig,ax=plt.subplots(figsize=(SINGLE_COLUMN_WIDTH_MM/25.4,2.55)); y=np.arange(3); a=np.array([seg[s]["r2"] for s in STRAINS]); b=np.array([glob[s]["r2"] for s in STRAINS])
    for yi,x0,x1 in zip(y,b,a): ax.plot([x0,x1],[yi,yi],color="#c9c9c9",lw=1.25,zorder=1)
    ax.scatter(a,y,s=54,color="#2f73b7",label="Segmented objective",zorder=3)
    ax.scatter(b,y,s=44,color="#777",marker="s",label="Full single-shooting diagnostic",zorder=3)
    ax.axvline(0,color="#999",lw=.8); ax.set(yticks=y,yticklabels=STRAINS,xlim=(-.25,.9),xlabel=r"In-sample $R^2$",title="Segmented fit versus mandatory global closure")
    ax.legend(loc="lower right",fontsize=5.6)
    fig.tight_layout()
    return _save(fig,out,"reconstruction_r2_objective_vs_closure")

def _fig1(d: dict[str,Any], out: Path) -> list[str]:
    names=[]
    for strain in STRAINS: names += _fig_reconstruction(d,out,strain)
    return names + _fig_latent_beta(d,out) + _fig_attention(d,out) + _fig_reconstruction_r2(d,out)

def _display_feature(feature: str) -> str:
    return {"Temp_mean":"Temperature","AH_mean":"Absolute humidity","SO2_mean":"SO$_2$","NO2_mean":"NO$_2$","RSP_mean":"RSP","O3_mean":"O$_3$","UV_Index_mean":"UV index"}.get(feature,feature)

def _fig_shap_top8(d: dict[str,Any], out: Path, strain: str) -> list[str]:
    """Render exactly the audited top-eight ranking, not a pseudo-full matrix."""
    table=d["rank"].loc[d["rank"]["strain"].astype(str).eq(strain)].sort_values("rank",kind="stable").copy()
    if len(table)!=8 or table["rank"].tolist()!=list(range(1,9)): raise IntegratedResultsError(f"expected audited top-eight ranking for {strain}")
    labels=[f"{_display_feature(str(row.feature))} (L{int(row.lag_week)})" for row in table.itertuples(index=False)]
    lag_colors={1:"#2B6CB0",2:"#4C8DC2",3:"#74A9CF",4:"#A6CEE3"}
    values=table.global_share.to_numpy(float)*100.0; y=np.arange(len(table))
    fig,ax=plt.subplots(figsize=(4.75,3.50))
    bars=ax.barh(y,values,color=[lag_colors[int(v)] for v in table.lag_week],edgecolor="white",linewidth=.8)
    ax.set(yticks=y,yticklabels=labels,xlabel="Global mean |SHAP| share (%)",title=f"{strain} | Top-8 weather–lag attributions")
    ax.invert_yaxis(); xmax=max(values)*1.24; ax.set_xlim(0,xmax); ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    for bar,value in zip(bars,values): ax.text(value+xmax*.018,bar.get_y()+bar.get_height()/2,f"{value:.1f}",va="center",ha="left",fontsize=6.2,color="#1f2937")
    handles=[plt.Rectangle((0,0),1,1,color=lag_colors[lag]) for lag in (1,2,3,4)]
    ax.legend(handles,[f"L{lag}" for lag in (1,2,3,4)],title="Lag",fontsize=5.8,title_fontsize=5.8,ncol=4,loc="lower right",handlelength=1.0,columnspacing=.8)
    fig.tight_layout()
    return _save(fig,out,f"shap_top8_{strain}")

def _fig_attribution_agreement(d: dict[str,Any], out: Path) -> list[str]:
    agree=d["agree"].set_index("strain").reindex(STRAINS); y=np.arange(3); rho=agree.spearman_abs_attribution.to_numpy(float); overlap=agree.top5_overlap_fraction.to_numpy(float)
    fig,ax=plt.subplots(figsize=(SINGLE_COLUMN_WIDTH_MM/25.4,2.55))
    for yi,x0,x1 in zip(y,overlap,rho): ax.plot([x0,x1],[yi,yi],color="#c9c9c9",lw=1.25,zorder=1)
    ax.scatter(rho,y,color="#2B6CB0",s=55,label="IG–SHAP rank agreement",zorder=3)
    ax.scatter(overlap,y,color="#E45756",marker="s",s=47,label="Top-5 overlap",zorder=3)
    ax.set(xlim=(0,1.04),yticks=y,yticklabels=STRAINS,xlabel="Agreement score",title="IG–SHAP attribution concordance")
    ax.legend(loc="lower left",fontsize=5.7)
    fig.tight_layout()
    return _save(fig,out,"attribution_method_agreement")

def _fig2(d: dict[str,Any], out: Path) -> list[str]:
    names=[]
    for strain in STRAINS: names += _fig_shap_top8(d,out,strain)
    return names + _fig_attribution_agreement(d,out)

def _symbolic(d: dict[str,Any]) -> pd.DataFrame:
    c=d["v2"].rename(columns={"r2_full":"compact_r2","complexity":"compact_complexity","equation":"compact_equation"})
    s=d["stable"].copy(); s.available=s.available.astype(str).str.lower().eq("true")
    f=s[(s.selection=="full_best")&s.available].rename(columns={"r2_full":"full_best_r2","complexity":"full_best_complexity","equation":"full_best_equation","block_r2_min":"full_best_min_block_r2"})
    q=s[(s.selection=="stable_best")&s.available].rename(columns={"r2_full":"stable_r2","complexity":"stable_complexity","equation":"stable_equation","block_r2_min":"stable_min_block_r2"})
    result=c.merge(f[["route","strain","full_best_r2","full_best_complexity","full_best_equation","full_best_min_block_r2"]],on=["route","strain"],validate="one_to_one").merge(q[["route","strain","stable_r2","stable_complexity","stable_equation","stable_min_block_r2"]],on=["route","strain"],validate="one_to_one")
    if len(result)!=6: raise IntegratedResultsError("incomplete PySR route/strain coverage")
    order={"H1":0,"H3":1,"B":2,"weather_eta":0,"calendar_eta":1}; return result.sort_values(["strain","route"],key=lambda x:x.map(order)).reset_index(drop=True)

def _fig_symbolic_comparison(s: pd.DataFrame, out: Path) -> list[str]:
    labels=[f"{r.strain}\n{'calendar' if r.route=='calendar_eta' else 'weather'}" for r in s.itertuples(index=False)]; x=np.arange(6)
    fig,ax=plt.subplots(figsize=(FIG_WIDTH_MM/25.4,2.75))
    compact=ax.bar(x-.17,s.compact_r2,.34,color="#A3C4E8",label="Compact equation")
    flexible=ax.bar(x+.17,s.full_best_r2,.34,color="#2F6FA8",label="Highest in-sample candidate")
    ax.set(xticks=x,xticklabels=labels,ylim=(0,.9),ylabel=r"Surrogate full-series $R^2$",title="PySR approximation: compact versus flexible candidates")
    ax.tick_params(axis="x",labelsize=6.0); ax.legend(fontsize=6.0,loc="upper left")
    for bars in (compact,flexible):
        for bar in bars: ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.018,f"{bar.get_height():.2f}",ha="center",va="bottom",fontsize=5.5,color="#293241")
    fig.tight_layout()
    return _save(fig,out,"pysr_compact_vs_flexible")

def _fig_symbolic_stability(s: pd.DataFrame, out: Path) -> list[str]:
    labels=[f"{r.strain}\n{'calendar' if r.route=='calendar_eta' else 'weather'}" for r in s.itertuples(index=False)]; y=np.arange(6)
    fig,ax=plt.subplots(figsize=(FIG_WIDTH_MM/25.4,2.75))
    for i,row in enumerate(s.itertuples(index=False)):
        col=ROUTE_COLORS[row.route]; ax.plot([row.full_best_min_block_r2,row.stable_min_block_r2],[i,i],color="#c5c5c5",lw=1.25,zorder=1); ax.scatter(row.full_best_min_block_r2,i,s=42,color=col,zorder=3); ax.scatter(row.stable_min_block_r2,i,s=42,color=col,marker="s",zorder=3)
    ax.set(yticks=y,yticklabels=labels,xlim=(0,.8),xlabel=r"Minimum chronological-block $R^2$",title="Checkpoint-only temporal stability selection")
    ax.scatter([],[],color="#555",label="Full-best"); ax.scatter([],[],color="#555",marker="s",label="Stability-selected"); ax.plot([],[],color=ROUTE_COLORS["weather_eta"],label="Weather pathway"); ax.plot([],[],color=ROUTE_COLORS["calendar_eta"],label="Calendar-aware pathway")
    ax.legend(fontsize=5.7,loc="lower right",ncol=4,columnspacing=.8)
    fig.tight_layout()
    return _save(fig,out,"pysr_temporal_stability")

def _fig3(d: dict[str,Any], out: Path) -> tuple[list[str],pd.DataFrame]:
    s=_symbolic(d)
    return _fig_symbolic_comparison(s,out)+_fig_symbolic_stability(s,out),s

def _write(d: dict[str,Any], out: Path, sym: pd.DataFrame) -> None:
    diag,agree=d["diag"],d["agree"].set_index("strain")
    summary=pd.DataFrame([{ "strain":s,"segmented_reconstruction_r2":diag["segmented_objective_fit"][s]["r2"],"global_single_shooting_r2":diag["global_single_shooting_diagnostic_fit"][s]["r2"],"ig_shap_spearman":agree.loc[s,"spearman_abs_attribution"],"ig_shap_top5_overlap_fraction":agree.loc[s,"top5_overlap_fraction"],"ig_peak_lag_week":agree.loc[s,"ig_peak_lag"],"shap_peak_lag_week":agree.loc[s,"shap_peak_lag"]} for s in STRAINS])
    for name,table in (("summary_metrics.csv",summary),("symbolic_surrogate_summary.csv",sym),("source_data_reconstruction.csv",d["tr"]),("source_data_attention.csv",d["att"]),("source_data_shap_global_ranking.csv",d["rank"]),("source_data_attribution_agreement.csv",agree.reset_index())): table.to_csv(out/name,index=False,encoding="utf-8",lineterminator="\n")
    r=diag["segmented_objective_fit"]; g=diag["global_single_shooting_diagnostic_fit"]
    text=f'''# Hong Kong real-data integrated result synthesis

## Scope

This immutable package integrates existing validated artifacts for the fixed Hong Kong pre-2020 weekly series (2014-02-01 to 2019-12-28; 309 weeks). It creates no new model fit and does not rerun PySR.

## Main evidence

- Both segmented and mandatory full single-shooting Hard-RK4 physics gates passed (mass, positivity and one-week-defect checks).
- Segmented in-sample reconstruction R²: H1={r["H1"]["r2"]:.3f}, H3={r["H3"]["r2"]:.3f}, B={r["B"]["r2"]:.3f}.
- The non-optimized full single-shooting closure diagnostic R²: H1={g["H1"]["r2"]:.3f}, H3={g["H3"]["r2"]:.3f}, B={g["B"]["r2"]:.3f}. It must not be conflated with the segmented objective.
- The full 309-week trajectories are retained. The 2019 H1 high-incidence peak is visibly under-reconstructed rather than concealed by a high-incidence-only plot.
- IG–SHAP attribution rank agreement: H1={agree.loc["H1","spearman_abs_attribution"]:.3f}, H3={agree.loc["H3","spearman_abs_attribution"]:.3f}, B={agree.loc["B","spearman_abs_attribution"]:.3f}. This is fitted-model agreement, not a causal effect estimate.
- Compact PySR equations are interpretable symbolic surrogates; complexity-29–32 formulas are sensitivity candidates, not biological mechanism laws.

## Claim boundary and limitations

- This is an in-sample ODE-constrained reconstruction, not a forecasting or intervention result.
- Multiple shooting assists training; the full single-shooting Hard-RK4 check remains mandatory but was not the fit objective.
- IG, SHAP and PySR contain no incidence predictor and are reported only as association/attribution or symbolic approximation of fitted beta. No causal claim is authorized.
- Calendar bases can absorb seasonality, behaviour, reporting, vaccination and unobserved time structure; they are not causal exposures.
- The 2020–2022 policy-intervention interval is outside this fixed series and is not bridged by integration.

## Figure legends

**Reconstruction figures | Audited Hard-RK4 multiple-shooting reconstruction.** Separate full-series observed-versus-segmented reconstruction plots are provided for H1, H3 and B. Separate figures show checkpoint-replayed latent daily transmission-rate trajectories, mean attention over the fixed four weather lags, and the segmented objective versus mandatory full single-shooting diagnostic. n=309 weeks. Source data are provided in this package.

**Attribution figures | Weather associations with fitted transmission rate.** Separate bar charts show the eight audited global mean absolute-SHAP entries retained per strain (`matrix_k=8`); they are not a full 28-input heat map. A separate plot shows IG–SHAP agreement and top-five overlap for the fitted model. These plots do not estimate biological causality. n=309 weekly inputs. Source data are provided in this package.

**Symbolic-surrogate figures | Approximation of fitted transmission pathways.** Separate plots compare compact equations with highest in-sample flexible candidates, and compare full-best with stability-selected candidates by minimum chronological-block R². Calendar-aware pathways do not identify causal exposure effects. Source data are provided in this package.
'''
    (out/"RESULTS_SYNTHESIS.md").write_text(text,encoding="utf-8")

def _manifest(d: dict[str,Any], out: Path, figures: list[str]) -> None:
    inv={str(p.relative_to(out)).replace("\\","/"):{"sha256":_hash(p),"size_bytes":p.stat().st_size} for p in sorted(out.rglob("*")) if p.is_file() and p.name!="SUCCESS.json"}
    m={"schema":"hong_kong_integrated_results/v1","created_at_utc":datetime.now(timezone.utc).isoformat().replace("+00:00","Z"),"scope":"fixed 309-week Hong Kong pre-2020 in-sample Hard-RK4 reconstruction and evidence-bounded interpretation","n_weeks":309,"incidence_used_as_predictor":False,"future_or_holdout_incidence_allowed":False,"forecast_claim_authorized":False,"causal_claim_authorized":False,"single_shooting_physics_gate_passed":True,"source_artifacts":d["sources"],"source_audits":d["audits"],"figures":["figures/"+x for x in figures],"artifact_inventory":inv,"figure_contract":{"core_conclusion":"The versioned Hard-RK4 reconstruction is physically valid, but global-closure and H1 peak limitations remain visible; attribution and PySR results are non-causal fitted-model evidence.","archetype":"quantitative_grid","backend":"python_matplotlib","target":"SCI manuscript evidence package","source_data":["source_data_reconstruction.csv","source_data_attention.csv","source_data_shap_global_ranking.csv","source_data_attribution_agreement.csv","summary_metrics.csv","symbolic_surrogate_summary.csv"],"reviewer_risks":["multiple-shooting fit confused with global closure","attribution overstated as causal","complex PySR equation overstated as mechanism","H1 peak miss concealed"]}}
    (out/"manifest.json").write_text(json.dumps(m,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    success={"schema":"hong_kong_integrated_results_success/v1","status":"success","success_written_last":True,"artifact_inventory":inv}
    (out/"SUCCESS.json").write_text(json.dumps(success,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def build_integrated_results(*,run_dir: str|Path,diagnostic_dir: str|Path,attribution_dir: str|Path,shap_extended_dir: str|Path,interpretation_audit_dir: str|Path,pysr_v2_dir: str|Path,pysr_v3_dir: str|Path,stability_dir: str|Path,output_dir: str|Path) -> Path:
    out=Path(output_dir).resolve()
    if out.exists(): raise IntegratedResultsError(f"refusing to overwrite integrated results directory: {out}")
    d=_load(Path(run_dir),Path(diagnostic_dir),Path(attribution_dir),Path(shap_extended_dir),Path(interpretation_audit_dir),Path(pysr_v2_dir),Path(pysr_v3_dir),Path(stability_dir)); out.mkdir(parents=True); figs=out/"figures"; figs.mkdir()
    try:
        names=_fig1(d,figs)+_fig2(d,figs); n,sym=_fig3(d,figs); names+=n; _write(d,out,sym); _manifest(d,out,names)
    except Exception:
        shutil.rmtree(out); raise
    return out

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run-dir","diagnostic-dir","attribution-dir","shap-extended-dir","interpretation-audit-dir","pysr-v2-dir","pysr-v3-dir","stability-dir","output-dir"): p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args(); out=build_integrated_results(**{k.replace("-","_"):v for k,v in vars(a).items()}); print(f"Hong Kong integrated results completed: {out}"); return 0
if __name__=="__main__": raise SystemExit(main())




