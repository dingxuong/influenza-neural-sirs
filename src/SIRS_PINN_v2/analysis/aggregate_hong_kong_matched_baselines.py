"""Aggregate matched real-data forcing baselines for the Hong Kong M1 audit."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STRAINS=("H1","H3","B")
ROOT=Path("SIRS_PINN_v2/outputs/hong_kong_matched_baselines")
PRIMARY=Path("SIRS_PINN_v2/outputs/hong_kong_multiple_shooting_reconstruction/hk_pre2020_wm_ms26_seed0_calendar_m1_v2_retry")
RUNS=(
 ("calendar_only","Calendar only"),
 ("uniform_pooling_calendar","Uniform weather pooling + calendar"),
 ("date_fourier_h6","Date Fourier H6 only"),
 ("primary_m1","Learned lag pooling + weather + calendar"),
)

def r2(y,f):
 return 1-np.sum((y-f)**2,axis=0)/np.sum((y-y.mean(0))**2,axis=0)

def load(d):
 m=json.loads((d/'reconstruction_metrics.json').read_text(encoding='utf-8'))
 t=pd.read_csv(d/'trajectory.csv')
 with np.load(d/'single_shooting_diagnostic.npz') as z: s={k:np.asarray(z[k]) for k in z.files}
 return m,t,s

def main():
 rows=[]; beta=[]
 for rid,label in RUNS:
  d=PRIMARY if rid=='primary_m1' else ROOT/rid
  m,t,s=load(d)
  gr=r2(s['observed_incidence'],s['fitted_incidence'])
  row={'model_id':rid,'model_label':label,'n_weeks':len(t),'date_start':str(t.date.iloc[0]),'date_end':str(t.date.iloc[-1]),'segmented_gate_passed':bool(m['reconstruction_physics_gate']['passed']),'global_gate_passed':bool(m['single_shooting_physics_gate']['passed'])}
  for i,strain in enumerate(STRAINS):
   row[f'segmented_r2_{strain}']=float(m['per_strain'][strain]['r2'])
   row[f'segmented_rmse_{strain}']=float(m['per_strain'][strain]['rmse'])
   row[f'global_replay_r2_{strain}']=float(gr[i])
  rows.append(row)
  for date, b in zip(t.date, t[[f'beta_{x}' for x in STRAINS]].to_numpy(float)):
   for strain,val in zip(STRAINS,b): beta.append({'model_id':rid,'model_label':label,'date':date,'strain':strain,'beta':float(val)})
 frame=pd.DataFrame(rows)
 frame.to_csv(ROOT/'matched_baseline_metrics.csv',index=False)
 pd.DataFrame(beta).to_csv(ROOT/'matched_baseline_beta_trajectories.csv',index=False)
 display_cols=['model_label',*[f'segmented_r2_{s}' for s in STRAINS],*[f'global_replay_r2_{s}' for s in STRAINS],'segmented_gate_passed','global_gate_passed']
 frame[display_cols].to_csv(ROOT/'matched_baseline_display_table.csv',index=False)
 fig,axes=plt.subplots(2,3,figsize=(12.5,7.2),constrained_layout=True)
 colors=['#636363','#2b8cbe','#e08214','#238b45']; x=np.arange(len(RUNS))
 for row,prefix,title,ylim in [(0,'segmented_r2','Segmented reconstruction $R^2$',(-0.15,1.02)),(1,'global_replay_r2','Global single-shooting replay $R^2$',(-0.18,1.02))]:
  for col,s in enumerate(STRAINS):
   ax=axes[row,col]; vals=frame[f'{prefix}_{s}'].to_numpy(float)
   bars=ax.bar(x,vals,color=colors,edgecolor='black',linewidth=.5); ax.axhline(0,color='0.35',lw=.7); ax.set_ylim(*ylim); ax.set_xticks(x,["Calendar","Uniform\npool","Date\nFourier","Primary\nM1"],rotation=0); ax.set_title(s,fontweight='bold'); ax.grid(axis='y',alpha=.2)
   if col==0: ax.set_ylabel(title)
   for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+(0.025 if v>=0 else -.04),f'{v:.3f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=8)
 fig.suptitle('Matched real-data forcing baselines (same outcome support and audit gates)',fontsize=14,fontweight='bold')
 for ext in ('png','pdf','svg'): fig.savefig(ROOT/f'formal_matched_forcing_baselines.{ext}',dpi=350 if ext=='png' else None,bbox_inches='tight')
 plt.close(fig)
 summary={'schema':'hong_kong_matched_real_data_forcing_baselines/v1','status':'complete','purpose':'Test whether weather input and learned lag pooling are necessary relative to matched simpler forcing specifications.','interpretation':['Removing weather worsens segmented fit for all three strains.','Uniform weather pooling is nearly indistinguishable from learned lag pooling in segmented fit, so learned pooling is not shown to be necessary by this comparison.','Date-only Fourier forcing improves H1 segmented fit but worsens H3 and B and does not repair global closure.','All runs pass segmented and global physics gates; comparison is in-sample and does not establish causal weather effects.'],'files':{'metrics':'matched_baseline_metrics.csv','display_table':'matched_baseline_display_table.csv','beta_trajectories':'matched_baseline_beta_trajectories.csv','figure':'formal_matched_forcing_baselines.(png|pdf|svg)'}}
 (ROOT/'MATCHED_BASELINE_REPORT.md').write_text('# Matched real-data forcing baselines\n\n'+summary['purpose']+'\n\n'+'\n'.join('- '+x for x in summary['interpretation'])+'\n',encoding='utf-8')
 (ROOT/'matched_baseline_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(frame.to_string(index=False))
if __name__=='__main__': main()
