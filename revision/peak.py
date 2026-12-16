"""Redraw Figure S21 from the local target series and twenty fitted trajectories."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from refit import inputs
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib import font_manager

font = 'Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'

def records(source,folder):
    _,y,_,dates = inputs(source,'reset',4)
    keep = (dates>='2017-12-02') & (dates<='2018-03-31')
    rows = []
    for label in ['reset','aligned']:
        for seed in range(5):
            for arm in 'EC':
                path = folder / f'{label}_{seed}_{arm}' / 'fit.npz'
                with np.load(path,allow_pickle=False) as data:
                    np.testing.assert_array_equal(data['dates'], dates)
                    for date,obs,fit in zip(dates[keep],y[keep,2],data['fitted'][keep,2]):
                        rows.append(dict(label=label,seed=seed,arm=arm,date=date,observed=obs,fitted=fit))
    return pd.DataFrame(rows)

C={'H1':'#4c78a8','H3':'#e45756','B':'#54a24b'}
def label(ax,l,txt='',x=-.205):
    ax.text(x,1.045,'('+l+')',fontsize=14,fontweight='bold',transform=ax.transAxes,ha='left',va='bottom')
    if txt:ax.set_title(txt,loc='left',fontsize=10.3,fontweight='bold',pad=5)
def grid(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',color='#e2e9f2',lw=.53)
def zero(ax):ax.axhline(0,ls=(0,(3,2)),lw=.65,color='#73849a',zorder=1)
def box(ax):
    for s in ax.spines.values():s.set_visible(True)
def peak(d,output):
    f,ax=plt.subplots(2,2,figsize=(7.25,4.45))
    f.subplots_adjust(left=.111,right=.981,bottom=.105,top=.908,wspace=.29,hspace=.53)
    for i,mode in enumerate(['reset','aligned']):
        for j,arm in enumerate('EC'):
            a=ax[i,j];box(a)
            label(a,chr(97+2*i+j),['Environmental + calendar','Matched calendar'][j],-.235)
            sub=d.query('label==@mode and arm==@arm')
            vals=sub.pivot(index='date',columns='seed',values='fitted')
            obs=sub.groupby('date')['observed'].first()
            X=np.arange(len(vals));day=vals.index.get_loc(['2018-02-24','2018-01-27'][i])
            a.axvline(day,ymax=.86,ls='--',lw=.75,color='#666')
            a.scatter(X,100*obs,c='#898989',s=10,edgecolor='white',lw=.3,zorder=5,label='Observed')
            for s in range(5):a.plot(X,100*vals[s],lw=.92,color=C['B'],alpha=.8,label='Reconstruction' if s==0 else '_')
            a.set(xticks=[0,4,8,12,16],xticklabels=['2 Dec','30 Dec','27 Jan','24 Feb','24 Mar'],ylim=(-.04,2.24),xlim=(-.55,17.55),yticks=[0,.5,1,1.5,2])
            a.yaxis.set_major_formatter(FormatStrFormatter('%.1f'));a.tick_params(axis='x',labelsize=8.5)
            if not j:a.set_ylabel('Weekly proxy')
            a.text(.012,.955,'×10$^{-2}$',transform=a.transAxes,fontsize=8.1,va='top')
            a.legend(loc='upper right',ncol=2,handlelength=1.1,fontsize=8.1,borderaxespad=.18)
            if i:a.set_xlabel('Dec 2017 – Mar 2018')
    f.savefig(output,dpi=600,facecolor='white')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('runs',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    plt.rcParams.update({'font.family':font,'font.size':9.4,'axes.labelsize':10,'font.sans-serif':['Arial','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.58,'axes.edgecolor':'#444','axes.labelpad':2,'axes.titlepad':4,'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2.2,'ytick.major.size':2.2,'xtick.major.pad':2.4,'ytick.major.pad':2.4,'legend.frameon':False,'legend.fontsize':8.7,'lines.linewidth':1.05,'legend.borderpad':.12,'legend.columnspacing':.85,'legend.handletextpad':.4,'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold','pdf.fonttype':42,'svg.fonttype':'none'})
    peak(records(args.inputs,args.runs),args.output)
