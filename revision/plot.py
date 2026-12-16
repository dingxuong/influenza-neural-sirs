"""Redraw Figures 7, 8, S17–S20 and S22 from the supplied fit summaries."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
font = 'Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
def read(name):
    return pd.read_csv(base / 'results' / (name + '.csv'))

def save(f, name):
    f.savefig(out / (name+'.pdf'), dpi=600, facecolor='white')
    plt.close(f)

items=['Temp','AH','SO2','NO2','RSP','O3','UV_Index']
labels=['Temp','AH','SO$_2$','NO$_2$','RSP','O$_3$','UV']
cols=['#4c78a8','#e45756','#54a24b']
types=['H1','H3','B']
def figx():
 d=read('ale')
 f,axes=plt.subplots(2,3,figsize=(7.35,5.65))
 f.subplots_adjust(left=.085,right=.982,top=.921,bottom=.198,wspace=.225,hspace=.48)
 for i,series in enumerate([d.run.str.startswith('g'),d.run.str.startswith('L')]):
  for j,t in enumerate(types):
   q=d[series & (d.strain==t)].groupby('feature').delta
   pct=q.apply(lambda x:100*(x>0).mean())
   mat=np.array([[pct[v+'_L'+str(k)] for k in [1,2,3,4]] for v in items])
   ax=axes[i,j];im=ax.imshow(mat,cmap='RdBu_r',vmin=0,vmax=100,aspect='auto')
   ax.text(-.245 if j==0 else -.14,1.045,'('+chr(97+i*3+j)+')',transform=ax.transAxes,fontsize=13.5,fontweight='bold',va='bottom')
   ax.set_title('  '+t+('   Parameters' if i==0 else '   Windows'),loc='left',fontsize=10.3,fontweight='bold')
   ax.set_yticks(range(7),labels if j==0 else ['']*7)
   ax.set_xticks(range(4),range(1,5))
   if i:ax.set_xlabel('Lag (weeks)')
   for (h,k),v in np.ndenumerate(mat):
    ax.text(k,h,str(round(v)),ha='center',va='center',color='white' if v<23 or v>77 else 'black',fontsize=9)
 cb=f.colorbar(im,cax=f.add_axes([.25,.087,.53,.021]),orientation='horizontal',ticks=[0,25,50,75,100])
 cb.set_label('Fits with a higher estimated rate at high than at low values (%)',labelpad=1.5)
 save(f,'Figure_S19')
def figg():
 d=read('grouped_detail')
 f,axes=plt.subplots(2,3,figsize=(7.35,5.25));f.subplots_adjust(left=.094,right=.982,top=.92,bottom=.107,wspace=.24,hspace=.55)
 for j,t in enumerate(types):
  v=d[d.strain==t]
  for i in range(2):
   ax=axes[i,j]
   ax.spines[['right','top']].set_visible(False)
   ax.text(-.27 if j==0 else -.16,1.05,'('+chr(97+i*3+j)+')',transform=ax.transAxes,fontsize=13.5,fontweight='bold',va='bottom')
   ax.set_title('  '+t,loc='left',fontsize=10.7,fontweight='bold')
   ax.set_yticks(range(7),labels if j==0 else ['']*7);ax.set_ylim(6.55,-.55)
   ax.grid(axis='x',color='#dfe6ed',lw=.6);ax.set_axisbelow(True)
   if i==0:
    for l,marker in enumerate(['o','s','^']):
     sub=v[v.run==f'formal{l}'].set_index('variable').loc[items]
     ax.scatter(sub.share*100,np.arange(7)+(l-1)*.16,marker=marker,facecolor='white' if l==0 else cols[j],edgecolor=cols[j],s=16,lw=.85,label=str(l))
    ax.set_xlim(0,37);ax.set_xticks([0,10,20,30]);ax.set_xlabel('Grouped attribution (%)')
   else:
    for l,m in enumerate([v.run.str.startswith('g'),v.run.str.startswith('L')]):
     a=v[m].groupby('variable')['rank'].apply(lambda x:(x<=3).mean()*100).loc[items]
     ax.barh(np.arange(7)+(l-.5)*.38,a,height=.345,color=cols[j] if l==0 else '#fff',edgecolor=cols[j],linewidth=.8)
    ax.set_xlim(0,102);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Fits ranking in top three (%)')
 save(f,'Figure_07')
C={'H1':'#4c78a8','H3':'#e45756','B':'#54a24b'}
def label(ax,l,txt='',x=-.205):
    ax.text(x,1.045,'('+l+')',fontsize=14,fontweight='bold',transform=ax.transAxes,ha='left',va='bottom')
    if txt:ax.set_title(txt,loc='left',fontsize=10.3,fontweight='bold',pad=5)
def grid(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',color='#e2e9f2',lw=.53)
def zero(ax):ax.axhline(0,ls=(0,(3,2)),lw=.65,color='#73849a',zorder=1)
def box(ax):
    for s in ax.spines.values():s.set_visible(True)
def window():
    f,axes=plt.subplots(3,2,figsize=(7.25,5.74))
    f.subplots_adjust(left=.115,right=.985,bottom=.084,top=.916,wspace=.26,hspace=.54)
    for j,(data,L) in enumerate([(read('windows309'),[2,3,4]),(read('windows305'),[2,4,6,8])]):
        for i,t in enumerate(['H1','H3','B']):
            a=axes[i,j];label(a,chr(97+2*i+j),t+('  (309 weeks)' if not j else '  (305 weeks)'))
            grid(a);zero(a)
            for k,l in enumerate(L):
                ar=data.query('L==@l and strain==@t').sort_values('seed').gap.values
                assert len(ar)==5
                a.scatter(k+np.linspace(-.17,.17,5),ar,s=14,facecolor='white',edgecolor=C[t],lw=.8,zorder=3)
                a.plot([k-.205,k+.205],[np.mean(ar)]*2,lw=1.65,color=C[t],zorder=4)
            a.set_xticks(range(len(L)),L);a.set_xlim(-.44,len(L)-.56)
            a.set_ylim([(-.65,.79),(.045,.255),(-.67,.225)][i]);a.set_yticks([[-.6,-.3,0,.3,.6],[.05,.10,.15,.20,.25],[-.6,-.4,-.2,0,.2]][i])
            if j==0:a.set_ylabel(r'Δ$R^2$')
            if i==2:a.set_xlabel('History length (weeks)')
    save(f,'Figure_08')
def dates():
    d=read('four_week').query('strain=="B"')
    f,ax=plt.subplots(1,2,figsize=(7.25,2.83));f.subplots_adjust(left=.102,right=.984,bottom=.206,top=.837,wspace=.29)
    order=['original309','crop309','aligned','reset'];titles=['309\noriginal','305\nrescored','305\nfixed dates','305\nrestarted']
    for i,a in enumerate(ax):
        label(a,'ab'[i],'Influenza B',-.20);grid(a)
        a.set_xticks(range(4),titles);a.set_xlim(-.44,3.44);a.tick_params(axis='x',labelsize=8.2)
    a=ax[0];a.set_ylim(.2,1.17);a.set_yticks(np.arange(.2,1.1,.2));a.set_ylabel(r'Segmented $R^2$')
    for i,(key,name,col) in enumerate([('E','Environmental + calendar',C['B']),('C','Matched calendar','#696969')]):
        for k,t in enumerate(order):
            y=d.query('group==@t').sort_values('seed')[key].values
            x=k-.145+i*.29
            a.scatter(x+np.linspace(-.09,.09,5),y,facecolors='white',edgecolors=col,s=11,linewidths=.72)
            a.plot([x-.115,x+.115],[np.mean(y)]*2,color=col,lw=1.65,label=name if not k else '_')
    a.legend(loc='upper left',fontsize=7.8,ncol=2,handlelength=1,columnspacing=.58,borderaxespad=.19)
    a=ax[1];a.set_ylim(-.67,.23);a.set_yticks([-.6,-.4,-.2,0,.2]);zero(a);a.set_ylabel(r'Δ$R^2$')
    for k,t in enumerate(order):
        u=d.query('group==@t').sort_values('seed').gap.values
        a.scatter(k+np.linspace(-.15,.15,5),u,facecolors='white',edgecolors=C['B'],lw=.8,s=14)
        a.plot([k-.2,k+.2],[u.mean()]*2,lw=1.65,color=C['B'])
    save(f,'Figure_S20')
def attribution():
    v=read('grouped_detail'); v=v[v.run.str.startswith('formal')].copy(); v['seed']=v.run.str[-1].astype(int); z=read('background')
    f,ax=plt.subplots(2,2,figsize=(7.25,4.73),gridspec_kw={'height_ratios':[1.25,1]})
    f.subplots_adjust(left=.120,right=.977,top=.91,bottom=.096,wspace=.315,hspace=.58)
    for i,t in enumerate(['H3','B']):
        a=ax[0,i];label(a,'ab'[i],t,-.255)
        vv=['Temp','AH','SO2','NO2','RSP','O3','UV_Index']
        for s in range(3):
            x=v.query('strain==@t and seed==@s').set_index('variable').loc[vv].share*100
            a.scatter(x,np.arange(7)+(s-1)*.22,marker='os^'[s],s=15,lw=.75,edgecolors=C[t],facecolors=['white',C[t],C[t]][s],label=f'Seed {s}')
        a.set(yticks=range(7),yticklabels=['Temp','AH','SO$_2$','NO$_2$','RSP','O$_3$','UV'],ylim=(6.6,-1.47),xlim=(0,26),xticks=[0,5,10,15,20,25],xlabel='Grouped Shapley share (%)')
        a.set_axisbelow(True);a.grid(axis='x',color='#e2e9f2',lw=.5)
        a.legend(loc='upper left',ncol=3,handlelength=1,borderaxespad=.12)
        a=ax[1,i];label(a,'cd'[i],['H3    UV–AH','B    Temp–O$_3$'][i],-.255)
        for s in range(3):
            q=z.query('strain==@t and seed==@s')
            assert len(q)==309 and q.fixed.sum()==1
            art=a.boxplot([q.r],positions=[2-s],orientation='horizontal',widths=.42,whis=(10,90),patch_artist=True,showfliers=False,manage_ticks=False,boxprops=dict(edgecolor=C[t],facecolor=(*to_rgb(C[t]),.15)),medianprops=dict(color=C[t],lw=1.5),whiskerprops=dict(color=C[t]),capprops=dict(color=C[t]))
            a.scatter(q.loc[q.fixed,'r'],[2-s],marker='x',c='black',lw=1,s=20,zorder=5)
        a.axvline(0,c='#79889a',lw=.75,ls='--');a.set(yticks=[2,1,0],yticklabels=['Seed 0','Seed 1','Seed 2'],ylim=(-.49,2.55),xticks=[-1,-.5,0,.5,1],xlim=(-1.06,1.06),xlabel='Surface correlation')
    save(f,'Figure_S18')
def refbox(a,x,y):
    a.add_patch(Rectangle((x-.48,y-.48),.96,.96,fill=False,edgecolor='#ff304b',lw=1.15,zorder=4))
def param():
    p = read('grid').pivot(index=['d_days','w_days','rho'],columns='strain',values='pct')
    d = p.rename(columns={'B':'B_pct'}).assign(first_pct=p.idxmax(axis=1)).reset_index()
    f,ax=plt.subplots(3,2,figsize=(7.25,5.92))
    f.subplots_adjust(left=.112,right=.976,top=.926,bottom=.17,hspace=.62,wspace=.25)
    for i,k in enumerate([2,3,4]):
        z=d[d.d_days==k].sort_values(['w_days','rho'])
        for j,a in enumerate(ax[i]):
            label(a,'abcdef'[2*i+j],f'{k}-day infectious period',-.225);box(a)
            y=z['first_pct' if j else 'B_pct'].to_numpy().reshape(3,7)
            if not j:
                im=a.imshow(y,aspect='auto',origin='lower',cmap='viridis',vmin=8,vmax=31)
            else:a.imshow(np.array([[to_rgb(C[v]) for v in row] for row in y])*.38+.62,aspect='auto',origin='lower')
            for r,c in np.ndindex(y.shape):
                s=str(y[r,c]) if j else f'{y[r,c]:.1f}'
                a.text(c,r,s,fontsize=8.5,ha='center',va='center',weight='bold',color='black' if j or y[r,c]>20.7 else 'white')
            if k==3:refbox(a,3,1)
            a.set_xticks(range(7),['0.80','1.10','1.40','1.62','1.90','2.20','2.70']);a.tick_params(axis='x',labelsize=8.2)
            a.set_yticks(range(3),[90,180,365])
            if i==2:a.set_xlabel(r'$\rho$')
    f.text(.015,.55,'Mean immune duration (days)',rotation=90,ha='center',va='center',fontsize=10)
    cb=f.colorbar(im,cax=f.add_axes([.115,.079,.38,.019]),orientation='horizontal',ticks=[10,15,20,25,30]);cb.set_label('Relative gain for B (%)')
    f.text(.781,.073,'Type with the largest relative gain',ha='center',va='center',fontsize=9.6)
    save(f,'Figure_S17')
def patterns():
    d=read('original_pairs')
    f,ax=plt.subplots(2,2,figsize=(7.25,6.55))
    f.subplots_adjust(left=.123,right=.976,top=.935,bottom=.16,hspace=.345,wspace=.268)
    for i,(t,key,title) in enumerate([('H3','ale1','H3    UV Wk-1'),('H3','ale2','H3    AH Wk-1'),('B','ale1','B    Temp Wk-2'),('B','ale2','B    O$_3$ Wk-2')]):
        a=ax.flat[i];label(a,'abcd'[i],title,-.256);box(a)
        z=d[d.strain==t].sort_values(['d_days','w_days','rho'])
        v=1000*z[key].to_numpy().reshape(9,7)
        im=a.imshow(v,aspect='auto',cmap='RdBu_r',vmin=-65,vmax=65)
        for r,c in np.ndindex(v.shape):
            k=v[r,c];s=f'{k:.1f}' if abs(k)>=.05 else ('−ε' if k<0 else '+ε')
            a.text(c,r,s.replace('-','−'),color='white' if abs(k)>42 else 'black',fontsize=7.8,va='center',ha='center')
        for b in [2.5,5.5]:a.axhline(b,color='#686868',lw=.75)
        refbox(a,3,4)
        a.set_yticks(range(9),[f'{k} / {w}' for k in [2,3,4] for w in [90,180,365]])
        a.set_xticks(range(7),['0.80','1.10','1.40','1.62','1.90','2.20','2.70'])
        a.tick_params(labelsize=8.3)
        if i>=2:a.set_xlabel(r'$\rho$')
    cb=f.colorbar(im,cax=f.add_axes([.282,.079,.50,.017]),orientation='horizontal',ticks=[-60,-40,-20,0,20,40,60])
    cb.set_label(r'ALE contrast for fitted $\beta$  (10$^{-3}$ day$^{-1}$)')
    save(f,'Figure_S22')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('redrawn_figures'))
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context():
        plt.rcParams.update({'font.family':font,'font.size':9.6,'axes.labelsize':10,'font.sans-serif':['Arial','DejaVu Sans'],'axes.linewidth':.55,'axes.edgecolor':'#444','xtick.major.size':2,'ytick.major.size':2,'xtick.major.width':.45,'ytick.major.width':.45,'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','pdf.fonttype':42,'svg.fonttype':'none','axes.titlepad':5})
        figg()
        figx()
    with plt.rc_context():
        plt.rcParams.update({'font.family':font,'font.size':9.4,'axes.labelsize':10,'font.sans-serif':['Arial','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.58,'axes.edgecolor':'#444','axes.labelpad':2,'axes.titlepad':4,'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2.2,'ytick.major.size':2.2,'xtick.major.pad':2.4,'ytick.major.pad':2.4,'legend.frameon':False,'legend.fontsize':8.7,'lines.linewidth':1.05,'legend.borderpad':.12,'legend.columnspacing':.85,'legend.handletextpad':.4,'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold','pdf.fonttype':42,'svg.fonttype':'none'})
        window()
        param()
        attribution()
        dates()
        patterns()
