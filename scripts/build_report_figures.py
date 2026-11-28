"""Static figures from preserved and reproduced experiment artifacts."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/report/assets'
OUT.mkdir(parents=True,exist_ok=True)
original=json.loads((ROOT/'runs/movielens_cpu/results.json').read_text())
reproduced=json.loads((ROOT/'runs/reproduced_cpu/results.json').read_text())
NAVY='#29465e'; TEAL='#258187'; GRAY='#b6c4cf'; MID='#7795aa'; INK='#203648'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none',
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b8c4ce',
 'axes.labelcolor':INK,'xtick.color':'#4d6272','ytick.color':INK,
 'grid.color':'#e7edf1','axes.titlesize':10,'axes.titleweight':'bold'})

def save(fig,name):
 fig.savefig(OUT/(name+'.png'),dpi=300,facecolor='white')
 fig.savefig(OUT/(name+'.svg'),facecolor='white',metadata={'Title':name.replace('_',' ')})
 plt.close(fig)

# Quality: two metric panels retain independent, explicit units.
names=['popularity','retrieval_only','sequence_ranker','student_without_distillation','student_distilled']
labels=['Popularity','Two-tower retrieval','GRU reranker','Student, plain','Student, distilled']
colors=[GRAY,TEAL,MID,'#b6c4cf',NAVY]
metrics=original['quality']['test']['metrics']
assert metrics==reproduced['quality']['test']['metrics']
fig,axs=plt.subplots(1,2,figsize=(6.8,2.7),sharey=True)
for ax,key,scale,title,xmax,ticks in [
 (axs[0],'hit_rate_at_10',100,'Hit Rate@10 (%)',13.7,[0,4,8,12]),
 (axs[1],'ndcg_at_10',1,'NDCG@10',.074,[0,.02,.04,.06])]:
 vals=[metrics[k][key]*scale for k in names]
 ax.barh(np.arange(5),vals,height=.58,color=colors,zorder=3)
 ax.set_title(title,loc='left',pad=9)
 ax.set_xlim(0,xmax);ax.set_xticks(ticks);ax.grid(axis='x',zorder=0)
 ax.tick_params(axis='y',length=0,pad=5)
 for i,v in enumerate(vals):
  label=f'{v:.2f}' if scale==100 else f'{v:.4f}'
  ax.text(v+.018*xmax,i,label,va='center',ha='left',fontsize=8.2,color=INK)
axs[0].set_yticks(np.arange(5),labels);axs[0].invert_yaxis()
fig.text(.01,.98,'Recommendation quality · held-out chronological test',va='top',fontsize=11,fontweight='bold',color=INK)
fig.text(.01,.027,'5,406 eligible queries · original and reproduction metrics match · higher is better',fontsize=8.1,color='#546a7b')
fig.subplots_adjust(left=.225,right=.99,bottom=.18,top=.77,wspace=.18)
save(fig,'quality_comparison')

# Latency: original/reproduction side-by-side within each scope.
fig,axs=plt.subplots(1,2,figsize=(6.8,2.7))
x=np.arange(2);width=.27
for ax,eager_key,compiled_key,title,ymax in [
 (axs[0],'student_vectorized','student_compiled','Student ranking only',.405),
 (axs[1],'pipeline_student','pipeline_student_compiled','Retrieval + student ranking',.74)]:
 eager=[r['performance']['latency'][eager_key]['p50_ms'] for r in [original,reproduced]]
 compiled=[r['performance']['latency'][compiled_key]['p50_ms'] for r in [original,reproduced]]
 ax.bar(x-width/2,eager,width,color=NAVY,label='Eager',zorder=3)
 ax.bar(x+width/2,compiled,width,color=TEAL,label='Compiled',zorder=3)
 for xx,v in zip(x-width/2,eager):ax.text(xx,v+.018*ymax,f'{v:.3f}',ha='center',va='bottom',fontsize=8.5,color=INK)
 for xx,v in zip(x+width/2,compiled):ax.text(xx,v+.018*ymax,f'{v:.3f}',ha='center',va='bottom',fontsize=8.5,color=INK)
 ax.set_ylim(0,ymax);ax.set_xticks(x,['Original','Reproduction']);ax.set_title(title,loc='left',pad=8)
 ax.grid(axis='y',zorder=0);ax.set_ylabel('Median ms / batch of 16',fontsize=8.5)
 ax.tick_params(axis='x',length=0)
axs[1].legend(loc='upper right',frameon=False,ncol=2,fontsize=8,handlelength=1.1,handletextpad=.4,borderpad=.1,columnspacing=.9)
fig.text(.01,.98,'Compilation gains vary by workload and run',va='top',fontsize=11,fontweight='bold',color=INK)
fig.text(.01,.025,'CPU · 2 threads · 10 warmups + 100 timed calls · warm serial latency; first-call time excluded',fontsize=7.8,color='#546a7b')
fig.subplots_adjust(left=.095,right=.99,bottom=.21,top=.77,wspace=.3)
save(fig,'latency_reproduction')

# Optional compact checkpoint illustration, actual saved state-dictionary bytes.
sizes=original['performance']['serialized_state_dict_bytes']
fig,ax=plt.subplots(figsize=(6.8,1.8))
v=[sizes['teacher']/1024,sizes['student']/1024]
ax.barh([0,1],v,height=.48,color=[MID,TEAL],zorder=3)
ax.set_yticks([0,1],['GRU teacher','Distilled student']);ax.invert_yaxis()
ax.set_xlim(0,420);ax.set_xticks([0,100,200,300,400]);ax.grid(axis='x',zorder=0)
for i,(value,key) in enumerate(zip(v,['teacher','student'])):
 ax.text(value+5,i,f"{sizes[key]:,} bytes",ha='left',va='center',fontsize=9,color=INK)
ax.tick_params(axis='y',length=0);ax.set_xlabel('Saved state dictionary (KiB; 1 KiB = 1,024 bytes)',fontsize=8)
fig.text(.01,.97,'Compact student checkpoint · 64.60% smaller than teacher',va='top',fontsize=10.5,fontweight='bold',color=INK)
fig.subplots_adjust(left=.19,right=.99,bottom=.32,top=.72)
save(fig,'checkpoint_size')
print('\n'.join(str(OUT/(n+'.png')) for n in ['quality_comparison','latency_reproduction','checkpoint_size']))
