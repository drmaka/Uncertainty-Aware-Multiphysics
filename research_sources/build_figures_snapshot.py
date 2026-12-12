from pathlib import Path
import shutil,json,hashlib,sys,platform
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Circle
p=Path('/mnt/data'); root=p/'PCF_manuscript'; s=root/'supplement'; f=root/'paper/figures'
for x in p.iterdir():
 if x.is_file() and x.suffix in ('.py','.json','.npz','.log','.zip') and x.name!='PCF_manuscript.zip':
  dest=s/('software' if x.suffix=='.py' else 'test_data' if x.suffix=='.npz' and 'mesh' in x.name else 'archives' if x.suffix=='.zip' else 'results');dest.mkdir(exist_ok=True);shutil.copy2(x,dest/x.name)
for name in ['hcfs','fem','e03','pcf_package']:
 shutil.copytree(p/name,s/'software'/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
fig,ax=plt.subplots(figsize=(5,5));ax.add_patch(Circle((0,0),159,fc='#b9c9d9',ec='black'));ax.add_patch(Circle((0,0),134,fc='white',ec='black'))
for th in np.arange(6)*np.pi/3:
 xy=92*np.array([np.cos(th),np.sin(th)]);ax.add_patch(Circle(xy,42,fc='#b9c9d9',ec='black',lw=.6));ax.add_patch(Circle(xy,41.18,fc='white',ec='black',lw=.5))
ax.add_patch(Circle((0,0),50,fill=False,ls='--',ec='#555555'));ax.set(xlim=(-165,165),ylim=(-165,165),aspect='equal',xlabel='x (µm)',ylabel='y (µm)');fig.tight_layout();fig.savefig(f/'geometry.pdf');plt.close(fig)
r=json.loads((p/'c01_results.json').read_text());fig,ax=plt.subplots(figsize=(6,3.4));
for D in [60,100,120]:
 rows=[x for x in r['rows'] if x['D']==D];ax.plot([x['t'] for x in rows],[100*x['transmission'][0] for x in rows],marker='o',label=f'D = {D} µm')
ax.set(xlabel='Wall thickness (µm)',ylabel='TE wall transmission (%)');ax.legend(frameon=False);fig.tight_layout();fig.savefig(f/'arrow.pdf');plt.close(fig)
r=json.loads((p/'c02_fine_compare.json').read_text());fig,ax=plt.subplots(figsize=(6,3.3));ax.bar(np.arange(2)-.18,[.5729784748848481,.5172089369940347],.36,label='Original search');ax.bar(np.arange(2)+.18,r['span_overlap'],.36,label='Targeted search');ax.axhline(.95,ls='--',color='black',label='Acceptance limit');ax.set(xticks=[0,1],xticklabels=['Principal overlap 1','Principal overlap 2'],ylabel='Squared principal overlap',ylim=(0,1.13));ax.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(f/'overlap.pdf');plt.close(fig)
(s/'README.md').write_text('Computational evidence snapshot. Original scripts retain their original working-directory assumptions. The ZIP archives preserve experiment-specific layouts. Raw eigenpairs are exploratory, not certified sensor losses. No coupled optimisation or spectroscopic validation is represented. Python dependencies are listed in software/pcf_package/requirements.txt.\n')
(s/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+str(x.relative_to(s))+'\n' for x in sorted(s.rglob('*')) if x.is_file() and x.name!='SHA256SUMS.txt'))
