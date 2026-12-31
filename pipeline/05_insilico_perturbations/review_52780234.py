"""E0/E3 formal audit. Run from article root."""
import os
os.environ['VECLIB_MAXIMUM_THREADS']='1'
import numpy as np,pandas as pd
from pathlib import Path
root=Path('full_cohort_data')
out=root/'mechanism_checks/formal_review'
out.mkdir(exist_ok=True,parents=True)
table=Path.home()/'Documents/UKBiobank/table'
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests
rng=np.random.default_rng(52780234)
B=3000
ids=[];e0=[];sim=[];tests=[];labels=[]
u,v=np.triu_indices(8)
sizes=np.bincount(np.load('full_cohort_pipeline/atlas_meta_376.npz')['yeo7'].astype(int))[1:]
within=(u==v)&(v<7);between=(u!=v)&(v<7)
for fig in [7,8]:
 d=np.load(next((out.parent/'E3_full').glob(f'e3_fig{fig}_*.npz')))
 a=pd.read_csv(next((root/f'fig{fig}_outputs').glob('*heldout_unified70k*.csv'))).set_index('eid').loc[d['eids']]
 print(fig,len(a),a.sex.value_counts().to_dict(),a.age.min(),a.age.max())
 ids.extend(d['eids'])
 c=d['conditions'];y=d['e0'];w=d['budgets'];z=d['blk36_z']
 assert all(np.isfinite(d[k]).all() for k in ['blk36_z','blk36_raw','e0','budgets'])
 net=np.array([z[:,:,within][:,:,k]-np.average(z[:,:,(between&((u==k)|(v==k)))],axis=-1,weights=np.delete(sizes,k)) for k in range(7)]).mean(0)
 edge=np.average(z[:,:,within],axis=-1,weights=sizes*(sizes-1))-np.average(z[:,:,between],axis=-1,weights=sizes[u[between]]*sizes[v[between]])
 print('budget spread',abs(w[:,1::2]-w[:,2::2]).max() if fig==7 else np.ptp(w[:,1:],axis=1).max(),'e0 errors',abs(edge-y[:,:,0]).max(),abs(net-y[:,:,1]).max())
 assert np.allclose(edge,y[:,:,0]) and np.allclose(net,y[:,:,1])
 ix=rng.integers(100,size=(B,100))
 raw=d['blk36_raw']
 delta=raw-raw[:,0:1]
 means=np.concatenate([delta.mean(0)[None],delta[ix].mean(1)])
 sim.extend(means[:,1:].transpose(1,0,2));labels.extend(c[1:])
 contrasts=[(k,0) for k in range(1,5)]+([(1,2),(3,4)] if fig==7 else [(1,2),(1,3),(1,4)])
 for i,j in contrasts:
  lab=c[i] if not j else c[i]+' minus '+c[j]
  tests.append((lab,len(sim)-5+i,len(sim)-5+j if j else None))
  for h,m in enumerate(d['e0_names']):
   diff=y[:,i,h]-y[:,j,h];t=ttest_1samp(diff,0)
   e0.append([fig,lab,m,diff.mean(),*t.confidence_interval(),t.pvalue,(diff>0).sum()])
assert len(set(ids))==200
e0=pd.DataFrame(e0,columns=['fig','contrast','metric','mean','lo','hi','p','positive'])
e0['q65']=multipletests(e0.p,method='fdr_bh')[1];e0.to_csv(out/'E0.csv',index=False)
sim=np.array(sim)
nets='Vis SMN DAN SN Lim FPN DMN Sub'.split()
blocks=[nets[a]+'_'+nets[b] for a,b in zip(u,v)]
cols=['blk_'+a+'_fc' for a in blocks]
def features(t):
 return pd.read_csv(root/f'step1_extracted/ukb_gec_features_inst{t}.csv',usecols=cols+['eid','sc_max','r_comp'])
a=features(2);b=features(3)
cv=['Sex_0_0','BMI','t1_vol_eTIV_2_0','fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0','sc_max','r_comp']
cov=pd.read_csv(root/'ukb_master_covariates_inst2.csv',usecols=['eid','AgeAttend_2_0','Centre_2_0','fmri_all_mean_3_0','fmri_tSNR_clean_3_0']+cv[:-2])
x=a[~a.eid.isin(ids)].merge(cov,on='eid',validate='1:1')
c=x[cv].fillna(x[cv].median())
X=np.column_stack([pd.get_dummies(x.Centre_2_0).astype(float),(c-c.mean())/c.std(),x.AgeAttend_2_0])
cross=np.linalg.lstsq(X,x[cols],rcond=None)[0][-1]*10
# HC0 influence multiplier bootstrap of cross-sectional slope
yy=x[cols].to_numpy()
res=yy-np.einsum('ij,jk->ik',X,np.linalg.lstsq(X,yy,rcond=None)[0])
weights=np.linalg.lstsq(X.T,np.eye(X.shape[1])[-1],rcond=None)[0]*10
inf=res*weights[:,None]
covb=np.einsum('ij,ik->jk',inf,inf)
crossboot=np.vstack([cross,cross+np.einsum('ij,kj->ik',rng.standard_normal((B,len(cross))),np.linalg.cholesky(covb))])
df=a.merge(b,on='eid',suffixes=('_2','_3'),validate='1:1')
n0=len(df)
df=df[~df.eid.isin(ids)].merge(cov,on='eid',validate='1:1')
for f,keys in [('UKB_AttendDate',['AttendDate_2_0','AttendDate_3_0']),('UKB_Basic',['Centre_3_0'])]:
 df=df.merge(pd.read_csv(table/(f+'.csv'),sep=';' if f=='UKB_Basic' else ',',usecols=['eid']+keys),on='eid',how='left',validate='1:1')
df['dt']=(pd.to_datetime(df.AttendDate_3_0)-pd.to_datetime(df.AttendDate_2_0)).dt.days/365.25
df=df[df.dt.between(.5,10)]
t=df.dt.to_numpy()[:,None]
Y=(df[[c+'_3' for c in cols]].values-df[[c+'_2' for c in cols]].values)*10/t
X=df[['AgeAttend_2_0','Sex_0_0','dt']].join(pd.get_dummies(df.Centre_2_0,prefix='s',drop_first=True,dtype=float)).to_numpy()
D=np.column_stack([(df[f+'_3'+k]-df[f+'_2'+k]).values for f,k in [('fmri_all_mean','_0'),('fmri_tSNR_clean','_0'),('r_comp',''),('sc_max','')]])/t
assert np.isfinite(np.column_stack([Y,X,D])).all()
print('cross n, paired before/after, years, unknown repeat site, changed known',len(x),n0,len(df),t.mean(),df.Centre_3_0.isna().sum(),((df.Centre_3_0!=df.Centre_2_0)&df.Centre_3_0.notna()).sum())
models={'raw':[],'quality':[0,1],'quality_fit':[0,1,2],'quality_sc':[0,1,3],'quality_fit_sc':[0,1,2,3]}
def fit(ix):
 z=X[ix];e=D[ix];f=Y[ix]
 # centered demographics/site; quality and fit evaluated at zero change
 Z=np.column_stack([np.ones(len(ix)),z-z.mean(0),e])
 G=np.einsum('ij,ik->jk',Z,Z);H=np.einsum('ij,ik->jk',Z,f)
 r=[f.mean(0)]
 for add in list(models.values())[1:]:
  q=list(range(Z.shape[1]-4))+[Z.shape[1]-4+h for h in add]
  r.append(np.linalg.solve(G[np.ix_(q,q)],H[q])[0])
 return r
est=np.array([fit(np.arange(len(Y)))]+[fit(rng.integers(0,len(Y),len(Y))) for _ in range(B)])
assert np.isfinite(est).all()
pd.DataFrame(dict(block=blocks,cross=cross,**dict(zip(labels,sim[:,0])),**dict(zip(models,est[0])))).to_csv(out/'maps.csv',index=False)
def tr(x,scope):
 mask=v<7 if scope.startswith('28') else np.ones(len(u),bool)
 if scope=='between21':mask=between
 a=x[...,mask]
 if scope.endswith('adj'):
  m=(u==v)[mask]
  a=a-np.where(m,a[...,m].mean(-1,keepdims=True),a[...,~m].mean(-1,keepdims=True))
 a=a-a.mean(-1,keepdims=True)
 return a/np.linalg.norm(a,axis=-1,keepdims=True)
rows=[]
def assess(label,E):
 for scope in ['36','28','36adj','28adj','between21']:
  r=np.einsum('bij,ij->bi',tr(sim,scope),tr(E,scope))
  for nm,i,j in tests:
   a=r[i] if j is None else r[i]-r[j]
   rows.append([label,scope,nm,a[0],*np.quantile(a[1:],[.025,.975])])
assess('cross',crossboot)
for k,n in enumerate(models):assess(n,est[:,k])
kin=pd.read_csv(table/'UKB_Kinship.csv').set_index('eid').Kinship_status
pool=np.flatnonzero(df.eid.map(kin).values==0)
print('kin0 n',len(pool))
assess('kin0',np.array([fit(pool)[1]]+[fit(rng.choice(pool,len(pool)))[1] for _ in range(B)]))
result=pd.DataFrame(rows,columns=['map','scope','contrast','r','lo','hi'])
assert np.isfinite(result[['r','lo','hi']]).all().all()
result.to_csv(out/'E3.csv',index=False)
diag=[]
for fig in [7,8]:
 d=np.load(next((out.parent/'E3_full').glob(f'e3_fig{fig}_*.npz')))
 raw=d['blk36_raw'];bad=(np.abs(raw)>.95).any((1,2))
 print(fig,'high abs any',bad.sum())
 for i,c in enumerate(d['conditions'][1:],1):
  delta=raw[:,i]-raw[:,0]
  for label,ref in [('cross',cross),('quality',est[0,1])]:
   def corr(x):return np.einsum('...i,i->...',tr(x,'36'),tr(ref,'36'))
   ind=corr(delta)
   diag.append([c,label,np.median(ind),sum(ind>0),corr(np.median(delta,0)),corr(delta[~bad].mean(0)),corr(tr(delta,'36').mean(0)),(~bad).sum()])
 if fig==8:
  from scipy.stats import wilcoxon
  for j in [2,3,4]:
   dif=d['e0'][:,1,0]-d['e0'][:,j,0]
   print(j,'hub minus comparator signed',np.mean(dif),np.median(dif),sum(dif>0),wilcoxon(dif).pvalue,np.mean(dif[~bad]),ttest_1samp(dif[~bad],0).pvalue)
df=pd.DataFrame(diag,columns='condition reference median_indiv n_positive median_map no_high unit_norm n_kept'.split())
df.to_csv(out/'checks.csv',index=False)
print(df.round(3).to_string(index=False))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'font.size':10,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,sharey=True,figsize=(10.5,4.6))
for ax,key,title in zip(axes,['cross','quality'],['Cross-sectional age slopes  ·  36,321','Within-person change  ·  2,478 pairs']):
 tab=result[(result['map']==key)&(result.scope=='36')].set_index('contrast')
 ax.axvline(0,color='#9ca3af',lw=.8,ls='--');ax.axhline(3.5,color='#ddd',lw=.7)
 for h,l in enumerate(labels):
  t=tab.loc[l];col=['#ab4831','#586778','#ab4831','#586778'] [h] if h<4 else '#007570'
  ax.plot([t.lo,t.hi],[h,h],lw=1.8,color=col);ax.scatter(t.r,h,color=col,s=28)
  ax.text(.98,h,f'{t.r:+.3f}',ha='right',va='center',fontsize=9,color=col)
 ax.set(xlim=(-.85,1),ylim=(7.6,-.7),xticks=[-.75,-.5,-.25,0,.25,.5,.75],xlabel='Spatial Pearson r')
 ax.tick_params(axis='y',length=0)
 ax.set_title(title,fontsize=11,loc='left',fontweight='bold',pad=12)
axes[0].set_yticks(range(8),['Comp 50%','Coop matched 50%','Comp 100%','Coop matched 100%','AssocHub +7.5%','SensoryCtrl +7.5%','Lifestyle +7.5%','Global +7.5%'])
fig.subplots_adjust(left=.19,right=.98,bottom=.20,top=.89,wspace=.12)
fig.text(.19,.025,'36 FC blocks  ·  Group mean perturbation maps  ·  100 younger and 100 older models  ·  Pointwise 95% intervals',fontsize=9,color='#475569')
for ext in ['pdf','png']:fig.savefig(out/('E3_alignment.'+ext),dpi=180)
