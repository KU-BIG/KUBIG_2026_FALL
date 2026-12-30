from common import *
c=json.loads((ROOT/'config.json').read_text());src=REPO/c['source_run'];out=ROOT/'prepared';out.mkdir(exist_ok=False)
records=[];inputs={};allB=[];seedinfo={};extra=[]
for seed in c['seeds']:
 p=src/f'seed_{seed}/D';train=pd.read_csv(p/'training.csv').values;mask=pd.read_csv(p/'intervention_mask.csv').values
 assert train.shape==(224,4) and not mask[:,1].any()
 inputs[str((p/'training.csv').relative_to(REPO))]=sha(p/'training.csv');inputs[str((p/'intervention_mask.csv').relative_to(REPO))]=sha(p/'intervention_mask.csv')
 allB.extend(train[:,1]);groups=row_groups(mask)
 for group,keep in groups.items():
  for j,g in enumerate(GENES):
   values=train[keep,j];q=np.quantile(values,[0,.05,.25,.5,.75,.95,1]);records.append(dict(seed=seed,training_condition='D',row_group=group,gene=g,n=len(values),min=q[0],q05=q[1],q25=q[2],q50=q[3],q75=q[4],q95=q[5],max=q[6],mean=values.mean()))
   if g=='B' and group in ['all','D_likelihood_active']:extra.extend(q);extra.append(values.mean())
 eligible=np.flatnonzero(groups['D_likelihood_active']);ac=train[eligible][:,[0,2]];scale=np.maximum(np.quantile(ac,.75,axis=0)-np.quantile(ac,.25,axis=0),1e-8);dist=np.sum(((ac-np.median(ac,axis=0))/scale)**2,axis=1);anchor=int(eligible[np.argmin(dist)])
 q=np.quantile(train[:,1],[0,.05,.25,.5,.75,.95,1]);seedinfo[str(seed)]={'B_min':q[0],'B_q05':q[1],'B_q25':q[2],'B_q50':q[3],'B_q75':q[4],'B_q95':q[5],'B_max':q[6],'anchor_row':anchor,'anchor_values':train[anchor].tolist()}
allB=np.array(allB);near=float(c['near_zero_max_fraction_pooled_B_median']*np.median(allB));h=float(c['sensitivity_step_fraction_pooled_B_IQR']*(np.quantile(allB,.75)-np.quantile(allB,.25)))
grid=np.unique(np.r_[np.linspace(0,allB.max(),c['regular_grid_points']),np.linspace(0,near,c['near_zero_points']),extra]);assert h>0 and near<allB.min()
dump(out/'grid_lock.json',{'grid':grid,'near_zero_max':near,'finite_difference_h':h,'seed_info':seedinfo,'training_input_sha256':inputs,'defined_from_training_only':True,'config_sha256':sha(ROOT/'config.json')})
pd.DataFrame(records).to_csv(out/'training_ranges.csv',index=False)
print('TRAINING_ONLY_GRID',len(grid),'near_zero',near,'h',h);print(pd.DataFrame(records).query("gene=='B' and row_group=='all'").to_string(index=False))
