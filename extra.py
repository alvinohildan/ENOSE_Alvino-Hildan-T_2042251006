from process import *
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score
from sklearn.linear_model import RidgeClassifier
from sklearn.decomposition import PCA

def zread(key):return zipfile.ZipFile(OUT/f'{key}_processed.zip')
def addcsv(z,name,df):z.writestr(name,df.to_csv(index=False))
def chart(name,draw,sz=(7.5,3.2)):
 fig,ax=plt.subplots(figsize=sz,layout='constrained');draw(ax);ax.grid(alpha=.22);fig.savefig(FIG/f'{name}.png',dpi=155);plt.close(fig)
def main():
 extra={}
 # Beef: split by whole cut; regression TVC, classification quality. Offline smoothing.
 z=zread('beef');X=[];Y=[];L=[];G=[];times=[]
 for n in z.namelist():
  if not n.startswith('signals/'):continue
  d=pd.read_csv(z.open(n)); c=[i for i in d if i.startswith('MQ')];v=d[c].to_numpy();X.append(v);Y.append(d.TVC.to_numpy());L.append(d.Label.to_numpy());G.extend([Path(n).stem]*len(d));times.extend(d.axis/60)
 z.close();X=np.concatenate(X);Y=np.concatenate(Y);L=np.concatenate(L);G=np.array(G);times=np.array(times);cv=GroupKFold(12);pred=cross_val_predict(make_pipeline(StandardScaler(),Ridge(alpha=10)),X,Y,groups=G,cv=cv);cl=cross_val_predict(make_pipeline(StandardScaler(),RidgeClassifier(alpha=10)),X,L,groups=G,cv=cv);extra['beef']={'mae':float(mean_absolute_error(Y,pred)),'r2':float(r2_score(Y,pred)),'accuracy':float(accuracy_score(L,cl))};trans=[]
 for g in np.unique(G):
  mask=G==g;t=times[mask];truth=L[mask];est=cl[mask]
  for lab in np.unique(truth)[1:]:
   real=np.flatnonzero(truth>=lab);found=np.flatnonzero(est>=lab);trans.append([g,lab,t[real[0]],t[found[0]] if len(found) else np.nan,(t[found[0]]-t[real[0]]) if len(found) else np.nan])
 tr=pd.DataFrame(trans,columns=['cut','target_class','true_min','pred_min','signed_error_min']);extra['beef']['transition_detected']=int(tr.pred_min.notna().sum());extra['beef']['transition_total']=len(tr);extra['beef']['transition_median_abs_error']=float(tr.signed_error_min.abs().median());
 with zipfile.ZipFile(OUT/'beef_processed.zip','a',zipfile.ZIP_DEFLATED) as w:
  addcsv(w,'validation_leave_one_cut.csv',pd.DataFrame({'cut':G,'minute':times,'TVC_true':Y,'TVC_pred':pred,'label_true':L,'label_pred':cl}));addcsv(w,'transition_validation.csv',tr)
 def draw(ax):
  mask=G=='4.Tenderloin';ax.plot(times[mask],Y[mask],label='TVC tercatat');ax.plot(times[mask],pred[mask],label='Prediksi held-out');ax.set(xlabel='Menit',ylabel='TVC (skala file)');ax.legend()
 chart('beef_validation',draw)
 # pork compare descriptors on equal support, deterministic dither only as sensitivity exercise
 with zipfile.ZipFile(RAW/'pork.zip') as z:
  vv=[];labels=[]
  for name,x,t,c,u,lab,meta in records('pork',z):vv.append(x[:60]);labels.append(lab)
 v=np.array(vv);labels=np.array(labels);rng=np.random.default_rng(42)
 def timefeatures(a):
  d=a-a[:,:3].mean(axis=1,keepdims=True);return np.stack([a.mean(axis=1),d.min(axis=1),d.max(axis=1),np.trapezoid(d,axis=1),np.max(abs(np.gradient(a,axis=1)),axis=1)],axis=2).reshape(len(a),-1)
 def dftfeatures(a):return (abs(np.fft.rfft(a-a[:,:3].mean(axis=1,keepdims=True),axis=1)[:,:8,:])/60).reshape(len(a),-1)
 methods={'raw_time':timefeatures(v),'SG_time':timefeatures(signal.savgol_filter(v,5,2,axis=1)),'DFT8':dftfeatures(v),'integral':np.trapezoid(v-v[:,:3].mean(axis=1,keepdims=True),axis=1),'dither_time':timefeatures(v+rng.uniform(-.5,.5,v.shape))}; cv=StratifiedKFold(5,shuffle=True,random_state=42);results={k:cross_val_score(make_pipeline(StandardScaler(),KNeighborsClassifier(5)),x,labels,cv=cv).tolist() for k,x in methods.items()};extra['pork']=results
 with zipfile.ZipFile(OUT/'pork_processed.zip','a',zipfile.ZIP_DEFLATED) as w:addcsv(w,'comparison_features.csv',pd.DataFrame(results))
 chart('pork_validation',lambda ax:(ax.bar(list(results),[np.mean(v)*100 for v in results.values()],yerr=[np.std(v)*100 for v in results.values()]),ax.set(ylabel='Akurasi CV (%)',ylim=(0,100)),ax.tick_params(axis='x',labelsize=9)))
 # NH3 actual combination, and stress test with noise added to held-out condition only
 z=zread('nh3h2'); d=pd.read_csv(z.open('signals/A75.0_B75.0.csv'));comb=pd.read_csv(z.open('combinations.csv'));row=comb[comb.record=='A75.0_B75.0'].iloc[0];extra['nh3h2']={'correlation':float(row.correlation),'var_mean':float(row.var_mean),'var_diff':float(row.var_difference)};z.close()
 chart('nh3_combination',lambda ax:(ax.plot(d.axis,d.z_mean,label='(z8 + z9)/2'),ax.plot(d.axis,d.z_difference,label='z8 - z9'),ax.plot(d.axis,d.z_product,label='z8 × z9',alpha=.6),ax.set(xlabel='Indeks sampel',ylabel='Tak berdimensi'),ax.legend()))
 # fruit: aggregate within same object and maturity label, no temporal merging or interpolation across days
 z=zread('fruit');rs=[]
 for n in z.namelist():
  if not n.startswith('signals/'):continue
  d=pd.read_csv(z.open(n));stem=Path(n).stem;obj=stem.rsplit('_',1)[-1];sensor=stem.split('-')[0];cols=[c for c in d if c.startswith('NIR') or c==sensor]
  for lab,g in d.groupby('label'):
   r={'object':obj,'label':lab,'sensor':sensor,'n':len(g)};r.update({c:float(g[c].median()) for c in cols});rs.append(r)
 z.close();f=pd.DataFrame(rs);valuecols=[c for c in f.columns if c not in ['object','label','sensor','n']];fusion=f.groupby(['object','label'])[valuecols].first().reset_index();complete=fusion[fusion.label!='Unknown'].dropna(subset=valuecols);extra['fruit']={'object_label_pairs':len(fusion),'complete_pairs':len(complete),'objects':int(fusion.object.nunique())}
 with zipfile.ZipFile(OUT/'fruit_processed.zip','a',zipfile.ZIP_DEFLATED) as w:addcsv(w,'fusion_object_label.csv',fusion)
 if len(complete)>10 and len(complete.label.unique())>=2 and complete.object.nunique()>=5:
  cv=GroupKFold(5);p=cross_val_predict(make_pipeline(StandardScaler(),KNeighborsClassifier(3)),complete[valuecols],complete.label,groups=complete.object,cv=cv);extra['fruit']['accuracy']=float(accuracy_score(complete.label,p));withpred=complete[['object','label']].copy();withpred['predicted']=p
  with zipfile.ZipFile(OUT/'fruit_processed.zip','a',zipfile.ZIP_DEFLATED) as w:addcsv(w,'validation_group_object.csv',withpred)
 # PSD figures on each representative; no PSD fruit
 for key in KEYS:
  with zread(key) as z:
   if 'representative_psd.csv' not in z.namelist():continue
   d=pd.read_csv(z.open('representative_psd.csv'));u={'beef':'Hz','pork':'cycles/sample','nh3h2':'cycles/sample','mixed':'Hz','polymer':'Hz','thermal':'cycles/V','calibration':'Hz'}[key]
   chart(key+'_psd',lambda ax:(ax.semilogy(d.frequency,np.maximum(d.raw,1e-30),label='Raw'),ax.semilogy(d.frequency,np.maximum(d.filtered,1e-30),label='Filter'),ax.set(xlabel=u,ylabel='PSD (unit² per unit frekuensi)'),ax.legend()))
 # response design: MA, SG and Butterworth examples normalized frequency
 def response(ax):
  for lab,h in [('MA 15',np.ones(15)/15),('SG 15, p=2',signal.savgol_coeffs(15,2)),('FIR Hamming 41',signal.firwin(41,.1,fs=1))]:
   f,H=signal.freqz(h,fs=1);ax.plot(f,20*np.log10(np.maximum(abs(H),1e-8)),label=lab)
  f,H=signal.sosfreqz(signal.butter(4,.03,fs=1,output='sos'),fs=1);ax.plot(f,40*np.log10(np.maximum(abs(H),1e-8)),label='Butterworth 4, filtfilt');ax.set(xlabel='Siklus/sampel',ylabel='Magnitudo (dB)',ylim=(-100,5));ax.legend(fontsize=8)
 chart('filter_response',response)
 (OUT/'extra_summary.json').write_text(json.dumps(extra,indent=2));print(extra,flush=True)
if __name__=='__main__':main()
