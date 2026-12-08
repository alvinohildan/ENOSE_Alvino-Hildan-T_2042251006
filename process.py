from pathlib import Path
import zipfile,io,json,warnings,argparse
import numpy as np,pandas as pd,scipy,h5py
from scipy import signal,ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score, LeaveOneOut,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error,r2_score,silhouette_score
warnings.filterwarnings('ignore',category=RuntimeWarning)
ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'raw'; OUT=ROOT/'processed'; FIG=ROOT/'report'/'figures'
KEYS=['beef','pork','nh3h2','mixed','polymer','thermal','calibration','fruit']
MATCH=['Dataset for electronic nose from various beef cuts','The dataset for pork adulteration','NH3H2 Gas','Mixed explosives','Multi-Task','Staircase','Calibration chemicals','MOS-Based']
def split_archive(path):
 with zipfile.ZipFile(path) as outer:
  data=io.BytesIO(outer.read('Datasets.zip')) if 'Datasets.zip' in outer.namelist() else path
  with zipfile.ZipFile(data) as z:
   for key,match in zip(KEYS,MATCH):
    with zipfile.ZipFile(RAW/f'{key}.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as w:
     for n in z.namelist():
      if not n.endswith('/') and n.split('/')[1].startswith(match):w.writestr(n,z.read(n))
def read_x(z,part,**kw):return pd.read_excel(io.BytesIO(z.read(next(n for n in z.namelist() if part in n and n.endswith('.xlsx')))),**kw)
def records(key,z):
 ns=sorted(z.namelist())
 if key=='beef':
  for name,d in read_x(z,'e-nose_dataset',sheet_name=None).items():
   c=[i for i in d if str(i).startswith('MQ')];yield name,d[c].to_numpy(float),d.Minute.to_numpy(float)*60,c,'s',name,d[['TVC','Label']]
 elif key=='pork':
  for n in ns:
   if '/Data_Pork_Adulteration/' not in n or '__MACOSX' in n or not n.endswith('.csv'):continue
   d=pd.read_csv(io.BytesIO(z.read(n)),header=None);name=Path(n).stem;yield name,d.iloc[:,:8].to_numpy(float),np.arange(len(d)),['MQ2','MQ4','MQ6','MQ9','MQ135','MQ136','MQ137','MQ138'],'sample',name.split('_')[0],pd.DataFrame({'temperature':d[8],'RH':d[9]})
 elif key=='nh3h2':
  d=pd.read_csv(io.BytesIO(z.read(next(n for n in ns if n.endswith('.csv')))));c=list(d.columns[:10])
  for (a,b),g in d.groupby(['Gas A','Gas B'],sort=False):yield f'A{a}_B{b}',g[c].to_numpy(float),np.arange(len(g)),c,'sample',f'{a},{b}',g[['Gas A','Gas B','Label']]
 elif key=='mixed':
  with h5py.File(io.BytesIO(z.read(next(n for n in ns if n.endswith('.h5'))))) as h:a=h['dataset_1'][:]
  labels=z.read(next(n for n in ns if n.endswith('binary_labels_augmented.txt'))).decode().splitlines();assert len(labels)==len(a)
  for i,x in enumerate(a):yield f'R{i+1:03}',x[:6].T,np.arange(x.shape[1]),[f'MOX{k+1}' for k in range(6)],'s',labels[i],pd.DataFrame({'temperature':x[6]})
 elif key=='polymer':
  x=read_x(z,'Concentration Estimation',header=None,skiprows=2).to_numpy(float);yield 'array',x,np.arange(len(x))*30,[f'IDA{i+1}_S{j+1}' for i in range(8) for j in range(7)],'s','unlabelled',None
 elif key=='thermal':
  x=read_x(z,'/data.xlsx',header=None).to_numpy(float);lab=read_x(z,'/label.xlsx',header=None).to_numpy().ravel()
  for i,r in enumerate(x):yield f'R{i+1:03}',r.reshape(30,15).T,2.6+.2*np.arange(15),[f'S{j+1:02}' for j in range(30)],'V',str(lab[i]),None
 elif key=='calibration':
  for n in ns:
   if '/dataset/' not in n or not n.endswith('.txt'):continue
   rows=[l.split() for l in z.read(n).splitlines() if len(l.split())>=51];name=Path(n).stem
   if not rows:continue
   d=pd.DataFrame([r[5:51] for r in rows]).apply(lambda c:pd.to_numeric(c.str.decode('ascii',errors='replace'),errors='coerce'));t=pd.to_datetime([r[2].decode()+' '+r[3].decode() for r in rows],errors='coerce');sec=(t-t[0]).total_seconds().to_numpy();yield name,d.iloc[:,7:].to_numpy(float),sec,[f'G{j+1:02}' for j in range(39)],'s',name.split('-')[1],pd.DataFrame(d.iloc[:,:7].to_numpy(),columns=[f'ENV{j+1}' for j in range(7)])
 elif key=='fruit':
  for n in ns:
   if not n.endswith('.csv'):continue
   d=pd.read_csv(io.BytesIO(z.read(n)));d=d.rename(columns={'level':'label'});d['label']=d['label'].fillna('Unknown') if 'label' in d else 'Unknown';parts=d.value.astype(str).str.split(':',n=1,expand=True);d['object']=parts[0];vals=parts[1].str.split(',',expand=True).apply(pd.to_numeric,errors='coerce');c=[f'NIR{i+1}' for i in range(vals.shape[1])] if 'nir' in n else [Path(n).stem.split('-gas')[0]];vals.columns=c;d=pd.concat([d,vals],axis=1);d['t']=pd.to_datetime(d.created_at,utc=True,errors='coerce')
   for obj,g in d.groupby('object'):
    g=g.sort_values('t').reset_index(drop=True);t=(g.t-g.t.iloc[0]).dt.total_seconds().to_numpy();yield f'{Path(n).stem}_{obj}',g[c].to_numpy(float),t,c,'irregular_s','mixed',g[['label','created_at','id','feed_id']]
def conv(x,h):
 x=np.asarray(x,float);y=np.zeros(len(x)+len(h)-1)
 for j,v in enumerate(h):y[j:j+len(x)]+=v*x
 return y
def selftest():
 assert np.allclose(conv([1,2,3],[1,-1,2]),[1,1,3,1,6]);n=np.arange(64);x=2*np.cos(2*np.pi*5*n/64);D=np.exp(-2j*np.pi*np.outer(n,n)/64)@x;F=np.fft.fft(x);assert np.allclose(D,F,atol=1e-10);assert np.isclose(np.sum(x*x),np.sum(abs(F)**2)/64);assert np.isclose(2*abs(F[5])/64,2);return {'dft_fft_max_error':float(np.max(abs(D-F))),'parseval_error':float(abs(np.sum(x*x)-np.sum(abs(F)**2)/64))}
def run(key):
 m={'beef':15,'pork':5,'nh3h2':15,'mixed':9,'polymer':9,'thermal':5,'calibration':5,'fruit':3}[key];rows=[];feats=[];model=[];reps=None;combos=[]
 with zipfile.ZipFile(RAW/f'{key}.zip') as z,zipfile.ZipFile(OUT/f'{key}_processed.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as w:
  for name,x,t,c,unit,label,meta in records(key,z):
   N,C=x.shape;dt=np.diff(t);step=float(np.nanmedian(dt)) if len(dt) else np.nan;uniform=bool(len(dt) and np.isfinite(dt).all() and step>0 and np.allclose(dt,step,rtol=.01,atol=1e-6));invalid=~np.isfinite(x);sat=np.zeros_like(invalid)
   if key=='calibration':sat=x < -1000;invalid|=sat
   bad=invalid.mean(axis=0)>.01 if key=='calibration' else invalid.any(axis=0)
   if key=='calibration':
    for j in range(C):
     ids=np.flatnonzero(invalid[:,j]);runs=np.split(ids,np.where(np.diff(ids)>1)[0]+1);bad[j]|=any(len(r)>5 for r in runs)
   a=x.copy();a[invalid]=np.nan
   for j in range(C):
    if bad[j]:a[:,j]=np.nan
    elif invalid[:,j].any():
     good=np.flatnonzero(~invalid[:,j]);a[:,j]=np.interp(np.arange(N),good,a[good,j])
   if key=='fruit':
    gaps=np.r_[True,(dt>3*step)|(dt<=0)|~np.isfinite(dt)] if N>1 else np.ones(N,bool)
    if N>1:gaps[1:]|=meta.label.to_numpy()[1:]!=meta.label.to_numpy()[:-1]
    seg=np.cumsum(gaps);y=a.copy();alt=a.copy();uniform=False
    for s in np.unique(seg):
     idx=np.flatnonzero(seg==s)
     if len(idx)>=3:y[idx]=ndimage.median_filter(a[idx],size=(3,1),mode='nearest');alt[idx]=ndimage.uniform_filter1d(a[idx],size=3,axis=0,mode='nearest')
   else:
    seg=np.ones(N,int);mm=max(1,min(m,N if N%2 else N-1));alt=ndimage.uniform_filter1d(a,size=mm,axis=0,mode='reflect') if mm>1 else a.copy()
    if key=='calibration':y=ndimage.median_filter(a,size=(mm,1),mode='nearest');y[:,bad]=np.nan
    elif key=='mixed' and N>15:y=signal.sosfiltfilt(signal.butter(4,.03,fs=1,output='sos'),a,axis=0)
    else:y=signal.savgol_filter(a,mm,min(2,mm-1),axis=0,mode='interp') if mm>=3 else a.copy()
   base=np.nanmean(y[:max(1,int(.05*N))],axis=0);centered=y-base
   rough=lambda v:np.sqrt(np.nanmean(np.diff(v,axis=0)**2,axis=0)) if N>1 else np.full(C,np.nan)
   rr,ra,ry=rough(a),rough(alt),rough(y);residual=np.sqrt(np.nanmean((a-y)**2,axis=0));F=np.full((C,8),np.nan);dom=np.full(C,np.nan);parse=np.full(C,np.nan);high=np.full(C,np.nan)
   if uniform and N>=3:
    fft=np.fft.rfft(centered,axis=0);k=min(8,len(fft));F[:,:k]=abs(fft[:k].T)/N;raw0=a-np.nanmean(a,axis=0);Y=y-np.nanmean(y,axis=0);fr=np.fft.rfftfreq(N,step);win=signal.windows.hann(N,sym=False);A=abs(np.fft.rfft(raw0*win[:,None],axis=0))
    for j in np.flatnonzero(~bad):
     if A[1:,j].max()>0:dom[j]=fr[1+np.argmax(A[1:,j])]
    parse=np.abs(np.sum(raw0**2,axis=0)-np.sum(abs(np.fft.fft(raw0,axis=0))**2,axis=0)/N)/np.maximum(np.sum(raw0**2,axis=0),1e-15)
    p=abs(np.fft.rfft(raw0,axis=0))**2;q=abs(np.fft.rfft(Y,axis=0))**2;mask=fr>=.25/step;den=np.sum(p[mask],axis=0);high=np.divide(np.sum(q[mask],axis=0),den,out=np.full(C,np.nan),where=den>0)
   integ=np.trapezoid(centered,x=t,axis=0) if uniform else np.full(C,np.nan);slope=np.nanmax(abs(np.gradient(y,step,axis=0)),axis=0) if uniform and N>1 else np.full(C,np.nan)
   mean=np.nanmean(y,axis=0);lo=np.nanmin(centered,axis=0);hi=np.nanmax(centered,axis=0);tail=np.nanmean(y[-max(1,N//10):],axis=0)
   for j,ch in enumerate(c):feats.append([name,label,ch,N,unit,step,uniform,int(invalid[:,j].sum()),bool(bad[j]),base[j],mean[j],lo[j],hi[j],tail[j],integ[j],slope[j],rr[j],ra[j],ry[j],residual[j],dom[j],parse[j],high[j],*F[j]])
   pair=(7,8) if key=='nh3h2' else (0,1);combo=None
   if C>max(pair) and not bad[list(pair)].any() and key!='fruit':
    p=a[:,list(pair)];s=p.std(axis=0);zz=(p-p.mean(axis=0))/np.where(s>0,s,1);combo=np.c_[zz.mean(axis=1),zz[:,0]-zz[:,1],zz[:,0]*zz[:,1]];combos.append([name,c[pair[0]],c[pair[1]],float(np.corrcoef(zz.T)[0,1]),float(np.var(combo[:,0])),float(np.var(combo[:,1]))])
   df=pd.DataFrame(y,columns=c);df.insert(0,'axis',t);df.insert(1,'segment',seg)
   if combo is not None:df[['z_mean','z_difference','z_product']]=combo
   if meta is not None:df=pd.concat([df,meta.reset_index(drop=True)],axis=1)
   w.writestr('signals/'+name+'.csv',df.to_csv(index=False,float_format='%.9g'))
   rows.append([name,label,N,C,unit,step,uniform,int(invalid.sum()),int(sat.sum()),int(bad.sum()),len(np.unique(seg)),int(np.sum(dt<=0)),float(np.nanmax(dt)) if len(dt) else np.nan])
   if not bad.any() and uniform and N>=3:
    if key=='pork':
     v=signal.savgol_filter(a[:60],5,2,axis=0); d=v-v[:3].mean(axis=0); model.append((name,label,np.stack([v.mean(axis=0),d.min(axis=0),d.max(axis=0),np.trapezoid(d,axis=0),np.max(abs(np.gradient(v,axis=0)),axis=0)],axis=1).ravel()))
    else:model.append((name,label,np.stack([mean,lo,hi,integ,slope],axis=1).ravel()))
   wanted={'beef':'4.Tenderloin','pork':'S000_10','nh3h2':'A75.0_B75.0','mixed':'R001','polymer':'array','thermal':'R001','calibration':'','fruit':'mq135-gas-apple_apple1'}[key]
   if reps is None or name==wanted:
    good=np.flatnonzero(~bad);j=7 if key=='nh3h2' else 3 if key=='mixed' else 0;j=j if j in good else (good[0] if len(good) else 0);reps=(name,t.copy(),a[:,j].copy(),alt[:,j].copy(),y[:,j].copy(),c[j],unit,uniform,step,seg.copy())
  audit=pd.DataFrame(rows,columns=['record','label','N','C','axis_unit','median_step','uniform','invalid_values','below_minus1000','excluded_channels','segments','nonpositive_dt','max_dt']);ft=pd.DataFrame(feats,columns=['record','label','channel','N','axis_unit','step','uniform','invalid','excluded','baseline','mean','min_delta','max_delta','tail_mean','integral_delta','max_abs_slope','rough_raw','rough_MA','rough_final','residual_RMS','dominant_frequency','parseval_relative_error','high_band_ratio']+[f'DFT_{i}_abs_over_N' for i in range(8)])
  w.writestr('audit.csv',audit.to_csv(index=False));w.writestr('features.csv',ft.to_csv(index=False));w.writestr('combinations.csv',pd.DataFrame(combos,columns=['record','channel_a','channel_b','correlation','var_mean','var_difference']).to_csv(index=False))
  name,t,a,b,y,ch,unit,uniform,step,seg=reps;freq_unit={'s':'Hz','V':'cycles/V','sample':'cycles/sample'}.get(unit,'none');fr=None
  if uniform and np.isfinite(a).all():
   win=signal.windows.hann(len(a),sym=False);fr=np.fft.rfftfreq(len(a),step)
   def amp(v):
    v=abs(np.fft.rfft((v-v.mean())*win))/win.sum();v[1:-1 if len(a)%2==0 else None]*=2;return v
   f,p=signal.welch(a,fs=1/step,nperseg=min(128,len(a)));_,q=signal.welch(y,fs=1/step,nperseg=min(128,len(a)));w.writestr('representative_fft.csv',pd.DataFrame({'frequency':fr,'raw':amp(a),'MA':amp(b),'filtered':amp(y)}).to_csv(index=False));w.writestr('representative_psd.csv',pd.DataFrame({'frequency':f,'raw':p,'filtered':q}).to_csv(index=False))
  fig,axs=plt.subplots(3,1,figsize=(8,6.8),layout='constrained');ax=axs[0];ax.plot(t,a,label='Raw valid',lw=.8);ax.plot(t,b,label='Moving average',lw=1);ax.plot(t,y,label='Filter terpilih',lw=1);ax.set(ylabel='Nilai kanal',title=f'{name} | {ch}');ax.legend(fontsize=8,ncol=3);axs[1].plot(t,a-y,lw=.8);axs[1].set(ylabel='Raw - hasil',xlabel=unit,title='Residual (bukan noise terukur)')
  if fr is not None:axs[2].plot(fr,amp(a),label='Raw');axs[2].plot(fr,amp(y),label='Filter');axs[2].set(xlabel=freq_unit,ylabel='Amplitudo satu sisi',title='FFT Hann, DC dihilangkan');axs[2].legend(fontsize=8)
  else:axs[2].plot(t[1:],np.diff(t),'.',ms=3);axs[2].set(xlabel='Waktu relatif (s)',ylabel='Interval (s)',title='Audit interval; FFT tidak diterapkan');axs[2].set_yscale('symlog')
  for ax in axs:ax.grid(alpha=.22)
  fig.savefig(FIG/f'{key}.png',dpi=145);plt.close(fig)
  extra={}
  if key=='polymer':
   der=signal.savgol_filter(a,9,2,deriv=1,delta=30);mad=np.median(abs(der-np.median(der)));peaks,_=signal.find_peaks(der,height=np.median(der)+4*mad,distance=40);template=a[:80]-a[:80].mean();corr=signal.correlate(a-a.mean(),template,mode='valid')/(np.linalg.norm(a-a.mean())*np.linalg.norm(template));f,ts,S=signal.stft(a,fs=1/30,nperseg=128,noverlap=112);fig,ax=plt.subplots(figsize=(8,3),layout='constrained');im=ax.pcolormesh(ts/3600,f*3600,20*np.log10(np.maximum(abs(S),1e-9)),shading='auto');ax.set(xlabel='Waktu (jam)',ylabel='Siklus/jam',ylim=(0,12));fig.colorbar(im,ax=ax,label='Magnitudo (dB re 1 unit)');fig.savefig(FIG/'polymer_stft.png',dpi=145);plt.close(fig);w.writestr('polymer_derivative.csv',pd.DataFrame({'time_s':t,'SG_derivative':der,'candidate_onset':np.isin(np.arange(len(t)),peaks)}).to_csv(index=False));w.writestr('polymer_correlation.csv',pd.DataFrame({'lag_s':t[:len(corr)],'correlation':corr}).to_csv(index=False));extra={'onset_candidates':len(peaks)}
  if key=='mixed':w.writestr('representative_dynamic_compensation.csv',pd.DataFrame({'time_s':t,'measured':a,'compensated_tau6':a+6*signal.savgol_filter(a,9,2,deriv=1,delta=1)}).to_csv(index=False))
  result={'records':len(audit),'rows':int(audit.N.sum()),'channels_min':int(audit.C.min()),'channels_max':int(audit.C.max()),'median_N':float(audit.N.median()),'invalid':int(audit.invalid_values.sum()),'excluded_channels':int(audit.excluded_channels.sum()),'records_excluded_channels':int((audit.excluded_channels>0).sum()),'uniform_records':int(audit.uniform.sum()),'segments':int(audit.segments.sum()),'rep':name,'channel':ch,'step':step,'rep_N':len(a),'median_rough_ratio_MA':float((ft.rough_MA/ft.rough_raw.replace(0,np.nan)).median()),'median_rough_ratio_final':float((ft.rough_final/ft.rough_raw.replace(0,np.nan)).median()),'parseval_max':float(ft.parseval_relative_error.max()),'rep_frequency_unit':freq_unit,**extra}
  if key=='nh3h2' and model:
   X=np.array([r[2] for r in model]);Y=np.array([[float(i) for i in r[1].split(',')] for r in model]);pred=cross_val_predict(make_pipeline(StandardScaler(),Ridge(alpha=10)),X,Y,cv=LeaveOneOut());result.update(mae=mean_absolute_error(Y,pred,multioutput='raw_values').tolist(),r2=r2_score(Y,pred,multioutput='raw_values').tolist());w.writestr('validation.csv',pd.DataFrame(np.c_[Y,pred],columns=['A_true','B_true','A_pred','B_pred']).to_csv(index=False))
  if key in ('pork','thermal') and model:
   X=np.array([r[2] for r in model]);Y=np.array([r[1] for r in model]);cv=StratifiedKFold(5,shuffle=True,random_state=42);scores=cross_val_score(make_pipeline(StandardScaler(),KNeighborsClassifier(5)),X,Y,cv=cv);result.update(cv_accuracy=scores.tolist());w.writestr('validation.csv',pd.DataFrame({'fold':np.arange(1,6),'accuracy':scores}).to_csv(index=False))
  if key=='calibration' and model:
   X=np.array([r[2] for r in model]);batches=np.array(['B2' if r[0].startswith('202204') else 'B1' for r in model]);chem=np.array([r[1] for r in model]);vals={}
   for lab in np.unique(chem):
    mask=chem==lab
    if len(np.unique(batches[mask]))==2 and mask.sum()>2:vals[lab]=float(silhouette_score(StandardScaler().fit_transform(X[mask]),batches[mask]))
   result['silhouette']=vals
 print(key,result,flush=True);return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--only',choices=KEYS);args=p.parse_args()
 for d in (RAW,OUT,FIG):d.mkdir(parents=True,exist_ok=True)
 if args.archive:split_archive(args.archive)
 results={'tests':selftest(),'versions':{'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__}};dest=OUT/'summary.json'
 if args.only and dest.exists():results.update(json.loads(dest.read_text()))
 for key in ([args.only] if args.only else KEYS):results[key]=run(key);dest.write_text(json.dumps(results,indent=2))
