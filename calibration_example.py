from process import *
# Select the first regular, varying, fully valid gas channel from the audit.
with zipfile.ZipFile(OUT/'calibration_processed.zip') as z:
 audit=pd.read_csv(z.open('audit.csv')); ft=pd.read_csv(z.open('features.csv')); valid=ft[(ft.uniform==True)&(ft.excluded==False)&(ft.invalid==0)&(ft.rough_raw>0)]
 row=valid.iloc[0]; record=row.record; ch=row.channel
with zipfile.ZipFile(RAW/'calibration.zip') as z:
 for n,x,t,c,u,lab,meta in records('calibration',z):
  if n==record:break
j=c.index(ch);a=x[:,j];y=ndimage.median_filter(a,5,mode='nearest');f,p=signal.welch(a,fs=1,nperseg=128);_,q=signal.welch(y,fs=1,nperseg=128)
fig,ax=plt.subplots(figsize=(7.5,3.2),layout='constrained');ax.semilogy(f,np.maximum(p,1e-30),label='Raw');ax.semilogy(f,np.maximum(q,1e-30),label='Median 5');ax.set(xlabel='Hz',ylabel='PSD (unit²/Hz)',title=f'{record} | {ch}');ax.legend();ax.grid(alpha=.2);fig.savefig(FIG/'calibration_psd.png',dpi=150);plt.close(fig)
with zipfile.ZipFile(OUT/'calibration_processed.zip','a',zipfile.ZIP_DEFLATED) as z:z.writestr('uniform_example_psd.csv',pd.DataFrame({'record':record,'channel':ch,'frequency_Hz':f,'raw_psd':p,'median_psd':q}).to_csv(index=False))
print(record,ch)
