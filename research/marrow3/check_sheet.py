import sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; DIR=os.environ.get('LEGS','D:/interior_enhance_ct/legs'); ids=sys.argv[2:]; rows=[(i,s) for i in ids for s in ('left','right')]
cols=['hip ball, front view','thigh, 1/4','thigh, middle','thigh, 3/4','knee ball, side view','knee ball, front view','knee ball, across','lower leg, 1/3','lower leg, 2/3']
fig,ax=plt.subplots(len(rows),len(cols),figsize=(1.9*len(cols),1.95*len(rows)),facecolor='#111')
for r,(i,s) in enumerate(rows):
    d=np.load((DIR+'/%s.npz'%i)); m=json.load(open((DIR+'/%s.json'%i))).get(s,{})
    g=lambda k: d[k+'_'+s] if k+'_'+s in d.files else None
    hip,th,kn,sh=g('hip'),g('thigh'),g('knee'),g('shank'); ims=[None]*9
    if hip is not None: ims[0]=hip[:,hip.shape[1]//2,:]
    if th is not None: ims[1:4]=[th[int(len(th)*f)] for f in (0.25,0.5,0.75)]
    if kn is not None: n=kn.shape[0]; ims[4]=kn[:,:,n//2]; ims[5]=kn[:,n//2,:]; ims[6]=kn[n//2]
    if sh is not None: ims[7:9]=[sh[int(len(sh)*f)] for f in (0.33,0.67)]
    for c in range(9):
        a=ax[r,c]; a.set_xticks([]); a.set_yticks([]); a.set_facecolor('#111')
        for sp in a.spines.values(): sp.set_visible(False)
        if ims[c] is None: a.text(0.5,0.5,'not in this scan',color='#666',ha='center',va='center',transform=a.transAxes,fontsize=8)
        else: a.imshow(np.clip((ims[c]+160.)/400,0,1),cmap='gray',vmin=0,vmax=1)
        if r==0: a.set_title(cols[c],color='w',fontsize=9)
    an=m.get('angles',{}); ax[r,0].set_ylabel('scan %s %s\nknee %s deg'%(i,s,'%.0f'%an['knee_angle'] if 'knee_angle' in an else '-'),color='w',fontsize=8)
plt.subplots_adjust(left=0.035,right=0.998,top=0.975,bottom=0.005,wspace=0.03,hspace=0.03); plt.savefig(sys.argv[1],dpi=100,facecolor='#111'); print('saved')
