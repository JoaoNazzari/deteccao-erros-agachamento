import os
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Circle
LS,LT,LTR=0.46,0.46,0.62
C_BODY='#4a4f57'; C_PT='#2a6db0'; C_MEAS='#d9822b'; C_ERR='#c0392b'
def pose(phi_s,phi_t,phi_tr,heel=0.0):
    # angles from vertical, degrees. shank top leans forward (+x) by phi_s; thigh from knee to hip leans backward by phi_t; trunk leans forward by phi_tr
    r=np.radians
    hal=np.array([0.17,0.0]); cal=np.array([-0.05,heel])
    ank=np.array([0.0,0.07+heel*0.8])
    kne=ank+LS*np.array([np.sin(r(phi_s)),np.cos(r(phi_s))])
    hip=kne+LT*np.array([-np.sin(r(phi_t)),np.cos(r(phi_t))])
    sho=hip+LTR*np.array([np.sin(r(phi_tr)),np.cos(r(phi_tr))])
    return dict(hal=hal,cal=cal,ank=ank,kne=kne,hip=hip,sho=sho)
def draw(ax,P,lab=False,alpha=1,ls='-',col=C_BODY,bar=True):
    seq=[P['sho'],P['hip'],P['kne'],P['ank']]
    ax.plot(*np.array(seq).T,color=col,lw=3,alpha=alpha,ls=ls,solid_capstyle='round')
    ax.plot(*np.array([P['cal'],P['ank'],P['hal'],P['cal']]).T,color=col,lw=2,alpha=alpha,ls=ls)
    v=P['sho']-P['hip']; v=v/np.linalg.norm(v)
    ax.add_patch(Circle(P['sho']+0.13*v,0.085,fc='none',ec=col,lw=2,alpha=alpha,ls=ls))
    if bar: ax.plot(*P['sho'],'s',ms=9,color='#222',alpha=alpha)
    if alpha==1:
        for k in ['sho','hip','kne','ank','cal','hal']: ax.plot(*P[k],'o',ms=6,color=C_PT,zorder=5)
    if lab:
        names=dict(sho='ombro',hip='quadril',kne='joelho',ank='tornozelo',cal='calcanhar',hal='hálux')
        off=dict(sho=(0.08,0.02),hip=(-0.36,-0.02),kne=(0.06,0.0),ank=(0.06,0.05),cal=(-0.3,-0.09),hal=(0.02,-0.09))
        for k,n in names.items(): ax.text(*(P[k]+off[k]),n,fontsize=8,color=C_PT)
def ang_between(a,b): 
    return np.degrees(np.arctan2(a[1],a[0])),np.degrees(np.arctan2(b[1],b[0]))
def arc(ax,c,v1,v2,r,col=C_MEAS,txt=None,toff=(0,0),fs=8):
    a1,a2=ang_between(v1,v2)
    lo,hi=sorted([a1,a2])
    if hi-lo>180: lo,hi=hi,lo+360
    ax.add_patch(Arc(c,2*r,2*r,theta1=lo,theta2=hi,color=col,lw=1.6))
    if txt:
        m=np.radians((lo+hi)/2); ax.text(c[0]+(r+0.05)*np.cos(m)+toff[0],c[1]+(r+0.05)*np.sin(m)+toff[1],txt,fontsize=fs,color=col,ha='center',va='center')
def vert(ax,p,h=0.35,col=C_MEAS): ax.plot([p[0],p[0]],[p[1],p[1]+h],ls=':',color=col,lw=1.2)
def setup(ax,title):
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title,fontsize=10,fontweight='bold')
    ax.axhline(0,color='#999',lw=1); ax.set_xlim(-0.75,0.75); ax.set_ylim(-0.12,1.9)

fig=plt.figure(figsize=(13,7.6))
gs=fig.add_gridspec(2,4,hspace=0.18,wspace=0.05)
# Row 1 phases
ph=[('(a) Topo: em pé',pose(0,0,0)),('(b) Descida',pose(18,35,22)),('(c) Fundo',pose(38,78,40)),('(d) Subida',pose(18,35,22))]
for i,(t,P) in enumerate(ph):
    ax=fig.add_subplot(gs[0,i]); setup(ax,t); draw(ax,P,lab=(i==0))
    if i==2:
        kn=P['kne']; arc(ax,kn,P['hip']-kn,P['ank']-kn,0.12); ax.annotate('ângulo do joelho',xy=(kn[0]-0.08,kn[1]-0.07),xytext=(kn[0]+0.08,kn[1]+0.12),fontsize=8,color=C_MEAS,arrowprops=dict(arrowstyle='-',color=C_MEAS,lw=0.8))
        vert(ax,P['hip']); arc(ax,P['hip'],np.array([0,1]),P['sho']-P['hip'],0.2,txt='inclinação\ndo tronco',toff=(-0.14,0.12))
        vert(ax,P['ank'],0.3); arc(ax,P['ank'],np.array([0,1]),P['kne']-P['ank'],0.2); ax.text(P['ank'][0]+0.27,P['ank'][1]+0.05,'inclinação\nda tíbia',fontsize=8,color=C_MEAS)
        ax.text(-0.72,1.62,'tronco-tíbia =\ninclinação do tronco\n− inclinação da tíbia',fontsize=7.5,color=C_MEAS,va='top')
    if i==1: ax.annotate('',xy=(0.55,0.5),xytext=(0.55,1.1),arrowprops=dict(arrowstyle='->',color='#777',lw=1.5))
    if i==3: ax.annotate('',xy=(0.55,1.1),xytext=(0.55,0.5),arrowprops=dict(arrowstyle='->',color='#777',lw=1.5))
# Row 2 errors
ax=fig.add_subplot(gs[1,0]); setup(ax,'(e) Profundidade insuficiente'); P=pose(22,42,25); draw(ax,P)
kn=P['kne']; arc(ax,kn,P['hip']-kn,P['ank']-kn,0.12,col=C_ERR); ax.text(kn[0]-0.2,kn[1]-0.02,'> 90°',fontsize=9,color=C_ERR,ha='right')
ax=fig.add_subplot(gs[1,1]); setup(ax,'(f) Inclinação excessiva do tronco'); P=pose(25,78,68); draw(ax,P)
vert(ax,P['hip'],col=C_ERR); arc(ax,P['hip'],np.array([0,1]),P['sho']-P['hip'],0.2,col=C_ERR,txt='inclinação\naumentada',toff=(0.1,0.12))
ax=fig.add_subplot(gs[1,2]); setup(ax,'(g) Calcanhar elevado'); P=pose(48,82,38,heel=0.14); draw(ax,P)
ax.annotate('',xy=P['cal'],xytext=(P['cal'][0],0),arrowprops=dict(arrowstyle='<->',color=C_ERR,lw=1.4))
ax.text(P['cal'][0]-0.05,0.25,'calcanhar\nacima do\nhálux',fontsize=8,color=C_ERR,ha='right')
# frontal valgus
ax=fig.add_subplot(gs[1,3]); ax.set_aspect('equal'); ax.axis('off'); ax.set_title('(h) Valgo de joelho (vista frontal)',fontsize=10,fontweight='bold')
ax.axhline(0,color='#999',lw=1); ax.set_xlim(-0.75,0.75); ax.set_ylim(-0.12,1.9)
def front(kx,col,ls,alpha,pts):
    for s in (-1,1):
        ank=(s*0.22,0.07); kne=(s*kx,0.45); hip=(s*0.16,0.72)
        ax.plot([hip[0],kne[0],ank[0]],[hip[1],kne[1],ank[1]],color=col,lw=3 if ls=='-' else 2,ls=ls,alpha=alpha)
        if pts:
            for p in (ank,kne,hip): ax.plot(*p,'o',ms=6,color=C_PT,zorder=5)
    if pts:
        ax.plot([-0.16,0.16],[0.72,0.72],color=col,lw=3); ax.plot([0,0],[0.72,1.25],color=col,lw=3)
        ax.plot([-0.22,0.22],[1.25,1.25],color=col,lw=3); ax.add_patch(Circle((0,1.4),0.09,fc='none',ec=col,lw=2))
        ax.plot([-0.55,0.55],[1.27,1.27],color='#222',lw=4)
front(0.30,C_BODY,'--',0.45,False); front(0.12,C_BODY,'-',1,True)
ax.annotate('',xy=(-0.12,0.52),xytext=(0.12,0.52),arrowprops=dict(arrowstyle='<->',color=C_ERR,lw=1.3)); ax.text(0,0.56,'$d_J$',color=C_ERR,ha='center',fontsize=10)
ax.annotate('',xy=(-0.22,0.0),xytext=(0.22,0.0),arrowprops=dict(arrowstyle='<->',color=C_MEAS,lw=1.3)); ax.text(0,0.02,'$d_T$',color=C_MEAS,ha='center',fontsize=10,va='bottom')
ax.text(0.33,0.42,'tracejado:\nsem valgo',fontsize=7.5,color='#777')
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)),'agachamento_fases_medidas.png'),dpi=200,bbox_inches='tight')
