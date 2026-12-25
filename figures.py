"""从本次实验保存的拆分索引、逐轮记录和预测概率重建报告图表。"""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from experiment import idx, pixels, OUT, ROOT, write_csv

DEST = ROOT / "figures"
DEST.mkdir(exist_ok=True)
fonts = {f.name for f in font_manager.fontManager.ttflist}
face = next((f for f in ['Microsoft YaHei','SimHei','Noto Sans CJK SC','PingFang SC','SimSun'] if f in fonts),'DejaVu Sans')
mpl.rcParams.update({'font.family':face,'font.size':11,'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#889591',
    'text.color':'#1b2d29','xtick.color':'#273833','ytick.color':'#273833'})
green,light,bronze = '#19634e','#83b9a0','#a35c28'
cmap=LinearSegmentedColormap.from_list('leaf',['#f5f8f6','#94cbb6','#125442'])


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf-8'))


def rows(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(DEST/(name+'.png'),dpi=230,bbox_inches='tight',pad_inches=.08,facecolor='white')
    plt.close(fig)


def axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dce6e1',lw=.75)
    ax.tick_params(length=0,pad=5)


def samples(a,labels,name):
    fig,aa=plt.subplots(1,len(a),figsize=(8,1.85),layout='constrained')
    for ax,img,label in zip(aa,a,labels):
        ax.imshow(img,cmap='gray_r',vmin=0,vmax=255,interpolation='nearest')
        ax.axis('off')
        ax.set_title(label,fontsize=11)
    save(fig,name)


def exploration():
    tr=np.load(OUT/'split.npz')['train_ids']
    images=idx('train-images-idx3-ubyte.gz')[tr]
    y=idx('train-labels-idx1-ubyte.gz')[tr]
    ed=read('eda.json')
    fig,ax=plt.subplots(figsize=(8,3.05),layout='constrained')
    counts=ed['counts']
    ax.bar(range(10),counts,color=[green if i in (1,5) else light for i in range(10)],width=.64)
    for i,v in enumerate(counts):
        ax.text(i,v+110,f'{v:,}',ha='center',fontsize=10)
    ax.set(xticks=range(10),xlabel='真实数字',ylabel='训练图像数（张）',ylim=(0,6950))
    axes(ax)
    save(fig,'counts')
    ink=images.mean((1,2))/255
    fig,ax=plt.subplots(figsize=(8,2.45),layout='constrained')
    ax.hist(ink,bins=65,color=light,edgecolor='white',linewidth=.45)
    for cut,label,col in [(ed['median'],'中位数',green),(ed['borders'][1],'上界',bronze)]:
        ax.axvline(cut,color=col,ls='--')
        ax.text(cut+.015,ax.get_ylim()[1]*.88,f'{label} {cut:.3f}',color=col,bbox=dict(facecolor='white',edgecolor='none',alpha=.92,pad=1.5))
    ax.set(xlabel='单张图像平均灰度（归一化后）',ylabel='图像数（张）')
    axes(ax)
    save(fig,'ink')
    order=np.argsort(ink)
    ids=order[[0,1,27499,27500,-2,-1]]
    samples(images[ids],[f'{y[i]}  /  {ink[i]:.3f}' for i in ids],'tails')
    # 同一张原图的空间压缩与行列投影。
    i=np.flatnonzero(y==8)[0]
    m=pixels(images[i:i+1]).reshape(14,14)
    fig,aa=plt.subplots(1,3,figsize=(8,2.5),layout='constrained')
    for ax,arr,title in zip(aa[:2],[images[i],m],['原始灰度图（28×28）','局部均值（14×14）']):
        ax.imshow(arr,cmap='gray_r',interpolation='nearest')
        ax.set_title(title)
        ax.axis('off')
    aa[2].plot(range(1,15),m.mean(1),'-o',color=green,ms=3,label='行均值')
    aa[2].plot(range(1,15),m.mean(0),'--s',color=bronze,ms=3,label='列均值')
    aa[2].set(xlabel='行号或列号',ylabel='平均灰度',xticks=[1,4,7,10,14])
    aa[2].legend(frameon=False,fontsize=9)
    axes(aa[2])
    save(fig,'profiles')
    feat=read('features.json')
    fig,aa=plt.subplots(1,2,figsize=(8,3.35),layout='constrained')
    cor=np.array(ed['corr'])
    names=[f'{i+1},{j+1}' for i,j in ed['coords']]
    aa[0].imshow(cor,vmin=-1,vmax=1,cmap='BrBG')
    for i,j in np.ndindex(cor.shape):
        aa[0].text(j,i,f'{cor[i,j]:.2f}',fontsize=8,ha='center',va='center',color='white' if abs(cor[i,j])>.53 else 'black')
    aa[0].tick_params(axis='x',labelrotation=45,labelsize=9)
    aa[0].set(xticks=range(8),yticks=range(8),xticklabels=names,yticklabels=names,title='像素坐标之间的相关系数')
    a=np.zeros(196,dtype=int)
    a[feat['F']]+=1
    a[feat['ET']]+=2
    color=['#edf1ef','#b6d6ca','#d59b63',green]
    aa[1].imshow(a.reshape(14,14),vmin=0,vmax=3,cmap=mpl.colors.ListedColormap(color))
    aa[1].set(xticks=[],yticks=[],title='两种方法选中的像素位置')
    aa[1].legend(handles=[mpl.patches.Patch(color=c,label=l) for c,l in zip(color,['均未选','仅 F 检验','仅极端随机树','共同选中'])],
                 loc='upper center',ncol=2,bbox_to_anchor=(.5,-.01),frameon=False,fontsize=9)
    save(fig,'selection')


def evaluations():
    fig,aa=plt.subplots(1,2,figsize=(8.5,3.1),layout='constrained')
    for name,c in zip(['DNN','CNN','GRU'],[bronze,green,'#607298']):
        hist=rows(f'history_{name}.csv')
        for ax,key in zip(aa,['val_loss','val_f1']):
            ax.plot(range(1,11),[float(r[key]) for r in hist],'-o',color=c,label=name,ms=4)
            ax.set(xticks=[1,2,4,6,8,10],xlabel='训练轮次')
            axes(ax)
    aa[0].set_ylabel('验证集交叉熵')
    aa[1].set_ylabel('验证集宏 F1')
    aa[1].legend(frameon=False,loc='lower right')
    save(fig,'learning')
    test=rows('test_metrics.csv')[:8]
    fig,ax=plt.subplots(figsize=(8,2.9),layout='constrained')
    ax.bar([r['model'] for r in test],[int(r['errors']) for r in test],color=[green if r['model']=='CNN' else light for r in test],width=.55)
    for i,r in enumerate(test):
        ax.text(i,int(r['errors'])+22,r['errors'],ha='center')
    ax.set_ylabel('错分数（张）')
    ax.set_ylim(0,max(int(r['errors']) for r in test)*1.15)
    axes(ax)
    save(fig,'errors')
    opt=read('optimization.json')
    z=np.load(OUT/'predictions.npz')
    p=z['CNN' if opt['winner']=='base' else opt['winner']]
    y=z['labels']
    truth=idx('t10k-labels-idx1-ubyte.gz')
    assert np.array_equal(y,truth)
    cm=np.loadtxt(OUT/'confusion_matrix.csv',delimiter=',',dtype=int)
    cp=cm.copy()
    np.fill_diagonal(cp,0)
    fig,ax=plt.subplots(figsize=(5.7,4.7),layout='constrained')
    ax.imshow(cp,cmap=cmap)
    for i,j in np.ndindex(cm.shape):
        if cm[i,j]:
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=10,
                    color='white' if cp[i,j]>.62*cp.max() else ('#4b675f' if i==j else '#18342c'))
    ax.set(xticks=range(10),yticks=range(10),xlabel='预测数字',ylabel='真实数字')
    save(fig,'matrix')
    test_images=idx('t10k-images-idx3-ubyte.gz')
    wrong=np.flatnonzero(y!=p.argmax(1))
    order=wrong[np.argsort(p[wrong].max(1))]
    ids=np.r_[order[:3],order[-3:][::-1]]
    samples(test_images[ids],[f'{y[i]} → {p[i].argmax()}\n{p[i].max():.1%}' for i in ids],'mistakes')
    write_csv('examples.csv',[dict(index=int(i),label=y[i],prediction=p[i].argmax(),confidence=float(p[i].max())) for i in ids])
    base=z['CNN'].argmax(1)
    fig,aa=plt.subplots(1,2,figsize=(8,3.22),layout='constrained')
    effect=100*np.array(opt['occlusion']).reshape(7,7)
    effect[abs(effect)<.05]=0
    im=aa[0].imshow(effect,cmap=cmap)
    for i,j in np.ndindex(effect.shape):
        aa[0].text(j,i,f'{effect[i,j]:.1f}',fontsize=8.8,ha='center',va='center',color='white' if effect[i,j]>.60*effect.max() else 'black')
    aa[0].set(xticks=range(7),yticks=range(7),xticklabels=range(1,8),yticklabels=range(1,8),title='遮挡后真实类别概率的平均降幅')
    aa[1].imshow(test_images.mean(0),cmap=cmap)
    aa[1].set(xticks=[],yticks=[],title='测试集平均灰度图')
    save(fig,'importance')
    # 验证集确定的阈值固定后，按测试置信度分段核查错误数。
    conf=p.max(1)
    thresholds=[0,.5,.8,.9,.95,.99,1.000001]
    details=[]
    for lo,hi in zip(thresholds,thresholds[1:]):
        ix=(conf>=lo)&(conf<hi)
        details.append(dict(lower=lo,upper=min(1,hi),n=int(ix.sum()),wrong=int((ix&(p.argmax(1)!=y)).sum())))
    write_csv('confidence.csv',details)
    write_csv('by_class.csv',[dict(digit=k,n=int(cm[k].sum()),miss=int(cp[k].sum()),false_alarm=int(cp[:,k].sum()),
         precision=cm[k,k]/cm[:,k].sum(),recall=cm[k,k]/cm[k].sum(),f1=2*cm[k,k]/(cm[k].sum()+cm[:,k].sum()),
         base_miss=int(((base!=y)&(y==k)).sum())) for k in range(10)])


if __name__=='__main__':
    exploration()
    evaluations()
    print('Figures saved to',DEST)

