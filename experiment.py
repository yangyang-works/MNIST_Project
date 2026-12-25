"""MNIST 十分类：三折调参、独立验证、优化和锁定后的测试。

运行 python experiment.py。首次运行若 data/ 缺少原始文件，将从公开镜像下载并校验。
"""
from pathlib import Path
from time import perf_counter
import csv
import gzip
import hashlib
import json
import os
import platform
import struct
import sys
from urllib.request import urlopen

for var, value in [('OPENBLAS_NUM_THREADS','1'), ('MKL_NUM_THREADS','4'), ('OMP_NUM_THREADS','4')]:
    os.environ[var] = value

import numpy as np
import scipy
from scipy.stats import rankdata
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
RAW = ROOT / 'data'
SEED = 2026
FILES = {
    'train-images-idx3-ubyte.gz': 'f68b3c2dcbeaaa9fbdd348bbdeb94873',
    'train-labels-idx1-ubyte.gz': 'd53e105ee54ea40749a09fcbcd1e9432',
    't10k-images-idx3-ubyte.gz': '9fb629c4189551a2d022fa330f9573f3',
    't10k-labels-idx1-ubyte.gz': 'ec29112dd5afa0611ce80d1b7f02629c',
}
GRID = {
    'LR': [{'C': .3}, {'C': 3.0}],
    'CART': [{'depth': 12}, {'depth': 24}],
    'KNN': [{'k': 3}, {'k': 7}],
    'RF': [{'trees': 80, 'features': 'sqrt'}, {'trees': 130, 'features': .22}],
    'HGB': [{'rounds': 35, 'leaves': 15}, {'rounds': 55, 'leaves': 25}],
    'DNN': [{'width': 96, 'lr': .003}, {'width': 160, 'lr': .002}],
    'CNN': [{'width': 12, 'lr': .003}, {'width': 20, 'lr': .002}],
    'GRU': [{'width': 48, 'lr': .003}, {'width': 80, 'lr': .002}],
}
SEEDS = [SEED, SEED + 1, SEED + 2]


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def idx(filename):
    RAW.mkdir(exist_ok=True)
    path = RAW / filename
    if not path.exists():
        base = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
        with urlopen(base + filename, timeout=90) as response:
            packed = response.read()
        if hashlib.md5(packed).hexdigest() != FILES[filename]:
            raise ValueError('Downloaded MNIST file failed its checksum.')
        path.write_bytes(packed)
    packed = path.read_bytes()
    if hashlib.md5(packed).hexdigest() != FILES[filename]:
        raise ValueError(f'Unexpected data in {filename}')
    contents = gzip.decompress(packed)
    magic, n = struct.unpack_from('>II', contents)
    if magic == 2051:
        assert struct.unpack_from('>II', contents, 8) == (28, 28)
        return np.frombuffer(contents, dtype=np.uint8, offset=16).reshape(n, 28, 28)
    assert magic == 2049
    return np.frombuffer(contents, dtype=np.uint8, offset=8).astype(np.int64).reshape(n)


def pixels(images):
    # 将每个互不重叠的 2×2 小块的平均灰度作为特征，除以 255 后得到 14×14。
    return images.reshape(-1, 14, 2, 14, 2).mean((2, 4), dtype=np.float32).reshape(-1, 196) / 255.


def describe(raw, labels, ids, y, x):
    train = raw[ids]
    ink = train.mean((1, 2)) / 255
    q1, med, q3 = np.quantile(ink, [.25, .5, .75])
    outlier = (ink < q1 - 1.5*(q3-q1)) | (ink > q3 + 1.5*(q3-q1))
    # 利用首末标签区分越界值，校验 IDX 长度和空图，保留真实的极细/极粗笔迹。
    assert raw.shape == (60_000, 28, 28) and labels.shape == (60_000,)
    assert not np.any((labels < 0) | (labels > 9)) and np.all(raw.max((1,2)) > 0)
    unique = len(np.unique(train.reshape(len(train), -1).view('V784')))
    # 记录横向相邻像素的配对相关性，以及几组坐标的相关性。
    a = x.reshape(-1, 14, 14).astype('float64')
    adjacent = float(np.corrcoef(a[:,:,:-1].ravel(), a[:,:,1:].ravel())[0,1])
    distant = float(np.corrcoef(a[:,:,:7].ravel(), a[:,:,7:].ravel())[0,1])
    points = [(6,6),(6,7),(6,8),(7,6),(7,7),(7,8),(5,4),(9,10)]
    cor = np.corrcoef(np.array([a[:,i,j] for i,j in points]))
    stats = dict(counts=np.bincount(y).tolist(), mean=float(ink.mean()), std=float(ink.std(ddof=1)),
                 quantile=np.quantile(ink,[0,.25,.5,.75,1]).tolist(), outside=int(outlier.sum()),
                 median=float(med), borders=[float(q1-1.5*(q3-q1)),float(q3+1.5*(q3-q1))],
                 duplicates=len(train)-unique, zeros=float(np.mean(train==0)), constant=int((np.ptp(x,axis=0)==0).sum()),
                 class_mean=[float(ink[y==k].mean()) for k in range(10)],
                 train_blank=int((train.max((1,2))==0).sum()), nonfinite=int((~np.isfinite(x)).sum()),
                 adj=adjacent, far=distant, corr=cor.tolist(), coords=points)
    dump('eda.json',stats)
    print('Training data audit',len(train),'IQR flags',stats['outside'],'repeats',stats['duplicates'],flush=True)


def classical(name, hp, seed):
    if name == 'LR':
        return LogisticRegression(C=hp['C'], solver='lbfgs', tol=1e-4, max_iter=500)
    if name == 'CART':
        return DecisionTreeClassifier(max_depth=hp['depth'], random_state=seed, min_samples_leaf=2)
    if name == 'KNN':
        return KNeighborsClassifier(n_neighbors=hp['k'], weights='distance', algorithm='brute', n_jobs=1)
    if name == 'RF':
        return RandomForestClassifier(n_estimators=hp['trees'], max_features=hp['features'],
                                      n_jobs=4, random_state=seed)
    if name == 'HGB':
        return HistGradientBoostingClassifier(learning_rate=.12, max_iter=hp['rounds'],
            max_leaf_nodes=hp['leaves'], max_bins=63, l2_regularization=1.,
            early_stopping=False, random_state=seed)
    raise KeyError(name)


class ScanRows(nn.Module):
    """把图像的 14 行作为序列，用最后的隐藏状态分类。"""
    def __init__(self, width):
        super().__init__()
        self.gru = nn.GRU(14, width, batch_first=True)
        self.readout = nn.Linear(width, 10)

    def forward(self, x):
        _, h = self.gru(x.reshape(-1, 14, 14))
        return self.readout(h[-1])


def network(name, width, drop, deeper):
    if name == 'DNN':
        return nn.Sequential(nn.Linear(196, width), nn.ReLU(), nn.Linear(width, 64),
                             nn.ReLU(), nn.Linear(64, 10))
    if name == 'GRU':
        return ScanRows(width)
    if name != 'CNN':
        raise KeyError(name)
    layers = [nn.Unflatten(1,(1,14,14)), nn.Conv2d(1,width,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
              nn.Conv2d(width,2*width,3,padding=1),nn.ReLU()]
    if deeper:
        layers.extend([nn.Conv2d(2*width,2*width,3,padding=1),nn.ReLU()])
    layers.extend([nn.MaxPool2d(2),nn.Flatten(),nn.Linear(18*width,64),nn.ReLU(),
                   nn.Dropout(drop),nn.Linear(64,10)])
    return nn.Sequential(*layers)


def infer(net, x):
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(row).softmax(1) for row in torch.from_numpy(x).split(512)]).numpy()


def train_net(name, hp, x, y, seed, epochs, validation=None, deeper=False, drop=0., wd=0.):
    torch.manual_seed(seed)
    net = network(name,hp['width'],drop,deeper)
    opt = torch.optim.AdamW(net.parameters(),lr=hp['lr'],weight_decay=wd)
    tx, ty = torch.from_numpy(x),torch.from_numpy(y)
    order_gen = torch.Generator().manual_seed(seed + 27)
    curves = []
    for epoch in range(epochs):
        net.train(); loss_sum=0.; correct=0
        for indexes in torch.randperm(len(y),generator=order_gen).split(256):
            opt.zero_grad(set_to_none=True)
            logits=net(tx[indexes]); truth=ty[indexes]
            loss=F.cross_entropy(logits,truth)
            loss.backward(); opt.step()
            loss_sum+=float(loss.detach())*len(truth)
            correct+=int((logits.detach().argmax(1)==truth).sum())
        if validation is not None:
            vx,vy=validation
            probs=infer(net,vx)
            curves.append(dict(epoch=epoch+1,train_loss=loss_sum/len(y),train_acc=correct/len(y),
                          val_loss=ce(vy,probs),val_acc=float((probs.argmax(1)==vy).mean()),
                          val_f1=fmacro(vy,probs)))
    return net,curves


def ce(y, prob):
    return float(-np.log(np.clip(prob[np.arange(len(y)),y].astype('float64'),1e-15,1)).mean())


def fmacro(y,p):
    return float(f1_score(y,p.argmax(1),average='macro',zero_division=0))


def metrics(y,p):
    predicted=p.argmax(1)
    precision, recall, f1, _=precision_recall_fscore_support(y,predicted,average='macro',zero_division=0)
    # 宏平均 OVR 曲线下面积，对每一类分别计算再做算术平均。
    auc=np.mean([roc_auc_score(y==k,p[:,k]) for k in range(10)])
    return dict(accuracy=float(accuracy_score(y,predicted)),precision=float(precision),recall=float(recall),
                f1=float(f1),auc=float(auc),errors=int((predicted!=y).sum()),loss=ce(y,p))


def pred(model,x):
    if isinstance(model,list):
        return np.mean([pred(net,x) for net in model],axis=0)
    if isinstance(model,nn.Module):
        return infer(model,x)
    return model.predict_proba(x)


def tune(x,y):
    # 小网格共享同一分层子集和同一套折，学习型预处理不接触折外标签。
    subset,_=train_test_split(np.arange(len(y)),train_size=9000,random_state=SEED+1,stratify=y)
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED+2).split(x[subset],y[subset]))
    rows=[]; settings={}
    for name,options in GRID.items():
        scores=[]
        for config,hp in enumerate(options,1):
            score=[]
            for fold,(ti,vi) in enumerate(folds,1):
                start=perf_counter(); t,v=subset[ti],subset[vi]
                if name in ('DNN','CNN','GRU'):
                    model,_=train_net(name,hp,x[t],y[t],SEED+fold,5)
                else:
                    model=classical(name,hp,SEED+fold).fit(x[t],y[t])
                prob=pred(model,x[v]); out=metrics(y[v],prob); score.append(out['f1'])
                rows.append(dict(model=name,config=config,params=json.dumps(hp),fold=fold,
                                 **out,seconds=perf_counter()-start))
            scores.append(float(np.mean(score)))
            print('CV',name,config,round(scores[-1],6),flush=True)
            write_csv('cv_folds.csv',rows)
        settings[name]=options[int(np.argmax(scores))]
    dump('chosen_params.json',settings)
    return settings


def feature_ablation(x,y,v,vy,settings):
    # 方差过滤先剔除常量列，另比较 F 检验和极端随机树选出的相同维数。
    varying=np.flatnonzero(np.ptp(x,axis=0)>0)
    fval=f_classif(x[:,varying],y)[0]
    fset=varying[np.argsort(-fval,kind='stable')[:128]]
    trees=ExtraTreesClassifier(n_estimators=60,random_state=SEED,n_jobs=4).fit(x,y)
    eset=np.argsort(-trees.feature_importances_,kind='stable')[:128]
    def projected(arr):
        mat=arr.reshape(-1,14,14)
        return np.column_stack([arr,mat.mean(1),mat.mean(2)])
    rows=[]
    for key,a,b in [('raw',x,v),('F128',x[:,fset],v[:,fset]),('ET128',x[:,eset],v[:,eset]),
                    ('profiles',projected(x),projected(v))]:
        learner=classical('LR',settings['LR'],SEED).fit(a,y)
        rows.append(dict(features=key,dim=a.shape[1],**metrics(vy,pred(learner,b))))
    dump('features.json',{'overlap':len(set(fset)&set(eset)),'F':fset.tolist(),'ET':eset.tolist(),
                          'constant':196-len(varying),'results':rows})
    print('Feature checks', [(s['features'],s['f1']) for s in rows],flush=True)


def optimize(nets,hp,x,y,v,vy):
    # 对比只改变一个环节的候选方案。所有取舍在测试集评估前完成。
    models={'base':nets['CNN']}; variants=[]
    def register(key,model,features):
        models[key]=model
        variants.append(dict(variant=key,**metrics(vy,pred(model,features))))
        print('validation',key,round(variants[-1]['f1'],6),flush=True)
    register('base',nets['CNN'],v)
    pca=PCA(n_components=.95,svd_solver='full').fit(x)
    def reconstruct(a):
        return np.ascontiguousarray(pca.inverse_transform(pca.transform(a)).clip(0,1),dtype=np.float32)
    pcax,pcav=reconstruct(x),reconstruct(v)
    model,_=train_net('CNN',hp,pcax,y,SEED,10)
    register('pca95',model,pcav)
    for key,deeper,drop,wd in [('regularized',False,.25,.01),('extra_conv',True,0.,0.),('both',True,.25,.01)]:
        model,hist=train_net('CNN',hp,x,y,SEED,10,(v,vy),deeper,drop,wd)
        register(key,model,v)
        write_csv(f'history_{key}.csv',hist)
    # 从可以直接使用原图片的单模型中挑选结构，追加两个独立初始化作概率平均。
    single=max((z for z in variants if z['variant']!='pca95'),key=lambda z:z['f1'])['variant']
    deep=single in ('extra_conv','both'); reg=single in ('regularized','both')
    members=[models[single]]
    for seed in SEEDS[1:]:
        member,_=train_net('CNN',hp,x,y,seed,10,None,deep,.25 if reg else 0.,.01 if reg else 0.)
        members.append(member)
    register('mean3',members,v)
    top=max(variants,key=lambda z:z['f1'])['variant']
    # 由模型完全独立于测试集的验证结果，确定按置信度转人工复核的门槛。
    pv=pred(models[top],pcav if top=='pca95' else v)
    conf=pv.max(1); threshold=float(np.sort(conf)[int(len(conf)*.05)])
    # 逐块遮挡 2×2 个池化单元，每次遮挡相当于原图中的 4×4 区域。
    baseline=pv[np.arange(len(vy)),vy]; effects=[]
    for i in range(7):
        for j in range(7):
            blocked=v.copy().reshape(-1,14,14); blocked[:,2*i:2*i+2,2*j:2*j+2]=0
            flat=blocked.reshape(-1,196)
            val=pred(models[top],reconstruct(flat) if top=='pca95' else flat)
            effects.append(float((baseline-val[np.arange(len(vy)),vy]).mean()))
    info=dict(pca_components=int(pca.n_components_),pca_variance=float(pca.explained_variance_ratio_.sum()),
              single=single,winner=top,variants=variants,threshold=threshold,occlusion=effects)
    dump('optimization.json',info)
    return models,info,reconstruct


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    np.random.seed(SEED)
    raw=idx('train-images-idx3-ubyte.gz'); labels=idx('train-labels-idx1-ubyte.gz')
    tr,va=train_test_split(np.arange(len(labels)),test_size=5000,stratify=labels,random_state=SEED)
    x,y=pixels(raw[tr]),labels[tr]; v,vy=pixels(raw[va]),labels[va]
    print('Versions',platform.platform(),sys.version.split()[0],torch.__version__,sklearn.__version__,scipy.__version__,np.__version__,flush=True)
    describe(raw,labels,tr,y,x)
    np.savez_compressed(OUT/'split.npz',train_ids=tr,val_ids=va)
    settings=tune(x,y)
    trained={}; val_rows=[]
    for name,hp in settings.items():
        start=perf_counter()
        if name in ('DNN','CNN','GRU'):
            net,log=train_net(name,hp,x,y,SEED,10,(v,vy))
            write_csv(f'history_{name}.csv',log)
        else:
            net=classical(name,hp,SEED).fit(x,y)
        seconds=perf_counter()-start
        trained[name]=net
        res=metrics(vy,pred(net,v));val_rows.append(dict(model=name,**res,fit_seconds=seconds))
        print('Refit',name,round(res['f1'],6),round(seconds,2),flush=True)
        write_csv('validation.csv',val_rows)
    first=max(val_rows,key=lambda row:row['f1'])['model']
    print('Validation winner:',first,flush=True)
    if first!='CNN':
        raise RuntimeError('Review the validation winner before applying CNN-specific optimizations.')
    feature_ablation(x,y,v,vy,settings)
    variants,info,reconstruct=optimize(trained,settings[first],x,y,v,vy)
    # 选择与阈值均已固定。此处才加载测试图像，统一进行最终比较。
    test_raw=idx('t10k-images-idx3-ubyte.gz'); ty=idx('t10k-labels-idx1-ubyte.gz'); tx=pixels(test_raw)
    assert len(ty)==len(tx)==10000 and ty.min()==0 and ty.max()==9
    predictions={key:pred(net,tx) for key,net in trained.items()}
    for key,model in variants.items():
        if key!='base': predictions[key]=pred(model,reconstruct(tx) if key=='pca95' else tx)
    scores=[dict(model=name,**metrics(ty,prob)) for name,prob in predictions.items()]
    write_csv('test_metrics.csv',scores)
    selection=info['winner']; p=predictions[first if selection=='base' else selection]; pred_y=p.argmax(1)
    cm=confusion_matrix(ty,pred_y); assert int(cm.sum())==10000
    np.savetxt(OUT/'confusion_matrix.csv',cm,fmt='%d',delimiter=',')
    p1=predictions['CNN']; err=pred_y!=ty; raw_err=p1.argmax(1)!=ty
    covered=p.max(1)>=info['threshold']
    discord=[int((raw_err&~err).sum()),int((~raw_err&err).sum())]
    rng=np.random.default_rng(SEED+3)
    boot=np.empty(2000); delta=(raw_err.astype(int)-err.astype(int))
    for j in range(len(boot)):
        boot[j]=delta[rng.integers(0,len(ty),size=len(ty))].mean()
    # 数字错分的方向和复核比例，均用同一组锁定预测推导。
    q=dict(test_count=len(ty),labels=np.bincount(ty).tolist(),wrong=int(err.sum()),
           reviewed=int((~covered).sum()),caught=int((err&~covered).sum()),
           accepted=int(covered.sum()),residual_errors=int((err&covered).sum()),
           review_accuracy=float((pred_y[covered]==ty[covered]).mean()),
           paired=discord,ci=np.quantile(boot,[.025,.975]).tolist(),
           error_examples=[int(i) for i in np.flatnonzero(err)[:12]])
    dump('audit.json',q)
    np.savez_compressed(OUT/'predictions.npz',labels=ty,**predictions)
    print('Test results:',[(r['model'],round(r['accuracy'],5)) for r in scores],flush=True)
    print('Final:',selection,q,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        main()
