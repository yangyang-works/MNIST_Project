"""独立核对分层索引、逐图预测、报告统计与人工复核数据，无须重新训练。"""
from pathlib import Path
import csv
import json
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

folder=Path(__file__).resolve().parent / 'results'


def read_csv(name):
    with (folder/name).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def read_json(name):
    return json.loads((folder/name).read_text(encoding='utf-8'))


def check():
    with np.load(folder/'split.npz') as split:
        tr,va=split['train_ids'],split['val_ids']
        assert len(tr)==55000 and len(va)==5000
        assert np.array_equal(np.sort(np.r_[tr,va]),np.arange(60000))
    folds=read_csv('cv_folds.csv')
    scores=read_csv('test_metrics.csv')
    assert len(folds)==48 and len(scores)==13
    assert len(set((r['model'],r['config'],r['fold']) for r in folds))==48
    info=read_json('optimization.json')
    audit=read_json('audit.json')
    with np.load(folder/'predictions.npz') as z:
        labels=z['labels']
        for row in scores:
            p=z[row['model']]
            assert p.shape==(10000,10) and np.all(np.isfinite(p))
            assert np.allclose(p.sum(1),1,atol=1e-5) and p.min()>=0
            guess=p.argmax(1)
            prec,rec,f1,_=precision_recall_fscore_support(labels,guess,average='macro',zero_division=0)
            auc=np.mean([roc_auc_score(labels==c,p[:,c]) for c in range(10)])
            metrics=[(guess==labels).mean(),prec,rec,f1,auc]
            assert np.allclose(metrics,[float(row[k]) for k in ('accuracy','precision','recall','f1','auc')])
            assert int(row['errors'])==int((guess!=labels).sum())
        best=z[info['winner'] if info['winner']!='base' else 'CNN']
        err=best.argmax(1)!=labels
        initial=z['CNN'].argmax(1)!=labels
        cm=confusion_matrix(labels,best.argmax(1))
        assert np.array_equal(cm,np.loadtxt(folder/'confusion_matrix.csv',delimiter=','))
        sent=best.max(1)<info['threshold']
        assert int(sent.sum())==audit['reviewed'] and int((sent&err).sum())==audit['caught']
        assert int((~sent&err).sum())==audit['residual_errors']
        assert audit['paired']==[int((initial&~err).sum()),int((~initial&err).sum())]
        for r in read_csv('examples.csv'):
            i=int(r['index'])
            assert (labels[i],best[i].argmax())==(int(r['label']),int(r['prediction']))
        print('Verified 48 folds, 13 test rows, 10,000 paired examples and all audit totals.')
        print('Test errors:',int(err.sum()),'reviewed:',int(sent.sum()),'caught:',int((sent&err).sum()))


if __name__=='__main__':
    check()
