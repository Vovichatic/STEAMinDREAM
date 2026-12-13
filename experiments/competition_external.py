"""Audit external pulse similarity and test selective transfer for the competition."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from competition_refine import amplitude_and_scope, match_caen, read_sources
from competition_submission import DATA, ROOT, SUBMISSIONS, features, model_for, predict, sha256, write_json
from psd_pooled_data import representations


OUT = ROOT / 'experiments/results'
V2 = SUBMISSIONS / 'submission_export_full2_v2.csv'
V3 = SUBMISSIONS / 'submission_export_full2_v3.csv'
CACHE = ROOT / 'data/external/pooled/raw/features_v1.npz'
PREFIX = OUT / 'competition_external'
SEED = 42
GROUPS = ('NE213A', 'Maedgen', 'CLYC', 'NE213A extended')
GEOMETRY = (80, 90, 116, -1, 1, 1.)
BOXES = ((-8,-4),(-4,-2),(-2,0),(0,3),(3,6),(6,10),(10,16),
         (16,24),(24,38),(38,58),(58,90),(90,125),(125,155))
RECIPES = ('course_shared', 'all_trusted', 'ne213a', 'maedgen', 'clyc', 'extended',
           'near_2k', 'near_8k', 'near_8k_more_weight', 'near_agree_8k', 'near_agree_2k')


def common(waves):
    parts = []
    profiles = []
    for start in range(0, len(waves), 640):
        bundle = representations(waves[start:start + 640], geometry=GEOMETRY)
        parts.append(np.column_stack((bundle['shape_fft'], bundle['cc'])).astype(np.float32))
        profiles.append(bundle['wave'][:, 0].astype(np.float32))
    return np.concatenate(parts), np.concatenate(profiles)


def external_data():
    with np.load(CACHE, allow_pickle=False) as cache:
        x = np.column_stack((cache['shape_fft'], cache['cc']))
        wave = np.ascontiguousarray(cache['wave'][:, 0])
        split = cache['split']
        group = np.where(split == -1, 3, cache['domain'])
        return dict(x=x, wave=wave, split=split, group=group, y=cache['y'], key=cache['key'], snr=cache['snr'])


def test_data():
    source = pd.read_csv(DATA)
    v2, v3 = (pd.read_csv(file) for file in (V2,V3))
    if not np.array_equal(source.id, v2.id) or not np.array_equal(source.id, v3.id):
        raise ValueError('Prediction IDs differ from original competition IDs')
    if not np.array_equal(source.id, np.arange(1, len(source)+1)):
        raise ValueError('Unexpected competition order')
    raw = source.iloc[:,7:].to_numpy(dtype=np.float32)
    repeated = source.iloc[:,7:].duplicated(keep=False).to_numpy()
    label = v3.target.to_numpy()
    anchor = v2.target.to_numpy()
    _, scope = amplitude_and_scope(raw, anchor)
    pedestal = np.median(raw[:,:80],axis=1)
    rms = raw[:,:80].std(axis=1)
    peak = raw.argmin(axis=1)
    clean = ~repeated & (raw.min(axis=1)>0) & (peak>=97) & (peak<=105) & (label>=0)
    donor_mask = ~repeated & scope & (pedestal>15250) & (pedestal<15285) & (rms>=7) & (rms<=15)
    return dict(raw=raw, id=source.id.to_numpy(), label=label, anchor=anchor, scope=scope&~repeated,
                clean=clean, donors=raw[donor_mask,:80], repeated=repeated)


def profile_boxes(wave):
    return np.column_stack([wave[:,10+a:10+b].mean(axis=1) for a,b in BOXES])


def profile_summary(profile):
    return dict(mean=profile.mean(axis=0).tolist(),
                q10=np.quantile(profile,.1,axis=0).tolist(),
                median=np.median(profile,axis=0).tolist(),
                q90=np.quantile(profile,.9,axis=0).tolist())


def classifier(seed, threads, trees=250):
    return LGBMClassifier(n_estimators=trees, learning_rate=.055, num_leaves=15,
                          min_child_samples=25, reg_lambda=6., colsample_bytree=.85,
                          subsample=.9, subsample_freq=1, n_jobs=threads, verbosity=-1,
                          force_col_wise=True, deterministic=True, random_state=seed)


def domain_auc(reference, values, rng, threads):
    n = min(len(reference), len(values), 2500)
    x = np.concatenate((reference[rng.choice(len(reference),n,False)],
                        values[rng.choice(len(values),n,False)]))
    y = np.r_[np.zeros(n,dtype=np.int8),np.ones(n,dtype=np.int8)]
    fit,test = train_test_split(np.arange(len(y)),test_size=.33,random_state=SEED,stratify=y)
    model = classifier(SEED,threads,110)
    model.fit(x[fit],y[fit])
    return float(roc_auc_score(y[test],model.booster_.predict(x[test],num_threads=threads)))


def binary_metrics(y, p):
    pred = (p>=.5).astype(np.int8)
    return dict(n=len(y), accuracy=float(accuracy_score(y,pred)),
                balanced_accuracy=float(np.mean([np.mean(pred[y==cls]==cls) for cls in (0,1)])),
                auc=float(roc_auc_score(y,p)), confusion_matrix=confusion_matrix(y,pred,labels=(0,1)).tolist())


def audit(target, course_x, course_wave, course_y, external, threads):
    rng = np.random.default_rng(SEED)
    sample = target['raw'][target['clean']]
    target_x,target_wave = common(sample)
    test_boxes = profile_boxes(target_wave)
    train_boxes = profile_boxes(course_wave)
    external_boxes = profile_boxes(external['wave'])
    order = rng.permutation(len(test_boxes))
    ref, check = order[:5000],order[5000:10000]
    spread = np.maximum(np.quantile(test_boxes[ref],.75,axis=0)-np.quantile(test_boxes[ref],.25,axis=0),.018)
    neighbors = NearestNeighbors(n_neighbors=5,n_jobs=threads).fit(test_boxes[ref]/spread)
    reference_distance = neighbors.kneighbors(test_boxes[check]/spread)[0][:,-1]
    distance_parts = []
    for start in range(0,len(external_boxes),4096):
        distance_parts.append(neighbors.kneighbors(external_boxes[start:start+4096]/spread)[0][:,-1])
    distance = np.concatenate(distance_parts)
    overlap_limit = float(np.quantile(reference_distance,.95))
    local_distance = neighbors.kneighbors(train_boxes/spread)[0][:,-1]
    drift_rows = []
    cohorts = {}
    local = classifier(SEED,threads,450)
    local.fit(course_x,course_y)
    sample_test = target_x[rng.choice(len(target_x),min(5000,len(target_x)),False)]
    domain_specs = [('course',course_x,course_wave,local_distance)] + [
        (name,external['x'][external['group']==i],external['wave'][external['group']==i],
         distance[external['group']==i]) for i,name in enumerate(GROUPS)]
    for name,x,w,d in domain_specs:
        pool = x[rng.choice(len(x),min(5000,len(x)),False)]
        ks = np.array([ks_2samp(sample_test[:,col],pool[:,col]).statistic for col in range(x.shape[1])])
        blocks = {'shape':ks[:60],'fft_dct':ks[60:198],'charge_comparison':ks[198:]}
        for col,value in enumerate(ks):
            drift_rows.append((name,col,'shape' if col<60 else 'fft_dct' if col<198 else 'charge_comparison',value))
        row = dict(n=len(x), domain_auc_shape=domain_auc(test_boxes,profile_boxes(w),rng,threads),
                   domain_auc_222=domain_auc(target_x,x,rng,threads),
                   distance_median=float(np.median(d)),
                   fraction_inside_test_distance95=float(np.mean(d<=overlap_limit)),
                   median_ks={block:float(np.median(v)) for block,v in blocks.items()})
        if name != 'course':
            group = GROUPS.index(name)
            group_rows=np.flatnonzero(external['group']==group)
            evaluation=group_rows[external['split'][group_rows]>=2] if group != 3 else group_rows
            y=external['y'][evaluation]
            score=local.booster_.predict(external['x'][evaluation],num_threads=threads)
            row['course_teacher_external']=binary_metrics(y,score)
            tail=distance[evaluation]
            nearest=tail<=np.quantile(tail,.2)
            if np.unique(y[nearest]).size==2:
                row['course_teacher_nearest_20pct']=binary_metrics(y[nearest],score[nearest])
            row['external_snr_quantiles']=np.quantile(external['snr'][group_rows],[.1,.5,.9]).tolist()
        cohorts[name]=row
        print('Audit',name,row,flush=True)
    stats=dict(test_reference=len(sample), cohorts=cohorts, target_distance_p95=overlap_limit,
               test_pedestal_median=float(np.median(np.median(sample[:,:80],axis=1))),
               test_rms_pretrigger_median=float(np.median(sample[:,:80].std(axis=1))),
               feature_groups={'shape':60,'fft_dct':138,'charge_comparison':24},
               external_wide_evaluation='Descriptive score on weaker labels, with no transfer holdout claim')
    pd.DataFrame(drift_rows,columns=['source','feature_index','block','ks_vs_test']).to_csv(
        PREFIX.with_name(PREFIX.name+'_feature_drift.csv'),index=False)
    plot(target_wave,course_wave,course_y,external,cohorts)
    return stats,distance


def plot(test_wave,course_wave,course_y,external,cohorts):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes=plt.subplots(2,2,figsize=(11,7.8),layout='constrained')
    indices=np.arange(-10,160)
    panels=((0,0,0,'Gamma'),(0,1,1,'Neutron'))
    colors=('tab:blue','tab:orange','tab:green','tab:purple')
    for row,col,cls,title in panels:
        ax=axes[row,col]
        ax.plot(indices,np.median(course_wave[course_y==cls],axis=0),label='Course labels',color='black',lw=2)
        ax.plot(indices,np.median(test_wave,axis=0),label='Competition, unlabelled',color='0.55',ls='--',lw=1.5)
        for group,name in enumerate(GROUPS):
            mask=(external['group']==group)&(external['y']==cls)
            ax.plot(indices,np.median(external['wave'][mask],axis=0),label=name,color=colors[group],alpha=.85)
        ax.set(title=title,xlabel='Samples relative to peak on detector grid',ylabel='Normalized amplitude',xlim=(-6,85))
        ax.grid(alpha=.22)
    axes[0,0].legend(fontsize=8,frameon=False)
    names=list(cohorts)
    ax=axes[1,0]
    ax.barh(names,[cohorts[n]['domain_auc_222'] for n in names],color='tab:blue')
    ax.axvline(.5,color='0.4',ls='--',lw=1)
    ax.set(xlim=(.5,1.02),title='Source vs competition',xlabel='ROC-AUC of a source classifier')
    ax=axes[1,1]
    ax.barh(names,[100*cohorts[n]['fraction_inside_test_distance95'] for n in names],color='tab:green')
    ax.set(xlim=(0,103),title='Profile overlap with competition',xlabel='Within competition distance cutoff (%)')
    fig.savefig(PREFIX.with_name(PREFIX.name+'_profiles.png'),dpi=160)
    plt.close(fig)


def shortlist(external,distance,name,agree):
    group,split,y=external['group'],external['split'],external['y']
    trusted=(split==0)|(split==1)
    if name=='course_shared':
        return np.empty(0,dtype=np.int64),0.
    if name=='all_trusted':
        return np.flatnonzero(trusted),.35
    if name in ('ne213a','maedgen','clyc','extended'):
        d=('ne213a','maedgen','clyc','extended').index(name)
        return np.flatnonzero((group==d)&(trusted|(group==3))),.35
    eligible=trusted|(group==3)
    if 'agree' in name:
        eligible &= agree
    size=2000 if '2k' in name else 8000
    selected=[]
    for cls in (0,1):
        pool=np.flatnonzero(eligible&(y==cls))
        ordered=pool[np.argsort(distance[pool],kind='stable')]
        selected.append(ordered[:size//2])
    return np.sort(np.concatenate(selected)), .65 if 'more_weight' in name else .30


def fit_shared(x,y,external,rows,ratio,threads):
    weights=np.ones(len(x))
    if len(rows):
        extra_y=external['y'][rows]
        weighted=np.empty(len(rows))
        for cls in (0,1):
            mask=extra_y==cls
            weighted[mask]=ratio*len(x)/(2*max(mask.sum(),1))
        x=np.concatenate((x,external['x'][rows]))
        y=np.r_[y,extra_y]
        weights=np.r_[weights,weighted]
    model=classifier(SEED,threads,300)
    model.fit(x,y,sample_weight=weights)
    return model


def v3_models(waves,labels,rows,donors,threads):
    clean=features(waves[rows])
    baseline=model_for('lightgbm_full',threads,SEED)
    baseline.fit(clean['full'],labels[rows])
    usable=rows[(labels[rows]>=0)&(waves[rows].min(axis=1)>160)]
    augmentation=features(match_caen(waves[usable],donors,SEED+2))
    shifted=model_for('lightgbm_full',threads,SEED)
    shifted.fit(np.concatenate((clean['full'],augmentation['full'])),np.r_[labels[rows],labels[usable]])
    binary=labels[rows]>=0
    shared=np.concatenate((clean['shape'][binary],augmentation['shape']))
    shared_y=np.r_[labels[rows][binary],labels[usable]]
    return baseline,shifted,shared,shared_y


def evaluation_matrix(waves,baseline,shifted,threads):
    views=features(waves)
    base=predict(baseline,views['full'])
    base=baseline.classes_[base.argmax(axis=1)]
    amp,scope=amplitude_and_scope(waves,base)
    prob=predict(shifted,views['full'])[:,1:]
    score=prob[:,1]/np.maximum(prob.sum(axis=1),1e-12)
    category=np.where(scope,score>=.5,base).astype(np.int8)
    return views['shape'],score,category,amp,scope


def compare(prediction,base,y,amp):
    correct=prediction==y
    correct_base=base==y
    low=amp<=900
    return dict(n=len(y), correct=int(correct.sum()), accuracy=float(correct.mean()),
                fixed=int((correct&~correct_base).sum()), regressed=int((~correct&correct_base).sum()),
                low_n=int(low.sum()),low_correct=int(correct[low].sum()),changed=int((prediction!=base).sum()))


def projections(base,expert,amp,scope):
    _,score,category,_,_=base
    blend=(.75*score+.25*expert)>=.5
    return {'blend':np.where(scope,blend,category),
            'weak':np.where(scope&(amp<=900),blend,category)}


def run_fold(waves, labels, external, distance, train_rows, eval_rows, donors, noise_donors, seeds, threads, recipes):
    baseline,shifted,shared,shared_y=v3_models(waves,labels,train_rows,donors,threads)
    suite={'clean':waves[eval_rows]}
    suite.update({f'stress_{seed}':match_caen(waves[eval_rows],noise_donors,seed) for seed in seeds})
    bundles={name:evaluation_matrix(wave,baseline,shifted,threads) for name,wave in suite.items()}
    y=labels[eval_rows]
    results={name:{'v3':compare(b[2],b[2],y,b[3])} for name,b in bundles.items()}
    teacher=fit_shared(shared,shared_y,external,np.empty(0,dtype=int),0.,threads)
    agree=(teacher.booster_.predict(external['x'],num_threads=threads)>=.5)==external['y']
    selections={}
    for recipe in recipes:
        chosen,ratio=shortlist(external,distance,recipe,agree)
        model=teacher if recipe=='course_shared' else fit_shared(shared,shared_y,external,chosen,ratio,threads)
        selections[recipe]=dict(n=len(chosen), ratio=ratio,
                                 groups=np.bincount(external['group'][chosen],minlength=4).tolist(),
                                 classes=np.bincount(external['y'][chosen],minlength=2).tolist(),
                                 median_distance=float(np.median(distance[chosen])) if len(chosen) else None)
        for name,b in bundles.items():
            score=model.booster_.predict(b[0],num_threads=threads)
            for mode,pred in projections(b,score,b[3],b[4]).items():
                results[name][f'{recipe}/{mode}']=compare(pred,b[2],y,b[3])
        print('Transfer',recipe,'n',len(chosen),
              {cond:results[cond][f'{recipe}/blend']['correct']-results[cond]['v3']['correct'] for cond in results},flush=True)
    return results,selections


def rank(results):
    names=next(iter(results.values()))['clean'].keys()
    ranked={}
    for name in names:
        clean=[]
        stress=[]
        for fold in results.values():
            clean.append(fold['clean'][name]['correct']-fold['clean']['v3']['correct'])
            stress.append(sum(table[name]['correct']-table['v3']['correct'] for key,table in fold.items() if key!='clean'))
        ranked[name]=dict(clean=clean,stress=stress,clean_total=sum(clean),stress_total=sum(stress))
    return ranked


def run(args):
    with threadpool_limits(limits=args.threads):
        waves, labels, datar, members=read_sources()
        regular=(labels>=0)&(waves.min(axis=1)>0)
        course_x,course_wave=common(waves[regular])
        external=external_data()
        target=test_data()
        stats,distance=audit(target,course_x,course_wave,labels[regular],external,args.threads)
        report=dict(status='screening', audit=stats, fold={}, selection={},
                    source_sha256=sha256(DATA), cache_sha256=sha256(CACHE), v3_sha256=sha256(V3))
        report_path=PREFIX.with_suffix('.json')
        write_json(report_path,report)
        donors=target['donors']
        order=np.random.default_rng(SEED).permutation(len(donors))
        train_donors,eval_donors=donors[order[::2]],donors[order[1::2]]
        for number,(train,test) in enumerate(((members[0],members[1]),(members[1],members[0])),1):
            training=np.flatnonzero(train&~datar)
            evaluation=np.flatnonzero(test&~train&~datar&(labels>=0))
            print('Source fold',number,'train',len(training),'test',len(evaluation),flush=True)
            result,selected=run_fold(waves,labels,external,distance,training,evaluation,
                                     train_donors,eval_donors,(100+number,200+number),args.threads,RECIPES)
            report['fold'][str(number)]=result
            report['selection'][str(number)]=selected
            write_json(report_path,report)
        ranked=rank(report['fold'])
        report['rank']=ranked
        external_names=[name for name in ranked if name not in ('v3','course_shared/blend','course_shared/weak')]
        best=sorted(external_names,key=lambda name:(ranked[name]['stress_total'],ranked[name]['clean_total']),reverse=True)
        finalists=list(dict.fromkeys(name.split('/')[0] for name in best[:4]))[:3]
        report['datar_finalists']=finalists
        write_json(report_path,report)
        training=np.flatnonzero(~datar)
        evaluation=np.flatnonzero(datar&(labels>=0))
        result,selected=run_fold(waves,labels,external,distance,training,evaluation,train_donors,
                                 eval_donors,(112,212,312),args.threads,['course_shared',*finalists])
        report['datar']=result
        report['datar_selection']=selected
        report['status']='finished'
        write_json(report_path,report)
        print('Final report',report_path,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads',type=int,default=5)
    run(parser.parse_args())
