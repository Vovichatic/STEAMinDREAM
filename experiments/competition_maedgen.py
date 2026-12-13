"""Pretrain an auxiliary competition classifier on Maedgen and adapt it on course labels."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from competition_external import (
    DATA, SEED, V3, common, compare, evaluation_matrix, external_data,
    profile_boxes, rank, test_data, v3_models,
)
from competition_refine import match_caen, read_sources
from competition_submission import SUBMISSIONS, features, predict, sha256, write_json
from competition_external import classifier


MODEL_NAMES = ('full', 'shape_charge', 'matched')
WEIGHTS = (.25, .50)
SCOPES = ('weak', 'all')


def raw_score(model, x, threads):
    return model.booster_.predict(x, raw_score=True, num_threads=threads)


def closest_training_rows(external, maedgen, waves, labels):
    _, profiles = common(waves)
    profiles = profile_boxes(profiles)
    cross = profile_boxes(external['wave'][maedgen])
    chosen = []
    for cls in (0,1):
        a = profiles[labels==cls]
        scale = np.maximum(np.quantile(a,.75,axis=0)-np.quantile(a,.25,axis=0),.018)
        local = np.flatnonzero(external['y'][maedgen]==cls)
        search = NearestNeighbors(n_neighbors=5).fit(a/scale)
        d = search.kneighbors(cross[local]/scale)[0][:,-1]
        chosen.append(maedgen[local[np.argsort(d,kind='stable')[:700]]])
    return np.sort(np.concatenate(chosen))


def fit_external(external, maedgen, waves, labels, threads):
    result = {}
    diagnostics = {}
    for name in MODEL_NAMES:
        columns = np.r_[0:60,198:222] if name=='shape_charge' else np.arange(222)
        rows = (closest_training_rows(external,maedgen,waves,labels) if name=='matched'
                else maedgen)
        model = classifier(SEED,threads,350)
        model.fit(external['x'][rows][:,columns],external['y'][rows])
        held = (external['group']==1)&(external['split']==3)
        score = raw_score(model,external['x'][held][:,columns],threads)
        result[name] = (columns,model)
        diagnostics[name] = dict(n=len(rows), source_test_n=int(held.sum()),
                                 source_test_auc=float(roc_auc_score(external['y'][held],score)))
    return result,diagnostics


def adapted_models(waves, y, training, donors, external, maedgen, threads):
    baseline, shifted, x, labels = v3_models(waves,y,training,donors,threads)
    binary = training[y[training]>=0]
    usable = binary[waves[binary].min(axis=1)>160]
    amplitudes = np.r_[amplitude(waves[binary]),amplitude(waves[usable])]
    if len(amplitudes)!=len(labels):
        raise ValueError('Course features and amplitudes do not align')
    experts,diagnostics = fit_external(external,maedgen,waves[binary],y[binary],threads)
    fitted = {}
    for name,(columns,prior) in experts.items():
        margin = raw_score(prior,x[:,columns],threads)
        calibration = make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=400))
        calibration.fit(calibration_matrix(margin,amplitudes),labels)
        offset = calibration.decision_function(calibration_matrix(margin,amplitudes))
        correction = classifier(SEED,threads,260)
        correction.fit(x,labels,init_score=offset)
        fitted[name] = (columns,prior,calibration,correction)
    control = classifier(SEED,threads,260)
    control.fit(x,labels)
    return (baseline,shifted,fitted,control),diagnostics


def amplitude(waves):
    return np.median(waves[:,:80],axis=1)-waves.min(axis=1)


def calibration_matrix(margin,amps):
    scale = np.log(np.maximum(amps,100)/1000)
    return np.column_stack((margin,scale,margin*scale))


def auxiliary(fitted,x,amp,threads):
    _,_,models,control = fitted
    out = {'course_only':expit(raw_score(control,x,threads))}
    for name,(columns,prior,calibration,corrector) in models.items():
        margin = raw_score(prior,x[:,columns],threads)
        offset = calibration.decision_function(calibration_matrix(margin,amp))
        out[name] = expit(offset+raw_score(corrector,x,threads))
    return out


def evaluate(raw,labels,fitted,threads):
    base,shifted,_,_ = fitted
    x,p,category,amp,scope = evaluation_matrix(raw,base,shifted,threads)
    result = {'v3':compare(category,category,labels,amp)}
    for name,other in auxiliary(fitted,x,amp,threads).items():
        for weight in WEIGHTS:
            scored = (1-weight)*p+weight*other
            for band in SCOPES:
                select = scope & (amp<=900) if band=='weak' else scope
                candidate = np.where(select,scored>=.5,category)
                result[f'{name}/{weight}/{band}'] = compare(candidate,category,labels,amp)
    return result


def noise_suite(raw, labels, fitted, donors, seeds, threads):
    scores = {'clean':evaluate(raw,labels,fitted,threads)}
    for seed in seeds:
        scores[f'stress_{seed}'] = evaluate(match_caen(raw,donors,seed),labels,fitted,threads)
    return scores


def candidate_score(rank_row):
    return (min(rank_row['stress']),rank_row['stress_total']+rank_row['clean_total'],
            rank_row['clean_total'],rank_row['stress_total'])


def save_candidate(filename, alias, ids, predicted):
    if filename.exists() or alias.exists():
        raise FileExistsError('Choose an unused submission version')
    submission = pd.DataFrame({'id':ids,'target':predicted})
    with filename.open('x',encoding='utf-8',newline='') as stream:
        submission.to_csv(stream,index=False,lineterminator=chr(10))
    if not pd.read_csv(filename).equals(submission):
        raise ValueError('Submission round-trip verification failed')
    with filename.open('rb') as source,alias.open('xb') as copy:
        shutil.copyfileobj(source,copy)
    if sha256(filename)!=sha256(alias):
        raise ValueError('Decision file differs from the original CSV')


def run(args):
    with threadpool_limits(limits=args.threads):
        waves,y,datar,members = read_sources()
        external = external_data()
        maedgen = np.flatnonzero((external['group']==1)&np.isin(external['split'],[0,1]))
        target = test_data()
        donors = target['donors']
        order = np.random.default_rng(SEED).permutation(len(donors))
        train_donors,eval_donors = donors[order[::2]],donors[order[1::2]]
        report_path = args.out.with_suffix('.json')
        alias = args.out.with_name(args.alias)
        if any(f.exists() for f in (args.out,alias,report_path)):
            raise FileExistsError('Choose an unused output version')
        report = dict(status='screening',fold={},pretrain={},source_sha256=sha256(DATA),
                      baseline_sha256=sha256(V3), external_training='Maedgen split 0 and 1')
        for number,(train,test) in enumerate(((members[0],members[1]),(members[1],members[0])),1):
            training=np.flatnonzero(train&~datar)
            evaluation=test&~train&~datar&(y>=0)
            fitted,diagnostics=adapted_models(waves,y,training,train_donors,external,maedgen,args.threads)
            report['fold'][str(number)] = noise_suite(waves[evaluation],y[evaluation],fitted,eval_donors,
                                                     (100+number,200+number),args.threads)
            report['pretrain'][str(number)] = diagnostics
            print('Source fold',number,{name:vals for name,vals in rank({'fold':report['fold'][str(number)]}).items()
                                        if name.startswith('matched')},flush=True)
            write_json(report_path,report)
        ranks = rank(report['fold'])
        options = [name for name in ranks if name.split('/')[0] in MODEL_NAMES]
        frozen = max(options,key=lambda name:candidate_score(ranks[name]))
        report.update(rank=ranks,selected=frozen,status='confirmation')
        print('Frozen recipe',frozen,ranks[frozen],flush=True)
        write_json(report_path,report)
        evaluation=datar&(y>=0)
        fitted,diagnostics=adapted_models(waves,y,np.flatnonzero(~datar),train_donors,
                                         external,maedgen,args.threads)
        confirmation=noise_suite(waves[evaluation],y[evaluation],fitted,eval_donors,(112,212,312),args.threads)
        report.update(datar=confirmation,datar_pretrain=diagnostics)
        print('DataR',{k:v[frozen]['correct']-v['v3']['correct'] for k,v in confirmation.items()},flush=True)
        fitted,diag=adapted_models(waves,y,np.arange(len(y)),donors,external,maedgen,args.threads)
        test_rows = target['scope']
        raw = target['raw'][test_rows]
        view=features(raw)
        shifted_score=predict(fitted[1],view['full'])[:,1:]
        p=shifted_score[:,1]/np.maximum(shifted_score.sum(axis=1),1e-12)
        if not np.array_equal(p>=.5,target['label'][test_rows]):
            raise ValueError('Recomputed v3 differs from the verified competition submission')
        amp=amplitude(raw)
        name,weight,band=frozen.split('/')
        weight=float(weight)
        score=auxiliary(fitted,view['shape'],amp,args.threads)[name]
        adjusted=(1-weight)*p+weight*score>=.5
        local=np.where(amp<=900,adjusted,target['label'][test_rows]) if band=='weak' else adjusted
        predicted=target['label'].copy()
        predicted[test_rows]=local
        if not np.array_equal(predicted==-1,target['label']==-1):
            raise ValueError('Transfer changed the -1 class')
        save_candidate(args.out,alias,target['id'],predicted)
        report.update(status='finished',final_pretrain=diag,changed=int((predicted!=target['label']).sum()),
                      transitions={'gamma_to_neutron':int(((target['label']==0)&(predicted==1)).sum()),
                                   'neutron_to_gamma':int(((target['label']==1)&(predicted==0)).sum())},
                      predicted_counts={str(c):int((predicted==c).sum()) for c in (-1,0,1)},
                      submission_sha256=sha256(args.out),alias=alias.name)
        write_json(report_path,report)
        print('Saved',args.out,alias,'changed',report['changed'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads',type=int,default=5)
    parser.add_argument('--out',type=Path,default=SUBMISSIONS/'submission_export_full2_v5.csv')
    parser.add_argument('--alias',default='decision5.csv')
    run(parser.parse_args())
