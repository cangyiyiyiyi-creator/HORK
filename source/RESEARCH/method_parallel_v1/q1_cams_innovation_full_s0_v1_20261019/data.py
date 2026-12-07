import gc
import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from common import HERE, ROOT, CACHE, CAMS, DATA, REGIONS, sha, write, locked_dates
from research_v2.multiyear_method import fit_harmonic_climatology, make_multiyear_case
from research_v2.train_multiyear_fusion import select_dates, donor_dates

LAT = np.round(np.arange(40.8, 27.1, -.4), 1)
LON = np.round(np.arange(101.2, 122.9, .4), 1)

def read_cams(date, lat, lon):
    date = str(date)
    p = CAMS / 'daily' / date[:4] / date[5:7] / (date + '.npy')
    meta = json.loads(p.with_suffix('.json').read_text())
    expected = str(np.datetime64(date) - np.timedelta64(1, 'D')) + 'T12:00:00Z'
    if meta['init_utc'] != expected or meta['valid_utc'] != date + 'T06:00:00Z' or meta['lead_hours'] != 18:
        raise RuntimeError('CAMS time mismatch')
    if sha(p) != meta['sha256']: raise RuntimeError('CAMS hash mismatch')
    a = np.load(p, allow_pickle=False)
    if a.dtype.names:
        if a.dtype.names != ('total_column_nitrogen_dioxide_surface',): raise ValueError('band')
        a = a[a.dtype.names[0]]
    if a.shape != (35,55) or not np.isfinite(a).all() or not (a>0).all(): raise ValueError('CAMS values')
    # Float32 clip can round 122.8 upward past the float64 interpolation bound.
    yy, xx = np.meshgrid(np.asarray(lat,dtype=np.float64), np.asarray(lon,dtype=np.float64), indexing='ij')
    if yy.min()<27 or yy.max()>41 or xx.min()<101 or xx.max()>123: raise ValueError('outside CAMS footprints')
    edge = (yy<LAT.min()) | (yy>LAT.max()) | (xx<LON.min()) | (xx>LON.max())
    points = np.stack((np.clip(yy,LAT.min(),LAT.max()),np.clip(xx,LON.min(),LON.max())), -1)
    grid = RegularGridInterpolator((LAT[::-1],LON),np.log10(np.asarray(a,float))[::-1],bounds_error=True)(points)
    return grid.astype('float32'), int(edge.sum()), meta['sha256']

def innovation_features(prior, xs):
    # Interface deliberately cannot access target labels, hidden values or miss.
    keep = np.asarray(xs[1] > .5)
    observed = np.asarray(xs[0], dtype=np.float64)
    support = gaussian_filter(keep.astype(float),4,mode='constant',cval=0)
    innovation = np.where(keep, observed-prior, 0.)
    correction = gaussian_filter(innovation,4,mode='constant',cval=0)/(support+.02)
    return np.stack((prior,prior+correction,support)).astype('float32')

def bridge_fit(arrays, dates, lat, lon, climate, legal_train):
    if any(str(dates[i])[:4] not in ('2022','2023') for i in np.flatnonzero(legal_train)):
        raise ValueError('bridge fitting outside 2022/2023')
    rng=np.random.default_rng(20261019)
    normal=np.diag([1e-6,1.,1.]); rhs=np.zeros(3); used=[]; refs={}
    climate_normal=np.diag([1e-6,1.]);climate_rhs=np.zeros(2)
    for day in np.flatnonzero(legal_train):
        field=np.asarray(arrays['field_linear'][day])
        ids=np.flatnonzero(np.isfinite(field)&(field>0))
        if not len(ids): continue
        locked_dates.assert_not_protected([str(dates[day])],context='cams_bridge_train')
        ids=rng.choice(ids,min(128,len(ids)),replace=False)
        cams,_,h=read_cams(dates[day],lat,lon)
        # Center log CAMS near zero for stable ridge; coefficients are train-only.
        X=np.column_stack((np.ones(len(ids)),cams.ravel()[ids]+5,climate[day].ravel()[ids]))
        y=np.log10(field.ravel()[ids]); normal+=X.T@X;rhs+=X.T@y
        Xc=X[:,[0,2]];climate_normal+=Xc.T@Xc;climate_rhs+=Xc.T@y
        used.append(str(dates[day]));refs[str(dates[day])]=h
    beta=np.linalg.solve(normal,rhs)
    if not np.isfinite(beta).all() or not used: raise ValueError('bridge fit')
    return beta,np.linalg.solve(climate_normal,climate_rhs),used,refs

def prepare():
    if (CACHE/'manifest.json').exists(): return json.loads((CACHE/'manifest.json').read_text())
    CACHE.mkdir(exist_ok=True)
    # A partial cache is NOT reused: never silently mix preprocessing versions.
    if list(CACHE.glob('*.npz')): raise RuntimeError('partial cache; use a new output version')
    all_dates=np.load(DATA/'dates.npy',allow_pickle=False).astype('datetime64[D]')
    if not np.all(np.diff(all_dates)>np.timedelta64(0,'D')):raise ValueError('dates not unique/sorted')
    # Prefix includes only past-history through 2024. Never load 2025 label values.
    length=int(np.searchsorted(all_dates,np.datetime64('2025-01-01')))
    dates=all_dates[:length]; years=dates.astype('datetime64[Y]').astype(int)+1970
    protected=locked_dates.protected_dates()
    is_protected=np.array([locked_dates.normalize_date(str(d)) in protected for d in dates])
    train=np.isin(years,[2022,2023]) & ~is_protected
    records=[];regions={};source={};guard_calls=0;exclusions={}
    for region in REGIONS:
        folder=DATA/region
        arrays={k:np.array(np.load(folder/(k+'.npy'),mmap_mode='r')[:length],copy=True)
                for k in ('field_linear','count','qa','cloud')}
        for key,a in arrays.items(): a[is_protected]=0 if key=='count' else np.nan
        lat=np.load(folder/'lat.npy');lon=np.load(folder/'lon.npy')
        climate=fit_harmonic_climatology(arrays['field_linear'],dates,train,arrays['count']).predict(dates)
        beta,climate_beta,fit_dates,refs=bridge_fit(arrays,dates,lat,lon,climate,train)
        coverage=(np.isfinite(arrays['field_linear']) & (arrays['field_linear']>0)).mean((1,2))
        n=0;leakage_checks={};exclusions[region]={}
        for split,target_years in [('train',(2022,2023)),('dev',(2024,))]:
            for year in target_years:
                for day in np.flatnonzero((years==year)&(coverage>=.08)&~is_protected):
                    month=int(str(dates[day])[5:7])
                    for donor in donor_dates(dates,coverage,year,month,1):
                        guard_calls+=1
                        try: locked_dates.assert_not_protected([str(dates[day]),str(dates[donor])],context='cams_new_case')
                        except PermissionError: continue
                        if day==donor:
                            exclusions[region]['self_donor']=exclusions[region].get('self_donor',0)+1
                            continue
                        case=make_multiyear_case(*(arrays[k] for k in ('field_linear','count','qa','cloud')),
                            dates,lat,lon,climate,day,donor,split)
                        if case is None:
                            exclusions[region]['insufficient_keep_or_hidden']=exclusions[region].get('insufficient_keep_or_hidden',0)+1
                            continue
                        cams,edge,h=read_cams(dates[day],lat,lon)
                        prior=(beta[0]+beta[1]*(cams+5)+beta[2]*climate[day]).astype('float32')
                        extra=innovation_features(prior,case['xs'].numpy())
                        climate_prior=(climate_beta[0]+climate_beta[1]*climate[day]).astype('float32')
                        extra_climate=innovation_features(climate_prior,case['xs'].numpy())
                        if split not in leakage_checks:
                            # Actual upstream rebuild after changing hidden labels, fixed validity.
                            original=arrays['field_linear'][day].copy()
                            hidden=case['miss'][0].numpy()
                            arrays['field_linear'][day][hidden]*=1.75
                            modified=make_multiyear_case(*(arrays[k] for k in ('field_linear','count','qa','cloud')),
                                dates,lat,lon,climate,day,donor,split)
                            arrays['field_linear'][day]=original
                            for key in ('xs','xt','xc'):
                                if not torch.equal(case[key],modified[key]): raise RuntimeError('real hidden leakage '+key)
                            if not np.array_equal(extra,innovation_features(prior,modified['xs'].numpy())):
                                raise RuntimeError('innovation leakage')
                            if not np.array_equal(extra_climate,innovation_features(climate_prior,modified['xs'].numpy())):
                                raise RuntimeError('climate innovation leakage')
                            leakage_checks[split]=True
                        name=f'{split}_{region}_{str(dates[day])}_{str(dates[donor])}.npz'
                        path=CACHE/name
                        np.savez(path,**{k:case[k].numpy() for k in ('xs','xt','xc','y','miss')},extra=extra,extra_climate=extra_climate)
                        records.append({'file':name,'sha256':sha(path),'region':region,'date':str(dates[day]),
                                        'donor':str(dates[donor]),'split':split,'edge_pixels':edge,'cams_sha256':h})
                        n+=1
                        if n%100==0:print(json.dumps({'region':region,'cached':n,'latest_date':str(dates[day])}),flush=True)
        for month in range(1,13):
            days={x['date'] for x in records if x['region']==region and x['split']=='dev' and int(x['date'][5:7])==month}
            if len(days)<2:
                raise RuntimeError('dev region/month needs two distinct target dates for shuffle: '+region+'/'+str(month))
        regions[region]={'bridge_beta':beta.tolist(),'fit_dates':fit_dates,'cams_fit_hashes':refs,
                         'real_hidden_intervention_pass':leakage_checks,'climate_bridge_beta':climate_beta.tolist(),'cases':n}
        for yy in (2022,2023,2024):
            yy_mask=years==yy
            exclusions[region][str(yy)]={'calendar_rows':int(yy_mask.sum()),'protected':int((yy_mask&is_protected).sum()),'low_coverage_unprotected':int((yy_mask&~is_protected&(coverage<.08)).sum())}
        for key in ('field_linear','count','qa','cloud','lat','lon'):
            p=folder/(key+'.npy');source[str(p.relative_to(ROOT))]=sha(p)
        print(json.dumps({'prepared':region,'cases':n,'bridge_beta':beta.tolist()}),flush=True)
        del arrays,climate;gc.collect()
    manifest={'records':records,'regions':regions,'guard_calls':guard_calls,'satellite_hashes':source,
              'dates_sha256':sha(DATA/'dates.npy'),'training_years':[2022,2023],'development_year':2024,
              'exclusions':exclusions,'scope':'all eligible 2022/23 train and 2024 dev dates; one fixed donor/month',
              'seed':0,'train_label_latest':'2023-12-31','no_2025_scoring':True}
    write(CACHE/'manifest.json',manifest)
    return manifest

class Cases:
    def __init__(self, records, limit=4096, climate_only=False):
        self.records=records;self.cache=OrderedDict();self.limit=limit;self.climate_only=climate_only
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        if index not in self.cache:
            row=self.records[index];p=CACHE/row['file']
            if sha(p)!=row['sha256']: raise RuntimeError('case hash mismatch')
            with np.load(p,allow_pickle=False) as z:
                value={k:torch.from_numpy(z[k].copy()) for k in ('xs','xt','xc','extra','extra_climate','y','miss')}
            if self.climate_only:value['extra']=value['extra_climate']
            value['base']=value['xs'][0].numpy()
            value.update(row);self.cache[index]=value
            if len(self.cache)>self.limit:self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

if __name__=='__main__': prepare()
