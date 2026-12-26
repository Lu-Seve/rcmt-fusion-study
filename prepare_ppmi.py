from pathlib import Path
import pickle, zipfile, io, hashlib, json, sys
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE/'data'
ZIP = DATA/'SIMN-Data.zip'
OUT = BASE/'processed_data/PPMI/overlap'
MRI = 'SIMN-Data/PPMI/mri_meta_2D_4class_nobrain_Month.pkl'
KEY = 'PATNO Month'
LABEL = 'SIMN-Data/PPMI/PPMI_label.csv'
RNA = 'SIMN-Data/PPMI/transcriptomics/omics/'
class Restricted(pickle.Unpickler):
    allowed = {'pandas.core.frame.DataFrame','pandas.core.internals.managers.BlockManager',
               'pandas._libs.internals._unpickle_block','numpy.core.multiarray._reconstruct',
               'numpy.core.numeric._frombuffer','numpy.ndarray','numpy.dtype','builtins.slice',
               'pandas.core.indexes.base._new_Index','pandas.core.indexes.base.Index',
               'pandas.core.indexes.range.RangeIndex','numpy.core.multiarray.scalar',
               'pandas.core.indexes.numeric.Int64Index'}
    def find_class(self, module, name):
        if f'{module}.{name}' not in self.allowed:
            raise ValueError(f'unknown type {module}.{name}')
        if module=='pandas.core.indexes.numeric':
            return pd.Index
        return super().find_class(module,name)

def verify():
    rec=json.loads((DATA/'record.json').read_text(encoding='utf-8'))
    assert rec['doi']=='10.5281/zenodo.24388267'
    item=rec['files'][0]
    assert ZIP.stat().st_size==item['size']==526126621
    md5=hashlib.md5()
    sha=hashlib.sha256()
    with ZIP.open('rb') as src:
        for chunk in iter(lambda:src.read(1048576), b''):
            md5.update(chunk)
            sha.update(chunk)
    assert 'md5:'+md5.hexdigest()==item['checksum']=='md5:e39b7119c54251f702f6baefbfd0ffc1'
    print('bytes, md5, sha256', ZIP.stat().st_size,md5.hexdigest(),sha.hexdigest())
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        print('CRC ok, files',sum(not i.is_dir() for i in z.infolist()))

def inspect(z):
    m=Restricted(io.BytesIO(z.read(MRI))).load()
    print('MRI',m.shape,list(m.columns))
    print(m.iloc[:,0].map(np.shape).value_counts())
    for n in ['PPMI_allgene.csv','PPMI_1500.csv','PPMI_immune.csv']:
        with z.open(RNA+n) as f:
            a=pd.read_csv(f,nrows=2)
            print(n,a.shape,a.columns[0],a.iloc[:,1:].to_numpy().min(),a.iloc[:,1:].to_numpy().max())
    return m

def matched(z, m):
    y=pd.read_csv(z.open(LABEL))
    print('labels',y.shape,'counts',y.label.value_counts().sort_index().to_dict())
    print('duplicate keys',y[KEY].duplicated().sum(),'MRI',m[KEY].duplicated().sum())
    for name in [RNA+'PPMI_label.csv','SIMN-Data/PPMI/PPMI_clinic_label.csv']:
        other=pd.read_csv(z.open(name)).set_index(KEY)
        print(name,'labels',len(other),'dupes',other.index.duplicated().sum())
        assert other.index.is_unique
        assert (other.loc[y[KEY],'label'].to_numpy()==y.label.values).all()
    assert y[KEY].is_unique and m[KEY].is_unique
    assert y[KEY].str.fullmatch(r'\d+_M\d+').all()
    y['subject']=y[KEY].str.split('_').str[0]
    y['month']=y[KEY].str.split('_M').str[1].astype(int)
    y['label']=y.label.astype(int)
    print('visits',y.groupby('subject').size().value_counts().to_dict(),'distinct labels per person',y.groupby('subject').label.nunique().value_counts().to_dict())
    assert y.groupby('subject').label.nunique().max()==1
    df=y.merge(m.rename(columns={'label':'mri_label'}),on=KEY,how='inner',validate='1:1')
    print('matched MRI',len(df),pd.crosstab(df.label,df.mri_label))
    assert (df.label==df.mri_label).all()
    valid=df.img_array.map(lambda a:a.shape==(3,72,72) and np.isfinite(a).all() and a.std()>0)
    print('MRI QC pass',valid.sum())
    return df.loc[valid].sort_values(['month','subject'])

def assign(df):
    rng=np.random.default_rng(2026)
    partitions={k:[] for k in ['train','val','test']}
    for cls, group in df.groupby('label'):
        ids=rng.permutation(group.index)
        n=max(1,round(len(ids)*.15))
        for split,rows in zip(partitions,[ids[2*n:],ids[:n],ids[n:2*n]]):
            partitions[split].extend(rows)
    result={}
    for split,ids in partitions.items():
        part=df.loc[rng.permutation(ids)]
        assert set(part.label)=={0,1,2,3}
        print(split,len(part),part.label.value_counts().sort_index().to_dict())
        result[split]=part
    assert len(pd.concat(result.values()))==len(df)==pd.concat(result.values()).subject.nunique()
    assert len(result['train'])%32!=1
    return result

def expression(z,df):
    import csv
    samples={}
    wanted=set(df[KEY])
    with io.TextIOWrapper(z.open(RNA+'PPMI_allgene.csv'),encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f)
        header=next(reader)
        genes=np.array(header[1:])
        print('allgene index name',header[0],'genes',len(genes))
        assert len(set(genes))==len(genes)
        count=0
        for row in reader:
            count+=1
            if row[0] not in wanted: continue
            assert row[0] not in samples
            assert len(row)==len(header)
            samples[row[0]]=np.array(row[1:],dtype=np.float64)
    print('RNA rows',count,'matched',len(samples))
    x=pd.DataFrame.from_dict(samples,orient='index',columns=genes)
    print('counts range',x.min().min(),x.max().max())
    assert x.min().min()>=0
    good=np.isfinite(x).all(axis=1)&(x.sum(axis=1)>0)
    x=x.loc[good]
    print('RNA QC pass',len(x))
    x=np.log1p(x.div(x.sum(axis=1),axis=0)*10000)
    df=df[df[KEY].isin(x.index)].drop_duplicates('subject',keep='first')
    print('paired subjects',len(df),'months',df.month.value_counts().sort_index().to_dict())
    return df,x

def export(parts,x):
    OUT.mkdir(exist_ok=True,parents=True)
    train=x.loc[parts['train'][KEY]]
    genes=train.var().sort_values(ascending=False,kind='stable').iloc[:1500]
    assert genes.min()>0
    x=x[genes.index]
    for split,part in parts.items():
        selected=x.loc[part[KEY]].rename_axis('PATNO Visit')
        y=part[[KEY,'label']].rename(columns={KEY:'PATNO Visit'})
        m=part[['img_array',KEY]].rename(columns={KEY:'PATNO Visit'}).reset_index(drop=True)
        assert selected.index.tolist()==y.iloc[:,0].tolist()==m.iloc[:,1].tolist()
        selected.to_csv(OUT/f'X_{split}_transpot.csv')
        y.to_csv(OUT/f'y_{split}.csv',index=False)
        m.to_pickle(OUT/f'X_{split}_img.pkl')
    for f in sorted(OUT.glob('*')):
        if f.is_file():print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())

if __name__=='__main__':
    verify()
    with zipfile.ZipFile(ZIP) as z:
        m=inspect(z)
        df=matched(z,m)
        df,x=expression(z,df)
        export(assign(df),x)


def check_export():
    subjects=set()
    reference=None
    for split in ('train','val','test'):
        y=pd.read_csv(OUT/f'y_{split}.csv')
        x=pd.read_csv(OUT/f'X_{split}_transpot.csv')
        # Only read local outputs written by export().
        m=pd.read_pickle(OUT/f'X_{split}_img.pkl')
        ids=y['PATNO Visit']
        assert ids.equals(x['PATNO Visit']) and ids.equals(m['PATNO Visit'])
        people=ids.str.split('_').str[0]
        assert people.is_unique and not subjects.intersection(people)
        subjects.update(people)
        assert x.shape==(len(ids),1501) and np.isfinite(x.iloc[:,1:].to_numpy()).all()
        if reference is not None:assert reference.equals(x.columns)
        reference=x.columns
        image=np.stack(m.iloc[:,0])
        assert image.shape==(len(ids),3,72,72) and np.isfinite(image).all()
        assert set(y.label)=={0,1,2,3}
        print('verified',split,'RNA/MRI/labels aligned, sha256 of newline-joined visit keys',hashlib.sha256('\n'.join(ids).encode()).hexdigest())
    print('unique people',len(subjects),'pairwise overlap 0')

if __name__=='__main__':
    check_export()
