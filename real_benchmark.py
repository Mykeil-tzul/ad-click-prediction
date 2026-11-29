"""Historical OpenML sample: held-out ads, not chronological deployment evidence."""
import argparse,hashlib,json
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from train import run
ROOT=Path(__file__).resolve().parent
URL='https://data.openml.org/datasets/0000/1220/dataset_1220.pq'
FEATURES=['advertiser_id','depth','position','keyword_id','title_id','description_id']

def real_features(frame):
    return frame[FEATURES].astype('string').fillna('(missing)').astype(str)

def grouped_parts(frame):
    # Freeze the protocol before measuring performance: 60/20/20, grouped by ad.
    splitter=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
    dev,test=next(splitter.split(frame,groups=frame.ad_id))
    earlier=frame.iloc[dev]
    train,valid=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43).split(earlier,groups=earlier.ad_id))
    return {'train':earlier.iloc[train],'validation':earlier.iloc[valid],'test':frame.iloc[test]}

def benchmark(path,output):
    frame=pd.read_parquet(path);frame['click']=frame['click'].astype(int)
    if not set(['ad_id','click',*FEATURES]).issubset(frame) or frame.ad_id.isna().any():raise ValueError('Invalid source schema')
    parts=grouped_parts(frame)
    report=run(frame,output,'OpenML 1220 / Tencent KDD Cup 2012 balanced historical sample',parts,real_features,'60/20/20 ad-ID group holdouts, seeds 42 and 43; no timestamps available')
    report.update(source_url=URL,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),features=FEATURES,excluded=['impression (aggregated exposure)','url_hash','query_id','user_id','ad_id (grouping only)'],groups={k:int(v.ad_id.nunique()) for k,v in parts.items()},limitations=['The source downsampled non-clicks. Probabilities and CTR reflect the sample, not the original ad market.','No dates are available. This measures transfer to unseen ads, not future-day performance.','Ads are disjoint across splits; advertisers or other contexts can overlap.','Retrospective row labels do not establish incremental clicks, revenue impact, or serving latency.'])
    (output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=ROOT/'data/openml-1220.parquet');p.add_argument('--output',type=Path,default=ROOT/'reports/real');a=p.parse_args()
    if not a.input.exists():a.input.parent.mkdir(exist_ok=True,parents=True);urlretrieve(URL,a.input)
    benchmark(a.input,a.output)
