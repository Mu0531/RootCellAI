"""Public accession inventories for data-only screening, with no model imports."""
from fetch import *
import pandas as pd

INT=OUT/'intake'
INITIAL=['GSE121619','GSE122687','GSE225118','GSE262840','GSE198394','GSE212230','GSE225299']
def soft(acc):
    return (LABEL if acc=='GSE152766' else NEW)/'geo'/(acc+'_family.soft.gz')

def read_geo(acc):
    res=[]
    source=soft(acc)
    with gzip.open(source,'rt',encoding='utf-8',errors='replace') as f:
        site=''
        for line in f:
            if line.startswith(('^SERIES','^SAMPLE','^PLATFORM')):
                site=line.strip().split(' = ')[-1]
            if line.startswith(('!Series_','!Sample_')) and ' = ' in line:
                k,v=line.strip('\r\n').split(' = ',1)
                res.append(dict(series=acc,owner=site,attribute=k[1:],value=v))
    return pd.DataFrame(res)

def ena_data(acc):
    return (LABEL if acc=='PRJNA640389' or acc in STUDIES else NEW)/'ena'/(acc+'.tsv')

def fetch_ena(acc):
    if acc in STUDIES or acc=='PRJNA640389':return ena_data(acc)
    return get('ena/'+acc+'.tsv',ena(acc),folder=NEW)

def metadata(items):
    rows=[]
    for a in items:
        if a!='GSE152766':
            get('geo/'+a+'.html',geo(a),folder=NEW)
            get('geo/'+a+'_family.soft.gz',geo(a,'soft',a+'_family.soft.gz'),folder=NEW,cap=200*2**20)
        if not soft(a).exists():continue
        df=read_geo(a)
        series=df[df.attribute=='Series_relation'].value
        prj=sorted(set(re.findall('PRJ[A-Z]+[0-9]+',' '.join(series))))
        srp=sorted(set(re.findall('(?:SRP|ERP|DRP)[0-9]+',' '.join(series))))
        accession=prj or srp
        for project in accession:fetch_ena(project)
        rows.append(df)
        print(a,prj,srp,df[df.attribute=='Series_title'].value.to_list(),flush=True)
    full=pd.concat(rows,ignore_index=True)
    table(INT/('geo_'+items[0]+'.csv'),full)

if __name__=='__main__':
    with single('intake_metadata',.25):
        metadata(sys.argv[1:] or [*INITIAL,'GSE152766'])
