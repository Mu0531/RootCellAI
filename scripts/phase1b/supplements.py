"""Original journal appendices only. Never send expression or barcode queries."""
from fetch import *
HOSTS.update({'ars.els-cdn.com','pmc-oa-opendata.s3.amazonaws.com'})

def appendix(article,file):
    return get('appendix/'+file,
               'https://pmc-oa-opendata.s3.amazonaws.com/PMC'+article+'.1/'+file)

def journal(pii,name):
    file='1-s2.0-'+pii+'-mmc'+name
    return get('appendix/'+file,'https://ars.els-cdn.com/content/image/'+file)

def atlas():
    for name in ['2.xls','3.xlsx','1.xlsx']:
        appendix('9014886','NIHMS1780093-supplement-'+name)
    for name in ['5.xlsx','6.xlsx','8.xlsx','9.xlsx']:
        appendix('5125536','NIHMS824562-supplement-'+name)

if __name__=='__main__':
    with single('public_appendices'):
        atlas()
