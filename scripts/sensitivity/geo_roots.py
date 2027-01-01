"""Root reporter contrasts and first-generation matrices for identifier coverage."""
from fetch import *

def reporters():
    for acc in ('GSE5749','GSE7641','GSE16468'):
        get('geo/'+acc+'_family.soft.gz',geo(acc,'soft',acc+'_family.soft.gz'))

def coverage():
    for name in ('GSE123013_RAW_matrices.tar.gz','GSE123818_Root_single_cell_wt_datamatrix.csv.gz',
                 'GSE141730_RAW.tar'):
        get('geo/'+name,geo(name.split('_')[0])+name)

if __name__=='__main__':
    with single('geo_roots'):
        reporters()
        coverage()
