"""Stream public supplementary workbooks as plain values, without running macros."""
import zipfile
import xml.etree.ElementTree as ET
import re
from functools import lru_cache

NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
@lru_cache(None)
def col(s):
    v=0
    for ch in s:
        v=26*v+ord(ch)-64
    return v-1

class Sheets:
    def __init__(self,p):
        self.z=zipfile.ZipFile(p)
        self.ss=[]
        if 'xl/sharedStrings.xml' in self.z.namelist():
            with self.z.open('xl/sharedStrings.xml') as f:
                for _,node in ET.iterparse(f):
                    if node.tag==NS+'si':
                        self.ss.append(''.join(t.text or '' for t in node.iter(NS+'t')))
                        node.clear()
        rels={e.attrib['Id']:e.attrib['Target'] for e in ET.fromstring(self.z.read('xl/_rels/workbook.xml.rels'))}
        self.sheets={}
        for s in ET.fromstring(self.z.read('xl/workbook.xml')).iter(NS+'sheet'):
            rid=s.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
            target=rels[rid]
            self.sheets[s.get('name')]=target[1:] if target.startswith('/') else 'xl/'+target

    def rows(self,sheet):
        with self.z.open(self.sheets[sheet]) as f:
            for _,r in ET.iterparse(f):
                if r.tag!=NS+'row':
                    continue
                row=[]
                for c in r.iter(NS+'c'):
                    ref=c.get('r')
                    ix=col(ref.rstrip('0123456789')) if ref else len(row)
                    t=c.get('t')
                    v=c.findtext(NS+'v') or ''
                    if t=='s' and v: v=self.ss[int(v)]
                    if t=='inlineStr': v=''.join(z.text or '' for z in c.iter(NS+'t'))
                    if ix>=len(row): row.extend(['']*(ix+1-len(row)))
                    row[ix]=v
                r.clear()
                yield row

if __name__=='__main__':
    from local import *
    from itertools import islice
    for p in sorted((LABEL/'appendix').glob('*.xls*')):
        if p.suffix not in ('.xls','.xlsx'): continue
        print(p.name)
        if not zipfile.is_zipfile(p):
            with p.open('rb') as f:print(f.read(420))
            continue
        w=Sheets(p)
        for sheet in w.sheets:
            print(sheet, str([r[:6] for r in islice(w.rows(sheet),3)])[:220])
