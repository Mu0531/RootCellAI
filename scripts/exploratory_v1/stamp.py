import os as _network_os
if _network_os.environ.get("ROOTCELL_ALLOW_NETWORK") != "1":
    raise SystemExit("Network utility disabled. See the replay notes.")
import subprocess as sp,ssl,urllib.request as u,re,zipfile,hashlib,sys
from pathlib import Path
from datetime import datetime,timezone
import json
s=Path(__file__).resolve().parent
x=s.parents[1]/"artifacts/exploratory_v1"
logs=x/"logs"
o="openssl"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def openssl(*args):
    r=sp.run([str(o),*map(str,args)],capture_output=True,cwd=x,timeout=25,creationflags=sp.CREATE_NO_WINDOW)
    print("openssl",*args,"\n",r.stdout.decode(errors="replace"),r.stderr.decode(errors="replace"),flush=True)
    r.check_returncode()
    return r.stdout.decode(errors="replace")
def field(t,k):return re.search("^"+k+r":\s*(.+?)\s*$",t,re.M|re.I)[1]
files=[x/"ANALYSIS_PLAN.md",s/"evaluator.py",x/"control.json"]
ctrl=json.loads(files[2].read_text(encoding="utf8"))
assert ctrl["pass"] and ctrl["files"]["scripts/exploratory_v1/evaluator.py"]==sha(files[1])
z=x/"analysis_plan.zip"
q=z.with_suffix(".tsq")
resp=z.with_suffix(".tsr")
assert not (x/"timestamp.json").exists()
if not z.exists():
    with zipfile.ZipFile(z,"x",zipfile.ZIP_DEFLATED) as a:
        for p in files:a.write(p,p.name)
with zipfile.ZipFile(z) as a:assert all(a.read(p.name)==p.read_bytes() for p in files)
openssl("version")
if not q.exists():openssl("ts","-query","-data",z,"-sha256","-cert","-out",q)
text=openssl("ts","-query","-in",q,"-text")
sig=sha(z)
print("bundle",sig,flush=True)
ca=logs/"trust.pem"
ca.write_text("".join(ssl.DER_cert_to_PEM_cert(v) for v in ssl.create_default_context().get_ca_certs(binary_form=True)),encoding="ascii")
class NoRedirect(u.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
fail=[]
for i,url in enumerate(["http://timestamp.digicert.com","https://timestamp.digicert.com","https://freetsa.org/tsr"]):
    try:
        req=u.Request(url,data=q.read_bytes(),headers={"Content-Type":"application/timestamp-query","Accept":"application/timestamp-reply","User-Agent":"OpenSSL/RFC3161"})
        with u.build_opener(NoRedirect).open(req,timeout=18) as r:b=r.read(1048576)
        path=logs/f"tsa_{i}.tsr"
        path.write_bytes(b)
        reply=openssl("ts","-reply","-in",path,"-text")
        assert field(reply,"Status").startswith("Granted") and field(text,"Nonce")==field(reply,"Nonce")
        assert field(reply,"Hash Algorithm")=="sha256" and sha(z)==sig
        if "freetsa" in url:
            with u.urlopen("https://freetsa.org/files/cacert.pem",timeout=15) as r:ca_data=r.read()
            ca=logs/"freetsa_ca.pem"
            ca.write_bytes(ca_data)
            with u.urlopen("https://freetsa.org/files/tsa.crt",timeout=15) as r:(logs/"tsa.crt").write_bytes(r.read())
            openssl("x509","-in",logs/"tsa.crt","-inform","DER","-out",logs/"tsa.pem")
        for arg,val in [("-queryfile",q),("-data",z)]:
            args=["ts","-verify","-in",path,arg,val,"-CAfile",ca]
            if "freetsa" in url:args+=["-untrusted",logs/"tsa.pem"]
            assert "Verification: OK" in openssl(*args)
        resp.write_bytes(b)
        d=dict(analysis="post_unblinding_exploratory",utc=field(reply,"Time stamp"),endpoint=url,chain_verified=True,nonce_verified=True,
               bundle_sha256=sig,tsq_sha256=sha(q),tsr_sha256=sha(resp),failures=fail)
        (x/"timestamp.json").write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf8")
        print("PASS",d["utc"],url)
        break
    except Exception as e:
        fail.append([url,str(e)])
        print(fail[-1],flush=True)
else:raise RuntimeError(fail)
