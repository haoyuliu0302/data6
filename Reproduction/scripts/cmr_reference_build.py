"""Construct a local reference from the reviewed public CMR2 source at the pinned digest.
Pazdera & Kahana (2023), jpazdera/PazdKaha22, CC BY 4.0.
The reference strips file loaders and an MKL-specific import, explicitly handles
1x1 dot products, and never reseeds from the wall clock on a tie.
"""
from pathlib import Path
import sys,os,sysconfig,subprocess,json,hashlib,zipfile,numpy as np
root=Path(__file__).resolve().parents[1];dest=root/'verify'/'cmr_reference'
def build():
    dest.mkdir(exist_ok=True,parents=True)
    z=zipfile.ZipFile(root/'sources'/'paz.zip')
    raw=z.read(z.namelist()[0]+'Modeling/CMR2/CMR2_pack_cyth.pyx')
    assert hashlib.sha256(raw).hexdigest()=='3d9c8e7f06a1bd8fb70c6ce9c67a873d2985b6e0863294dfdd0ecd932e57e6b2'
    txt=raw.decode('utf8').split('def load_pres')[0]
    txt=txt.replace('import mkl\nmkl.set_num_threads(1)\n','').replace('srand(time.time())','pass')
    for key in ['c_dot_s','c_dot_t']:
        txt=txt.replace('math.sqrt(1 + self.beta ** 2 * (c_dot_t ** 2 - 1))','math.sqrt(1 + self.beta ** 2 * (c_dot_t.item() ** 2 - 1))')
        txt=txt.replace('math.sqrt(1 + self.beta_source ** 2 * (c_dot_s ** 2 - 1))','math.sqrt(1 + self.beta_source ** 2 * (c_dot_s.item() ** 2 - 1))')
    txt+='\ndef set_noise_seed(unsigned int seed):\n    srand(seed)\n'
    assert 'mkl.'not in txt and 'time.time()'not in txt and 'open('not in txt
    (dest/'paz_reference.pyx').write_text(txt,encoding='utf8')
    env=dict(os.environ)
    if (root/'verify/ref_cy').is_dir():env['PYTHONPATH']=str(root/'verify/ref_cy')
    subprocess.run([sys.executable,'-B','-m','cython','-3','paz_reference.pyx'],cwd=dest,env=env,check=True)
    inc=sysconfig.get_paths()['include'];pylib=sysconfig.get_config_var('LIBDIR');version=str(sys.version_info.major)+str(sys.version_info.minor)
    args=['gcc','-O3','-shared','paz_reference.c','-I'+inc,'-I'+np.get_include()]
    if os.name=='nt':args+=['-L'+pylib,'-lpython'+version]
    else:args+=['-fPIC']
    args+=['-o','paz_reference'+sysconfig.get_config_var('EXT_SUFFIX')]
    subprocess.run(args,cwd=dest,check=True)
    print('Built local Cython reference from',hashlib.sha256(raw).hexdigest())
if __name__=='__main__':build()
