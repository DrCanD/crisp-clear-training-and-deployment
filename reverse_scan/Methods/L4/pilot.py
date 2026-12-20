#!/usr/bin/env python3
"""D6 ikincil duvar saati pilotu. Varsayılan: yalnız ön kontrol.

GPU çalışması için --run-pilot gerekir. Her kol yeni Python sürecinde çalışır;
kaynak ve veri dizinlerine yazılmaz. Yalnız SHD/51001 pilotu açılmıştır.
"""
import argparse
import csv
import ctypes
import glob
import hashlib
import importlib.metadata
import json
import os
import platform
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid
import zipfile

from saat_araci import Clock, archive_hooks, pspike_hooks, identity, balanced_order

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ZIP_HASH='2a3ff9833d1ddcfc39ea96a856c4a54e2482cba9909e939299f412e66b36b416'
BASELINE_HASH='c31e6d0aedaa9acef33bbeb454e856fe75c604b3e62bb7f07b7f2736a5c18622'
DEVICE_HASH='b00dec15fd5874117a9398c37d613495cec4bca9d079c5ab3312f0bf9eef85ef'
REF_HASH={
 '__init__.py':'f1df1d5f81199761c84ec0d047b7b2fecf8e1703929afa3acc3933d579c1af56',
 'paths.py':'0175ce0000324602270c966965522e36d0fe1a04ffbbc76e827978113b8348da',
 'datasets.py':'1c467ab704d0883a7b83fb79ef1bcb1fc6ad11dff1f6bbb32b0fc60da2af9f53',
 'training.py':'2b5bdb6b5e6c59d319b69e5a69875dd791b8f2d1a9b28936de697383356bdfec',
 'models/__init__.py':'d15a3f6a5cd7677ecedbb86d6908e1e21a9d9d60ad63df00fdb5f7681a440b8a',
 'models/crisp.py':'411cbc9a9363944b36ede9a419e23ebe59f287b1a9c59036831fca8c2fd4b8fa',
 'models/state_space.py':'e5737dbdf8d675aba0c2360f92028fccfb6ba17014b6c67f6ba7cebc9425798d',
}
PACKAGES={'spikingjelly':'0.0.0.0.14','hydra-core':'1.3.2','omegaconf':'2.3.0','einops':'0.8.2',
          'antlr4-python3-runtime':'4.9.3','opt-einsum':None}
UPSTREAM_COMMIT='8f7a954852ae29f4ef961bac341321f7f9330c51'

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def json_write(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def ensure_disjoint(output,inputs):
    output=Path(output).resolve()
    for source in inputs:
        p=Path(source).resolve()
        if output==p or output in p.parents or p in output.parents:
            raise ValueError(f'Çıktı ve kaynak dizini ayrık olmalı: {output} / {p}')

def profile_config(device_path,as_recorded=False):
    if not Path(device_path).is_file() or file_hash(device_path)!=DEVICE_HASH:
        raise RuntimeError('Önceki d06_device.json SHA-256 uyuşmadı')
    sessions=json.loads(Path(device_path).read_text(encoding='utf-8'))['sessions']
    if len(sessions)!=1:raise RuntimeError('Tek, tanımlı cihaz kaydı bekleniyor')
    rec=sessions[0]
    if rec['gpu']!='NVIDIA L4':raise RuntimeError('Başvuru GPU L4 değil')
    packages=dict(PACKAGES)
    if as_recorded:
        for name,value in rec['pspike_deps'].items():
            packages[name.replace('_','-')]=value
        # Bu sürüm cihaz kaydında yok; varlığı gerekir, eşitlik iddiası yok.
        packages['antlr4-python3-runtime']=None
    return {'name':'as-recorded' if as_recorded else 'protocol',
            'packages':packages,'device_sha256':DEVICE_HASH,
            'python':rec['python'] if as_recorded else None,
            'driver':rec['nvidia_smi'].split(',')[1].strip() if as_recorded else None,
            'nvrtc':rec['nvrtc'] if as_recorded else None,
            'gpu':rec['gpu'],'torch':rec['torch'],'torch_cuda':rec['torch_cuda'],
            'deviation':'OmegaConf 2.4.0: kayıtla aynı, protokol 2.3.0 ile farklı' if as_recorded else None,
            'unrecorded_versions':['antlr4-python3-runtime'] if as_recorded else []}

def check_packages(expected_versions=PACKAGES,version_fn=importlib.metadata.version):
    found={}
    for name,expected in expected_versions.items():
        try:actual=version_fn(name)
        except importlib.metadata.PackageNotFoundError:raise RuntimeError(f'Bağımlılık eksik: {name}')
        if expected is not None and actual!=expected:raise RuntimeError(f'Bağımlılık sürümü farklı: {name} {actual}, beklenen {expected}')
        found[name]=actual
    return found

def process_identity(pid):
    """Linux PID + başlama zamanı, PID yeniden kullanımını saptamak için."""
    stat=Path(f'/proc/{pid}/stat').read_text(encoding='utf-8')
    end=stat.rfind(')')
    if end<0:raise RuntimeError('Süreç stat okunamadı')
    fields=stat[end+2:].split()
    name=stat[stat.find('(')+1:end]
    return {'pid':int(pid),'name':name,'ppid':int(fields[1]),'start_ticks':int(fields[19])}

def verified_caller(pid,parent=None,reader=process_identity):
    if pid is None:return None
    parent=os.getppid() if parent is None else parent
    if int(pid)!=parent:
        intermediate=reader(parent)
        if intermediate['pid']!=parent or intermediate['ppid']!=int(pid) or 'python' not in intermediate['name'].lower():
            raise RuntimeError('İzinli PID doğrudan çağıran veya Python denetleyicisinin ebeveyni değil')
    ident=reader(int(pid))
    if 'python' not in ident['name'].lower():raise RuntimeError('Çağıran süreç Python değil')
    return ident

def validate_caller(allowed,controller_pid,reader=process_identity):
    if allowed is None:return
    current=reader(allowed['pid'])
    if current!=allowed:raise RuntimeError('Çağıran süreç kimliği değişti')
    node=reader(controller_pid)
    for _ in range(2):
        if node['ppid']==allowed['pid']:return
        if 'python' not in node['name'].lower():break
        node=reader(node['ppid'])
    raise RuntimeError('Çağıran süreç ebeveyn ilişkisi değişti')

def check_gpu(torch_module,expected='NVIDIA L4',flexible=False):
    if not torch_module.cuda.is_available():raise RuntimeError('CUDA GPU yok')
    n=torch_module.cuda.device_count()
    if n!=1:raise RuntimeError(f'Tam bir GPU görünmeli, görünen: {n}')
    name=torch_module.cuda.get_device_name(0)
    if name!=expected:raise RuntimeError(f'GPU farklı: {name}; beklenen: {expected}')
    if not flexible and (str(torch_module.__version__)!='2.14.1+cu130' or str(torch_module.version.cuda)!='13.0'):
        raise RuntimeError(f'PyTorch/CUDA sürümü farklı: {torch_module.__version__}/{torch_module.version.cuda}; beklenen 2.14.1+cu130/13.0')
    return {'name':name,'torch':str(torch_module.__version__),'cuda':str(torch_module.version.cuda),
            'capability':list(torch_module.cuda.get_device_capability(0))}

def check_gpu_idle(allowed=None,controller_pid=None,expected_driver=None,run=subprocess.run,sleep=time.sleep,expected_gpu='NVIDIA L4'):
    """Tek istisna: doğrulanmış çağıran Python PID'si; üç sayaç örneği."""
    samples=[]
    for i in range(3):
        if allowed:validate_caller(allowed,controller_pid)
        def query(fields):
            p=run(['nvidia-smi',fields,'--format=csv,noheader,nounits'],capture_output=True,text=True)
            if p.returncode:raise RuntimeError('GPU sayaçları okunamadı: '+p.stderr.strip())
            return list(csv.reader(p.stdout.splitlines(),skipinitialspace=True))
        devices=query('--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory')
        if len(devices)!=1 or len(devices[0])!=7:raise RuntimeError('Tek GPU sayaç satırı bekleniyor')
        name,driver,total,used,free,ug,um=devices[0]
        if name!=expected_gpu or (expected_driver and driver!=expected_driver):raise RuntimeError('GPU veya sürücü kaydı farklı')
        total,used,free,ug,um=map(float,(total,used,free,ug,um))
        if free<8192 or ug>5 or um>5:raise RuntimeError('GPU yeterince boş değil: bellek veya kullanım eşiği')
        processes=query('--query-compute-apps=pid,process_name,used_gpu_memory')
        active=[]
        for row in processes:
            if len(row)!=3:raise RuntimeError('GPU süreç satırı okunamadı')
            pid=int(row[0]);name=row[1].strip();mem=row[2].strip()
            if not allowed or pid!=allowed['pid'] or 'python' not in name.lower():
                raise RuntimeError(f'GPU üzerinde izin verilmeyen hesap süreci: {pid}, {name}')
            active.append({'pid':pid,'name':name,'used_mib':mem})
        samples.append({'driver':driver,'total_mib':total,'used_mib':used,'free_mib':free,
                        'gpu_util_pct':ug,'memory_util_pct':um,'processes':active})
        if i<2:sleep(1)
    return samples

def check_gpu_idle_wait(*args,timeout_s=60,sleep=time.sleep,now=time.monotonic,**kwargs):
    """Eşiği değiştirmeden kısa süreli kullanımın düşmesini bekle; yalnız meşguliyet tekrar denenir."""
    started=now(); attempts=0
    while True:
        attempts+=1
        try:
            samples=check_gpu_idle(*args,**kwargs)
            for sample in samples:sample['idle_check_attempts']=attempts;sample['idle_wait_s']=now()-started
            return samples
        except RuntimeError as exc:
            if 'GPU yeterince boş değil: bellek veya kullanım eşiği' not in str(exc) or now()-started>=timeout_s:raise
            print(f'GPU boşalma bekleniyor: deneme={attempts}, geçen_s={now()-started:.1f}',file=sys.stderr,flush=True)
            sleep(min(5,max(0,timeout_s-(now()-started))))

def gpu_probe_subprocess(expected,caller,profile):
    """Kontrol süreci kapanır; ana süreç GPU bağlamı tutmaz."""
    payload=json.dumps({'caller':caller,'controller_pid':os.getpid(),'profile':profile})
    p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--gpu-probe','--gpu',expected,'--probe-context',payload],
                     capture_output=True,text=True)
    if p.returncode:raise RuntimeError('GPU ön kontrolü başarısız: '+p.stderr.strip())
    return json.loads(p.stdout)

def archive_check(zpath):
    zpath=Path(zpath)
    if not zpath.is_file():raise RuntimeError(f'Arşiv eksik: {zpath}')
    digest=file_hash(zpath)
    if digest!=ZIP_HASH:raise RuntimeError(f'Arşiv zip SHA-256 farklı: {digest}')
    with zipfile.ZipFile(zpath) as z:
        expected=json.loads(z.read('results/data_audit.json'))
    return digest,expected

def check_ref(root):
    root=Path(root);base=root/'src'/'reproduce'
    for name,want in REF_HASH.items():
        p=base/name
        if not p.is_file() or file_hash(p)!=want:raise RuntimeError(f'Depo kaynak hash uyumsuz/eksik: {p}')
    up=root/'external_code'/'pspikessm'
    if not (up/'.git').is_dir() or (up/'.git').is_symlink():raise RuntimeError(f'P-Spike bağımsız Git deposu eksik: {up}')
    for directory in (base,up):
        for parent,dirs,files in os.walk(directory,followlinks=False):
            for name in dirs+files:
                if (Path(parent)/name).is_symlink():raise RuntimeError(f'Kaynakta sembolik bağlantı var: {Path(parent)/name}')
    if (up/'.git'/'objects'/'info'/'alternates').exists():
        raise RuntimeError('P-Spike Git nesneleri dış depoya bağlı')
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0')
    def git(*args):
        p=subprocess.run(['git','-C',str(up),*args],capture_output=True,text=True,env=env)
        if p.returncode:raise RuntimeError(f'Git kontrolü başarısız: {p.stderr.strip()}')
        return p.stdout.strip()
    if git('rev-parse','HEAD')!=UPSTREAM_COMMIT:raise RuntimeError('P-Spike commit farklı')
    status=git('status','--porcelain','--untracked-files=all')
    ignored=[]
    for line in status.splitlines():
        if re.fullmatch(r'\?\? (?:[^/]+/)*__pycache__/[^/]+\.cpython-[0-9]+\.pyc',line):
            ignored.append(line[3:])
        else:raise RuntimeError('P-Spike çalışma ağacında kaynak veya beklenmedik dosya değişikliği: '+line)
    return {'files':dict(REF_HASH),'pspike_commit':UPSTREAM_COMMIT,
            'ignored_untracked_python_caches':sorted(ignored),
            'cache_policy':'Kaynak kopyalanırken __pycache__ ve *.pyc dışlanır'}


def check_data(root,expected,task='shd'):
    import numpy as np
    root=Path(root);result={}
    for part in ('train','valid'):
        key=f'{task}100_{part}'; rec=expected[key]
        x=root/(key+'.npy'); ids=root/(key+'_ids.npz');meta=root/(key+'.json')
        for p in (x,ids,meta):
            if not p.is_file():raise RuntimeError(f'Geliştirme verisi eksik: {p}')
        paths=(x,ids,meta)
        before={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in paths}
        xsha=file_hash(x)
        if xsha!=rec['sha']:raise RuntimeError(f'Veri SHA-256 farklı: {x}')
        with np.load(ids,allow_pickle=False) as d:y=d['y']
        labelsha=hashlib.sha256(y.tobytes()).hexdigest()
        if len(y)!=rec['n'] or labelsha!=rec['label_sha']:raise RuntimeError(f'Etiket özeti farklı: {ids}')
        m=json.loads(meta.read_text(encoding='utf-8'))
        if m.get('sha')!=rec['sha']:raise RuntimeError(f'Veri meta özeti farklı: {meta}')
        idsha=file_hash(ids);metasha=file_hash(meta)
        after={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in paths}
        if before!=after:raise RuntimeError(f'Veri doğrulama sırasında değişti: {key}')
        result[part]={'npy_sha256':xsha,'ids_sha256':idsha,'labels_sha256':labelsha,
                      'meta_sha256':metasha,'n':len(y),'files_stat':after}
    return result

def preflight(args,caller=None,torch_module=None,version_fn=importlib.metadata.version):
    # Çalışma dosyaları, sonuç dizinleri ve arşiv yalnız okunur.
    ensure_disjoint(args.output,[args.data,args.ref,args.archive,args.baseline,args.device_record])
    zh,expected=archive_check(args.archive)
    if not args.baseline.is_file() or file_hash(args.baseline)!=BASELINE_HASH:
        raise RuntimeError('Başvuru 51001 eğri CSV özeti farklı veya dosya yok')
    profile=profile_config(args.device_record,args.as_recorded)
    if args.current_env:
        if args.gpu not in ('NVIDIA L4','Tesla T4'):raise RuntimeError('Yalnız L4 veya T4 desteklenir')
        out=subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip().splitlines()
        if len(out)!=1:raise RuntimeError('Tek sürücü kaydı beklenir')
        versions=check_packages({k:None for k in PACKAGES},version_fn)
        profile.update(name='current-env',packages=versions,python=platform.python_version(),driver=out[0].strip(),nvrtc=None,gpu=args.gpu,torch=None,torch_cuda=None,deviation='D06 önceki ortamından olası sürüm farkları kayıtlı',unrecorded_versions=[])
    if profile['python'] and platform.python_version()!=profile['python']:
        raise RuntimeError(f"Python sürümü farklı: {platform.python_version()}, beklenen {profile['python']}")
    ref=check_ref(args.ref)
    packages=check_packages(profile['packages'],version_fn)
    data=check_data(args.data,expected,args.task)
    if torch_module is None:
        probe=gpu_probe_subprocess(args.gpu,caller,profile)
        gpu=probe['gpu'];gpu_samples=probe['samples']
    else:
        gpu=check_gpu(torch_module,args.gpu,args.current_env);gpu_samples=[]
    return dict(archive_zip_sha256=zh,baseline_sha256=BASELINE_HASH,reference=ref,packages=packages,data=data,gpu=gpu,
                profile=profile,caller=caller,gpu_samples=gpu_samples,
                seed=args.seed,task=args.task,order=list(balanced_order(args.seed)),epochs=24,
                note='Bu yalnız ön kontroldür; GPU eğitim uygulaması doğrulanmış değildir.')

def resolve_nvrtc(torch):
    """D6 defterinin sürücüye uyumlu NVRTC çözümleme ilkesi."""
    def ver(lib):
        a,b=ctypes.c_int(),ctypes.c_int();lib.nvrtcVersion(ctypes.byref(a),ctypes.byref(b));return a.value*1000+b.value*10
    v=ctypes.c_int();ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(v));driver=v.value
    original=ctypes.CDLL
    try:
        lib=original('libnvrtc.so');default=ver(lib)
        if default<=driver:return {'driver_cuda':driver,'version':default,'shim':None}
    except OSError:pass
    patterns=[str(Path(torch.__file__).parent.parent/'nvidia'/'cuda_nvrtc'/'lib'/'libnvrtc.so*'),
              '/usr/local/cuda/lib64/libnvrtc.so*','/usr/local/cuda-*/lib64/libnvrtc.so*',
              '/usr/lib/x86_64-linux-gnu/libnvrtc.so*']
    choices=[]
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            if 'builtins' in path or 'alt' in path:continue
            try:version=ver(original(path))
            except OSError:continue
            if version<=driver:choices.append((version,path))
    if not choices:raise RuntimeError('Sürücüyle uyumlu NVRTC bulunamadı')
    version,path=sorted(choices)[-1]
    class Shim(original):
        def __init__(self,name,*a,**k):super().__init__(path if name=='libnvrtc.so' else name,*a,**k)
    ctypes.CDLL=Shim
    return {'driver_cuda':driver,'version':version,'shim':path}

def extract_archive(zpath,target):
    target.mkdir()
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name=Path(info.filename)
            if name.is_absolute() or '..' in name.parts:raise ValueError('Güvensiz arşiv yolu')
            if info.is_dir():continue
            dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as src,dest.open('xb') as out:shutil.copyfileobj(src,out)

def copy_upstream(src,dst):
    """Temiz commit'in tüm izlenen dosyaları ve Git deposu bağımsız kopyalanır."""
    src,dst=Path(src),Path(dst)
    p=subprocess.run(['git','-C',str(src),'ls-files','-z'],capture_output=True,check=True)
    names=p.stdout.decode('utf8').split('\0')
    dst.mkdir()
    shutil.copytree(src/'.git',dst/'.git')
    for name in filter(None,names):
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts or (src/rel).is_symlink():raise RuntimeError('Güvensiz Git yolu: '+name)
        target=dst/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src/rel,target)


def worker(arm,config,run_dir):
    """Bir kol, bir süreç. Yalnız kendi run_dir'ine yazar."""
    profile=config['preflight']['profile'] if config.get('current_env') else profile_config(config['device_record'],config['as_recorded'])
    if profile!=config['preflight']['profile']:raise RuntimeError('Profil ön kontrolden sonra değişti')
    caller=config['preflight']['caller']
    samples=check_gpu_idle_wait(caller,os.getppid(),profile['driver'],expected_gpu=profile['gpu'])
    import torch
    current_gpu=check_gpu(torch,config['preflight']['gpu']['name'],config.get('current_env',False))
    if current_gpu!=config['preflight']['gpu']:raise RuntimeError('GPU/PyTorch profili ön kontrolden sonra değişti')
    check_packages(profile['packages'])
    if profile['python'] and platform.python_version()!=profile['python']:raise RuntimeError('Python sürümü farklı')
    if file_hash(config['archive'])!=config['preflight']['archive_zip_sha256']:
        raise RuntimeError('Arşiv ön kontrolden sonra değişti')
    for part in ('train','valid'):
        for name,old in config['preflight']['data'][part]['files_stat'].items():
            p=Path(config['data'])/name
            if not p.is_file() or [p.stat().st_size,p.stat().st_mtime_ns]!=old:
                raise RuntimeError(f'Veri ön kontrolden sonra değişti: {p}')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    nvrtc=resolve_nvrtc(torch)
    if profile['nvrtc']:
        rec=profile['nvrtc']
        if nvrtc['driver_cuda']!=rec['driver_cuda'] or nvrtc['version']!=rec['default_version'] or nvrtc['shim']!=rec['shim']:
            raise RuntimeError('NVRTC sürüm veya yükleyici profili kayıttan farklı')
    work=run_dir/arm;work.mkdir()
    archive=work/'arsiv';extract_archive(Path(config['archive']),archive)
    os.environ['CRISP_DEV']=config['data']
    sys.path.insert(0,str(archive))
    # Kaynak kopyasına dar bir gözlem kancası ekle; özgün arşiv korunur.
    train_file=archive/'train.py'
    src_text=train_file.read_text(encoding='utf8')
    marker='    arms[k].graph.replay();ev[slot+2].record()'
    if src_text.count(marker)!=1:raise RuntimeError('İlk güncelleme gözlem noktası belirsiz')
    train_file.write_text(src_text.replace(marker,'    _d09_first_update();arms[k].graph.replay();ev[slot+2].record()'),encoding='utf8')
    import core, train
    # Önce yalnız CUDA bağlamı/cuBLAS hazırlanır. Arşiv NVRTC modülü çağrılmaz.
    w=torch.ones(64,64,device='cuda');(w@w).sum().item();del w
    torch.cuda.synchronize()
    task=config['preflight']['task'];seed=config['preflight']['seed']
    unit=identity(task,seed,arm,config['preflight']['gpu']['name'],
                  {'archive':config['preflight']['archive_zip_sha256'],**REF_HASH},config['preflight']['data'])
    clock=Clock(unit,torch.cuda.synchronize)
    train._d09_first_update=clock.first_update
    if arm!='pspike':
        # import, compilation caches boş; compile_times kesinlikle çağrılmaz.
        import kernels,lif34
        if kernels._init.cache_info().currsize or lif34.compile34.cache_info().currsize:
            raise RuntimeError('Ölçümden önce çekirdek derleme önbelleği dolu')
        train.O=work/'arsiv_cikti';train.O.mkdir()
        with archive_hooks(train,clock):train.fit(task,seed,(arm,),smoke=False)
        path=train.O/f'{task}_{seed}.json'
        if not path.is_file():raise RuntimeError('Arşiv son birim dosyası yok')
        archive_result=json.loads(path.read_text(encoding='utf-8'))
        if not archive_result.get('completed') or set(archive_result['history'])!={arm}:
            raise RuntimeError('Arşiv bitiş veya tek kol denetimi başarısız')
        supporting={'archive_result_sha256':file_hash(path),'archive_result':str(path),
                    'kernel_cache_after':{'crisp':kernels._init.cache_info().currsize,'lif34':lif34.compile34.cache_info().currsize}}
    else:
        # Kaynak kopyası ve çalışma kökü sadece yeni birimin klasöründe.
        ref=work/'ref';ref.mkdir()
        src=Path(config['ref'])
        (ref/'src').mkdir();(ref/'external_code').mkdir()
        ignore=shutil.ignore_patterns('__pycache__','*.pyc')
        shutil.copytree(src/'src'/'reproduce',ref/'src'/'reproduce',ignore=ignore)
        copy_upstream(src/'external_code'/'pspikessm',ref/'external_code'/'pspikessm')
        check_ref(ref)
        sys.path.insert(0,str(ref/'src'))
        from reproduce.models import state_space as ss
        from reproduce.training import TrainConfig
        old_cwd=Path.cwd();os.chdir(ref)
        try:
            ss.import_upstream('external_code/pspikessm')
            tx,ty=core.dataset(task,'train');v,t=core.dataset(task,'valid')
            if task!='ssc':tx=tx.to('cuda');v=v.to('cuda')
            torch.cuda.synchronize()
            tcfg=TrainConfig(lr=.001,weight_decay=.0001,grad_clip=1.,batch_size=128,n_epochs=24,patience=24,
                             schedule='cosine',eval_seed=2026,tf32=False,
                             aug=dict(aug_jitter=4,aug_chdrop=.05,aug_tmask=20),device='cuda')
            opts={'source':'external_code/pspikessm','n_in':700,'n_classes':(20 if task=='shd' else 35),'timesteps':100,'hidden':200}
            with pspike_hooks(ss,clock):
                info,model=ss.train_one(seed,((tx,ty),(v,t),None),opts,tcfg,'outputs/d06_duvar_pilot',
                                        rule='sample_ste',beta_start=1.,beta_end=1.,anneal_frac=.7,train_pool=1)
            supporting={'info':info,'params':sum(p.numel() for p in model.parameters())}
        finally:os.chdir(old_cwd)
    result=clock.result()
    result.update(run_key=config['run_key'],nvrtc=nvrtc,supporting=supporting,profile=profile,gpu_samples=samples,
                  note='Tek kol, bağımsız süreç; önceki epoch arşiv yazımları dahildir.')
    json_write(work/'duvar_saati.json',result)

def create_run(output,config,launch):
    """Atomik sabit pilot kilidi; önceden çalışmış/yarım kalan birim atlanmaz."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    run=output/f"{config['preflight']['task']}_{config['preflight']['seed']}_pilot"
    run.mkdir(mode=0o700,exist_ok=False)
    config=dict(config,run_key=uuid.uuid4().hex)
    json_write(run/'config.json',config)
    status={'run_key':config['run_key'],'status':'running','completed':[],'failed':None}
    json_write(run/'durum.json',status)
    for arm in config['preflight']['order']:
        print('D09 ARM START',config['preflight']['task'],config['preflight']['seed'],arm,flush=True)
        try:
            code=launch(arm,run)
            if code!=0:raise RuntimeError(f'Alt süreç çıkış kodu {code}')
            result=run/arm/'duvar_saati.json'
            if not result.is_file():raise RuntimeError('Alt süreç sonuç üretmedi')
            obj=json.loads(result.read_text(encoding='utf-8'))
            if obj.get('run_key')!=config['run_key'] or len(obj.get('epochs',[]))!=24:
                raise RuntimeError('Alt süreç sonucu eksik veya run_key farklı')
            status['completed'].append(arm);json_write(run/'durum.json',status)
            print('D09 ARM COMPLETE',config['preflight']['task'],config['preflight']['seed'],arm,flush=True)
        except Exception as exc:
            status.update(status='failed',failed=arm,error=str(exc));json_write(run/'durum.json',status)
            raise
    status['status']='completed';json_write(run/'durum.json',status)
    return run

def compare_baseline(run,baseline):
    if file_hash(baseline)!=BASELINE_HASH:raise RuntimeError('Başvuru eğrisi değişti')
    with Path(baseline).open(encoding='utf-8-sig',newline='') as f:
        old=list(csv.DictReader(f))
    results=[]
    def hit(rows,target,accuracy):
        return next((i for i in range(2,len(rows)) if all(float(r[accuracy])>=target for r in rows[i-2:i+1])),None)
    for arm in balanced_order(51001):
        new=json.loads((run/arm/'duvar_saati.json').read_text(encoding='utf-8'))['epochs']
        prior=sorted([r for r in old if r['task']=='shd' and r['seed']=='51001' and r['arm']==arm],key=lambda r:int(r['epoch']))
        if [int(r['epoch']) for r in prior]!=list(range(1,25)) or [r['epoch'] for r in new]!=list(range(1,25)):
            raise RuntimeError(f'Eksik veya yinelenen epoch: {arm}')
        for target in (85.,90.):
            a=hit(new,target,'val_acc');b=hit(prior,target,'val_acc')
            new_time=new[a]['wall_s'] if a is not None else None
            old_time=float(prior[b]['cum_incl_s']) if b is not None else None
            results.append(dict(arm=arm,target=target,new_hit_epoch=new[a]['epoch'] if a is not None else None,
                baseline_hit_epoch=int(prior[b]['epoch']) if b is not None else None,
                new_final3_hold=all(r['val_acc']>=target for r in new[-3:]),
                baseline_final3_hold=all(float(r['val_acc'])>=target for r in prior[-3:]),
                new_wall_s=new_time,baseline_incl_s=old_time,
                delta_s=new_time-old_time if new_time is not None and old_time is not None else None,
                ratio_new_to_baseline=new_time/old_time if new_time is not None and old_time else None,
                max_epoch_accuracy_delta_pp=max(abs(r['val_acc']-float(s['val_acc'])) for r,s in zip(new,prior))))
    config=json.loads((run/'config.json').read_text(encoding='utf-8'))
    report={'baseline_sha256':BASELINE_HASH,'baseline_run_key':'2ce3ae42','gpu':config['preflight']['gpu']['name'],
            'profile':config['preflight']['profile'],'caller':config['preflight']['caller'],
            'note':'Yeni bağımsız duvar saati ile eski hesaplanan dahil saat farklı kapsamdadır; hedef epochları değişebilir.',
            'rows':results}
    json_write(run/'karsilastirma.json',report)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,default=HERE/'d06_arsiv_kod.zip')
    ap.add_argument('--baseline',type=Path,default=HERE/'baseline_d06_curves_2ce3ae42.csv')
    ap.add_argument('--device-record',type=Path,default=HERE/'d06_device.json')
    ap.add_argument('--ref',type=Path,default=Path('./d06_ref'))
    ap.add_argument('--data',type=Path,default=Path('./d06_veri'))
    ap.add_argument('--output',type=Path,default=Path('./d06_duvar_saati_pilot'))
    ap.add_argument('--gpu',default='NVIDIA L4')
    ap.add_argument('--task',choices=['shd','ssc'],default='shd')
    ap.add_argument('--seed',type=int,choices=range(51001,51006),default=51001)
    ap.add_argument('--current-env',action='store_true',help='Aktif sürümleri kaydet ve birim içinde sabitle')
    ap.add_argument('--as-recorded',action='store_true',help='Özgün cihaz kaydındaki sürümlerle ikincil analiz; protokol sapmasını kaydeder')
    ap.add_argument('--caller-pid',type=int,help='Yalnız pilotu doğrudan çağıran Colab Python PID; tüm diğer süreçler reddedilir')
    ap.add_argument('--run-pilot',action='store_true',help='Yalnız yetkili SHD/51001 yedi kol pilotunu başlat')
    ap.add_argument('--worker',choices=balanced_order(51001),help=argparse.SUPPRESS)
    ap.add_argument('--run-dir',type=Path,help=argparse.SUPPRESS)
    ap.add_argument('--gpu-probe',action='store_true',help=argparse.SUPPRESS)
    ap.add_argument('--probe-context',help=argparse.SUPPRESS)
    args=ap.parse_args()
    if args.gpu_probe:
        context=json.loads(args.probe_context)
        if context['controller_pid']!=os.getppid():raise RuntimeError('GPU ön kontrol ebeveyni yanlış')
        samples=check_gpu_idle_wait(context['caller'],context['controller_pid'],context['profile']['driver'],expected_gpu=args.gpu)
        import torch
        print(json.dumps({'gpu':check_gpu(torch,args.gpu,context['profile']['name']=='current-env'),'samples':samples}))
        return
    if args.worker:
        if not args.run_dir:raise ValueError('Çalışan süreç için run-dir zorunlu')
        config=json.loads((args.run_dir/'config.json').read_text(encoding='utf-8'))
        worker(args.worker,config,args.run_dir)
        return
    caller=verified_caller(args.caller_pid)
    report=preflight(args,caller=caller)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    if not args.run_pilot:
        print('Ön kontrol tamam; eğitim başlatılmadı.')
        return
    config={'archive':str(args.archive.resolve()),'ref':str(args.ref.resolve()),'data':str(args.data.resolve()),
            'device_record':str(args.device_record.resolve()),'as_recorded':args.as_recorded,'current_env':args.current_env,'preflight':report}
    def launch(arm,run):
        logfile=run/(arm+'.log')
        with logfile.open('x',encoding='utf-8') as f:
            proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',arm,'--run-dir',str(run)],stdout=f,stderr=subprocess.STDOUT)
        if proc.returncode:
            print('D09 ARM ERROR',arm,logfile.read_text(encoding='utf8',errors='replace')[-6000:],file=sys.stderr,flush=True)
        return proc.returncode
    run=create_run(args.output,config,launch)
    if args.task=='shd' and args.seed==51001:compare_baseline(run,args.baseline)
    print(f'Pilot tamamlandı: {run}')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'HATA: {type(exc).__name__}: {exc}',file=sys.stderr)
        traceback.print_exc();sys.exit(1)
