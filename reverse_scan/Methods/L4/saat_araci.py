"""Ölçüm hazırlık araçları; bu modül eğitim başlatmaz veya CUDA içe aktarmaz.

Önce README'yi okuyun. Bu adaptörler, denetlenmiş bir çağırıcı içinde elle
kurulacak yapı taşlarıdır; tek başlarına çalıştırılabilir bir GPU deneyi değildir.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import os
import time

ARMS = ('bptt', 'remat', 'two', 'one', 'lif', 'psn', 'pspike')
SEEDS = tuple(range(51001, 51006))
TASKS = ('shd', 'ssc')

def balanced_order(seed):
    """Önceden sabit, tohumdan bağımsız döndürülmüş sıra; çıktıda kaydedilir."""
    if seed not in SEEDS:
        raise ValueError('İzin verilen tohum 51001–51005 olmalı')
    i = seed - SEEDS[0]
    return ARMS[i:] + ARMS[:i]

def identity(task, seed, arm, gpu, code_hashes, data_hashes):
    if task not in TASKS or seed not in SEEDS or arm not in ARMS:
        raise ValueError('Birim protokol kapsamı dışında')
    if not gpu or not code_hashes or not data_hashes:
        raise ValueError('GPU, kod ve veri kimliği gereklidir')
    return dict(schema='d06-independent-wall-v1', task=task, seed=seed, arm=arm,
                gpu=gpu, code_hashes=code_hashes, data_hashes=data_hashes,
                epochs=24, order=list(balanced_order(seed)))

class Clock:
    """sync(): cihazı eşzamanlar. tick(): monoton saniye sayacı."""
    def __init__(self, unit, sync, tick=time.perf_counter):
        self.unit=unit
        self.sync=sync
        self.tick=tick
        self.started=None
        self.epochs=[]
        self.update_started=None

    def start(self):
        if self.started is not None:
            raise RuntimeError('Saat zaten başlatıldı')
        self.sync()
        self.started=self.tick()

    def first_update(self):
        if self.update_started is None:
            self.sync()
            self.update_started=self.tick()

    def epoch_end(self, epoch, accuracy):
        if self.started is None or epoch != len(self.epochs)+1 or epoch > 24:
            raise RuntimeError('Başlamamış, yinelenen veya sırasız epoch')
        if not math.isfinite(float(accuracy)):
            raise ValueError('Doğruluk sonlu olmalı')
        self.sync()
        elapsed=self.tick()-self.started
        if elapsed < 0 or (self.epochs and elapsed < self.epochs[-1]['wall_s']):
            raise RuntimeError('Monoton saat ihlali')
        self.epochs.append(dict(epoch=epoch, val_acc=float(accuracy), wall_s=elapsed, first_update_wall_s=(self.tick()-self.update_started if self.update_started is not None else None)))

    def result(self):
        if len(self.epochs)!=24:
            raise RuntimeError('Eksik birim tamamlandı olarak yazılamaz')
        return dict(identity=self.unit, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    clock='synchronize; perf_counter; epoch bitişinde synchronize',
                    output_scope='sonuç bellekte tutulur, birim sonunda diske yazılır', compile_excluded_s=None, first_update_note='ilk batch hazırlığından sonra; derleme hariç olduğu iddia edilmez',
                    epochs=self.epochs)

@contextmanager
def archive_hooks(train, clock):
    """Tek kollu train.fit çevresinde kurulur; çağırıcı methods=(tek_kol,) kullanır.

    train.Arm başlangıcı, fit'in yerel veri yükleme ve ön hazırlığından sonra,
    modelin/ilk çağrının kurulumu ve olası tembel NVRTC derlemesinden öncedir.
    Yazma kancası değerlendirme sonrası metadata kurulumu bittiğinde saati okur.
    Arşivin kendi ara dosya yazımları korunur: önceki epoch yazımları sonraki
    zamanlara dahildir. Yalnız burada sağlanan hooks ile fit çağırılmaz.
    """
    if clock.unit['arm'] == 'pspike':
        raise ValueError('Arşiv kancası P-Spike için kullanılamaz')
    old_arm, old_write = train.Arm, train.write
    class TimedArm(old_arm):
        def __init__(self, ds, seed, m, *args, **kwargs):
            if (ds, seed, m)!=(clock.unit['task'],clock.unit['seed'],clock.unit['arm']):
                raise RuntimeError('Birden fazla veya yanlış kol/birim')
            clock.start()
            super().__init__(ds,seed,m,*args,**kwargs)
    def timed_write(path, data):
        if isinstance(data,dict) and 'history' in data and str(path).endswith('_partial.json'):
            history=data['history']
            if set(history)!={clock.unit['arm']}:
                raise RuntimeError('Tek kollu geçmiş bekleniyor')
            h=history[clock.unit['arm']]
            if len(h)!=len(clock.epochs)+1:
                raise RuntimeError('Eksik/yinelenen epoch geçmişi')
            clock.epoch_end(h[-1]['epoch'],h[-1]['accuracy'])
        return old_write(path,data)
    train.Arm,train.write=TimedArm,timed_write
    try:
        yield
    finally:
        train.Arm,train.write=old_arm,old_write

@contextmanager
def pspike_hooks(module, clock):
    """build_model ve evaluate çağrılarını sarar; eğitim çağırmaz.

    Yalnız eğitimde her epoch tek doğrulama yapıldığı kaynakla doğrulanmışsa
    kullanılmalıdır. Başka evaluate çağrısı saat kaydını geçersiz kılar.
    """
    if clock.unit['arm']!='pspike':
        raise ValueError('P-Spike kancasında kol pspike olmalı')
    build,evaluate,make_optimizer=module.build_model,module.evaluate,module.make_optimizer
    def timed_build(*args,**kwargs):
        clock.start()
        return build(*args,**kwargs)
    def timed_eval(*args,**kwargs):
        result=evaluate(*args,**kwargs)
        clock.epoch_end(len(clock.epochs)+1,100*float(result['acc']))
        return result
    def timed_optimizer(*args,**kwargs):
        optimizer,groups=make_optimizer(*args,**kwargs)
        zero=optimizer.zero_grad
        def timed_zero(*a,**k):
            clock.first_update()
            return zero(*a,**k)
        optimizer.zero_grad=timed_zero
        return optimizer,groups
    module.build_model,module.evaluate,module.make_optimizer=timed_build,timed_eval,timed_optimizer
    try:
        yield
    finally:
        module.build_model,module.evaluate,module.make_optimizer=build,evaluate,make_optimizer

def save_completed(clock, parent):
    """Yeni benzersiz birim klasörü aç, asla önceki sonucu üzerine yazma."""
    result=clock.result()
    payload=json.dumps(result['identity'],sort_keys=True,ensure_ascii=False,separators=(',',':')).encode('utf-8')
    # Zaman damgası tamamlanan tekrarları da ayrı bir run_key altında tutar.
    key=hashlib.sha256(payload+result['timestamp_utc'].encode()).hexdigest()[:16]
    root=Path(parent)
    if not root.is_dir():
        raise ValueError('Önceden hazırlanmış özel çıktı ana dizini gerekli')
    directory=root/key
    directory.mkdir(mode=0o700,exist_ok=False)
    result['run_key']=key
    path=directory/'duvar_saati.json'
    with path.open('x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    return path

if __name__=='__main__':
    print(json.dumps({'mode':'on_kontrol','gpu_calistirilir':False,'egitim_baslatilir':False,
                      'available_arms':ARMS,'tasks':TASKS,'seeds':SEEDS,
                      'status':'Hazırlık adaptörleri; bütünleşik GPU çalıştırıcısı yok.'},ensure_ascii=False,indent=2))
