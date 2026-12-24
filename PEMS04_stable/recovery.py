"""Two-generation, checksum-verified state for one training job at a time."""
from pathlib import Path
import hashlib, json, os, random
import numpy as np
import torch

def digest(f):
    h=hashlib.sha256()
    with open(f,"rb") as reader:
        for block in iter(lambda:reader.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def flush_dir(folder):
    if os.name=='posix':
        try:
            fd=os.open(folder,os.O_RDONLY)
            try: os.fsync(fd)
            finally: os.close(fd)
        except OSError:
            pass  # Some DrvFS mounts do not expose directory fsync.

def atomic(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)
    flush_dir(path.parent)

def setup(folder, key, interrupt=0):
    global root, identity, generation, test_stop
    root=Path(folder)
    root.mkdir(exist_ok=True,parents=True)
    identity=key
    generation=0
    test_stop=interrupt

def rng_state():
    kind,keys,pos,gaussian,cached=np.random.get_state()
    return dict(py=random.getstate(),numpy=(kind,torch.from_numpy(keys.astype('int64')),pos,gaussian,cached),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])

def restore_rng(state):
    random.setstate(state['py'])
    kind,keys,pos,gaussian,cached=state['numpy']
    np.random.set_state((kind,keys.numpy().astype('uint32'),pos,gaussian,cached))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        if torch.cuda.device_count()!=len(state['cuda']):
            raise RuntimeError("CUDA environment changed. Use the same WSL environment.")
        torch.cuda.set_rng_state_all(state['cuda'])

def save(payload):
    global generation
    seq=generation+1
    path=root/f'state-{seq%2}.pt'
    temp=path.with_suffix('.part')
    with temp.open('wb') as f:
        torch.save({'seq':seq,'key':identity,'rng':rng_state(),'payload':payload},f)
        f.flush()
        os.fsync(f.fileno())
    sha=digest(temp)
    os.replace(temp,path)
    flush_dir(root)
    atomic(path.with_suffix('.json'),json.dumps({'seq':seq,'key':identity,'sha256':sha,
           'through':int(payload.get('epoch',payload.get('next_node',seq)))}).encode())
    generation=seq
    print(f'Checkpoint committed: {root.name}, generation {seq}',flush=True)
    if test_stop==seq:
        raise InterruptedError("Requested recovery test")

def load():
    global generation
    indices=list(root.glob('state-*.json'))
    if not indices:
        return None
    candidates=[]
    for index in indices:
        try:
            meta=json.loads(index.read_text())
            candidates.append((int(meta['seq']),index.with_suffix('.pt'),meta))
        except Exception as exc:
            print("Unreadable checkpoint index",index,exc,flush=True)
    for seq,path,meta in sorted(candidates,reverse=True):
        if meta['key']!=identity:
            raise RuntimeError(f"Different model, source, data or options in {root}. Resume only the matching job.")
        try:
            if digest(path)!=meta['sha256']:
                raise ValueError("Digest mismatch")
            state=torch.load(path,map_location='cpu',weights_only=True)
            if state['key']!=identity or state['seq']!=seq:
                raise ValueError("Manifest mismatch")
        except Exception as exc:
            print("Rejected checkpoint",path,exc,flush=True)
            continue
        generation=seq
        restore_rng(state['rng'])
        print(f"Resuming {root.name} from generation {seq}, completed {meta['through']}",flush=True)
        return state['payload']
    raise RuntimeError(f"No verified checkpoint in {root}. Existing files have been preserved.")

