"""Optional native-JIT framing and filtering for private ITCH archive replay."""
import numpy as np
from numba import njit
from itch_pilot import LENGTHS, NS, ntime

LENS=np.zeros(256,dtype=np.int16)
for k,n in LENGTHS.items():
    LENS[k[0]]=n


@njit(cache=True)
def scan(x, loc, syms, prev, seen_close, end, require_close, lengths):
    # At most one selected frame per parsed frame; these byte offsets remain private.
    offsets=np.empty(len(x)//13+1,dtype=np.int32)
    count=total=i=0
    stop=False
    while i+2<=len(x):
        n=(int(x[i])<<8)|int(x[i+1])
        if n<11 or n>512:
            raise ValueError('Invalid frame size')
        j=i+2
        if j+n>len(x):
            break
        ty=x[j]
        if lengths[ty]!=0 and n!=lengths[ty]:
            raise ValueError('Wrong message length')
        t=0
        for p in range(5,11):
            t=(t<<8)|int(x[j+p])
        if t<prev:
            raise ValueError('Nonmonotonic timestamp')
        key=(int(x[j+1])<<8)|int(x[j+2])
        chosen=False
        if ty==82:  # R: stock directory
            sym=np.uint64(0)
            for p in range(11,19):
                sym=(sym<<np.uint64(8))|np.uint64(x[j+p])
            for k in range(len(syms)):
                if sym==syms[k]:
                    loc[key]=True
                    chosen=True
                    break
        elif ty==83:  # S: market state
            seen_close=seen_close or x[j+11]==77
            chosen=True
        elif ty==72 or ty==65 or ty==70 or ty==69 or ty==67 or ty==88 or ty==68 or ty==85:
            chosen=loc[key]
        if chosen or t//NS!=prev//NS:
            offsets[count]=i
            count+=1
        prev=t
        i=j+n
        total+=1
        if t>=end and (not require_close or seen_close):
            stop=True
            break
    return offsets[:count], i, prev, seen_close, stop, total


class SelectedFrames:
    """Emit selected messages, system events, and at least one message per nonempty second."""
    def __init__(self,g,cfg,chunk=2<<20):
        self.g=g
        self.chunk=chunk
        self.end=ntime(cfg['opening'][1])
        self.require_close=cfg.get('require_market_close',False)
        self.syms=np.array([int.from_bytes(x.encode('ascii').ljust(8,b' '),'big')
                            for x in cfg['symbols']],dtype=np.uint64)
        self.loc=np.zeros(65536,dtype=np.bool_)
        self.num_frames=0

    def __iter__(self):
        prev=-1
        seen_close=False
        carry=b''
        while True:
            data=self.g.read(self.chunk)
            if not data:
                if carry:
                    raise EOFError('partial frame')
                return
            buf=carry+data
            offsets,i,prev,seen_close,stop,total=scan(np.frombuffer(buf,dtype=np.uint8),
                self.loc,self.syms,prev,seen_close,self.end,self.require_close,LENS)
            self.num_frames+=total
            for ix in offsets:
                a=int(ix)
                n=int.from_bytes(buf[a:a+2],'big')
                yield buf[a+2:a+2+n]
            if stop:
                return
            carry=buf[i:]
