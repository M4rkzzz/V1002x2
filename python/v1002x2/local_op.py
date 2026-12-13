import ctypes as C
import torch
try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib
_lib=load_lib('shoal.so')
_lib.launch.argtypes=[C.c_int]+[C.c_void_p]*4
_seen=set()
def project(out,x,layer,name):
    assert x.shape==(8,1024) and layer.weight.shape==(2048,1024) and out.shape==(8,2048)
    assert all(t.is_contiguous() and t.dtype==torch.float16 and t.data_ptr()%16==0 for t in (x,out,layer.weight))
    assert not layer.reduce_results and layer.bias is None
    rc=_lib.launch(1,x.data_ptr(),layer.weight.data_ptr(),out.data_ptr(),torch.cuda.current_stream().cuda_stream)
    assert rc==0
    if name not in _seen:
        _seen.add(name)
        if len(_seen)==40:print(f'[local] rank={torch.cuda.current_device()} issued=40 mode=1',flush=True)
    return out
