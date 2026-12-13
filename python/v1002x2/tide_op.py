"""Tide's production ABI is also used in the four-rank admission."""
from pathlib import Path
import ctypes as ct
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib
lib=load_lib('flow.so')
lib.launch.argtypes=[ct.c_int,ct.c_int,ct.c_int]+[ct.c_void_p]*4


def pack(w):
    return w.view(96,4,2,4,256,8).permute(0,4,2,1,3,5).contiguous().view(96,256,32,8)


def gemm(x,w,y):
    status=lib.launch(4,4,3072,x.data_ptr(),w.data_ptr(),y.data_ptr(),torch.cuda.current_stream().cuda_stream)
    assert not status,status
