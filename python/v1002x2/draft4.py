import ctypes as C,torch
try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib
lib=load_lib('head.so')
lib.launch.argtypes=[C.c_int]+[C.c_void_p]*3+[C.c_float]+[C.c_void_p]*2

def pack(w):
    assert w.shape==(62080,2048) and w.dtype==torch.float16
    gain=w.abs().amax().item()/(6*448);lut=w.new_tensor([0.,.5,1.,1.5,2.,3.,4.,6.]);cuts=(lut[1:]+lut[:-1])/2
    codes=[];scales=[]
    for xx in w.split(512):
        z=xx.float().view(-1,16);scale=(z.abs().amax(1)/(6*gain)).to(torch.float8_e4m3fn);a=z.abs()/(scale.float()[:,None]*gain).clamp_min(1e-30)
        ix=torch.bucketize(a,cuts.float(),out_int32=True);ix+=((a==.75)|(a==1.75)|(a==3.5)).int();q=ix+8*(z<0).int()
        nib=q.view(-1,2,4,2).transpose(2,3).reshape(-1,8);pair=(nib[:,::2]+16*nib[:,1::2]).byte().view(-1,4,2,4,64,16)
        codes.append(pair.permute(0,4,2,1,3,5).contiguous());scales.append(scale.view(torch.uint8).view(-1,4,2,4,32,4).permute(0,4,2,1,3,5).contiguous())
    codes=torch.cat(codes);scales=torch.cat(scales)
    return codes,scales,gain

def project(x,y,parts):
    codes,scales,gain=parts
    assert lib.launch(3,x.data_ptr(),codes.data_ptr(),scales.data_ptr(),gain,y.data_ptr(),torch.cuda.current_stream().cuda_stream)==0
