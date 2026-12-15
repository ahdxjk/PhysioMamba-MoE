"""Thin typed bindings to the installed NVIDIA runtime compiler and driver on Windows."""
import ctypes as ct,os
from pathlib import Path
from functools import lru_cache
import torch

@lru_cache(maxsize=4)
def load_kernel(device):
    # torch already owns the current primary context. Do not create or pop another context.
    cvoid=ct.c_void_p;cchar=ct.c_char_p;ptr=ct.POINTER
    cuda=ct.WinDLL("nvcuda.dll")
    default_cuda = next((p for p in sorted(Path(os.environ.get("ProgramFiles", "/usr/local")).glob("NVIDIA GPU Computing Toolkit/CUDA/v*"), reverse=True)), Path("/usr/local/cuda"))
    nvpath=Path(os.environ.get("CUDA_PATH", str(default_cuda)))/"bin"
    scope=os.add_dll_directory(str(nvpath))
    files=sorted(p for p in nvpath.glob("nvrtc64_*.dll") if ".alt." not in p.name)
    nv=ct.WinDLL(str(files[0]))
    def fun(lib,name,types):
        fn=getattr(lib,name);fn.argtypes=types;fn.restype=ct.c_int;return fn
    def ck(v,op):
        if v:raise RuntimeError(f"{op} failed ({v})")
    create=fun(nv,"nvrtcCreateProgram",[ptr(cvoid),cchar,cchar,ct.c_int,ptr(cchar),ptr(cchar)])
    compile=fun(nv,"nvrtcCompileProgram",[cvoid,ct.c_int,ptr(cchar)])
    getsize=fun(nv,"nvrtcGetPTXSize",[cvoid,ptr(ct.c_size_t)])
    extract=fun(nv,"nvrtcGetPTX",[cvoid,cvoid])
    destroy=fun(nv,"nvrtcDestroyProgram",[ptr(cvoid)])
    source=Path(__file__).with_name("hr_scan_kernel.cu").read_bytes()
    pr=cvoid();ck(create(ct.byref(pr),source,b"hr_scan.cu",0,None,None),"nvrtcCreateProgram")
    try:
        maj,mn=torch.cuda.get_device_capability(device)
        args=(cchar*2)(f"--gpu-architecture=compute_{maj}{mn}".encode(),b"--fmad=false")
        stat=compile(pr,len(args),args)
        if stat:
            size=ct.c_size_t();fun(nv,"nvrtcGetProgramLogSize",[cvoid,ptr(ct.c_size_t)])(pr,ct.byref(size))
            msg=ct.create_string_buffer(size.value);fun(nv,"nvrtcGetProgramLog",[cvoid,cvoid])(pr,msg)
            raise RuntimeError(msg.value.decode(errors="replace"))
        n=ct.c_size_t();ck(getsize(pr,ct.byref(n)),"nvrtcGetPTXSize")
        buf=ct.create_string_buffer(n.value);ck(extract(pr,buf),"nvrtcGetPTX")
    finally:ck(destroy(ct.byref(pr)),"nvrtcDestroyProgram")
    mod=cvoid();func=cvoid()
    ck(fun(cuda,"cuModuleLoadData",[ptr(cvoid),cvoid])(ct.byref(mod),buf),"cuModuleLoadData")
    ck(fun(cuda,"cuModuleGetFunction",[ptr(cvoid),cvoid,cchar])(ct.byref(func),mod,b"hr_scan"),"cuModuleGetFunction")
    launch=fun(cuda,"cuLaunchKernel",[cvoid]+[ct.c_uint]*7+[cvoid,ptr(cvoid),ptr(cvoid)])
    return (scope,cuda,nv,mod,func,launch)

def forward_scan(obs,hr,step,init,base,wi,wo,bias):
    with torch.cuda.device(obs.device):
        *_,func,launch=load_kernel(obs.device.index)
        inputs=[x.contiguous() for x in (obs,hr,step,init,base,wi,wo,bias)]
        y=torch.empty_like(inputs[0]);a=torch.empty_like(y)
        # CUDA copies arguments during launch; tensors remain live on the current PyTorch stream.
        vals=[ct.c_void_p(x.data_ptr()) for x in [*inputs,y,a]]+[ct.c_int(obs.shape[1])]
        params=(ct.c_void_p*len(vals))(*[ct.addressof(x) for x in vals])
        rc=launch(func,len(obs),1,1,32,1,1,0,torch.cuda.current_stream().cuda_stream,params,None)
        if rc:raise RuntimeError(f"cuLaunchKernel: {rc}")
    return y,a
