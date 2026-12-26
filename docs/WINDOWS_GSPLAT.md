# Build gsplat on Windows with MSVC

Use this guide if `gsplat` fails to build its native `gsplat_cuda.pyd` extension on Windows with Visual Studio 2022 and CUDA 13.x.

## Tested configuration

- Windows x64, NVIDIA RTX 5080, CUDA Toolkit 13.3
- Visual Studio 2022 Build Tools with Desktop development with C++, MSVC 14.44, Windows SDK 10.0.26100.0
- Python 3.12 with `torch==2.10.0+cu130`, `gsplat==1.5.3`, and `ninja`

On this stack, the stock `gsplat` build hits GCC-only flags, a Windows `small` macro collision in a PyTorch header, and two const-qualifier declaration mismatches in `Rasterization.h`. The script below builds a private copy of `gsplat_cuda.pyd` without modifying installed packages. Keep build directories outside Git.

## 1. Check the build shell

Open **Developer PowerShell for VS 2022** targeting x64, point `$py` at your virtual environment's `python.exe`, and verify `cl`, `nvcc`, `ninja`, and CUDA:

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:Path = (Split-Path $py) + ";$env:Path"
Get-Command cl, nvcc, ninja
& $py -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
```

## 2. Compile in a fresh space-free directory

```powershell
$native = "C:\temp\gsplat-native"
$env:TORCH_CUDA_ARCH_LIST = & $py -c "import torch; print('%d.%d' % torch.cuda.get_device_capability())"
if ($LASTEXITCODE -ne 0) { throw "Cannot identify target GPU" }
@'
from importlib.metadata import distribution, version
from pathlib import Path
import ctypes, os, shutil, sys

if version("torch") != "2.10.0+cu130" or version("gsplat") != "1.5.3":
    raise RuntimeError("Expected torch 2.10.0+cu130 and gsplat 1.5.3")
if not shutil.which("cl") or not shutil.which("ninja"):
    raise RuntimeError("Run inside an x64 VS Developer shell with ninja on PATH")

def short(p):
    buf = ctypes.create_unicode_buffer(4096)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, len(buf))
    if not 0 < n < len(buf) or " " in buf.value:
        raise RuntimeError(f"Need a space-free path or 8.3 alias for {p}")
    return buf.value

cuda = short(os.environ["CUDA_PATH"])
os.environ["CUDA_HOME"] = os.environ["CUDA_PATH"] = cuda
os.environ["NVCC_PREPEND_FLAGS"] = f"--use-local-env -Xcompiler=/Zc:preprocessor -I{cuda}\\include\\cccl"
os.environ["CL"] = "/Zc:preprocessor /bigobj /utf-8"
os.environ["DISTUTILS_USE_SDK"] = "1"
os.environ["MAX_JOBS"] = "4"
os.environ["INCLUDE"] += ";" + cuda + r"\include\cccl"
for name in ("TEMP", "TMP"):
    os.environ[name] = short(os.environ[name])

from torch.utils.cpp_extension import load
build = Path(sys.argv[1]).resolve()
build.mkdir(parents=True, exist_ok=False)
build = Path(short(build))
src = build / "cuda"
shutil.copytree(distribution("gsplat").locate_file("gsplat/cuda"), src)

header = Path("c10/cuda/CUDACachingAllocator.h")
target = build / "include" / header
target.parent.mkdir(parents=True)
text = distribution("torch").locate_file("torch/include" / header).read_text(encoding="utf-8")
for old, new in [("bool small, size_t sz", "bool use_small_pool, size_t sz"),
                 ("is_small_pool(small)", "is_small_pool(use_small_pool)")]:
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected allocator declaration for {old}")
    text = text.replace(old, new)
target.write_text(text, encoding="utf-8")

cpp = src / "csrc"
text = (cpp / "Rasterization.h").read_text(encoding="utf-8")
for op in ("2dgs_bwd", "from_world_3dgs_fwd"):
    a = text.index("void launch_rasterize_to_pixels_" + op + "_kernel")
    b = text.index(");", a)
    updated = text[a:b].replace("\n    at::Tensor ", "\n    const at::Tensor ")
    if updated == text[a:b]:
        raise RuntimeError(f"Unexpected raster declaration for {op}")
    text = text[:a] + updated + text[b:]
(cpp / "RasterizationWin.h").write_text(text, encoding="utf-8")
unit = cpp / "Rasterization.cpp"
text = unit.read_text(encoding="utf-8")
if text.count('"Rasterization.h"') != 1:
    raise RuntimeError("Unexpected raster includes")
unit.write_text(text.replace('"Rasterization.h"', '"RasterizationWin.h"'), encoding="utf-8")

sources = [*cpp.glob("*.cu"), *cpp.glob("*.cpp"), src / "ext.cpp"]
include = [build / "include", src / "include", cpp / "third_party/glm"]
ext = load(name="gsplat_cuda", sources=list(map(str, sources)),
           extra_include_paths=list(map(str, include)), build_directory=str(build),
           extra_cflags=["/O2", "/bigobj", "/Zc:preprocessor"],
           extra_cuda_cflags=["-O3", "-use_fast_math"], verbose=True)
print(ext.__file__)
'@ | & $py - $native
if ($LASTEXITCODE -ne 0) { throw "gsplat build failed" }
$env:GSPLAT_CUDA_DIR = $native
```

Set `GSPLAT_CUDA_DIR` to `$native` in any shell that runs `gaussian_capture` or downstream CUDA pipelines.
