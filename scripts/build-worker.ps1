param(
    [switch]$TestOnly,
    [string]$OutputDir = (Join-Path $PSScriptRoot '../artifacts/bin'),
    [string]$SdkDir = (Join-Path $PSScriptRoot '../runs/native-sdk'),
    [string]$PythonRoot = (Join-Path $PSScriptRoot '../.venv-gpu')
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
function Resolve-WorkerPath([string]$path) {
    if ([IO.Path]::IsPathRooted($path)) { return $path }
    return (Join-Path $root $path)
}
$OutputDir = Resolve-WorkerPath $OutputDir
$SdkDir = Resolve-WorkerPath $SdkDir
$PythonRoot = Resolve-WorkerPath $PythonRoot
Push-Location $root
$previous = @{}
foreach ($name in 'PATH','RUSTUP_TOOLCHAIN','LIBCLANG_PATH','OPENCV_CLANG_ARGS','OPENCV_INCLUDE_PATHS','OPENCV_LINK_PATHS','OPENCV_LINK_LIBS','CMAKE_POLICY_VERSION_MINIMUM','CMAKE_GENERATOR','CARGO_BUILD_JOBS') {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    $env:PATH = "$HOME\.cargo\bin;$env:PATH"
    $env:RUSTUP_TOOLCHAIN = 'stable-x86_64-pc-windows-gnu'
    $sdk = (New-Item -ItemType Directory -Force $SdkDir).FullName
    $bin = (New-Item -ItemType Directory -Force $OutputDir).FullName
    function Get-LayoutSdkFile($name, $url, $hash) {
        $path = Join-Path $sdk $name
        if (-not (Test-Path -LiteralPath $path)) {
            curl.exe -fsSL --retry 3 -o $path $url
            if ($LASTEXITCODE) { throw "Cannot download $url" }
        }
        if ((Get-FileHash -LiteralPath $path).Hash -ne $hash) { throw "Unexpected SDK checksum at $path" }
        return $path
    }
    if (-not (Test-Path "$sdk/mingw64/bin/g++.exe")) {
        $archive = Get-LayoutSdkFile gcc.zip 'https://github.com/brechtsanders/winlibs_mingw/releases/download/16.2.0posix-23.1.3-14.0.0-ucrt-r3/winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.zip' '3C69305081E4A647144339A936244FCF7D3D9E558319E1AD7BE2CD2886D4B6A1'
        tar.exe -xf $archive -C $sdk
        if ($LASTEXITCODE) { throw 'Cannot unpack MinGW' }
    }
    $clang = "$sdk/llvm-mingw-20250613-ucrt-x86_64/bin"
    if (-not (Test-Path "$clang/clang.exe")) {
        $archive = Get-LayoutSdkFile clang.zip 'https://github.com/mstorsjo/llvm-mingw/releases/download/20250613/llvm-mingw-20250613-ucrt-x86_64.zip' '45145C035D9246E1DE16F1873AA9AFA863D93909F4A8F363E2EB38A04031D3C3'
        tar.exe -xf $archive -C $sdk
        if ($LASTEXITCODE) { throw 'Cannot unpack LLVM' }
    }
    # The hosted Windows images can ship newer MSVC headers than the Python
    # libclang wheel. Use a pinned LLVM distribution for the OpenCV bindings
    # generator so its parser matches those headers.
    $llvm = "$sdk/llvm-19.1.7"
    if (-not (Test-Path "$llvm/bin/libclang.dll")) {
        $archive = Get-LayoutSdkFile llvm.exe 'https://github.com/llvm/llvm-project/releases/download/llvmorg-19.1.7/LLVM-19.1.7-win64.exe' 'F19AE5BC4823AC69EC01DC2DED503EC80A04AD2208DDA1595D1F0413C148EF90'
        $job = Start-Process -FilePath $archive -ArgumentList @('/S', "/D=$llvm") -WindowStyle Hidden -Wait -PassThru
        if ($job.ExitCode) { throw 'Cannot install LLVM' }
    }
    if (-not (Test-Path "$llvm/bin/libclang.dll")) { throw 'LLVM libclang.dll is missing' }
    $env:LIBCLANG_PATH = (Resolve-Path "$llvm/bin").Path
    $env:OPENCV_CLANG_ARGS = '--target=x86_64-w64-windows-gnu'
    $env:OPENCV_INCLUDE_PATHS = "$sdk/opencv/build/include"
    $env:OPENCV_LINK_PATHS = "$sdk/local/x64/mingw/lib"
    $env:OPENCV_LINK_LIBS = 'opencv_core4130,opencv_imgproc4130,opencv_imgcodecs4130'
    $env:PATH = "$sdk/mingw64/bin;$sdk/local/x64/mingw/bin;$env:PATH;$clang"
    $env:CMAKE_POLICY_VERSION_MINIMUM = '3.5'
    $env:CMAKE_GENERATOR = 'MinGW Makefiles'
    $env:CARGO_BUILD_JOBS = '8'
    if (-not (Test-Path "$sdk/local/x64/mingw/bin/libopencv_imgcodecs4130.dll")) {
        if (-not (Test-Path "$sdk/opencv/sources/CMakeLists.txt")) {
            $archive = Get-LayoutSdkFile opencv.exe 'https://github.com/opencv/opencv/releases/download/4.13.0/opencv-4.13.0-windows.exe' 'F0E98C302464D6860777A7015065E11B9B271B5394E6BA92663F0CF1FC303F2C'
            $job = Start-Process -FilePath $archive -ArgumentList '-y', "-o$sdk" -WindowStyle Hidden -Wait -PassThru
            if ($job.ExitCode) { throw 'Cannot unpack OpenCV' }
        }
        cmake -S "$sdk/opencv/sources" -B "$sdk/build" -G 'MinGW Makefiles' "-DCMAKE_INSTALL_PREFIX=$sdk/local" `
            '-DBUILD_LIST=core,imgproc,imgcodecs' -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_TESTS=OFF `
            '-DBUILD_PERF_TESTS=OFF' '-DBUILD_EXAMPLES=OFF' '-DWITH_IPP=OFF' '-DWITH_OPENCL=ON' '-DWITH_EIGEN=OFF' `
            '-DWITH_FFMPEG=OFF' '-DWITH_MSMF=OFF' '-DWITH_GSTREAMER=OFF' '-DWITH_ITT=OFF' '-DBUILD_JAVA=OFF' `
            '-DWITH_OPENEXR=OFF' '-DWITH_JASPER=OFF' '-DWITH_OPENJPEG=OFF' '-DWITH_TIFF=OFF' '-DWITH_ADE=OFF' `
            '-DCPU_DISPATCH=' '-DENABLE_PRECOMPILED_HEADERS=OFF'
        if ($LASTEXITCODE) { throw 'OpenCV configuration failed' }
        cmake --build "$sdk/build" --target install -j 8
        if ($LASTEXITCODE) { throw 'OpenCV build failed' }
    }
    $manifest = Join-Path $root 'Cargo.toml'
    if ($TestOnly) {
        cargo test --release --locked --manifest-path $manifest
        if ($LASTEXITCODE) { throw 'Worker tests failed' }
        return
    }
    cargo build --release --locked --manifest-path $manifest
    if ($LASTEXITCODE) { throw 'Worker build failed' }
    $packages = "$PythonRoot/Lib/site-packages"
    $ort = "$packages/onnxruntime/capi"
    Copy-Item "$sdk/local/x64/mingw/bin/libopencv*.dll" -Destination $bin
    foreach ($name in 'libgcc_s_seh-1','libwinpthread-1','libstdc++-6') {
        Copy-Item -LiteralPath "$sdk/mingw64/bin/$name.dll" -Destination $bin
    }
    Copy-Item "$ort/onnxruntime*.dll" -Destination $bin
    $device = 'cpu'
    if (Test-Path "$ort/onnxruntime_providers_cuda.dll") {
        foreach ($name in 'cudart','cufft','cudnn','cublas','nvrtc','nvJitLink') {
            Copy-Item "$packages/torch/lib/$name*.dll" -Destination $bin
        }
        $available = uv run --offline --python "$PythonRoot/Scripts/python.exe" python -c "import torch; print(int(torch.cuda.is_available()))"
        if ($LASTEXITCODE) { throw 'Could not probe CUDA during installation' }
        if ($available -eq '1') { $device = 'cuda' }
    }
    Set-Content -Encoding ascii -LiteralPath "$bin/device.txt" -Value $device
    Copy-Item -LiteralPath "$root/target/release/koma-layout-worker.exe" -Destination $bin
} finally {
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
    Pop-Location
}
