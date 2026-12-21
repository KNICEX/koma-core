#!/bin/bash
# Build and test the native Apple Silicon worker. Requires Xcode command line
# tools, Rust, CMake and Ninja. The packaged worker needs none of these.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -sm) == 'Darwin arm64' ]] || { echo 'Use an Apple Silicon Mac' >&2; exit 1; }
sdk="$PWD/runs/mac"
mkdir -p "$sdk" artifacts
export MACOSX_DEPLOYMENT_TARGET=13.4 CMAKE_GENERATOR=Ninja CMAKE_POLICY_VERSION_MINIMUM=3.5

fetch() {
    local path=$1 url=$2 digest=$3
    if [[ ! -f "$path" ]]; then
        curl -fsSL --retry 3 "$url" -o "$path.part"
        mv "$path.part" "$path"
    fi
    echo "$digest  $path" | shasum -a 256 -c -
}

fetch "$sdk/opencv.tar.gz" https://github.com/opencv/opencv/archive/refs/tags/4.13.0.tar.gz \
    1d40ca017ea51c533cf9fd5cbde5b5fe7ae248291ddf2af99d4c17cf8e13017d
fetch "$sdk/ort.tgz" https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-osx-arm64-1.23.2.tgz \
    b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856
ort="$sdk/onnxruntime-osx-arm64-1.23.2"
[[ -d "$ort" ]] || tar xzf "$sdk/ort.tgz" -C "$sdk"
[[ -d "$sdk/opencv-4.13.0" ]] || tar xzf "$sdk/opencv.tar.gz" -C "$sdk"

cmake -S "$sdk/opencv-4.13.0" -B "$sdk/build" -G Ninja \
  -DCMAKE_INSTALL_PREFIX="$sdk/local" -DCMAKE_OSX_DEPLOYMENT_TARGET=13.4 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_LIST=core,imgproc,imgcodecs -DBUILD_SHARED_LIBS=ON \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
  -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_EIGEN=OFF -DWITH_ITT=OFF -DWITH_ADE=OFF \
  -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_AVFOUNDATION=OFF -DWITH_PROTOBUF=OFF \
  -DWITH_OPENEXR=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_TIFF=OFF -DWITH_AVIF=OFF \
  -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_WEBP=ON -DBUILD_ZLIB=ON -DBUILD_JAVA=OFF \
  -DCMAKE_INSTALL_NAME_DIR=@rpath -DOPENCV_FORCE_3RDPARTY_BUILD=ON
# CMake rewrites install paths even on an up-to-date OpenCV dylib. Always
# install a fresh copy from the incremental build before that rewrite.
CMAKE_INSTALL_ALWAYS=1 cmake --build "$sdk/build" --target install -j 6

export LIBCLANG_PATH="$(cd "$(dirname "$(xcrun --find clang)")/../lib" && pwd)"
export OPENCV_CLANG_ARGS="-isysroot $(xcrun --show-sdk-path)"
export OPENCV_LINK_LIBS=opencv_imgcodecs,opencv_imgproc,opencv_core
export OPENCV_LINK_PATHS="$sdk/local/lib" OPENCV_INCLUDE_PATHS="$sdk/local/include/opencv4"
export DYLD_LIBRARY_PATH="$OPENCV_LINK_PATHS"
cargo test --release --locked --no-default-features
cargo test --release --locked
cargo rustc -p koma-layout-worker --release --locked --bin koma-layout-worker -- -C link-arg=-Wl,-rpath,@executable_path/lib
unset DYLD_LIBRARY_PATH

stage=$(mktemp -d "$sdk/package.XXXXXX")
trap 'rm -rf "$stage"' EXIT
pkg="$stage/koma-core"
mkdir -p "$pkg"/{lib,runtime,models/segment,licenses/onnxruntime}
cp "${CARGO_TARGET_DIR:-target}/release/koma-layout-worker" "$pkg/"
cp -L "$ort/lib/libonnxruntime.dylib" "$pkg/runtime/"
cp "$ort"/{LICENSE,ThirdPartyNotices.txt} "$pkg/licenses/onnxruntime/"
cp -R "$sdk/local/share/licenses/opencv4" "$pkg/licenses/"
cp "$sdk/opencv-4.13.0/LICENSE" "$pkg/licenses/opencv4/"
cp "$sdk/opencv-4.13.0/3rdparty/libwebp/COPYING" "$pkg/licenses/opencv4/libwebp-COPYING"
cp -L "$sdk/local/lib/"libopencv_*.413.dylib "$pkg/lib/"
for lib in "$pkg"/lib/*.dylib; do
    # Keep dyld from looking in the build machine's library directories.
    while IFS= read -r path; do
        install_name_tool -delete_rpath "$path" "$lib"
    done < <(otool -l "$lib" | awk '/cmd LC_RPATH/{getline; getline; sub(/^ *path /,""); sub(/ \(offset .*/,""); print}')
done
for file in "$pkg"/{lib,runtime}/*.dylib "$pkg/koma-layout-worker"; do
    codesign --force --sign - "$file"
    codesign --verify --strict "$file"
done
"$pkg/koma-layout-worker" --replay </dev/null
echo auto > "$pkg/device.txt"
cp -R README.md README.zh-CN.md docs protocol "$pkg/"
cp models/segment/README.md "$pkg/models/segment/"
for name in layout-unet.onnx PP-OCRv5_server_det.onnx; do
    model="models/segment/$name"
    digest=$(git show "HEAD:$model" | awk -F: '/^oid sha256:/ {print $2}')
    # A checkout without Git LFS contains pointers. Cache the verified blobs
    # separately so the tracked files stay unchanged.
    if [[ $(wc -c < "$model") -lt 1024 ]]; then
        url="https://media.githubusercontent.com/media/KNICEX/koma-core/$(git rev-parse HEAD)/$model"
        model="$sdk/$name"
        fetch "$model" "$url" "$digest"
    else
        echo "$digest  $model" | shasum -a 256 -c -
    fi
    cp "$model" "$pkg/models/segment/"
done
(cd "$stage" && zip -qr koma-core-macos-arm64-local.zip koma-core)
mv "$stage/koma-core-macos-arm64-local.zip" artifacts/
shasum -a 256 artifacts/koma-core-macos-arm64-local.zip
