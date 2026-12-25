#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TOOLS="$(cd "$HERE/../toolchain/build" && pwd)"
BUILD="$HERE/build"
export LC_ALL=C MACOSX_DEPLOYMENT_TARGET=10.9
export PATH="$TOOLS/bin:/usr/bin:/bin:/usr/sbin:/sbin"
JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"
mkdir -p "$BUILD/src" "$BUILD/runtime"
if [ ! -f "$BUILD/legacy/.x86-64-baseline" ]; then
    mkdir -p "$BUILD/src/legacy"
    tar -xzf "$HERE/vendor/macports-legacy-support.tar.gz" -C "$BUILD/src/legacy"
    make -C "$BUILD/src/legacy" clean
    make -C "$BUILD/src/legacy" -j "$JOBS" lib/libMacportsLegacySupport.a CC="$TOOLS/bin/cc" CFLAGS="-march=x86-64 -mtune=generic"
    mkdir -p "$BUILD/legacy/lib" "$BUILD/legacy/include"
    cp "$BUILD/src/legacy/lib/libMacportsLegacySupport.a" "$BUILD/legacy/lib/"
    cp -R "$BUILD/src/legacy/include/" "$BUILD/legacy/include/"
    touch "$BUILD/legacy/.x86-64-baseline"
fi
if [ ! -f "$BUILD/runtime/.x86-64-baseline" ] || [ ! -f "$BUILD/runtime/lib/libc++.a" ] || [ ! -f "$BUILD/runtime/lib/libc++abi.a" ]; then
    mkdir -p "$BUILD/src/llvm-14"
    tar -xzf "$HERE/vendor/llvm-runtimes-14.0.6.tar.gz" -C "$BUILD/src/llvm-14"
    "$TOOLS/seed/bin/cmake" -G Ninja -S "$BUILD/src/llvm-14/runtimes" -B "$BUILD/runtime-build" \
        -DCMAKE_MAKE_PROGRAM="$TOOLS/bin/ninja" \
        -DCMAKE_C_COMPILER="$TOOLS/bin/cc" -DCMAKE_CXX_COMPILER="$TOOLS/bin/c++" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$BUILD/runtime" \
        -DCMAKE_OSX_DEPLOYMENT_TARGET=10.9 \
        -DPython3_EXECUTABLE="${PYTHON3:-/usr/local/bin/python3}" \
        -DCMAKE_C_FLAGS="-march=x86-64 -mtune=generic -I$BUILD/legacy/include" \
        -DCMAKE_CXX_FLAGS="-march=x86-64 -mtune=generic -I$BUILD/legacy/include" \
        -DCMAKE_SHARED_LINKER_FLAGS="$BUILD/legacy/lib/libMacportsLegacySupport.a -framework CoreFoundation -framework Security -lobjc" \
        -DLLVM_ENABLE_RUNTIMES="libcxx;libcxxabi" \
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_DOCS=OFF \
        -DLIBCXX_INCLUDE_TESTS=OFF -DLIBCXXABI_INCLUDE_TESTS=OFF -DLIBCXX_INCLUDE_BENCHMARKS=OFF \
        -DLIBCXX_ENABLE_STATIC=ON -DLIBCXXABI_ENABLE_STATIC=ON \
        -DLIBCXX_ENABLE_VENDOR_AVAILABILITY_ANNOTATIONS=OFF
    "$TOOLS/bin/ninja" -C "$BUILD/runtime-build" -j "$JOBS"
    "$TOOLS/bin/ninja" -C "$BUILD/runtime-build" install
    touch "$BUILD/runtime/.x86-64-baseline"
fi
for name in runtime-cc runtime-c++ static-runtime-cc static-runtime-c++; do
    cat > "$TOOLS/bin/$name" <<'WRAPPER'
#!/bin/bash
HERE="$(cd "$(dirname "$0")" && pwd)"
RUNTIME="$(cd "$HERE/../../../deps/build/runtime" && pwd)"
LEGACY="$(cd "$HERE/../../../deps/build/legacy" && pwd)"
case "$0" in
    *c++) COMPILER=clang++; FLAGS=(-nostdinc++ -isystem "$RUNTIME/include/c++/v1" -D_LIBCPP_DISABLE_AVAILABILITY) ;;
    *) COMPILER=clang; FLAGS=() ;;
esac
FLAGS+=(--no-default-config -fno-define-target-os-macros -Wno-undef-prefix -isysroot / -mmacosx-version-min=10.9 -isystem "$LEGACY/include")
for arg do
    case "$arg" in -c|-S|-E|-M|-MM|-fsyntax-only)
        exec "$HERE/../clang/bin/$COMPILER" "${FLAGS[@]}" "$@" ;;
    esac
done
LINK_FLAGS=()
case "$0" in
    */static-runtime-*)
        if [ "$COMPILER" = clang++ ]; then
            LINK_FLAGS+=(-nostdlib++ -Wl,-load_hidden,"$RUNTIME/lib/libc++.a" -Wl,-load_hidden,"$RUNTIME/lib/libc++abi.a")
        fi
        LINK_FLAGS+=(-Wl,-load_hidden,"$LEGACY/lib/libMacportsLegacySupport.a") ;;
    *)
        if [ "$COMPILER" = clang++ ]; then LINK_FLAGS+=(-lc++abi); fi
        LINK_FLAGS+=(-L"$RUNTIME/lib" -Wl,-rpath,"$RUNTIME/lib" "$LEGACY/lib/libMacportsLegacySupport.a") ;;
esac
exec "$HERE/../clang/bin/$COMPILER" "${FLAGS[@]}" -fuse-ld="$HERE/../clang/bin/ld64.lld" -mlinker-version=820 "$@" "${LINK_FLAGS[@]}" -framework CoreFoundation -framework Security -lobjc
WRAPPER
    chmod +x "$TOOLS/bin/$name"
done
