#!/bin/bash
# Rebuild tools from committed inputs. No Homebrew or global installs.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SUPPORT="$(cd "$HERE/.." && pwd)"
BUILD="$HERE/build"
export LC_ALL=C MACOSX_DEPLOYMENT_TARGET=10.9
JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"
mkdir -p "$BUILD/bin" "$BUILD/clang/bin" "$BUILD/src" "$SUPPORT/logs"
if [ ! -x "$BUILD/clang/bin/clang++" ] || [ ! -x "$BUILD/clang/bin/ld64.lld" ]; then
    (cd "$SUPPORT/.." && shasum -a 256 -c MavericksSupport/SHA256SUMS > "$SUPPORT/logs/checksums.log")
    for name in clang-22 lld; do
        bunzip2 -c "$HERE/vendor/clang/bin/$name.bz2" > "$BUILD/clang/bin/$name"
        chmod +x "$BUILD/clang/bin/$name"
    done
    cp "$HERE/vendor/clang/bin/llvm-ar" "$BUILD/clang/bin/"
    cp -R "$HERE/vendor/clang/lib" "$BUILD/clang/"
    for name in clang clang++; do ln -sf clang-22 "$BUILD/clang/bin/$name"; done
    ln -sf lld "$BUILD/clang/bin/ld64.lld"
fi
for name in libc++ libc++abi libunwind; do
    ln -sf "$name.1.0.dylib" "$BUILD/clang/lib/$name.1.dylib"
    ln -sf "$name.1.dylib" "$BUILD/clang/lib/$name.dylib"
done
# The compiler has no host-specific config files. Use lld: modern object-file
# relocations can crash the linker shipped with the Mavericks CLT.
for name in cc c++; do
    cat > "$BUILD/bin/$name" <<'WRAPPER'
#!/bin/bash
HERE="$(cd "$(dirname "$0")" && pwd)"
case "$0" in *c++) COMPILER=clang++ ;; *) COMPILER=clang ;; esac
FLAGS=()
if [ "$COMPILER" = clang++ ]; then
    FLAGS+=(-nostdinc++ -isystem /Library/Developer/CommandLineTools/usr/include/c++/v1)
fi
for arg do
    case "$arg" in -c|-S|-E|-M|-MM|-fsyntax-only)
        exec "$HERE/../clang/bin/$COMPILER" --no-default-config -fno-define-target-os-macros -Wno-undef-prefix -isysroot / -mmacosx-version-min=10.9 "${FLAGS[@]}" "$@" ;;
    esac
done
exec "$HERE/../clang/bin/$COMPILER" --no-default-config -fno-define-target-os-macros -Wno-undef-prefix -isysroot / -mmacosx-version-min=10.9 -fuse-ld="$HERE/../clang/bin/ld64.lld" -mlinker-version=820 "${FLAGS[@]}" "$@"
WRAPPER
    chmod +x "$BUILD/bin/$name"
done
export PATH="$BUILD/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export CC="$BUILD/bin/cc" CXX="$BUILD/bin/c++"
unset SDKROOT CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH
if [ ! -x "$BUILD/bin/ninja" ]; then
    tar -xzf "$HERE/vendor/ninja-1.11.1.tar.gz" -C "$BUILD/src"
    (cd "$BUILD/src/ninja-1.11.1" && CXX=/usr/bin/clang++ /usr/bin/python configure.py --bootstrap) || exit $?
    cp "$BUILD/src/ninja-1.11.1/ninja" "$BUILD/bin/"
fi
# CMake builds against the system C++11 library.
if [ ! -x "$BUILD/seed/bin/cmake" ]; then
    tar -xzf "$HERE/vendor/cmake-3.19.8.tar.gz" -C "$BUILD/src"
    (cd "$BUILD/src/cmake-3.19.8" &&
     CC=/usr/bin/clang CXX=/usr/bin/clang++ ./bootstrap --prefix="$BUILD/seed" --parallel="$JOBS" --no-qt-gui --generator=Ninja -- \
        -DCMAKE_USE_OPENSSL=OFF -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release &&
     ninja -j "$JOBS" &&
     ninja install) || exit $?
fi
"$SUPPORT/deps/build_runtime.sh"
