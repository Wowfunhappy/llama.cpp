# Keep the tools, the selector and the fallback backend on the x86-64 baseline.
add_compile_options(-march=x86-64)
foreach(feature NATIVE SSE42 AVX AVX2 AVX_VNNI AVX512 F16C FMA BMI2 AMX_TILE AMX_INT8 AMX_BF16)
    set(GGML_${feature} OFF CACHE BOOL "Select CPU features at runtime on Mavericks" FORCE)
endforeach()

function(mavericks_cpu_variant tag)
    set(target mavericks-cpu-${tag})
    set(entry mavericks_cpu_${tag})
    set(object "${CMAKE_BINARY_DIR}/mavericks/${target}.o")

    # Reuse the complete upstream CPU implementation, including repacking and SGEMM.
    get_target_property(sources ggml-cpu SOURCES)
    get_target_property(root ggml-cpu SOURCE_DIR)
    list(TRANSFORM sources PREPEND "${root}/" REGEX "^[^/]")
    get_target_property(includes ggml-cpu INCLUDE_DIRECTORIES)
    get_target_property(defines ggml-cpu COMPILE_DEFINITIONS)
    get_directory_property(directory_defines DIRECTORY "${root}" COMPILE_DEFINITIONS)
    add_library(${target} OBJECT ${sources})
    target_include_directories(${target} PRIVATE ${includes})
    target_compile_definitions(${target} PRIVATE ${directory_defines} ${defines} ggml_backend_cpu_reg=${entry})
    target_compile_options(${target} PRIVATE -fno-lto ${ARGN})
    set_target_properties(${target} PROPERTIES C_STANDARD 11 CXX_STANDARD 17)
    target_link_libraries(${target} PRIVATE ggml-base)

    # Localize every definition except the registry entry, including weak C++
    # templates. Otherwise the linker can merge code from different ISA levels.
    add_custom_command(OUTPUT "${object}"
        COMMAND /usr/bin/ld -r -arch x86_64 -exported_symbol _${entry}
                -o "${object}" $<TARGET_OBJECTS:${target}>
        DEPENDS ${target} $<TARGET_OBJECTS:${target}>
        COMMAND_EXPAND_LISTS VERBATIM)
    add_custom_target(${target}-link DEPENDS "${object}")
    add_dependencies(ggml ${target}-link)
    set_source_files_properties("${object}" TARGET_DIRECTORY ggml PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
    target_sources(ggml PRIVATE "${object}")
endfunction()

function(mavericks_cpu)
    # Wuffs checks CPU features but omits the OS check for YMM state.
    if(TARGET vendor-wuffs)
        target_compile_definitions(vendor-wuffs PRIVATE WUFFS_CONFIG__AVOID_CPU_ARCH)
    endif()

    mavericks_cpu_variant(ssse3 -mssse3)
    mavericks_cpu_variant(avx -mavx)
    mavericks_cpu_variant(f16c -mavx -mf16c)
    mavericks_cpu_variant(avx2 -mavx2 -mf16c -mfma -mbmi2 -mtune=haswell)
    target_compile_definitions(ggml-cpu PRIVATE ggml_backend_cpu_reg=mavericks_cpu_sse2)
    target_sources(ggml PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/dispatch.cpp")
endfunction()

cmake_language(DEFER CALL mavericks_cpu)
