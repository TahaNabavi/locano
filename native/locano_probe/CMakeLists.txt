cmake_minimum_required(VERSION 3.18)
project(locano_probe VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Do NOT turn on CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS: it would add a second,
# conflicting /DEF file. Exports come from locano_probe.def (forwarding) plus
# explicit __declspec(dllexport) on the intercepted and public functions.

option(LOCANO_PROBE_BUILD_TESTS "Build unit tests" OFF)

set(LOCANO_PROBE_SOURCES
    src/dllmain.cpp
    src/locano_probe.cpp
    src/ggml_interceptor.cpp
    src/tensor_capture.cpp
    src/telemetry.cpp
    src/ipc.cpp
)

add_library(locano_probe SHARED ${LOCANO_PROBE_SOURCES})

target_include_directories(locano_probe PRIVATE
    include
    src
)

set(LOCANO_PROBE_DEF "${CMAKE_CURRENT_SOURCE_DIR}/locano_probe.def")
set(LOCANO_PROBE_TARGET_DEF "${CMAKE_CURRENT_SOURCE_DIR}/ggml-base-orig.def")

if(MSVC)
    target_compile_options(locano_probe PRIVATE /W4 /O2 /D_USRDLL /D_WINDLL)
    target_link_options(locano_probe PRIVATE /DEBUG /OPT:REF /OPT:ICF)

    if(EXISTS "${LOCANO_PROBE_DEF}")
        target_link_options(locano_probe PRIVATE "/DEF:${LOCANO_PROBE_DEF}")
        set_property(TARGET locano_probe APPEND PROPERTY LINK_DEPENDS "${LOCANO_PROBE_DEF}")
        message(STATUS "Using module definition file: ${LOCANO_PROBE_DEF}")
    else()
        message(FATAL_ERROR "Missing ${LOCANO_PROBE_DEF}; run build_proxy_def.py first")
    endif()

    # MSVC link.exe only accepts "name = other_module.exported_name" forwarders
    # when it can find an import library for other_module; otherwise it reports
    # LNK2001 for every forwarded name. Build a link-time-only import library
    # from ggml-base-orig.def with lib.exe. Nothing in the proxy references its
    # symbols, so this adds no runtime import dependency on ggml-base-orig.dll
    # (the proxy loads the target dynamically in DllMain).
    if(EXISTS "${LOCANO_PROBE_TARGET_DEF}")
        file(STRINGS "${LOCANO_PROBE_TARGET_DEF}" _locano_target_def_lines)
        set(_locano_target_has_exports FALSE)
        set(_locano_in_exports FALSE)
        foreach(_line IN LISTS _locano_target_def_lines)
            string(STRIP "${_line}" _stripped)
            if(_stripped STREQUAL "")
                continue()
            endif()
            if(_stripped MATCHES "^;")
                continue()
            endif()
            if(_stripped STREQUAL "EXPORTS")
                set(_locano_in_exports TRUE)
                continue()
            endif()
            if(_locano_in_exports)
                set(_locano_target_has_exports TRUE)
                break()
            endif()
        endforeach()

        if(_locano_target_has_exports)
            set(LOCANO_PROBE_TARGET_LIB "${CMAKE_CURRENT_BINARY_DIR}/ggml-base-orig.lib")
            add_custom_command(
                OUTPUT "${LOCANO_PROBE_TARGET_LIB}"
                COMMAND "${CMAKE_AR}" /nologo /MACHINE:X64
                        "/DEF:${LOCANO_PROBE_TARGET_DEF}"
                        "/OUT:${LOCANO_PROBE_TARGET_LIB}"
                DEPENDS "${LOCANO_PROBE_TARGET_DEF}"
                COMMENT "Generating link-time import library for ggml-base-orig forwarders"
                VERBATIM
            )
            add_custom_target(locano_probe_target_implib DEPENDS "${LOCANO_PROBE_TARGET_LIB}")
            add_dependencies(locano_probe locano_probe_target_implib)
            target_link_libraries(locano_probe PRIVATE "${LOCANO_PROBE_TARGET_LIB}")
            set_property(TARGET locano_probe APPEND PROPERTY LINK_DEPENDS "${LOCANO_PROBE_TARGET_DEF}")
            message(STATUS "Using forwarder import-library definition: ${LOCANO_PROBE_TARGET_DEF}")
        else()
            message(STATUS "No forwarded exports in ${LOCANO_PROBE_TARGET_DEF}; skipping import library")
        endif()
    else()
        message(FATAL_ERROR "Missing ${LOCANO_PROBE_TARGET_DEF}; run build_proxy_def.py first")
    endif()
elseif(MINGW)
    target_compile_options(locano_probe PRIVATE -D_USRDLL -D_WINDLL -Wall -Wextra -O2)
    if(EXISTS "${LOCANO_PROBE_DEF}")
        target_link_options(locano_probe PRIVATE "${LOCANO_PROBE_DEF}")
    endif()
endif()

if(LOCANO_PROBE_BUILD_TESTS)
    enable_testing()
    add_executable(locano_probe_tests tests/test_probe.cpp)
    target_include_directories(locano_probe_tests PRIVATE include)
    add_test(NAME locano_probe_tests COMMAND locano_probe_tests)
endif()

install(TARGETS locano_probe
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION bin
    ARCHIVE DESTINATION lib
)
