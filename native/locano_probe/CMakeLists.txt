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
