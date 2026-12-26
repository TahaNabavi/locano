cmake_minimum_required(VERSION 3.18)
project(locano_probe VERSION 1.2.0 LANGUAGES C CXX)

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
    src/lifecycle.cpp
    src/diag.cpp
    src/log.cpp
    src/ggml_interceptor.cpp
    src/tensor_capture.cpp
    src/telemetry.cpp
    src/ipc.cpp
)

# Build metadata embedded in the DLL and exposed through diagnostics.
execute_process(
    COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}/../.." rev-parse HEAD
    OUTPUT_VARIABLE LOCANO_PROBE_GIT_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE LOCANO_PROBE_GIT_RESULT
)
if(NOT LOCANO_PROBE_GIT_RESULT EQUAL 0 OR LOCANO_PROBE_GIT_COMMIT STREQUAL "")
    set(LOCANO_PROBE_GIT_COMMIT "unknown")
endif()
string(TIMESTAMP LOCANO_PROBE_BUILD_TIME_UTC "%Y-%m-%dT%H:%M:%SZ" UTC)

add_library(locano_probe SHARED ${LOCANO_PROBE_SOURCES})

target_include_directories(locano_probe PRIVATE
    include
    src
)

target_compile_definitions(locano_probe PRIVATE
    LOCANO_PROBE_SOURCE_COMMIT="${LOCANO_PROBE_GIT_COMMIT}"
    LOCANO_PROBE_BUILD_TIME="${LOCANO_PROBE_BUILD_TIME_UTC}"
)

# bcrypt: SHA-256 of proxy/original DLLs. advapi32: SDDL local-only pipe DACL.
target_link_libraries(locano_probe PRIVATE bcrypt advapi32)

set(LOCANO_PROBE_DEF "${CMAKE_CURRENT_SOURCE_DIR}/locano_probe.def")
set(LOCANO_PROBE_TARGET_DEF "${CMAKE_CURRENT_SOURCE_DIR}/ggml-base-orig.def")

if(MSVC)
    target_compile_options(locano_probe PRIVATE /W4 /O2 /utf-8 /D_USRDLL /D_WINDLL)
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

    # Mock ggml-base-orig.dll variants and scenario-driven runtime tests.
    function(add_mock_ggml target_name out_dir)
        add_library(${target_name} SHARED tests/mock_ggml_base.cpp)
        target_include_directories(${target_name} PRIVATE src include)
        set_target_properties(${target_name} PROPERTIES
            OUTPUT_NAME "ggml-base-orig"
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/mock_runtime/${out_dir}"
            ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/mock_runtime/${out_dir}/lib"
            PDB_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/mock_runtime/${out_dir}"
        )
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /W4 /O2 /utf-8)
        endif()
    endfunction()

    add_mock_ggml(mock_ggml_full full)
    add_mock_ggml(mock_ggml_missing_required missing_required)
    target_compile_definitions(mock_ggml_missing_required PRIVATE MOCK_OMIT_REQUIRED_GET=1)
    add_mock_ggml(mock_ggml_no_optional no_optional)
    target_compile_definitions(mock_ggml_no_optional PRIVATE MOCK_OMIT_OPTIONAL=1)

    add_executable(locano_probe_runtime_tests tests/test_runtime.cpp)
    target_include_directories(locano_probe_runtime_tests PRIVATE include src)

    set(_rt "${CMAKE_BINARY_DIR}/runtime_tests")
    set(_rt_full "${_rt}/full")
    set(_rt_missing_original "${_rt}/missing_original")
    set(_rt_missing_required "${_rt}/missing_required")
    set(_rt_no_optional "${_rt}/no_optional")

    # Stage locano_probe.dll next to each mock original variant.
    add_custom_command(TARGET locano_probe POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_rt_full}" "${_rt_missing_original}"
                "${_rt_missing_required}" "${_rt_no_optional}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:locano_probe>" "${_rt_full}/locano_probe.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:locano_probe>" "${_rt_missing_original}/locano_probe.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:locano_probe>" "${_rt_missing_required}/locano_probe.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:locano_probe>" "${_rt_no_optional}/locano_probe.dll"
        COMMENT "Staging locano_probe.dll into runtime test directories"
    )
    add_custom_command(TARGET mock_ggml_full POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_rt_full}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:mock_ggml_full>" "${_rt_full}/ggml-base-orig.dll"
    )
    add_custom_command(TARGET mock_ggml_missing_required POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_rt_missing_required}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:mock_ggml_missing_required>" "${_rt_missing_required}/ggml-base-orig.dll"
    )
    add_custom_command(TARGET mock_ggml_no_optional POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_rt_no_optional}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:mock_ggml_no_optional>" "${_rt_no_optional}/ggml-base-orig.dll"
    )

    add_test(NAME runtime_full COMMAND locano_probe_runtime_tests "${_rt_full}" full)
    add_test(NAME runtime_missing_original COMMAND locano_probe_runtime_tests "${_rt_missing_original}" missing_original)
    add_test(NAME runtime_missing_required COMMAND locano_probe_runtime_tests "${_rt_missing_required}" missing_required)
    add_test(NAME runtime_no_optional COMMAND locano_probe_runtime_tests "${_rt_no_optional}" no_optional)
    add_test(NAME runtime_hash_mismatch COMMAND locano_probe_runtime_tests "${_rt_full}" hash_mismatch)
    add_test(NAME runtime_concurrent_init COMMAND locano_probe_runtime_tests "${_rt_full}" concurrent_init)
    add_test(NAME runtime_ipc_protocol COMMAND locano_probe_runtime_tests "${_rt_full}" ipc_protocol)
    add_test(NAME runtime_shutdown_during_wait COMMAND locano_probe_runtime_tests "${_rt_full}" shutdown_during_wait)
    foreach(_fault
            ipc_create_pipe
            ipc_create_stop_event
            ipc_create_queue_event
            ipc_create_write_event
            ipc_create_io_event
            ipc_start_server_thread
            ipc_start_writer_thread)
        add_test(NAME "runtime_fault_${_fault}"
                 COMMAND locano_probe_runtime_tests "${_rt_full}" fault "${_fault}")
    endforeach()
endif()

install(TARGETS locano_probe
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION bin
    ARCHIVE DESTINATION lib
)
