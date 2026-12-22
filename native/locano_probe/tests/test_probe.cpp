// Unit tests for locano_probe
#include <locano_probe.h>
#include <cassert>
#include <cstdio>
#include <string.h>

int main() {
    // Test protocol version
    assert(LOCANO_PROBE_PROTOCOL_VERSION == 1);

    // Test LocanoTensorEvent default initialization
    LocanoTensorEvent event{};
    event.version = LOCANO_PROBE_PROTOCOL_VERSION;
    event.tensor_id = 42;
    event.op = 5;
    event.type = static_cast<int32_t>(LocanoTensorType::F32);
    event.nelements = 100;
    strncpy_s(event.name, sizeof(event.name), "test_tensor", _TRUNCATE);
    strncpy_s(event.backend, sizeof(event.backend), "CPU", _TRUNCATE);

    assert(event.version == 1);
    assert(event.tensor_id == 42);
    assert(event.op == 5);
    assert(event.type == 0); // F32
    assert(event.nelements == 100);
    assert(strcmp(event.name, "test_tensor") == 0);
    assert(strcmp(event.backend, "CPU") == 0);

    // Test LocanoIpcHeader size
    static_assert(sizeof(LocanoIpcHeader) == 16, "IPC header must be 16 bytes");

    printf("All locano_probe unit tests passed.\n");
    return 0;
}
