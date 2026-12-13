#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NVML_SUCCESS 0
#define NVML_ERROR_INVALID_ARGUMENT 2
#define NVML_ERROR_NOT_SUPPORTED 3
#define NVML_ERROR_INSUFFICIENT_SIZE 7

#define DENSOR_FAKE_HANDLE ((void*)0xDEADBEEF0001ULL)
#define DENSOR_BUS_ID "00000000:DE:00.0"
#define DENSOR_BUS_ID_LEGACY "0000:DE:00.0"
#define DENSOR_UUID "GPU-DEADBEEF-DENS-0000-0000-000000000001"
#define DENSOR_STATE_FILE "/tmp/densor_cluster_state.json"

typedef void* nvmlDevice_t;
typedef int nvmlReturn_t;

typedef struct {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef struct {
    unsigned int version;
    unsigned int _pad;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_v2_t;

typedef struct {
    char busIdLegacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
} nvmlPciInfo_v1_t;

typedef struct {
    char busIdLegacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
    char busId[32];
} nvmlPciInfo_t;

typedef struct {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;

/* Real function pointers populated by sym_init.c constructor */
extern nvmlReturn_t (*real_nvmlDeviceGetCount)(unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceGetCount_v2)(unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceGetHandleByIndex)(unsigned int, nvmlDevice_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetHandleByIndex_v2)(unsigned int, nvmlDevice_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetHandleByPciBusId)(const char*, nvmlDevice_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetHandleByPciBusId_v2)(const char*, nvmlDevice_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetHandleByUUID)(const char*, nvmlDevice_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetName)(nvmlDevice_t, char*, unsigned int);
extern nvmlReturn_t (*real_nvmlDeviceGetUUID)(nvmlDevice_t, char*, unsigned int);
extern nvmlReturn_t (*real_nvmlDeviceGetIndex)(nvmlDevice_t, unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceGetPciInfo)(nvmlDevice_t, nvmlPciInfo_v1_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetPciInfo_v2)(nvmlDevice_t, nvmlPciInfo_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetPciInfo_v3)(nvmlDevice_t, nvmlPciInfo_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetMemoryInfo)(nvmlDevice_t, nvmlMemory_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetMemoryInfo_v2)(nvmlDevice_t, nvmlMemory_v2_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetUtilizationRates)(nvmlDevice_t, nvmlUtilization_t*);
extern nvmlReturn_t (*real_nvmlDeviceGetPersistenceMode)(nvmlDevice_t, unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceGetComputeMode)(nvmlDevice_t, unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceGetDisplayMode)(nvmlDevice_t, unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceGetDisplayActive)(nvmlDevice_t, unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceGetPerformanceState)(nvmlDevice_t, unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceGetBrand)(nvmlDevice_t, unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceGetComputeRunningProcesses)(nvmlDevice_t, unsigned int*, void*);
extern nvmlReturn_t (*real_nvmlDeviceGetComputeRunningProcesses_v2)(nvmlDevice_t, unsigned int*, void*);
extern nvmlReturn_t (*real_nvmlDeviceGetComputeRunningProcesses_v3)(nvmlDevice_t, unsigned int*, void*);
extern nvmlReturn_t (*real_nvmlDeviceGetGraphicsRunningProcesses)(nvmlDevice_t, unsigned int*, void*);
extern nvmlReturn_t (*real_nvmlDeviceGetGraphicsRunningProcesses_v2)(nvmlDevice_t, unsigned int*, void*);
extern nvmlReturn_t (*real_nvmlDeviceGetGraphicsRunningProcesses_v3)(nvmlDevice_t, unsigned int*, void*);
extern nvmlReturn_t (*real_nvmlDeviceGetMPSComputeRunningProcesses)(nvmlDevice_t, unsigned int*, void*);
extern nvmlReturn_t (*real_nvmlDeviceGetMPSComputeRunningProcesses_v2)(nvmlDevice_t, unsigned int*, void*);
extern nvmlReturn_t (*real_nvmlDeviceGetMPSComputeRunningProcesses_v3)(nvmlDevice_t, unsigned int*, void*);

typedef struct {
    unsigned long long total_bytes;
    unsigned long long used_bytes;
    unsigned int util_gpu;
    char name[96];
} densor_state_t;

static unsigned long long parse_u64_field(const char* buf, const char* key, unsigned long long fallback) {
    const char* p = strstr(buf, key);
    if (!p) return fallback;
    p += strlen(key);
    while (*p == ' ' || *p == ':' || *p == '\t') p++;
    if (*p < '0' || *p > '9') return fallback;
    return strtoull(p, NULL, 10);
}

static void parse_str_field(const char* buf, const char* key, char* out, size_t out_len, const char* fallback) {
    const char* p = strstr(buf, key);
    if (!p) {
        snprintf(out, out_len, "%s", fallback);
        return;
    }
    p += strlen(key);
    while (*p == ' ' || *p == ':' || *p == '\t') p++;
    if (*p != '"') {
        snprintf(out, out_len, "%s", fallback);
        return;
    }
    p++;
    const char* end = strchr(p, '"');
    if (!end) {
        snprintf(out, out_len, "%s", fallback);
        return;
    }
    size_t n = (size_t)(end - p);
    if (n >= out_len) n = out_len - 1;
    memcpy(out, p, n);
    out[n] = '\0';
}

static void read_densor_state(densor_state_t* st) {
    st->total_bytes = 41862ULL * 1024ULL * 1024ULL;
    st->used_bytes = 0;
    st->util_gpu = 0;
    snprintf(st->name, sizeof(st->name), "%s", "Densor Unified (CUDA+MPS)");

    const char* path = getenv("DENSOR_STATE_FILE");
    if (!path || !*path) path = DENSOR_STATE_FILE;
    FILE* f = fopen(path, "rb");
    if (!f) return;

    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';

    st->total_bytes = parse_u64_field(buf, "\"total_bytes\"", st->total_bytes);
    st->used_bytes = parse_u64_field(buf, "\"used_bytes\"", 0);
    if (st->used_bytes > st->total_bytes) {
        st->used_bytes = st->total_bytes;
    }
    st->util_gpu = (unsigned int)parse_u64_field(buf, "\"util_gpu\"", 0);
    if (st->util_gpu > 100) st->util_gpu = 100;
    parse_str_field(buf, "\"name\"", st->name, sizeof(st->name), "Densor Unified (CUDA+MPS)");
}

static int get_real_count(unsigned int* real_cnt) {
    nvmlReturn_t rc = real_nvmlDeviceGetCount_v2 ? real_nvmlDeviceGetCount_v2(real_cnt)
                                                : real_nvmlDeviceGetCount(real_cnt);
    if (rc != NVML_SUCCESS) *real_cnt = 0;
    return rc;
}

nvmlReturn_t nvmlDeviceGetCount(unsigned int* deviceCount) {
    if (!deviceCount) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned int real_cnt = 0;
    nvmlReturn_t rc = real_nvmlDeviceGetCount(&real_cnt);
    if (rc != NVML_SUCCESS) return rc;
    *deviceCount = real_cnt + 1;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int* deviceCount) {
    if (!deviceCount) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned int real_cnt = 0;
    nvmlReturn_t rc = real_nvmlDeviceGetCount_v2(&real_cnt);
    if (rc != NVML_SUCCESS) return rc;
    *deviceCount = real_cnt + 1;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t* device) {
    if (!device) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned int real_cnt = 0;
    get_real_count(&real_cnt);
    if (index == real_cnt) {
        *device = DENSOR_FAKE_HANDLE;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetHandleByIndex(index, device);
}

nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t* device) {
    if (!device) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned int real_cnt = 0;
    get_real_count(&real_cnt);
    if (index == real_cnt) {
        *device = DENSOR_FAKE_HANDLE;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetHandleByIndex_v2(index, device);
}

nvmlReturn_t nvmlDeviceGetHandleByPciBusId(const char* pciBusId, nvmlDevice_t* device) {
    if (pciBusId && (strcmp(pciBusId, DENSOR_BUS_ID) == 0 || strcmp(pciBusId, DENSOR_BUS_ID_LEGACY) == 0)) {
        if (!device) return NVML_ERROR_INVALID_ARGUMENT;
        *device = DENSOR_FAKE_HANDLE;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetHandleByPciBusId(pciBusId, device);
}

nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char* pciBusId, nvmlDevice_t* device) {
    if (pciBusId && (strcmp(pciBusId, DENSOR_BUS_ID) == 0 || strcmp(pciBusId, DENSOR_BUS_ID_LEGACY) == 0)) {
        if (!device) return NVML_ERROR_INVALID_ARGUMENT;
        *device = DENSOR_FAKE_HANDLE;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetHandleByPciBusId_v2(pciBusId, device);
}

nvmlReturn_t nvmlDeviceGetHandleByUUID(const char* uuid, nvmlDevice_t* device) {
    if (uuid && strcmp(uuid, DENSOR_UUID) == 0) {
        if (!device) return NVML_ERROR_INVALID_ARGUMENT;
        *device = DENSOR_FAKE_HANDLE;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetHandleByUUID(uuid, device);
}

nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char* name, unsigned int length) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!name || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
        densor_state_t st;
        read_densor_state(&st);
        snprintf(name, length, "%s", st.name);
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetName(device, name, length);
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char* uuid, unsigned int length) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!uuid || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
        snprintf(uuid, length, "%s", DENSOR_UUID);
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetUUID(device, uuid, length);
}

nvmlReturn_t nvmlDeviceGetIndex(nvmlDevice_t device, unsigned int* index) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!index) return NVML_ERROR_INVALID_ARGUMENT;
        unsigned int real_cnt = 0;
        get_real_count(&real_cnt);
        *index = real_cnt;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetIndex(device, index);
}

static void fill_fake_pci_v1(nvmlPciInfo_v1_t* pci) {
    memset(pci, 0, sizeof(*pci));
    snprintf(pci->busIdLegacy, sizeof(pci->busIdLegacy), "%s", DENSOR_BUS_ID_LEGACY);
    pci->domain = 0;
    pci->bus = 0xDE;
    pci->device = 0;
    pci->pciDeviceId = 0xDE5010DEu;
    pci->pciSubSystemId = 0xDE5010DEu;
}

static void fill_fake_pci(nvmlPciInfo_t* pci) {
    memset(pci, 0, sizeof(*pci));
    snprintf(pci->busIdLegacy, sizeof(pci->busIdLegacy), "%s", DENSOR_BUS_ID_LEGACY);
    pci->domain = 0;
    pci->bus = 0xDE;
    pci->device = 0;
    pci->pciDeviceId = 0xDE5010DEu;
    pci->pciSubSystemId = 0xDE5010DEu;
    snprintf(pci->busId, sizeof(pci->busId), "%s", DENSOR_BUS_ID);
}

nvmlReturn_t nvmlDeviceGetPciInfo(nvmlDevice_t device, nvmlPciInfo_v1_t* pci) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!pci) return NVML_ERROR_INVALID_ARGUMENT;
        fill_fake_pci_v1(pci);
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetPciInfo(device, pci);
}

nvmlReturn_t nvmlDeviceGetPciInfo_v2(nvmlDevice_t device, nvmlPciInfo_t* pci) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!pci) return NVML_ERROR_INVALID_ARGUMENT;
        fill_fake_pci(pci);
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetPciInfo_v2(device, pci);
}

nvmlReturn_t nvmlDeviceGetPciInfo_v3(nvmlDevice_t device, nvmlPciInfo_t* pci) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!pci) return NVML_ERROR_INVALID_ARGUMENT;
        fill_fake_pci(pci);
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetPciInfo_v3(device, pci);
}

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t* memory) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!memory) return NVML_ERROR_INVALID_ARGUMENT;
        densor_state_t st;
        read_densor_state(&st);
        memory->total = st.total_bytes;
        memory->used = st.used_bytes;
        memory->free = (st.total_bytes >= st.used_bytes) ? (st.total_bytes - st.used_bytes) : 0;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetMemoryInfo(device, memory);
}

nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device, nvmlMemory_v2_t* memory) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!memory) return NVML_ERROR_INVALID_ARGUMENT;
        densor_state_t st;
        read_densor_state(&st);
        memory->total = st.total_bytes;
        memory->reserved = 0;
        memory->used = st.used_bytes;
        memory->free = (st.total_bytes >= st.used_bytes) ? (st.total_bytes - st.used_bytes) : 0;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetMemoryInfo_v2(device, memory);
}

nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t device, nvmlUtilization_t* utilization) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!utilization) return NVML_ERROR_INVALID_ARGUMENT;
        densor_state_t st;
        read_densor_state(&st);
        utilization->gpu = st.util_gpu;
        utilization->memory = st.total_bytes > 0 ? (unsigned int)((st.used_bytes * 100ULL) / st.total_bytes) : 0;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetUtilizationRates(device, utilization);
}

nvmlReturn_t nvmlDeviceGetPersistenceMode(nvmlDevice_t device, unsigned int* mode) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!mode) return NVML_ERROR_INVALID_ARGUMENT;
        *mode = 1;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetPersistenceMode(device, mode);
}

nvmlReturn_t nvmlDeviceGetComputeMode(nvmlDevice_t device, unsigned int* mode) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!mode) return NVML_ERROR_INVALID_ARGUMENT;
        *mode = 0;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetComputeMode(device, mode);
}

nvmlReturn_t nvmlDeviceGetDisplayMode(nvmlDevice_t device, unsigned int* mode) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!mode) return NVML_ERROR_INVALID_ARGUMENT;
        *mode = 0;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetDisplayMode(device, mode);
}

nvmlReturn_t nvmlDeviceGetDisplayActive(nvmlDevice_t device, unsigned int* isActive) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!isActive) return NVML_ERROR_INVALID_ARGUMENT;
        *isActive = 0;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetDisplayActive(device, isActive);
}

nvmlReturn_t nvmlDeviceGetPerformanceState(nvmlDevice_t device, unsigned int* pState) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!pState) return NVML_ERROR_INVALID_ARGUMENT;
        *pState = 0;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetPerformanceState(device, pState);
}

nvmlReturn_t nvmlDeviceGetBrand(nvmlDevice_t device, unsigned int* type) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!type) return NVML_ERROR_INVALID_ARGUMENT;
        *type = 0;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetBrand(device, type);
}

#define ZERO_PROCS_IMPL(fn) \
    nvmlReturn_t fn(nvmlDevice_t device, unsigned int* infoCount, void* infos) { \
        if (device == DENSOR_FAKE_HANDLE) { \
            if (!infoCount) return NVML_ERROR_INVALID_ARGUMENT; \
            *infoCount = 0; \
            return NVML_SUCCESS; \
        } \
        return real_##fn(device, infoCount, infos); \
    }

ZERO_PROCS_IMPL(nvmlDeviceGetComputeRunningProcesses)
ZERO_PROCS_IMPL(nvmlDeviceGetComputeRunningProcesses_v2)
ZERO_PROCS_IMPL(nvmlDeviceGetComputeRunningProcesses_v3)
ZERO_PROCS_IMPL(nvmlDeviceGetGraphicsRunningProcesses)
ZERO_PROCS_IMPL(nvmlDeviceGetGraphicsRunningProcesses_v2)
ZERO_PROCS_IMPL(nvmlDeviceGetGraphicsRunningProcesses_v3)
ZERO_PROCS_IMPL(nvmlDeviceGetMPSComputeRunningProcesses)
ZERO_PROCS_IMPL(nvmlDeviceGetMPSComputeRunningProcesses_v2)
ZERO_PROCS_IMPL(nvmlDeviceGetMPSComputeRunningProcesses_v3)

extern nvmlReturn_t (*real_nvmlDeviceIsMigDeviceHandle)(nvmlDevice_t, unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceGetMaxMigDeviceCount)(nvmlDevice_t, unsigned int*);
extern nvmlReturn_t (*real_nvmlDeviceValidateInforom)(nvmlDevice_t);

nvmlReturn_t nvmlDeviceIsMigDeviceHandle(nvmlDevice_t device, unsigned int* isMigDevice) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!isMigDevice) return NVML_ERROR_INVALID_ARGUMENT;
        *isMigDevice = 0;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceIsMigDeviceHandle(device, isMigDevice);
}

nvmlReturn_t nvmlDeviceGetMaxMigDeviceCount(nvmlDevice_t device, unsigned int* count) {
    if (device == DENSOR_FAKE_HANDLE) {
        if (!count) return NVML_ERROR_INVALID_ARGUMENT;
        *count = 0;
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceGetMaxMigDeviceCount(device, count);
}

nvmlReturn_t nvmlDeviceValidateInforom(nvmlDevice_t device) {
    if (device == DENSOR_FAKE_HANDLE) {
        return NVML_SUCCESS;
    }
    return real_nvmlDeviceValidateInforom(device);
}

int densor_tramp_unsup(const char* sym) {
    if (getenv("DENSOR_NVML_DEBUG")) {
        fprintf(stderr, "[nvml_unsup] %s\n", sym);
    }
    return NVML_ERROR_NOT_SUPPORTED;
}

extern nvmlReturn_t (*real_nvmlInternalGetExportTable)(const void**, const void*);
extern void* densor_export_real_ptrs[320];
extern void* const densor_export_tramp_table[320];

static unsigned long long g_wrapped_export_table[320];

typedef nvmlReturn_t (*exp_proc_fn_t)(nvmlDevice_t, unsigned int*, void*, void*);

static nvmlReturn_t fake_exp_q3(nvmlDevice_t dev, unsigned int* cnt, void* a2, void* a3) {
    if (dev == DENSOR_FAKE_HANDLE) {
        if (cnt) *cnt = 0;
        return NVML_SUCCESS;
    }
    exp_proc_fn_t real_fn = (exp_proc_fn_t)densor_export_real_ptrs[3];
    return real_fn(dev, cnt, a2, a3);
}

nvmlReturn_t nvmlInternalGetExportTable(const void** ppExportTable, const void* pExportTableId) {
    nvmlReturn_t rc = real_nvmlInternalGetExportTable(ppExportTable, pExportTableId);
    if (rc == NVML_SUCCESS && ppExportTable && *ppExportTable) {
        const unsigned long long* src = (const unsigned long long*)(*ppExportTable);
        unsigned long long sz = src[0];
        if (sz >= 16 && sz <= sizeof(g_wrapped_export_table) && (sz % 8) == 0) {
            size_t n_q = (size_t)(sz / 8);
            g_wrapped_export_table[0] = sz;
            for (size_t i = 1; i < n_q; i++) {
                if (src[i] != 0) {
                    Dl_info info;
                    if (dladdr((void*)(uintptr_t)src[i], &info) != 0 && info.dli_fname && strstr(info.dli_fname, "nvidia-ml")) {
                        densor_export_real_ptrs[i] = (void*)(uintptr_t)src[i];
                        if (i == 3) {
                            g_wrapped_export_table[i] = (unsigned long long)(uintptr_t)&fake_exp_q3;
                        } else {
                            g_wrapped_export_table[i] = (unsigned long long)(uintptr_t)densor_export_tramp_table[i];
                        }
                        continue;
                    }
                }
                g_wrapped_export_table[i] = src[i];
            }
            *ppExportTable = (const void*)g_wrapped_export_table;
        }
    }
    return rc;
}
