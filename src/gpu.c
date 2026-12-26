/* The bridge to the graphics card. Finds the OpenCL that comes with its driver while the program runs, so nothing has
   to be installed and programs still start on computers without one. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define CALL __stdcall
__declspec(dllimport) void *__stdcall LoadLibraryExA(const char *, void *, unsigned long);
__declspec(dllimport) void *__stdcall GetProcAddress(void *, const char *);
// 0x800 is LOAD_LIBRARY_SEARCH_SYSTEM32: only the system folder, so a fake OpenCL.dll next to the program is never loaded.
static void *library(void) { return LoadLibraryExA("OpenCL.dll", NULL, 0x800); }
#define FIND GetProcAddress
#else
#define CALL
#include <dlfcn.h>
static void *library(void) {
    const char *names[] = {"libOpenCL.so.1", "libOpenCL.so", "/System/Library/Frameworks/OpenCL.framework/OpenCL"};
    for (int i = 0; i < 3; i++) { void *l = dlopen(names[i], RTLD_NOW); if (l) return l; }
    return NULL;
}
#define FIND dlsym
#endif

typedef void *obj;
static int32_t(CALL *platforms)(uint32_t, obj *, uint32_t *);
static int32_t(CALL *devices)(obj, uint64_t, uint32_t, obj *, uint32_t *);
static int32_t(CALL *device_info)(obj, uint32_t, size_t, void *, size_t *);
static obj(CALL *new_context)(const intptr_t *, uint32_t, const obj *, void *, void *, int32_t *);
static obj(CALL *new_queue)(obj, obj, uint64_t, int32_t *);
static obj(CALL *new_program)(obj, uint32_t, const char **, const size_t *, int32_t *);
static int32_t(CALL *build)(obj, uint32_t, const obj *, const char *, void *, void *);
static int32_t(CALL *build_info)(obj, obj, uint32_t, size_t, void *, size_t *);
static obj(CALL *new_kernel)(obj, const char *, int32_t *);
static int32_t(CALL *set_arg)(obj, uint32_t, size_t, const void *);
static obj(CALL *new_buffer)(obj, uint64_t, size_t, void *, int32_t *);
static int32_t(CALL *release)(obj);
static int32_t(CALL *write_to)(obj, obj, uint32_t, size_t, size_t, const void *, uint32_t, const obj *, obj *);
static int32_t(CALL *read_from)(obj, obj, uint32_t, size_t, size_t, void *, uint32_t, const obj *, obj *);
static int32_t(CALL *run)(obj, obj, uint32_t, const size_t *, const size_t *, const size_t *, uint32_t, const obj *, obj *);
static int32_t(CALL *finish)(obj);
static int32_t(CALL *flush)(obj);

static obj device, context, queue, program, kernels[96];
static char names[96][32];
static int known;
/* What went wrong first. Everything after it is skipped. */
static char trouble[4096];

static int32_t check(int32_t code, const char *what) {
    if (code != 0 && !trouble[0]) snprintf(trouble, sizeof trouble, "%s (OpenCL error %d)", what, code);
    return code;
}

/* Picks the best graphics card and compiles the kernels for it. Returns 0 if all is well.
   `message` gets the card's name, or what went wrong. */
int32_t bloodnet_gpu_open(const uint8_t *source, size_t size, uint8_t *message, size_t room) {
    int32_t code = 0;
    trouble[0] = 0;
    if (!queue) {
        void *l = library();
        if (!l) { snprintf((char *)message, room, "no OpenCL driver on this computer"); return 1; }
#define NEED(f, name) if (!(*(void **)&f = (void *)FIND(l, name))) { snprintf((char *)message, room, "%s is missing", name); return 1; }
        NEED(platforms, "clGetPlatformIDs") NEED(devices, "clGetDeviceIDs") NEED(device_info, "clGetDeviceInfo")
        NEED(new_context, "clCreateContext") NEED(new_queue, "clCreateCommandQueue") NEED(new_program, "clCreateProgramWithSource")
        NEED(build, "clBuildProgram") NEED(build_info, "clGetProgramBuildInfo") NEED(new_kernel, "clCreateKernel")
        NEED(set_arg, "clSetKernelArg") NEED(new_buffer, "clCreateBuffer") NEED(release, "clReleaseMemObject")
        NEED(write_to, "clEnqueueWriteBuffer") NEED(read_from, "clEnqueueReadBuffer") NEED(run, "clEnqueueNDRangeKernel")
        NEED(finish, "clFinish") NEED(flush, "clFlush")
        obj places[8], cards[8];
        uint32_t n = 0, m = 0;
        uint64_t most = 0, memory = 0;
        platforms(8, places, &n);
        for (uint32_t p = 0; p < n && p < 8; p++) {
            m = 0;
            if (devices(places[p], 4 /* GPU */, 8, cards, &m)) continue;
            for (uint32_t d = 0; d < m && d < 8; d++) {
                uint32_t shared = 0;
                device_info(cards[d], 0x101F /* memory */, 8, &memory, NULL);
                /* Chips that borrow the computer's own memory are slow, so any real card beats them. */
                device_info(cards[d], 0x1035 /* shares memory */, 4, &shared, NULL);
                if (!shared) memory += (uint64_t)1 << 50;
                /* BLOODNET_GPU=Intel, for example, picks the card whose name has that in it. */
                char name[256] = {0};
                const char *want = getenv("BLOODNET_GPU");
                device_info(cards[d], 0x102B /* name */, sizeof name - 1, name, NULL);
                if (want && *want && strstr(name, want)) memory += (uint64_t)1 << 60;
                if (memory > most) { most = memory; device = cards[d]; }
            }
        }
        if (!device) { snprintf((char *)message, room, "no graphics card found"); return 1; }
        context = new_context(NULL, 1, &device, NULL, NULL, &code);
        if (code) { snprintf((char *)message, room, "the graphics card said no (OpenCL error %d)", code); return 1; }
        queue = new_queue(context, device, 0, &code);
        if (code) { snprintf((char *)message, room, "the graphics card said no (OpenCL error %d)", code); return 1; }
    }
    if (!program) {
        const char *text = (const char *)source;
        program = new_program(context, 1, &text, &size, &code);
        if (code || build(program, 1, &device, "-cl-mad-enable -cl-no-signed-zeros", NULL, NULL)) {
            memset(message, 0, room);
            build_info(program, device, 0x1183 /* log */, room - 1, message, NULL);
            program = NULL;
            return 2;
        }
    }
    memset(message, 0, room);
    device_info(device, 0x102B /* name */, room - 1, message, NULL);
    return 0;
}

/* Room for `size` bytes on the card, or 0. */
uint64_t bloodnet_gpu_buffer(uint64_t size) {
    int32_t code = 0;
    if (trouble[0]) return 0;
    obj b = new_buffer(context, 1, size, NULL, &code);
    return check(code, "not enough memory on the graphics card") ? 0 : (uint64_t)(uintptr_t)b;
}

void bloodnet_gpu_free(uint64_t buffer) { if (buffer) release((obj)(uintptr_t)buffer); }

void bloodnet_gpu_write(uint64_t buffer, uint64_t at, const float *from, size_t count) {
    if (!trouble[0] && count) check(write_to(queue, (obj)(uintptr_t)buffer, 1, at * 4, count * 4, from, 0, NULL, NULL), "writing");
}

void bloodnet_gpu_write_ints(uint64_t buffer, uint64_t at, const int32_t *from, size_t count) {
    if (!trouble[0] && count) check(write_to(queue, (obj)(uintptr_t)buffer, 1, at * 4, count * 4, from, 0, NULL, NULL), "writing");
}

void bloodnet_gpu_read(uint64_t buffer, uint64_t at, float *to, size_t count) {
    if (!trouble[0] && count) check(read_from(queue, (obj)(uintptr_t)buffer, 1, at * 4, count * 4, to, 0, NULL, NULL), "reading");
}

/* Starts a kernel. Its arguments are the buffers, then the whole numbers, then the others. `sizes` holds how many
   items to run along each axis, then how many of them form a group. */
void bloodnet_gpu_run(const uint8_t *name, size_t length, const uint64_t *buffers, size_t many, const int32_t *whole, size_t wholes,
                      const float *part, size_t parts, const uint64_t *sizes, size_t axes) {
    int32_t code = 0;
    int k = 0;
    if (trouble[0]) return;
    while (k < known && (strncmp(names[k], (const char *)name, length) || names[k][length])) k++;
    if (k == known) {
        if (known == 96 || length > 31) { check(-1, "too many kernels"); return; }
        memcpy(names[k], name, length);
        names[k][length] = 0;
        kernels[k] = new_kernel(program, names[k], &code);
        if (check(code, names[k])) return;
        known++;
    }
    uint32_t at = 0;
    for (size_t i = 0; i < many; i++) { obj b = (obj)(uintptr_t)buffers[i]; code |= set_arg(kernels[k], at++, sizeof b, &b); }
    for (size_t i = 0; i < wholes; i++) code |= set_arg(kernels[k], at++, 4, &whole[i]);
    for (size_t i = 0; i < parts; i++) code |= set_arg(kernels[k], at++, 4, &part[i]);
    if (check(code, names[k])) return;
    size_t all[3], group[3];
    uint32_t n = (uint32_t)(axes / 2);
    for (uint32_t i = 0; i < n; i++) { all[i] = (size_t)sizes[i]; group[i] = (size_t)sizes[n + i]; }
    check(run(queue, kernels[k], n, NULL, all, group[0] ? group : NULL, 0, NULL, NULL), names[k]);
}

/* Hands the waiting work to the card without waiting for it. */
void bloodnet_gpu_flush(void) { if (!trouble[0]) check(flush(queue), "starting"); }

/* Waits until the card is done. Returns 0, or 1 and what went wrong. */
int32_t bloodnet_gpu_wait(uint8_t *message, size_t room) {
    if (!trouble[0]) check(finish(queue), "waiting");
    snprintf((char *)message, room, "%s", trouble);
    return trouble[0] != 0;
}
