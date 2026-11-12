/* CUDA driver observations for sizing NVDEC decoder sessions. They select no
 * device. The NVDEC engine count comes from the pinned nv-codec-headers
 * loader, so the capability struct layout is the one FFmpeg builds with; the
 * driver libraries are dlopen'ed, never linked. */
#define FFNV_LOG_FUNC(logctx, msg, ...) ((void)0)
#define FFNV_DEBUG_LOG_FUNC(logctx, msg, ...) ((void)0)
#include <ffnvcodec/dynlink_loader.h>

#include <dlfcn.h>
#include <pthread.h>

/* NVDEC engines that decode H.264 4:2:0 at 8 bits on the device of `context`,
 * or on CUDA device 0 (the one FFmpeg's default hwdevice opens) in a context
 * created and destroyed for the query when `context` is NULL. -1 when the
 * driver, the query or H.264 decoding is unavailable. */
int chowder_nvdec_engines(void *context)
{
    CudaFunctions *cuda = NULL;
    CuvidFunctions *cuvid = NULL;
    CUcontext created = NULL, popped = NULL;
    CUdevice device;
    CUVIDDECODECAPS caps = {0};
    int engines = -1;

    if (cuda_load_functions(&cuda, NULL) < 0 || cuvid_load_functions(&cuvid, NULL) < 0
        || !cuvid->cuvidGetDecoderCaps)
        goto done;
    if (context) {
        if (cuda->cuCtxPushCurrent((CUcontext)context) != CUDA_SUCCESS)
            goto done;
    } else if (cuda->cuInit(0) != CUDA_SUCCESS || cuda->cuDeviceGet(&device, 0) != CUDA_SUCCESS
               || cuda->cuCtxCreate(&created, 0, device) != CUDA_SUCCESS) {
        goto done;
    }
    caps.eCodecType = cudaVideoCodec_H264;
    caps.eChromaFormat = cudaVideoChromaFormat_420;
    caps.nBitDepthMinus8 = 0;
    if (cuvid->cuvidGetDecoderCaps(&caps) == CUDA_SUCCESS && caps.bIsSupported)
        engines = caps.nNumNVDECs;
    cuda->cuCtxPopCurrent(&popped);
done:
    if (created)
        cuda->cuCtxDestroy(created);
    cuvid_free_functions(&cuvid);
    cuda_free_functions(&cuda);
    return engines;
}

/* Driver entry points the loader above does not cover, resolved once. */
static struct {
    int (*push)(void *);
    int (*pop)(void **);
    int (*memory)(size_t *, size_t *);
    int (*synchronize)(void);
} driver;
static int driver_loaded;
static pthread_once_t driver_once = PTHREAD_ONCE_INIT;

static void load_driver(void)
{
    void *library = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!library)
        return;
    driver.push = (int (*)(void *))dlsym(library, "cuCtxPushCurrent_v2");
    driver.pop = (int (*)(void **))dlsym(library, "cuCtxPopCurrent_v2");
    driver.memory = (int (*)(size_t *, size_t *))dlsym(library, "cuMemGetInfo_v2");
    driver.synchronize = (int (*)(void))dlsym(library, "cuCtxSynchronize");
    driver_loaded = driver.push && driver.pop && driver.memory && driver.synchronize;
}

/* Free device memory, in bytes, seen from `context`. 0 on success. */
int chowder_cuda_free_bytes(void *context, unsigned long long *free_bytes)
{
    size_t available = 0, total = 0;
    void *popped = NULL;
    int status;

    pthread_once(&driver_once, load_driver);
    if (!driver_loaded || driver.push(context) != CUDA_SUCCESS)
        return -1;
    status = driver.memory(&available, &total);
    driver.pop(&popped);
    if (status != CUDA_SUCCESS)
        return -1;
    *free_bytes = available;
    return 0;
}

/* 1 when `context` has failed for good: a sticky error makes every later call
 * in it fail, so pushing it or waiting for its work reports one. Waits for
 * the context's outstanding work. */
int chowder_cuda_context_failed(void *context)
{
    void *popped = NULL;
    int status;

    pthread_once(&driver_once, load_driver);
    if (!driver_loaded)
        return 0;
    if (driver.push(context) != CUDA_SUCCESS)
        return 1;
    status = driver.synchronize();
    driver.pop(&popped);
    return status != CUDA_SUCCESS;
}
