/* Loader-contract stub only. No decoder, model, accelerator or legacy oracle. */
#include <stddef.h>

const char *whisper_version(void) { return "1.8.3"; }
const char *whisper_print_system_info(void) { return "loader-test-stub"; }
void whisper_log_set(void (*callback)(int, const char *, void *), void *data) {
    (void)callback;
    (void)data;
}
void ggml_log_set(void (*callback)(int, const char *, void *), void *data) {
    (void)callback;
    (void)data;
}
void *ggml_backend_load(const char *path) {
    /* Treat an offered fixture path as accepted without loading its contents. */
    return path ? (void *)path : NULL;
}
