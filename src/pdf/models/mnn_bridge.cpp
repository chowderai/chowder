// Thin exception-safe C ABI over MNN's public C++ inference API.
//
// Rust owns OCR orchestration, session pooling, preprocessing, postprocessing, and locking. This
// file exists solely because MNN publishes a C++ API rather than a Rust or stable C API. No C++
// object or exception crosses the boundary.

#include <MNN/Interpreter.hpp>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr const char* kExpectedMnnVersion = "3.6.1";

std::mutex g_mnn_load_mutex;

// MNN exposes a C++ ABI only. Calling those methods normally would leave undefined MNN symbols in
// chowder._native, and Python opens extension modules with RTLD_NOW: the import would therefore
// fail even when MNN is not selected. Resolve the small API surface explicitly so MNN remains an
// optional runtime, bound to one explicitly selected library per process.
struct MnnApi {
    void* handle = nullptr;
    std::string runtime_path;
    const char* (*get_version)() = nullptr;
    MNN::Interpreter* (*create_from_file)(const char*) = nullptr;
    void (*destroy_interpreter)(MNN::Interpreter*) = nullptr;
    MNN::Session* (*create_session)(MNN::Interpreter*, const MNN::ScheduleConfig&) = nullptr;
    bool (*get_session_info)(MNN::Interpreter*, const MNN::Session*,
                             MNN::Interpreter::SessionInfoCode, void*) = nullptr;
    MNN::Tensor* (*get_session_input)(MNN::Interpreter*, const MNN::Session*, const char*) = nullptr;
    void (*resize_tensor)(MNN::Interpreter*, MNN::Tensor*, const std::vector<int>&) = nullptr;
    void (*resize_session)(MNN::Interpreter*, MNN::Session*) = nullptr;
    MNN::ErrorCode (*run_session)(const MNN::Interpreter*, MNN::Session*) = nullptr;
    MNN::Tensor* (*get_session_output)(MNN::Interpreter*, const MNN::Session*, const char*) = nullptr;
    MNN::Tensor* (*create_host_tensor)(const MNN::Tensor*, bool) = nullptr;
    void (*destroy_tensor)(MNN::Tensor*) = nullptr;
    bool (*copy_from_host_tensor)(MNN::Tensor*, const MNN::Tensor*) = nullptr;
};

MnnApi* g_mnn_api = nullptr;

void write_error(char* destination, std::size_t capacity, const std::string& message) noexcept {
    if (destination == nullptr || capacity == 0) {
        return;
    }
    const std::size_t length = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), length);
    destination[length] = '\0';
}

template <typename Function>
bool resolve_symbol(void* handle, const char* name, Function& destination, char* error,
                    std::size_t error_capacity) {
    dlerror();
    void* symbol = dlsym(handle, name);
    const char* detail = dlerror();
    if (symbol == nullptr || detail != nullptr) {
        write_error(error, error_capacity,
                    std::string("MNN runtime is missing symbol ") + name + ": " +
                        (detail == nullptr ? "unknown dlsym error" : detail));
        return false;
    }
    destination = reinterpret_cast<Function>(symbol);
    return true;
}

MnnApi* load_mnn_runtime(const char* runtime_path, char* error,
                         std::size_t error_capacity) noexcept {
    try {
        if (runtime_path == nullptr || runtime_path[0] == '\0') {
            write_error(error, error_capacity, "MNN runtime path is empty");
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(g_mnn_load_mutex);
        if (g_mnn_api != nullptr) {
            if (g_mnn_api->runtime_path != runtime_path) {
                write_error(error, error_capacity,
                            "MNN runtime already bound to " + g_mnn_api->runtime_path +
                                "; cannot select " + runtime_path + " in the same process");
                return nullptr;
            }
            return g_mnn_api;
        }
        dlerror();
        // MNN's Metal backend contains registration code that discovers symbols from the loaded
        // image. It reports only the CPU backend when the dylib is local, so retain global symbol
        // visibility for MNN itself while Chowder continues to call it solely through this table.
        void* handle = dlopen(runtime_path, RTLD_NOW | RTLD_GLOBAL);
        if (handle == nullptr) {
            const char* detail = dlerror();
            write_error(error, error_capacity,
                        std::string("cannot load MNN runtime ") + runtime_path + ": " +
                            (detail == nullptr ? "unknown dlopen error" : detail));
            return nullptr;
        }
        std::unique_ptr<void, decltype(&dlclose)> handle_guard(handle, &dlclose);

        auto api = std::make_unique<MnnApi>();
        api->handle = handle;
        api->runtime_path = runtime_path;
#define CHOWDER_MNN_SYMBOL(field, symbol)                                                   \
    if (!resolve_symbol(handle, symbol, api->field, error, error_capacity)) {               \
        return nullptr;                                                                      \
    }
        CHOWDER_MNN_SYMBOL(get_version, "_ZN3MNN10getVersionEv")
        CHOWDER_MNN_SYMBOL(create_from_file, "_ZN3MNN11Interpreter14createFromFileEPKc")
        CHOWDER_MNN_SYMBOL(destroy_interpreter, "_ZN3MNN11Interpreter7destroyEPS0_")
        CHOWDER_MNN_SYMBOL(create_session,
                           "_ZN3MNN11Interpreter13createSessionERKNS_14ScheduleConfigE")
        CHOWDER_MNN_SYMBOL(
            get_session_info,
            "_ZN3MNN11Interpreter14getSessionInfoEPKNS_7SessionENS0_15SessionInfoCodeEPv")
        CHOWDER_MNN_SYMBOL(get_session_input,
                           "_ZN3MNN11Interpreter15getSessionInputEPKNS_7SessionEPKc")
        CHOWDER_MNN_SYMBOL(
            resize_tensor,
            "_ZN3MNN11Interpreter12resizeTensorEPNS_6TensorERKNSt3__16vectorIiNS3_9allocatorIiEEEE")
        CHOWDER_MNN_SYMBOL(resize_session,
                           "_ZN3MNN11Interpreter13resizeSessionEPNS_7SessionE")
        CHOWDER_MNN_SYMBOL(run_session,
                           "_ZNK3MNN11Interpreter10runSessionEPNS_7SessionE")
        CHOWDER_MNN_SYMBOL(get_session_output,
                           "_ZN3MNN11Interpreter16getSessionOutputEPKNS_7SessionEPKc")
        CHOWDER_MNN_SYMBOL(create_host_tensor,
                           "_ZN3MNN6Tensor26createHostTensorFromDeviceEPKS0_b")
        CHOWDER_MNN_SYMBOL(destroy_tensor, "_ZN3MNN6Tensor7destroyEPS0_")
        CHOWDER_MNN_SYMBOL(copy_from_host_tensor,
                           "_ZN3MNN6Tensor18copyFromHostTensorEPKS0_")
#undef CHOWDER_MNN_SYMBOL

        const char* version = api->get_version();
        if (version == nullptr || std::strcmp(version, kExpectedMnnVersion) != 0) {
            write_error(error, error_capacity,
                        std::string("MNN ABI mismatch: headers require ") + kExpectedMnnVersion +
                            ", runtime reports " + (version == nullptr ? "unknown" : version));
            return nullptr;
        }

        // Keep the library and symbol table process-resident. Every interpreter/session depends on
        // both, and destruction order during Python finalization is not under this bridge's control.
        g_mnn_api = api.release();
        handle_guard.release();
        return g_mnn_api;
    } catch (const std::exception& exception) {
        write_error(error, error_capacity,
                    std::string("cannot load MNN runtime: ") + exception.what());
        return nullptr;
    } catch (...) {
        write_error(error, error_capacity, "cannot load MNN runtime: unknown exception");
        return nullptr;
    }
}

struct TensorDeleter {
    MnnApi* api = nullptr;

    void operator()(MNN::Tensor* tensor) const noexcept {
        if (tensor != nullptr && api != nullptr) {
            api->destroy_tensor(tensor);
        }
    }
};

}  // namespace

struct ChowderMnnSession {
    MnnApi* api = nullptr;
    MNN::Interpreter* interpreter = nullptr;
    MNN::Session* session = nullptr;
    MNN::Tensor* input = nullptr;
    int backend = -1;
    std::vector<int> input_shape;
    std::vector<int> output_shape;
    std::vector<float> output;

    ~ChowderMnnSession() noexcept {
        if (interpreter != nullptr && api != nullptr) {
            api->destroy_interpreter(interpreter);
        }
    }
};

extern "C" {

ChowderMnnSession* chowder_mnn_session_create(const char* runtime_path, const char* model_path,
                                               int backend, int threads, char* error,
                                               std::size_t error_capacity) noexcept {
    try {
        MnnApi* api = load_mnn_runtime(runtime_path, error, error_capacity);
        if (api == nullptr) {
            return nullptr;
        }
        if (model_path == nullptr || model_path[0] == '\0') {
            write_error(error, error_capacity, "MNN model path is empty");
            return nullptr;
        }
        if (backend != MNN_FORWARD_CPU && backend != MNN_FORWARD_METAL) {
            write_error(error, error_capacity, "MNN backend must be CPU (0) or Metal (1)");
            return nullptr;
        }

        auto result = std::make_unique<ChowderMnnSession>();
        result->api = api;
        result->interpreter = api->create_from_file(model_path);
        if (result->interpreter == nullptr) {
            write_error(error, error_capacity, std::string("cannot load MNN model ") + model_path);
            return nullptr;
        }

        MNN::BackendConfig backend_config;
        backend_config.precision = MNN::BackendConfig::Precision_Normal;
        MNN::ScheduleConfig config;
        config.type = static_cast<MNNForwardType>(backend);
        config.backupType = MNN_FORWARD_CPU;
        config.numThread = std::max(1, threads);
        config.backendConfig = &backend_config;
        result->session = api->create_session(result->interpreter, config);
        if (result->session == nullptr) {
            write_error(error, error_capacity,
                        std::string("MNN returned no session for ") + model_path);
            return nullptr;
        }

        int actual_backends[2] = {-1, -1};
        if (!api->get_session_info(result->interpreter, result->session,
                                   MNN::Interpreter::BACKENDS, actual_backends)) {
            write_error(error, error_capacity, "MNN did not report the effective session backend");
            return nullptr;
        }
        if (actual_backends[0] != backend) {
            write_error(error, error_capacity,
                        "MNN requested backend " + std::to_string(backend) +
                            ", but session reported " + std::to_string(actual_backends[0]));
            return nullptr;
        }
        result->backend = actual_backends[0];
        result->input = api->get_session_input(result->interpreter, result->session, nullptr);
        if (result->input == nullptr) {
            write_error(error, error_capacity, "MNN model has no input tensor");
            return nullptr;
        }
        return result.release();
    } catch (const std::exception& exception) {
        write_error(error, error_capacity,
                    std::string("MNN session initialization failed: ") + exception.what());
        return nullptr;
    } catch (...) {
        write_error(error, error_capacity, "MNN session initialization failed: unknown exception");
        return nullptr;
    }
}

void chowder_mnn_session_destroy(ChowderMnnSession* session) noexcept {
    try {
        delete session;
    } catch (...) {
        // Destructors must never unwind through Rust.
    }
}

int chowder_mnn_session_run(ChowderMnnSession* state, const float* input_values,
                            std::size_t input_length, const std::size_t* shape,
                            std::size_t rank, char* error,
                            std::size_t error_capacity) noexcept {
    try {
        if (state == nullptr || state->api == nullptr || state->interpreter == nullptr ||
            state->session == nullptr || state->input == nullptr) {
            write_error(error, error_capacity, "MNN session is not initialized");
            return -1;
        }
        if (input_values == nullptr || shape == nullptr || rank == 0) {
            write_error(error, error_capacity, "MNN input tensor is empty");
            return -1;
        }

        std::vector<int> dimensions;
        dimensions.reserve(rank);
        std::size_t expected = 1;
        for (std::size_t index = 0; index < rank; ++index) {
            if (shape[index] == 0 ||
                shape[index] > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                expected > std::numeric_limits<std::size_t>::max() / shape[index]) {
                write_error(error, error_capacity, "MNN input shape is invalid or overflows");
                return -1;
            }
            expected *= shape[index];
            dimensions.push_back(static_cast<int>(shape[index]));
        }
        if (expected != input_length) {
            write_error(error, error_capacity,
                        "MNN input length " + std::to_string(input_length) +
                            " does not match shape product " + std::to_string(expected));
            return -1;
        }

        if (dimensions != state->input_shape) {
            state->api->resize_tensor(state->interpreter, state->input, dimensions);
            state->api->resize_session(state->interpreter, state->session);
            state->input_shape = dimensions;
        }

        std::unique_ptr<MNN::Tensor, TensorDeleter> host_input(
            state->api->create_host_tensor(state->input, false), TensorDeleter{state->api});
        if (host_input == nullptr) {
            write_error(error, error_capacity, "MNN could not create a host input tensor");
            return -1;
        }
        const auto& input_buffer = host_input->buffer();
        if (input_buffer.type.code != halide_type_float || input_buffer.type.bits != 32 ||
            input_buffer.host == nullptr) {
            write_error(error, error_capacity, "MNN input tensor is not contiguous float32");
            return -1;
        }
        std::size_t host_input_length = 1;
        for (int index = 0; index < input_buffer.dimensions; ++index) {
            const int extent = input_buffer.dim[index].extent;
            if (extent <= 0 || host_input_length > std::numeric_limits<std::size_t>::max() /
                                                      static_cast<std::size_t>(extent)) {
                write_error(error, error_capacity, "MNN host input shape is invalid or overflows");
                return -1;
            }
            host_input_length *= static_cast<std::size_t>(extent);
        }
        if (host_input_length != input_length) {
            write_error(error, error_capacity,
                        "MNN host input size does not match the requested input size");
            return -1;
        }
        std::memcpy(host_input->host<float>(), input_values, input_length * sizeof(float));
        if (!state->api->copy_from_host_tensor(state->input, host_input.get())) {
            write_error(error, error_capacity, "MNN could not copy the host input to the backend");
            return -1;
        }

        const int code =
            static_cast<int>(state->api->run_session(state->interpreter, state->session));
        if (code != 0) {
            write_error(error, error_capacity,
                        "MNN run failed with error code " + std::to_string(code));
            return code;
        }

        MNN::Tensor* device_output =
            state->api->get_session_output(state->interpreter, state->session, nullptr);
        if (device_output == nullptr) {
            write_error(error, error_capacity, "MNN model has no output tensor");
            return -1;
        }
        std::unique_ptr<MNN::Tensor, TensorDeleter> host_output(
            state->api->create_host_tensor(device_output, true), TensorDeleter{state->api});
        if (host_output == nullptr) {
            write_error(error, error_capacity, "MNN could not synchronize its output to the host");
            return -1;
        }
        const auto& output_buffer = host_output->buffer();
        if (output_buffer.type.code != halide_type_float || output_buffer.type.bits != 32) {
            write_error(error, error_capacity, "MNN output tensor is not float32");
            return -1;
        }
        state->output_shape.clear();
        state->output_shape.reserve(static_cast<std::size_t>(output_buffer.dimensions));
        std::size_t output_length = 1;
        for (int index = 0; index < output_buffer.dimensions; ++index) {
            const int extent = output_buffer.dim[index].extent;
            if (extent < 0 ||
                (extent > 0 && output_length > std::numeric_limits<std::size_t>::max() /
                                                  static_cast<std::size_t>(extent))) {
                write_error(error, error_capacity, "MNN output shape is invalid or overflows");
                return -1;
            }
            output_length *= static_cast<std::size_t>(extent);
            state->output_shape.push_back(extent);
        }
        if (output_length == 0) {
            state->output.clear();
        } else {
            const float* output = host_output->host<float>();
            if (output == nullptr) {
                write_error(error, error_capacity, "MNN returned no synchronized output data");
                return -1;
            }
            state->output.assign(output, output + output_length);
        }
        return 0;
    } catch (const std::exception& exception) {
        write_error(error, error_capacity,
                    std::string("MNN inference failed: ") + exception.what());
        return -1;
    } catch (...) {
        write_error(error, error_capacity, "MNN inference failed: unknown exception");
        return -1;
    }
}

const float* chowder_mnn_session_output_data(const ChowderMnnSession* state) noexcept {
    return state == nullptr || state->output.empty() ? nullptr : state->output.data();
}

std::size_t chowder_mnn_session_output_length(const ChowderMnnSession* state) noexcept {
    return state == nullptr ? 0 : state->output.size();
}

const int* chowder_mnn_session_output_shape(const ChowderMnnSession* state) noexcept {
    return state == nullptr || state->output_shape.empty() ? nullptr : state->output_shape.data();
}

std::size_t chowder_mnn_session_output_rank(const ChowderMnnSession* state) noexcept {
    return state == nullptr ? 0 : state->output_shape.size();
}

int chowder_mnn_session_backend(const ChowderMnnSession* state) noexcept {
    return state == nullptr ? -1 : state->backend;
}

}  // extern "C"
