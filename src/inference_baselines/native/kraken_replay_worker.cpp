#include "replay_loop.h"

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"

#include <array>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>

namespace {
constexpr std::uint64_t features = 40;
constexpr std::uint64_t max_parameters = 4'000'000;
constexpr std::uint64_t max_input_values = 16'000'000;

std::vector<float> read_floats(const char* path, std::size_t elements) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto bytes = elements * sizeof(float);
    if (!input || input.tellg() != static_cast<std::streamoff>(bytes)) {
        throw std::runtime_error("invalid FP32 buffer size");
    }
    input.seekg(0);
    std::vector<float> values(elements);
    if (!input.read(reinterpret_cast<char*>(values.data()), bytes)) {
        throw std::runtime_error("incomplete FP32 buffer");
    }
    return values;
}

struct DenseMlp {
    std::size_t width;
    std::vector<float> weights;

    float predict(std::span<const float> input) const {
        const auto first_bias = width * input.size();
        const auto output_weight = first_bias + width;
        float result = weights.back();
        for (std::size_t i = 0; i < width; ++i) {
            float activation = 0.0f;
            for (std::size_t j = 0; j < input.size(); ++j) {
                activation += weights[i * input.size() + j] * input[j];
            }
            result += std::max(0.0f, activation + weights[first_bias + i]) * weights[output_weight + i];
        }
        return result;
    }
};

struct CloseLibrary {
    void operator()(void* handle) const noexcept {
        dlclose(handle);
    }
};

struct Library {
    std::unique_ptr<void, CloseLibrary> handle;

    explicit Library(const char* path) {
        handle.reset(dlopen(path, RTLD_NOW | RTLD_LOCAL));
        if (!handle) {
            throw std::runtime_error(dlerror());
        }
    }

    void init_ort(std::string_view expected_version) const {
        using GetBase = const OrtApiBase* (ORT_API_CALL*)();
        const auto get_base = reinterpret_cast<GetBase>(dlsym(handle.get(), "OrtGetApiBase"));
        if (!get_base) {
            throw std::runtime_error("ONNX Runtime API unavailable");
        }
        const OrtApiBase* base = get_base();
        if (expected_version != base->GetVersionString()) {
            throw std::runtime_error("loaded ONNX Runtime version differs from the Python package");
        }
        const auto* api = base->GetApi(ORT_API_VERSION);
        if (!api) {
            throw std::runtime_error("ONNX Runtime headers do not match the library");
        }
        Ort::InitApi(api);
    }
};
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 13) {
            throw std::runtime_error(
                "usage: worker SCHEDULE INPUTS MODEL RECORDS native-mlp|onnxruntime "
                "paced|back-to-back CPU WARMUP HISTORY WIDTH ORT_LIBRARY ORT_VERSION");
        }
        using namespace replay;
        const std::string_view backend = argv[5], mode = argv[6];
        if ((backend != "native-mlp" && backend != "onnxruntime") ||
            (mode != "paced" && mode != "back-to-back")) {
            throw std::runtime_error("invalid backend or replay mode");
        }
        pin(number(argv[7]));
        const auto warmup = number(argv[8]);
        const auto history = number(argv[9]);
        const auto width = number(argv[10]);
        if (history == 0 || history > max_parameters / features) {
            throw std::runtime_error("invalid Kraken history");
        }
        const auto row_size = history * features;
        if (backend == "native-mlp" && (width == 0 || width > (max_parameters - 1) / (row_size + 2))) {
            throw std::runtime_error("invalid MLP shape");
        }
        const auto schedule_size = std::filesystem::file_size(argv[1]);
        if (schedule_size % sizeof(Nanoseconds) || schedule_size / sizeof(Nanoseconds) > max_input_values / row_size) {
            throw std::runtime_error("invalid or oversized Kraken replay schedule");
        }
        const auto arrivals = read_schedule(argv[1], 0, schedule_size / sizeof(Nanoseconds));
        const auto inputs = read_floats(argv[2], arrivals.size() * row_size);
        std::vector<float> prepared(row_size);
        auto prepare = [&](std::size_t i) -> std::span<const float> {
            std::copy_n(inputs.data() + i * row_size, row_size, prepared.data());
            return prepared;
        };
        auto capture_forecasts = [&](auto predict) {
            capture(argv[4], arrivals, mode, "detail", warmup, prepare, [&](std::span<const float> x) {
                return std::uint64_t{std::bit_cast<std::uint32_t>(predict(x))};
            });
        };
        if (backend == "native-mlp") {
            DenseMlp model{width, read_floats(argv[3], width * (row_size + 2) + 1)};
            capture_forecasts([&](auto x) { return model.predict(x); });
        } else {
            const Library library(argv[11]);
            library.init_ort(argv[12]);
            Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "kraken-replay");
            Ort::SessionOptions options;
            options.SetIntraOpNumThreads(1);
            options.SetInterOpNumThreads(1);
            options.SetExecutionMode(ORT_SEQUENTIAL);
            options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
            Ort::Session session(env, argv[3], options);
            Ort::IoBinding binding(session);
            Ort::RunOptions run;
            auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            const std::array<std::int64_t, 3> shape{1, static_cast<std::int64_t>(history), features};
            const std::array<std::int64_t, 2> output_shape{1, 1};
            float forecast = 0.0f;
            auto input = Ort::Value::CreateTensor<float>(memory, prepared.data(), prepared.size(),
                                                         shape.data(), shape.size());
            auto output = Ort::Value::CreateTensor<float>(memory, &forecast, 1,
                                                          output_shape.data(), output_shape.size());
            binding.BindInput("input", input);
            binding.BindOutput("forecast", output);
            capture_forecasts([&](auto) {
                session.Run(run, binding);
                return forecast;
            });
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Kraken replay worker: " << error.what() << '\n';
        return 1;
    }
}
