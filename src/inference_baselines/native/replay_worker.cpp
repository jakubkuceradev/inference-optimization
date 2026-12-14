// The replay loop owns the clock for both the empty and fixed MLP adapters.
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sched.h>
#include <stdexcept>
#include <string_view>
#include <vector>

using Nanoseconds = std::uint64_t;
using Time = std::chrono::steady_clock;
constexpr std::size_t input_width = 32;
constexpr std::size_t hidden_width = 64;
using Input = std::array<float, input_width>;

struct Record {
    Nanoseconds arrival;
    Nanoseconds start;
    Nanoseconds model_start;
    Nanoseconds decision_time;
    Nanoseconds occupied_until;
    std::uint64_t decision;
};

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(Nanoseconds) == 8 && sizeof(Record) == 48);

std::uint64_t number(std::string_view value) {
    std::uint64_t result;
    auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        throw std::runtime_error("invalid numeric argument");
    }
    return result;
}

Nanoseconds now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Time::now().time_since_epoch()).count();
}

float sample(std::uint64_t key) {
    key += 0x9e3779b97f4a7c15ULL;
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
    key ^= key >> 31;
    return (static_cast<int>(key & 1023) - 512) * (1.0f / 1024);
}

struct Mlp {
    std::array<Input, hidden_width> weights{};
    std::array<std::array<float, hidden_width>, 3> output_weights{};

    Mlp() {
        for (std::size_t i = 0; i < hidden_width; ++i) {
            for (std::size_t j = 0; j < input_width; ++j) {
                weights[i][j] = sample(0x5ca1eULL + i * input_width + j);
            }
            for (std::size_t output = 0; output < output_weights.size(); ++output) {
                output_weights[output][i] = sample(0x60303ULL + output * hidden_width + i);
            }
        }
    }

    std::uint64_t evaluate(const Input& input) const {
        std::array<float, hidden_width> hidden;
        for (std::size_t i = 0; i < hidden.size(); ++i) {
            float sum = 0;
            for (std::size_t j = 0; j < input.size(); ++j) {
                sum += input[j] * weights[i][j];
            }
            hidden[i] = std::max(0.0f, sum);
        }
        std::array<float, 3> logits{};
        for (std::size_t i = 0; i < logits.size(); ++i) {
            for (std::size_t j = 0; j < hidden.size(); ++j) {
                logits[i] += hidden[j] * output_weights[i][j];
            }
        }
        return std::max_element(logits.begin(), logits.end()) - logits.begin();
    }
};

std::uint64_t predict(const Mlp& model, const Input& source) {
    return model.evaluate(source);
}

std::uint64_t empty(const Mlp&, const Input& source) {
    return source.front() > 0;
}

std::vector<Nanoseconds> read_schedule(const char* path, std::uint64_t first, std::uint64_t stop) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() < 0 || first >= stop ||
        stop > static_cast<std::uint64_t>(input.tellg()) / sizeof(Nanoseconds)) {
        throw std::runtime_error("invalid schedule range");
    }
    input.seekg(first * sizeof(Nanoseconds));
    std::vector<Nanoseconds> arrivals(stop - first);
    auto bytes = arrivals.size() * sizeof(Nanoseconds);
    if (!input.read(reinterpret_cast<char*>(arrivals.data()), bytes) ||
        !std::is_sorted(arrivals.begin(), arrivals.end())) {
        throw std::runtime_error("incomplete or nonmonotone schedule");
    }
    return arrivals;
}

void pin(std::uint64_t cpu) {
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    if (cpu >= CPU_SETSIZE) {
        throw std::runtime_error("CPU exceeds native affinity mask");
    }
    CPU_SET(cpu, &cpus);
    if (sched_setaffinity(0, sizeof(cpus), &cpus) != 0) {
        throw std::runtime_error("failed to pin worker");
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 10) {
            throw std::runtime_error("usage: worker SCHEDULE RECORDS paced|back-to-back mlp|empty detail|reduced CPU WARMUP FIRST STOP");
        }
        const std::string_view mode = argv[3], backend = argv[4], stamps = argv[5];
        if ((mode != "paced" && mode != "back-to-back") ||
            (backend != "mlp" && backend != "empty") ||
            (stamps != "detail" && stamps != "reduced")) {
            throw std::runtime_error("invalid mode, backend or stamp configuration");
        }

        pin(number(argv[6]));
        const auto first = number(argv[8]);
        const auto arrivals = read_schedule(argv[1], first, number(argv[9]));
        std::vector<Input> inputs(arrivals.size());
        for (std::size_t i = 0; i < arrivals.size(); ++i) {
            for (std::size_t j = 0; j < input_width; ++j) {
                inputs[i][j] = sample(0x1ce01ULL + (first + i) * input_width + j);
            }
        }
        const Mlp model;
        const auto evaluate = backend == "mlp" ? predict : empty;
        const auto warmup = number(argv[7]);
        volatile std::uint64_t warmup_sink = 0;
        for (std::uint64_t i = 0; i < warmup; ++i) {
            const Input prepared = inputs[i % inputs.size()];
            asm volatile("" : : "m"(prepared) : "memory");
            warmup_sink = evaluate(model, prepared);
        }
        (void)warmup_sink;
        std::vector<Record> records(arrivals.size());
        for (std::size_t i = 0; i < arrivals.size(); ++i) {
            records[i].arrival = arrivals[i];
        }
        const auto origin = now();
        for (std::size_t i = 0; i < arrivals.size(); ++i) {
            auto& record = records[i];
            const auto deadline = origin + (record.arrival - arrivals.front());
            auto start = now();
            if (mode == "paced") {
                while (start < deadline) {
                    start = now();
                }
            }
            record.start = start - origin;
            const Input prepared = inputs[i];
            // Materialize the prepared buffer before sampling model start.
            asm volatile("" : : "m"(prepared) : "memory");
            record.model_start = stamps == "detail" ? now() - origin : record.start;
            record.decision = evaluate(model, prepared);
            record.decision_time = now() - origin;
            record.occupied_until = stamps == "detail" ? now() - origin : record.decision_time;
        }
        std::ofstream output(argv[2], std::ios::binary);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.write(reinterpret_cast<const char*>(records.data()), records.size() * sizeof(Record));
        output.close();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "replay worker: " << error.what() << '\n';
        return 1;
    }
}
