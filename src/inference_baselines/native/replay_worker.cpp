// Fixed synthetic adapters for the original replay pilot.
#include "replay_loop.h"
#include <array>
#include <iostream>

using namespace replay;

constexpr std::size_t input_width = 32;
constexpr std::size_t hidden_width = 64;
using Input = std::array<float, input_width>;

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
        capture(argv[2], arrivals, mode, stamps, warmup,
                [&](std::size_t i) { return inputs[i]; },
                [&](const Input& input) { return evaluate(model, input); });
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "replay worker: " << error.what() << '\n';
        return 1;
    }
}
