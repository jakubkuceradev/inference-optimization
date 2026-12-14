#pragma once

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <sched.h>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace replay {

using Nanoseconds = std::uint64_t;
using Time = std::chrono::steady_clock;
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

inline std::uint64_t number(std::string_view value) {
    std::uint64_t result;
    auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        throw std::runtime_error("invalid numeric argument");
    }
    return result;
}

inline Nanoseconds now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Time::now().time_since_epoch()).count();
}

inline std::vector<Nanoseconds> read_schedule(const char* path, std::uint64_t first, std::uint64_t stop) {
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

inline void pin(std::uint64_t cpu) {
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

// Input assembly and runtime setup happen before this loop. Each adapter
// supplies the same two steps for warm-up and measurement.
template<class Prepare, class Evaluate>
void capture(const char* path, const std::vector<Nanoseconds>& arrivals,
             std::string_view mode, std::string_view stamps, std::uint64_t warmup,
             Prepare prepare, Evaluate evaluate) {
    volatile std::uint64_t warmup_sink = 0;
    for (std::uint64_t i = 0; i < warmup; ++i) {
        decltype(auto) prepared = prepare(i % arrivals.size());
        asm volatile("" : : "m"(prepared) : "memory");
        warmup_sink = evaluate(prepared);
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
        decltype(auto) prepared = prepare(i);
        // Materialize the prepared buffer before sampling model start.
        asm volatile("" : : "m"(prepared) : "memory");
        record.model_start = stamps == "detail" ? now() - origin : record.start;
        record.decision = evaluate(prepared);
        record.decision_time = now() - origin;
        record.occupied_until = stamps == "detail" ? now() - origin : record.decision_time;
    }
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.write(reinterpret_cast<const char*>(records.data()), records.size() * sizeof(Record));
    output.close();
}

}  // namespace replay
