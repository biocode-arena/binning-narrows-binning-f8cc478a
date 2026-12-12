#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int words = 512;
constexpr int window = 4096;
constexpr int end_size = 224;
constexpr int key_size = 31;
constexpr int min_overlap = 35;
constexpr uint64_t key_mask = (uint64_t{1} << (2 * key_size)) - 1;

struct Encoding {
    std::array<uint8_t, 256> base;
    std::array<uint16_t, 1024> word;

    Encoding() {
        base.fill(4);
        base['A'] = base['a'] = 0;
        base['C'] = base['c'] = 1;
        base['G'] = base['g'] = 2;
        base['T'] = base['t'] = 3;
        int next = 0;
        for (int i = 0; i < 1024; ++i) {
            int reversed = 0;
            for (int j = 0; j < 5; ++j) {
                reversed = (reversed << 2) | (3 ^ ((i >> (2 * j)) & 3));
            }
            word[i] = reversed < i ? word[reversed] : next++;
        }
    }
};

const Encoding encoding;

struct Edge {
    int first;
    int second;
    int overlap;
};

using End = std::array<uint8_t, end_size>;

void save_ends(const std::string& sequence, End& left, End& right) {
    const int n = std::min<size_t>(sequence.size(), end_size);
    for (int i = 0; i < n; ++i) {
        left[i] = encoding.base[static_cast<unsigned char>(sequence[i])];
        const auto b = encoding.base[static_cast<unsigned char>(sequence[sequence.size() - i - 1])];
        right[i] = b < 4 ? b ^ 3 : 4;
    }
    std::fill(left.begin() + n, left.end(), 4);
    std::fill(right.begin() + n, right.end(), 4);
}

uint64_t prefix_key(const End& end) {
    uint64_t key = 0;
    std::array<int, 4> counts{};
    unsigned transitions = 0;
    for (int i = 0; i < key_size; ++i) {
        const auto b = end[i];
        if (b >= 4) return key_mask + 1;
        key = (key << 2) | b;
        ++counts[b];
        transitions |= 1u << ((key & 15));
    }
    if (*std::max_element(counts.begin(), counts.end()) > 23 ||
        __builtin_popcount(transitions) < 5) return key_mask + 1;
    return key;
}

size_t hash_key(uint64_t key) {
    key ^= key >> 30;
    key *= uint64_t{0xbf58476d1ce4e5b9};
    key ^= key >> 27;
    key *= uint64_t{0x94d049bb133111eb};
    return key ^ (key >> 31);
}

class EndIndex {
    struct Slot {
        uint64_t key = key_mask + 1;
        int head = -1;
        int count = 0;
    };
    size_t mask;
    std::vector<Slot> slots;
    std::vector<int> next;

    size_t find(uint64_t key) const {
        auto index = hash_key(key) & mask;
        while (slots[index].head >= 0 && slots[index].key != key) {
            index = (index + 1) & mask;
        }
        return index;
    }

public:
    explicit EndIndex(const std::vector<End>& ends) : next(ends.size(), -1) {
        size_t capacity = 1;
        while (capacity < ends.size() * 2) capacity *= 2;
        mask = capacity - 1;
        slots.resize(capacity);
        for (size_t i = 0; i < ends.size(); ++i) {
            uint64_t key = prefix_key(ends[i]);
            if (key > key_mask) continue;
            auto& entry = slots[find(key)];
            entry.key = key;
            next[i] = entry.head;
            entry.head = i;
            ++entry.count;
        }
    }

    void match(const std::vector<End>& ends, int id, std::vector<Edge>& edges) const {
        const auto& end = ends[id];
        if (prefix_key(end) > key_mask) return;
        std::array<Edge, 24> matches;
        int count = 0;
        uint64_t reverse = 0;
        for (int i = 0; i < end_size; ++i) {
            const auto b = end[i];
            if (b >= 4) break;
            reverse = (reverse >> 2) | (static_cast<uint64_t>(b ^ 3) << (2 * (key_size - 1)));
            if (i + 1 < min_overlap) continue;
            const auto& entry = slots[find(reverse)];
            if (entry.count > 12) continue;
            for (int other = entry.head; other > id; other = next[other]) {
                if (other / 2 == id / 2) continue;
                int j = key_size;
                while (j <= i && ends[other][j] == (end[i - j] ^ 3)) ++j;
                if (j <= i) continue;
                auto* found = std::find_if(matches.begin(), matches.begin() + count,
                                           [&](const Edge& e) { return e.second == other; });
                if (found == matches.begin() + count) {
                    if (count == static_cast<int>(matches.size())) return;
                    ++count;
                }
                *found = {id, other, i + 1};
            }
        }
        edges.insert(edges.end(), matches.begin(), matches.begin() + count);
    }
};

class Groups {
    const int composition_dim;
    const int depth_dim;
    float* composition;
    float* depth;
    float* variance;
    uint8_t* observed;
    float* mass;
    double* size;
    int32_t* parent;

public:
    Groups(int n, int nc, int nd, float* c, float* d, float* e, uint8_t* o,
           float* m, double* s, int32_t* p)
        : composition_dim(nc), depth_dim(nd), composition(c), depth(d), variance(e),
          observed(o), mass(m), size(s), parent(p) {
        for (int i = 0; i < n; ++i) parent[i] = i;
    }

    int root(int i) {
        while (i != parent[i]) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }

    void try_merge(int i, int j, float link, float scale, float level_variance, bool physical) {
        i = root(i);
        j = root(j);
        if (i == j) return;
        if (mass[j] > mass[i]) std::swap(i, j);

        auto* a = composition + static_cast<size_t>(i) * composition_dim;
        const auto* b = composition + static_cast<size_t>(j) * composition_dim;
        float cd = 0;
        for (int k = 0; k < composition_dim; ++k) {
            const float delta = a[k] - b[k];
            cd += delta * delta;
        }
        cd /= scale * ((physical ? 0.54f : 0.52f) + window / mass[i] + window / mass[j]);

        auto* x = depth + static_cast<size_t>(i) * depth_dim;
        const auto* y = depth + static_cast<size_t>(j) * depth_dim;
        auto* ex = variance + static_cast<size_t>(i) * depth_dim;
        const auto* ey = variance + static_cast<size_t>(j) * depth_dim;
        auto* ox = observed + static_cast<size_t>(i) * depth_dim;
        const auto* oy = observed + static_cast<size_t>(j) * depth_dim;
        float weight = 0;
        float mean = 0;
        int shared = 0;
        for (int k = 0; k < depth_dim; ++k) {
            if (!(ox[k] && oy[k])) continue;
            const float w = 1.0f / (ex[k] + ey[k]);
            weight += w;
            mean += (x[k] - y[k]) * w;
            ++shared;
        }
        float sd = 0;
        float ld = 0;
        if (shared) {
            mean /= weight;
            for (int k = 0; k < depth_dim; ++k) {
                if (!(ox[k] && oy[k])) continue;
                const float delta = x[k] - y[k] - mean;
                sd += delta * delta / (ex[k] + ey[k]);
            }
            sd /= std::max(1, shared - 1);
            ld = mean * mean / (level_variance + 1.0f / weight);
        }

        if (physical) {
            if (mass[j] > 22000) {
                if (0.43f * cd + 0.74f * sd + 0.46f * ld > 7.2f + link) return;
            } else if (0.35f * cd + 0.50f * sd + 0.12f * ld > 9.0f + link) {
                return;
            }
        } else {
            const float penalty = 3.0f * std::log1p(cd);
            float cost = penalty + 0.46f * sd + 0.49f * ld;
            if (shared >= 2) {
                cost = std::min(cost, 1.5f + 0.52f * penalty + 0.65f * sd + 0.77f * ld);
            }
            const float cutoff = std::min(size[i], size[j]) >= 120000 ? 4.5f : 5.1f;
            if (cost > cutoff) return;
        }
        const float fraction = mass[j] / (mass[i] + mass[j]);
        for (int k = 0; k < composition_dim; ++k) a[k] += fraction * (b[k] - a[k]);
        for (int k = 0; k < depth_dim; ++k) {
            if (!oy[k]) continue;
            if (ox[k]) {
                x[k] += fraction * (y[k] - x[k]);
                ex[k] += fraction * (ey[k] - ex[k]);
            } else {
                x[k] = y[k];
                ex[k] = ey[k];
                ox[k] = 1;
            }
        }
        mass[i] += mass[j];
        size[i] += size[j];
        parent[j] = i;
    }
};

template <typename Count>
void count_words(const char* sequence, size_t length, Count* counts) {
    unsigned state = 0;
    unsigned gap = 0;
    for (size_t i = 0; i < length; ++i) {
        unsigned base = encoding.base[static_cast<unsigned char>(sequence[i])];
        state = ((state << 2) | (base & 3)) & 1023;
        gap = base == 4 ? 5 : (gap > 0 ? gap - 1 : 0);
        counts[encoding.word[state]] += gap == 0 && i >= 4;
    }
}

struct Reader {
    std::ifstream input;
    std::string line;
    std::string pending;
    std::string names;
    std::vector<End> ends;
    std::vector<Edge> edges;
    int record = 0;

    explicit Reader(const char* path) : input(path) {}

    bool read(std::string& name, std::string& sequence) {
        if (pending.empty()) {
            while (std::getline(input, line)) {
                if (!line.empty() && line[0] == '>') {
                    pending = line;
                    break;
                }
            }
        }
        if (pending.empty()) return false;
        const auto start = pending.find_first_not_of(" \t", 1);
        if (start == std::string::npos) return false;
        name = pending.substr(start, pending.find_first_of(" \t\r", start) - start);
        pending.clear();
        sequence.clear();
        while (std::getline(input, line)) {
            if (line.empty()) continue;
            if (line[0] == '>') {
                pending = line;
                break;
            }
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
                line.pop_back();
            }
            sequence.append(line);
        }
        return true;
    }
};

}  // namespace

extern "C" {

void merge_groups(int n, int nc, int nd, size_t edges,
                  const int32_t* a, const int32_t* b, const float* confidence,
                  float scale, float level_variance,
                  float* composition, float* depth, float* variance, uint8_t* observed,
                  float* mass, double* size, int32_t* parent) {
    Groups groups(n, nc, nd, composition, depth, variance, observed, mass, size, parent);
    for (size_t i = 0; i < edges; ++i) {
        groups.try_merge(a[i], b[i], confidence ? confidence[i] : 0, scale, level_variance,
                         confidence != nullptr);
    }
    // Fully resolve each root before writing it back.
    for (int i = 0; i < n; ++i) parent[i] = groups.root(i);
}

Reader* open_fasta(const char* path) {
    try {
        auto reader = std::make_unique<Reader>(path);
        return reader->input ? reader.release() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

void close_fasta(Reader* reader) {
    delete reader;
}

const char* fasta_names(Reader* reader) {
    return reader->names.c_str();
}

const Edge* fasta_links(Reader* reader, int threads, size_t* count) {
    try {
        const EndIndex index(reader->ends);
        const int workers = std::min(threads, std::max(1, static_cast<int>(reader->ends.size() / 512)));
        std::vector<std::thread> pool;
        std::vector<std::vector<Edge>> edges(workers);
        std::atomic<int> next{0};
        auto process = [&](int worker) {
            constexpr int batch = 128;
            for (int start = next.fetch_add(batch); start < static_cast<int>(reader->ends.size());
                 start = next.fetch_add(batch)) {
                const int stop = std::min(start + batch, static_cast<int>(reader->ends.size()));
                for (int i = start; i < stop; ++i) index.match(reader->ends, i, edges[worker]);
            }
        };
        for (int i = 1; i < workers; ++i) pool.emplace_back(process, i);
        process(0);
        for (auto& worker : pool) worker.join();
        reader->edges.clear();
        for (auto& block : edges) {
            reader->edges.insert(reader->edges.end(), block.begin(), block.end());
        }
        std::sort(reader->edges.begin(), reader->edges.end(), [](const Edge& a, const Edge& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        *count = reader->edges.size();
        return reader->edges.data();
    } catch (...) {
        *count = std::numeric_limits<size_t>::max();
        return nullptr;
    }
}

int next_fasta(Reader* reader, int limit, int threads, int sample_stride,
               uint32_t* length, uint16_t* counts, int16_t* contrasts,
               uint8_t* sampled) {
    try {
        std::vector<std::string> sequences;
        sequences.reserve(limit);
        reader->names.clear();
        std::string name, sequence;
        size_t bases = 0;
        while (static_cast<int>(sequences.size()) < limit &&
               (bases < 16 * 1024 * 1024 || sequences.empty()) &&
               reader->read(name, sequence)) {
            if (sequence.empty()) continue;
            const auto i = sequences.size();
            length[i] = sequence.size();
            sampled[i] = sequence.size() >= 2 * window &&
                         (reader->record % sample_stride == 0);
            ++reader->record;
            bases += sequence.size();
            reader->names.append(name);
            reader->names.push_back('\n');
            sequences.push_back(std::move(sequence));
        }
        const int size = sequences.size();
        const size_t end_offset = reader->ends.size();
        reader->ends.resize(end_offset + 2 * size);
        std::atomic<int> next{0};
        auto process = [&]() {
            for (int i = next++; i < size; i = next++) {
                const auto& sequence = sequences[i];
                save_ends(sequence, reader->ends[end_offset + 2 * i],
                          reader->ends[end_offset + 2 * i + 1]);
                auto* row = counts + static_cast<size_t>(i) * words;
                if (sequence.size() < 65536) {
                    std::fill_n(row, words, 0);
                    count_words(sequence.data(), sequence.size(), row);
                } else {
                    std::array<uint32_t, words> wide{};
                    count_words(sequence.data(), sequence.size(), wide.data());
                    const auto largest = *std::max_element(wide.begin(), wide.end());
                    const float scale = largest > 65535 ? 65535.0f / largest : 1.0f;
                    for (int j = 0; j < words; ++j) row[j] = wide[j] * scale + 0.5f;
                }
                if (sampled[i]) {
                    std::array<int16_t, words> second{};
                    auto* contrast = contrasts + static_cast<size_t>(i) * words;
                    std::fill_n(contrast, words, 0);
                    const auto offset = (sequence.size() - 2 * window) / 4;
                    count_words(sequence.data() + offset, window, contrast);
                    count_words(sequence.data() + sequence.size() - offset - window, window,
                                second.data());
                    for (int j = 0; j < words; ++j) contrast[j] -= second[j];
                }
            }
        };
        std::vector<std::thread> pool;
        const int workers = std::min(threads, std::max(1, size / 10));
        for (int i = 1; i < workers; ++i) pool.emplace_back(process);
        process();
        for (auto& worker : pool) worker.join();
        return size;
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
