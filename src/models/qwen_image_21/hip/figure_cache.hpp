#ifndef GUFO_MODELS_QWEN_IMAGE_21_HIP_FIGURE_CACHE_HPP_
#define GUFO_MODELS_QWEN_IMAGE_21_HIP_FIGURE_CACHE_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <list>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/models/qwen_image_21/hip/memory.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"

namespace gufo::models::qwen_image_21::hip {

struct ReferenceKey {
  int width, height;
  std::string digest;
  bool operator==(const ReferenceKey&) const = default;
};
using ReferenceList = std::vector<ReferenceKey>;

inline std::size_t CommonImages(const ReferenceList& a,
                                const ReferenceList& b) {
  return std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first -
         a.begin();
}

struct Visual {
  Matrix embedded;
  std::array<Matrix, 3> deep;
};

// Only these features are independent of slot, surrounding images and text.
struct ReferenceFeature {
  Visual visual;
  Matrix projected;
  std::size_t Bytes() const {
    auto bytes = visual.embedded.allocation_bytes + projected.allocation_bytes;
    for (const auto& m : visual.deep)
      bytes += m.allocation_bytes;
    return bytes;
  }
};

struct EncoderPrefix {
  std::vector<std::uint32_t> ids;
  std::array<Matrix, 36> keys, values;
  Matrix hidden;
  std::size_t Bytes() const {
    auto bytes = hidden.allocation_bytes;
    for (std::size_t i = 0; i < keys.size(); ++i)
      bytes += keys[i].allocation_bytes + values[i].allocation_bytes;
    return bytes;
  }
};

// Small, model-local LRUs. Lookup never pins an unrelated entry, and the
// owner of a view is charged at the pool's actual block size, not view size.
// Mutation is serialized by Model. Publish new values only after decode.
template<class Key, class Value, std::size_t BudgetGiB>
class FigureLru {
  struct Entry {
    Key key;
    std::shared_ptr<Value> value;
  };
  std::list<Entry> entries_;

public:
  static constexpr std::size_t budget = BudgetGiB << 30;

  template<class Score>
  std::shared_ptr<Value> Best(Score score) {
    auto best = entries_.end();
    std::size_t maximum = 0;
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      const std::size_t n = score(it->key);
      if (n > maximum) {
        maximum = n;
        best = it;
      }
    }
    if (!maximum)
      return {};
    entries_.splice(entries_.begin(), entries_, best);
    return best->value;
  }

  const Key& FrontKey() const { return entries_.front().key; }
  std::shared_ptr<Value> Find(const Key& key) {
    return Best([&](const Key& k) { return k == key; });
  }

  void Put(const Key& key, const std::shared_ptr<Value>& value) {
    if (value->Bytes() > budget)
      return;
    if (Find(key))
      entries_.front().value = value;
    else
      entries_.push_front({key, value});
    Trim(budget);
  }

  // Pending nodes own their keys and list storage. Transfer oldest first
  // so the resulting order matches sequential insertion without allocating.
  void Commit(FigureLru& pending) noexcept {
    while (!pending.entries_.empty()) {
      auto entry = std::prev(pending.entries_.end());
      if (Find(entry->key))
        entries_.pop_front();
      entries_.splice(entries_.begin(), pending.entries_, entry);
    }
    Trim(budget);
  }

  std::size_t Bytes() const {
    std::size_t bytes = 0;
    for (const auto& entry : entries_)
      bytes += entry.value->Bytes();
    return bytes;
  }

  void Trim(std::size_t target) {
    auto bytes = Bytes();
    while (bytes > target) {
      bytes -= entries_.back().value->Bytes();
      entries_.pop_back();
    }
  }
};

struct ReferenceFeatures {
  std::vector<std::shared_ptr<ReferenceFeature>> slots;
  std::shared_ptr<const EncoderPrefix> prior;
  std::shared_ptr<EncoderPrefix> capture;
  std::size_t common{};
  int skipped{};
};

struct DiffusionContext {
  Matrix prefix;
  Matrix rope;
  std::vector<int> limits;
  std::array<Matrix, 32> keys, values;
  // Leading condition rows taken from `base`'s caches instead of `prefix`.
  // Block-causal rows never see later tokens, so a prefix that is identical
  // in both prompts (the reference images before the prompt text) has
  // identical K/V for the negative pass. `rope` and `limits` cover only the
  // own rows; limits count keys in the full sequence.
  const DiffusionContext* base{nullptr};
  int shared_rows{0};
  // Image rows can attend across a K/V chunk boundary. Reuse must check
  // the complete image even if the skipped tiles stop before its end.
  std::vector<int> image_ends;
  bool keep_heads{false};
  // Prefill already filled keys/values; every step then runs target rows.
  bool prefilled{false};

  std::size_t Bytes() const {
    auto bytes = prefix.allocation_bytes + rope.allocation_bytes;
    for (std::size_t i = 0; i < keys.size(); ++i)
      bytes += keys[i].allocation_bytes + values[i].allocation_bytes;
    return bytes;
  }
};

struct FigureKey {
  ReferenceList images;
  int width, height, steps;
  ext::ImageBackground background;
  bool operator==(const FigureKey&) const = default;

  std::size_t Match(const FigureKey& other) const {
    if (width != other.width || height != other.height ||
        steps != other.steps || background != other.background)
      return 0;
    return 2 * CommonImages(images, other.images) + (images == other.images);
  }
};

struct PromptState {
  std::string text;
  DiffusionContext context;
};

// Alternative prompts own only their tails and reference this stable anchor.
struct Figure {
  PromptState primary;
  std::list<PromptState> alternatives;

  const DiffusionContext* Find(const std::string& text) {
    if (primary.text == text)
      return &primary.context;
    for (auto it = alternatives.begin(); it != alternatives.end(); ++it) {
      if (it->text == text) {
        alternatives.splice(alternatives.begin(), alternatives, it);
        return &it->context;
      }
    }
    return nullptr;
  }

  std::size_t Bytes() const {
    auto bytes = primary.context.Bytes();
    for (const auto& entry : alternatives)
      bytes += entry.context.Bytes();
    return bytes;
  }
};

inline constexpr std::uint64_t kHostReserveBytes = 3ULL << 30;
inline constexpr std::uint64_t kMinimumFreeBytes = 512ULL << 20;
inline constexpr std::uint64_t kEditHeadroom = 12ULL << 30;

inline std::uint64_t EditAvailable(const DeviceMemory& memory) {
  // On Linux the HIP budget can exceed remaining shared system RAM.
  const auto device = memory.Available(kHostReserveBytes);
  if (!memory.host_available)
    return device;
  return std::min(device, memory.host_available > kHostReserveBytes
                              ? memory.host_available - kHostReserveBytes
                              : std::uint64_t{0});
}

// Only the opt-in single-user runner retains intermediate features. All
// three levels belong to one model and are cleared before changing adapters.
struct EditCache {
  FigureLru<ReferenceKey, ReferenceFeature, 4> inputs;
  FigureLru<ReferenceList, EncoderPrefix, 4> encoders;
  FigureLru<FigureKey, Figure, 24> figures;

  std::size_t Bytes() const {
    return inputs.Bytes() + encoders.Bytes() + figures.Bytes();
  }

  void Trim(std::size_t target) {
    // Drop expensive combinations first; independent slots are cheapest
    // to keep and still useful when their position in a request changes.
    auto trim = [&](auto& lru) {
      const auto bytes = Bytes();
      if (bytes > target) {
        auto n = lru.Bytes();
        lru.Trim(n - std::min(n, bytes - target));
      }
    };
    trim(figures);
    trim(encoders);
    trim(inputs);
  }

  template<class Pool, class Query = decltype(&QueryDeviceMemory)>
  bool MakeRoom(Pool& rt, std::uint64_t need = kEditHeadroom,
                Query query = QueryDeviceMemory) {
    for (;;) {
      const auto memory = query();
      if (!memory.hip_valid || !memory.host_available) {
        Trim(0);
        rt.Trim();
        return false;
      }
      const auto available = EditAvailable(memory);
      if (available >= need)
        return true;
      if (!rt.CachedBytes()) {
        const auto bytes = Bytes();
        if (!bytes)
          return false;
        Trim(bytes - std::min<std::uint64_t>(bytes, need - available));
      }
      // Dropping the last handle returns blocks to the scratch pool first.
      rt.Trim();
    }
  }

  template<class Pool, class Query = decltype(&QueryDeviceMemory)>
  DeviceMemory StepMemory(Pool& rt, ReferenceFeatures& pending, bool& eligible,
                          Query query = QueryDeviceMemory) {
    auto memory = query();
    if (EditAvailable(memory) >= kMinimumFreeBytes)
      return memory;
    MakeRoom(rt, kMinimumFreeBytes, query);
    memory = query();
    if (eligible && EditAvailable(memory) < kMinimumFreeBytes) {
      // The input and encoder handles are now only for publication. The
      // current diffusion context and any anchor it needs remain pinned.
      eligible = false;
      pending = {};
      rt.Trim();
      memory = query();
    }
    return memory;
  }

  template<class Emit>
  void Report(Emit emit) const {
    // After commit, even an allocation failure formatting diagnostics must
    // not turn a successfully decoded image into a failed request.
    try {
      emit(inputs.Bytes() >> 20, encoders.Bytes() >> 20, figures.Bytes() >> 20);
    } catch (const std::bad_alloc&) {
      std::fputs("[image] event=edit_cache metrics_unavailable=bad_alloc\n",
                 stderr);
    }
  }

  template<class Pool, class Query = decltype(&QueryDeviceMemory)>
  bool CanPublish(Pool& rt, bool hit, Query query = QueryDeviceMemory) {
    // Decode can consume headroom even if no new entry is needed.
    return MakeRoom(rt, kEditHeadroom, query) && !hit;
  }

  std::size_t Load(const ReferenceList& keys, ReferenceFeatures& features) {
    std::size_t hits = 0;
    for (const auto& key : keys) {
      auto value = inputs.Find(key);
      if (value) {
        ++hits;
      } else {
        // A duplicate slot may be new in this request, not yet published.
        const auto first =
            std::find(keys.begin(), keys.end(), key) - keys.begin();
        value = std::size_t(first) < features.slots.size()
                    ? features.slots[first]
                    : std::make_shared<ReferenceFeature>();
      }
      features.slots.push_back(std::move(value));
    }
    features.prior = encoders.Best([&](const ReferenceList& old) {
      return 2 * CommonImages(old, keys) + (old == keys);
    });
    if (features.prior)
      features.common = CommonImages(encoders.FrontKey(), keys);
    if (!features.prior || encoders.FrontKey() != keys)
      features.capture = std::make_shared<EncoderPrefix>();
    return hits;
  }

  template<class BeforeCommit>
  void Publish(const FigureKey& key, const ReferenceFeatures& features,
               const std::string& text, std::shared_ptr<Figure> figure,
               std::optional<DiffusionContext>&& context,
               BeforeCommit before_commit) {
    // Stage only new list nodes and handles, never duplicate GPU buffers.
    // In particular, don't mutate a live anchor until every allocation and
    // the last cancellation check have succeeded.
    EditCache pending;
    std::list<PromptState> tail;
    for (std::size_t i = 0; i < features.slots.size(); ++i)
      pending.inputs.Put(key.images[i], features.slots[i]);
    if (features.capture)
      pending.encoders.Put(key.images, features.capture);
    if (context) {
      if (context->base) {
        tail.push_front({text, std::move(*context)});
      } else {
        figure = std::make_shared<Figure>();
        figure->primary = {text, std::move(*context)};
      }
      pending.figures.Put(key, figure);
    }
    before_commit();
    if (!tail.empty()) {
      auto& alternatives = figure->alternatives;
      alternatives.splice(alternatives.begin(), tail);
      while (alternatives.size() > 8 ||
             (figure->Bytes() > figures.budget && !alternatives.empty()))
        alternatives.pop_back();
    }
    inputs.Commit(pending.inputs);
    encoders.Commit(pending.encoders);
    figures.Commit(pending.figures);
  }
};

}  // namespace gufo::models::qwen_image_21::hip
#endif
