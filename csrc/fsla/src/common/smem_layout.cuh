// THE SHARED-MEMORY LAYOUT (docs/rules/kernels/facts-in-template.md): a kernel's shared memory declared once, as named tiles
// sized from the card's budget at compile time, so that a kernel states no size of its own.
#pragma once

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "common/hardware.cuh"

namespace fsla {

//: A TILE OF EXACTLY `COUNT` elements of `T`, named by the type `Tag`
template <class Name, class T, int COUNT>
struct Fixed {
  using Tag = Name;
  using Type = T;
  static constexpr std::int64_t kLeast = COUNT;
  //: FIXED by the tile's kind: no part of what the budget leaves
  static constexpr std::int64_t kWeight = 0;
};

//: A TILE OF ONE `T`
template <class Name, class T>
struct One {
  using Tag = Name;
  using Type = T;
  //: FIXED by the tile's kind: one element
  static constexpr std::int64_t kLeast = 1;
  //: FIXED by the tile's kind: no part of what the budget leaves
  static constexpr std::int64_t kWeight = 0;
};

//: A TILE OF WHAT THE BUDGET LEAVES, one part of it: its elements are addressed at run time -- see docs/rules/kernels/facts-in-template.md
template <class Name, class T>
struct Rest {
  using Tag = Name;
  using Type = T;
  //: FIXED by the tile's kind: no least
  static constexpr std::int64_t kLeast = 0;
  //: FIXED by the tile's kind: one part of what the budget leaves
  static constexpr std::int64_t kWeight = 1;
};

//: A TILE OF AT LEAST `LEAST` elements of `T`, and `WEIGHT` parts of what the budget leaves -- see docs/rules/kernels/facts-in-template.md
template <class Name, class T, int LEAST, int WEIGHT>
struct Share {
  using Tag = Name;
  using Type = T;
  static constexpr std::int64_t kLeast = LEAST;
  static constexpr std::int64_t kWeight = WEIGHT;
};

//: A TILE OF EXACTLY `COUNT` elements of `T` whose first is on an `ALIGN`-byte boundary -- see docs/rules/kernels/facts-in-template.md
template <class Name, class T, int COUNT, int ALIGN>
struct Aligned {
  using Tag = Name;
  using Type = T;
  static constexpr std::int64_t kLeast = COUNT;
  //: FIXED by the tile's kind: no part of what the budget leaves
  static constexpr std::int64_t kWeight = 0;
  static constexpr std::int64_t kAlign = ALIGN;
};

//: the boundary a tile asks for past the layout's own, 0 where its kind asks for none
template <class Tile, class = void>
struct TileAlign {
  //: FIXED by the tile's kind: no boundary of its own
  static constexpr std::int64_t kValue = 0;
};

template <class Tile>
struct TileAlign<Tile, std::void_t<decltype(Tile::kAlign)>> {
  static constexpr std::int64_t kValue = Tile::kAlign;
};

//: A CTA'S SHARED MEMORY on the build `Bt`, `CTAS` CTAs sharing an SM -- see docs/rules/kernels/facts-in-template.md
template <class Bt, int CTAS, class... Tiles>
struct SmemLayout {
  static constexpr int kTiles = static_cast<int>(sizeof...(Tiles));
  //: FIXED by the widest load a tile is read with: a tile starts on a 16-byte boundary
  static constexpr std::int64_t kAlign = 16;

  //: one CTA's budget: the SM's shared memory over the CTAs that share it, less what the card keeps of each CTA's
  static constexpr std::int64_t kKept =
      Bt::kTraits.caps.smem_per_sm - Bt::kTraits.caps.smem_per_cta_optin;
  static constexpr std::int64_t kBudget = Bt::kTraits.caps.smem_per_sm / CTAS - kKept;

  template <class Tile>
  static constexpr std::int64_t kElement = static_cast<std::int64_t>(sizeof(typename Tile::Type));

  //: a tile on its own boundary holds that many bytes more, and starts at the first boundary in them
  template <class Tile>
  static constexpr std::int64_t kSlack = TileAlign<Tile>::kValue;

  template <class Tile>
  static constexpr std::int64_t kLeastBytes =
      (Tile::kLeast * kElement<Tile> + kSlack<Tile> + kAlign - 1) & ~(kAlign - 1);

  template <class Tile>
  static constexpr std::int64_t kReservedLeast = Tile::kWeight == 0 ? 0 : kLeastBytes<Tile>;

  static constexpr std::int64_t kLeast = (std::int64_t{0} + ... + kLeastBytes<Tiles>);
  static constexpr std::int64_t kWeights = (std::int64_t{0} + ... + Tiles::kWeight);
  static_assert(kLeast <= kBudget, "SmemLayout: the least sizes do not fit this card");

  //: what the budget leaves, dealt to the shares by weight in whole aligned bytes
  static constexpr std::int64_t kSpare = kBudget - kLeast;

  template <class Tile>
  static constexpr std::int64_t kExtraBytes =
      Tile::kWeight == 0
          ? 0
          : (kSpare * Tile::kWeight / (kWeights == 0 ? 1 : kWeights)) & ~(kAlign - 1);

  template <class Tile>
  static constexpr std::int64_t kTileBytes = kLeastBytes<Tile> + kExtraBytes<Tile>;

  template <class Tile>
  static constexpr std::int64_t kTileCount = Tile::kLeast + kExtraBytes<Tile> / kElement<Tile>;

  //: A TILE WITH NO SHARE IS ITS OWN SHARED OBJECT, so the compiler knows no two overlap; a tile with a share is in what the launch reserves -- see docs/rules/kernels/facts-in-template.md
  template <class Tile>
  static constexpr std::int64_t kReservedBytes = Tile::kWeight == 0 ? 0 : kTileBytes<Tile>;

  static constexpr std::int64_t kOwnBytes =
      kLeast - (std::int64_t{0} + ... + kReservedLeast<Tiles>);

  //: the bytes the launch reserves: the shares'
  static constexpr std::int64_t kBytes = (std::int64_t{0} + ... + kReservedBytes<Tiles>);

  //: the place of the tile named `Tag` among the tiles, -1 where no tile or more than one has the name
  template <class Tag>
  static constexpr int index() {
    constexpr bool named[kTiles] = {std::is_same_v<Tag, typename Tiles::Tag>...};
    int at = -1, found = 0;
    for (int i = 0; i < kTiles; ++i) {
      if (named[i]) {
        at = i;
        ++found;
      }
    }
    return found == 1 ? at : -1;
  }

  //: `index`, where exactly one tile has the name: any other name does not compile
  template <class Tag>
  static constexpr int place() {
    static_assert(index<Tag>() >= 0, "SmemLayout: exactly one tile has this name");
    return index<Tag>();
  }

  template <class Tag>
  using Type = std::tuple_element_t<place<Tag>(), std::tuple<typename Tiles::Type...>>;

  //: the elements the tile named `Tag` holds on this card
  template <class Tag>
  static constexpr std::int64_t counted() {
    constexpr std::int64_t each[kTiles] = {kTileCount<Tiles>...};
    return each[place<Tag>()];
  }

  template <class Tag>
  static constexpr std::int64_t kCount = counted<Tag>();

  //: where a tile with a share starts in what the launch reserves
  template <class Tag>
  static constexpr std::int64_t offset() {
    constexpr std::int64_t each[kTiles] = {kReservedBytes<Tiles>...};
    std::int64_t at = 0;
    for (int i = 0; i < place<Tag>(); ++i) at += each[i];
    return at;
  }

  //: the bytes a launch reserves for a call that uses `used` elements of the tile named `Tag`, the last with a share -- see docs/rules/kernels/facts-in-template.md
  template <class Tag>
  static constexpr std::int64_t reserved_to(std::int64_t used) {
    constexpr std::int64_t each[kTiles] = {kReservedBytes<Tiles>...};
    static_assert(offset<Tag>() + each[place<Tag>()] == kBytes,
                  "SmemLayout: only the last tile with a share is reserved in part");
    const std::int64_t held = used * static_cast<std::int64_t>(sizeof(Type<Tag>));
    return offset<Tag>() + ((held + kAlign - 1) & ~(kAlign - 1));
  }

  //: what the launch reserves of the CTA's shared memory
  __device__ __forceinline__ static unsigned char* base() {
    extern __shared__ __align__(16) unsigned char fsla_shared_memory[];
    return fsla_shared_memory;
  }

  //: a tile with no share: its own shared object
  template <class Tile>
  __device__ __forceinline__ static typename Tile::Type* own() {
    if constexpr (kSlack<Tile> == 0) {
      __shared__ __align__(16) typename Tile::Type cells[Tile::kLeast];
      return cells;
    } else {
      __shared__ __align__(16) unsigned char room[kLeastBytes<Tile>];
      const std::int64_t at = static_cast<std::int64_t>(__cvta_generic_to_shared(room));
      const std::int64_t skip = (kSlack<Tile> - (at & (kSlack<Tile> - 1))) & (kSlack<Tile> - 1);
      return reinterpret_cast<typename Tile::Type*>(room + skip);
    }
  }

  template <class Tag, class Tile>
  __device__ __forceinline__ static void find(Type<Tag>*& at) {
    if constexpr (std::is_same_v<Tag, typename Tile::Tag>) {
      if constexpr (Tile::kWeight == 0) {
        at = own<Tile>();
      } else {
        at = reinterpret_cast<Type<Tag>*>(base() + offset<Tag>());
      }
    }
  }

  //: the tile named `Tag`, as its elements
  template <class Tag>
  __device__ __forceinline__ static Type<Tag>* get() {
    Type<Tag>* at = nullptr;
    (find<Tag, Tiles>(at), ...);
    return at;
  }
};

namespace smem_proof {

//: two cards that differ in shared memory alone: the layout below must fit both, and give the larger card more
struct Large {
  static constexpr ::fsla::arch::Traits kTraits = {
      {}, ::fsla::arch::Caps{.smem_per_sm = 66560, .smem_per_cta_optin = 65536}};
};

struct Small {
  static constexpr ::fsla::arch::Traits kTraits = {
      {}, ::fsla::arch::Caps{.smem_per_sm = 33280, .smem_per_cta_optin = 32256}};
};

struct Table;
struct Ring;
struct Panel;

using RingTile = Share<Ring, std::int64_t, 2, 3>;

template <class Bt, int CTAS>
using Proof = SmemLayout<Bt, CTAS, Fixed<Table, std::int32_t, 100>, RingTile,
                         Share<Panel, std::int16_t, 8, 1>>;

using L = Proof<Large, 1>;
using S = Proof<Small, 1>;
static_assert(L::kBytes + L::kOwnBytes <= L::kBudget, "a layout fits the larger card");
static_assert(S::kBytes + S::kOwnBytes <= S::kBudget, "a layout fits the smaller card");
static_assert(L::kCount<Table> == 100 && S::kCount<Table> == 100, "a fixed tile is the same");
static_assert(L::kCount<Ring> > S::kCount<Ring>, "a share is larger on the larger card");
static_assert(S::kCount<Ring> > 2 && S::kCount<Panel> > 8, "a share is above its least");
static_assert(L::kBudget == 65536 && S::kBudget == 32256, "a lone CTA reserves the card's limit");
static_assert(2 * (Proof<Large, 2>::kBudget + 1024) == 66560, "two CTAs' budgets fill the SM");
static_assert(S::kOwnBytes == 400 && S::offset<Ring>() == 0, "a fixed tile is its own object");
static_assert(S::offset<Panel>() == S::kTileBytes<RingTile>, "shares follow shares");
static_assert(S::reserved_to<Panel>(9) == S::offset<Panel>() + 32, "a call reserves what it uses");
static_assert(SmemLayout<Small, 1, Aligned<Table, char, 100, 1024>>::kOwnBytes == 1136,
              "a tile on its own boundary holds the boundary's bytes more");

}  // namespace smem_proof

}  // namespace fsla
