// One ordered TP4 stream per handle. The two rings are AFTER the existing six
// tagwire channels. Neither the handle ABI nor the Loom/Twin offsets change.
namespace neon {
using tagwire::U64;
constexpr int Threads = 64;
constexpr int Width = 224 * 256 / 8 / 2;  // uint4 per owner, 56 full CTAs
constexpr int Words = 8192 / 4;           // graph small AG, 32 CTAs at most
struct alignas(256) Device {
  U64 take[2][3*Width], give[2][3*Width];
  U64 local[2][Words], forwarded[2][Words];
  unsigned ar_epoch[Width/Threads], ag_epoch[Words/Threads];
};
struct alignas(256) Host {
  U64 data[2][2*Width + 2*(Width/32)];
  U64 direct[2][Words];
};
static_assert(Width == 56*Threads && Words == 32*Threads);
} // namespace neon
