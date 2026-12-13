// Keep Bight's immediate and delayed single-layer paths on the same warp body.
template<bool Next>
__global__ void publish(Bank* bank, Cache live, const int* path, const int* count, Metadata m) {
  publish_depth<Next>(bank, live, path, count, m);
}

// Launch parameters, not device globals. Only the persistent storage bindings
// are packed. Slot maps and the accepted prefix are read on the current stream.
struct Binding { Bank* bank; Cache live; };
struct Bindings { Binding layer[10]; };
static_assert(sizeof(Binding)==80 && sizeof(Bindings)==800);

__global__ void publish10(const __grid_constant__ Bindings bindings,
                          const int* path, const int* count) {
  const Binding& b=bindings.layer[blockIdx.y];
  publish_depth<false>(b.bank, b.live, path, count, Metadata{});
}
