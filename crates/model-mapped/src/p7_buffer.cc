// Allocate directly from MLX, including Metal shared storage in GPU builds.
#include "mlx/c/private/array.h"

namespace {
struct Storage {
  explicit Storage(size_t bytes) : buffer(mlx::core::allocator::malloc(bytes)) {}
  ~Storage() { mlx::core::allocator::free(buffer); }

  mlx::core::allocator::Buffer buffer;
};
}  // namespace

extern "C" mlx_array resut_p7_buffer(const int* shape, size_t rank, size_t bytes,
                                     bool bf16, void** destination) noexcept {
  using namespace mlx::core;
  try {
    auto storage = std::make_shared<Storage>(bytes);
    if (!storage->buffer.ptr()) {
      return {nullptr};
    }
    void* data = storage->buffer.raw_ptr();
    if (!data) {
      return {nullptr};
    }
    auto handle = mlx_array_new_(
        array(storage->buffer, Shape(shape, shape + rank),
              bf16 ? bfloat16 : float32,
              [storage](allocator::Buffer) { (void)storage; }));
    *destination = data;
    return handle;
  } catch (...) {
    return {nullptr};
  }
}
