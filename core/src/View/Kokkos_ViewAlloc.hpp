// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#include <Kokkos_Macros.hpp>
static_assert(false,
              "Including non-public Kokkos header files is not allowed.");
#endif

#ifndef KOKKOS_VIEW_ALLOC_HPP
#define KOKKOS_VIEW_ALLOC_HPP

#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <string>
#include <optional>

#include <impl/Kokkos_Tools.hpp>
#include <Kokkos_Core_fwd.hpp>
#include <Kokkos_MemoryTraits.hpp>
#include <Kokkos_ExecPolicy.hpp>
#include <impl/Kokkos_ZeroMemset_fwd.hpp>

namespace Kokkos::Impl {

template <class DeviceType, class ValueType>
struct ViewValueFunctor {
  using ExecSpace = typename DeviceType::execution_space;

  struct DestroyTag {};
  struct ConstructTag {};

  ExecSpace space;
  ValueType* ptr;
  size_t n;
  std::string name;
  bool default_exec_space;

  template <class SameValueType = ValueType>
  KOKKOS_FUNCTION
      std::enable_if_t<std::is_default_constructible_v<SameValueType>>
      operator()(ConstructTag, const size_t i) const {
    new (ptr + i) ValueType();
  }

  KOKKOS_FUNCTION void operator()(DestroyTag, const size_t i) const {
    // When instantiating a View on host execution space with a host only
    // destructor the workaround for CUDA device symbol instantiation tries to
    // still compile a destruction kernel for the device, and issues a warning
    // for host from host-device
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr (std::is_same_v<ExecSpace, Cuda>) {
      KOKKOS_IF_ON_DEVICE(((ptr + i)->~ValueType();))
    } else {
      KOKKOS_IF_ON_HOST(((ptr + i)->~ValueType();))
    }
#else
    (ptr + i)->~ValueType();
#endif
  }

  ViewValueFunctor() = default;

  ViewValueFunctor(ExecSpace const& arg_space, ValueType* const arg_ptr,
                   size_t const arg_n, std::string arg_name)
      : space(arg_space),
        ptr(arg_ptr),
        n(arg_n),
        name(std::move(arg_name)),
        default_exec_space(false) {
    functor_instantiate_workaround();
  }

  ViewValueFunctor(ValueType* const arg_ptr, size_t const arg_n,
                   std::string arg_name)
      : space(ExecSpace{}),
        ptr(arg_ptr),
        n(arg_n),
        name(std::move(arg_name)),
        default_exec_space(true) {
    functor_instantiate_workaround();
  }

  template <typename Tag>
  void parallel_for_implementation() {
    // Use a 64-bit index range: allocations can exceed what the execution
    // space default index_type (e.g. 32-bit on CUDA/HIP) can represent.
    using PolicyType =
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<size_t>, Tag>;
    PolicyType policy(space, size_t(0), n);
    uint64_t kpID = 0;
    if (Kokkos::Profiling::profileLibraryLoaded()) {
      const std::string functor_name =
          (std::is_same_v<Tag, DestroyTag>
               ? "Kokkos::View::destruction [" + name + "]"
               : "Kokkos::View::initialization [" + name + "]");
      Kokkos::Profiling::beginParallelFor(
          functor_name, Kokkos::Profiling::Experimental::device_id(space),
          &kpID);
    }

#ifdef KOKKOS_ENABLE_CUDA
    if constexpr (std::is_same<ExecSpace, Kokkos::Cuda>::value) {
      Kokkos::Impl::cuda_prefetch_pointer(space.cuda_stream(), ptr,
                                          sizeof(ValueType) * n, true);
    }
#endif
    const Kokkos::Impl::ParallelFor<ViewValueFunctor, PolicyType> closure(
        *this, policy);
    closure.execute();
    if (Kokkos::Profiling::profileLibraryLoaded()) {
      Kokkos::Profiling::endParallelFor(kpID);
    }
    if (default_exec_space || std::is_same_v<Tag, DestroyTag>) {
      space.fence(std::is_same_v<Tag, DestroyTag>
                      ? "Kokkos::View::destruction before deallocate"
                      : "Kokkos::View::initialization");
    }
  }

  // Shortcut for zero initialization
  void zero_memset_implementation() {
    uint64_t kpID = 0;
    if (Kokkos::Profiling::profileLibraryLoaded()) {
      // We are not really using parallel_for here but using beginParallelFor
      // instead of begin_parallel_for (and adding "via memset") is the best
      // we can do to indicate that this is not supposed to be tunable (and
      // doesn't really execute a parallel_for).
      Kokkos::Profiling::beginParallelFor(
          "Kokkos::View::initialization [" + name + "] via memset",
          Kokkos::Profiling::Experimental::device_id(space), &kpID);
    }

    (void)ZeroMemset(space, ptr, n * sizeof(ValueType));

    if (Kokkos::Profiling::profileLibraryLoaded()) {
      Kokkos::Profiling::endParallelFor(kpID);
    }
    if (default_exec_space) {
      space.fence("Kokkos::View::initialization via memset");
    }
  }

  void construct_shared_allocation() {
    if constexpr (std::is_trivially_default_constructible_v<ValueType>) {
      // value-initialization is equivalent to filling with zeros
      zero_memset_implementation();
    } else {
      parallel_for_implementation<ConstructTag>();
    }
  }

  void destroy_shared_allocation() {
    if constexpr (std::is_trivially_destructible_v<ValueType>) {
      // do nothing, don't bother calling the destructor
    } else {
      parallel_for_implementation<DestroyTag>();
    }
  }

  // This function is to ensure that the functor with DestroyTag is instantiated
  // This is a workaround to avoid "cudaErrorInvalidDeviceFunction" error later
  // when the function is queried with cudaFuncGetAttributes
  void functor_instantiate_workaround() {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || \
    defined(KOKKOS_ENABLE_SYCL)
    if (false) {
      parallel_for_implementation<DestroyTag>();
    }
#endif
  }
};

template <class DeviceType, class ValueType>
struct ViewValueFunctorSequentialHostInit {
  using ExecSpace = typename DeviceType::execution_space;
  using MemSpace  = typename DeviceType::memory_space;
  static_assert(SpaceAccessibility<HostSpace, MemSpace>::accessible);

  ValueType* ptr;
  size_t n;

  ViewValueFunctorSequentialHostInit() = default;

  ViewValueFunctorSequentialHostInit(ExecSpace const& /*arg_space*/,
                                     ValueType* const arg_ptr,
                                     size_t const arg_n,
                                     std::string /*arg_name*/)
      : ptr(arg_ptr), n(arg_n) {}

  ViewValueFunctorSequentialHostInit(ValueType* const arg_ptr,
                                     size_t const arg_n,
                                     std::string /*arg_name*/)
      : ptr(arg_ptr), n(arg_n) {}

  void construct_shared_allocation() {
    if constexpr (std::is_trivially_default_constructible_v<ValueType>) {
      // value-initialization is equivalent to filling with zeros
      std::memset(static_cast<void*>(ptr), 0, n * sizeof(ValueType));
    } else {
      size_t constructed = 0;
      try {
        for (; constructed < n; ++constructed) {
          new (ptr + constructed) ValueType();
        }
      } catch (...) {
        if constexpr (!std::is_trivially_destructible_v<ValueType>) {
          while (constructed > 0) (ptr + --constructed)->~ValueType();
        }
        throw;
      }
    }
  }

  void destroy_shared_allocation() {
    if constexpr (std::is_trivially_destructible_v<ValueType>) {
      // do nothing, don't bother calling the destructor
    } else {
      for (size_t i = 0; i < n; ++i) {
        (ptr + i)->~ValueType();
      }
    }
  }
};

// A backend allocator may return a base with less alignment than requested.
// Only records using that path store the original pointer for deallocation.
template <class Functor>
struct ViewValueFunctorWithRawAllocation : Functor {
  void* raw_allocation = nullptr;
};

template <class ElementType, class MemorySpace, class ExecutionSpace,
          bool Initialize, bool SequentialInit, size_t Alignment = 0>
Kokkos::Impl::SharedAllocationRecord<void, void>* make_shared_allocation_record(
    const size_t& required_span_size, std::string_view label,
    const MemorySpace& memory_space,
    const std::optional<ExecutionSpace> exec_space,
    std::bool_constant<Initialize>, std::bool_constant<SequentialInit>,
    std::integral_constant<size_t, Alignment> = {}) {
  static_assert(SpaceAccessibility<ExecutionSpace, MemorySpace>::accessible);

  // Use this for constructing and destroying the view
  using device_type  = Kokkos::Device<ExecutionSpace, MemorySpace>;
  using functor_type = std::conditional_t<
      SequentialInit,
      ViewValueFunctorSequentialHostInit<device_type, ElementType>,
      ViewValueFunctor<device_type, ElementType>>;
  using record_functor_type = std::conditional_t<
      Alignment != 0 && !std::is_same_v<MemorySpace, HostSpace>,
      ViewValueFunctorWithRawAllocation<functor_type>, functor_type>;
  using record_type =
      Kokkos::Impl::SharedAllocationRecord<MemorySpace, record_functor_type>;

  /* Force alignment of allocations on on 8 byte boundaries even for
   * element types smaller than 8 bytes */
  static constexpr std::size_t align_mask = 0x7;

  if constexpr (Alignment != 0) {
    constexpr size_t max_size = std::numeric_limits<size_t>::max();
    if (required_span_size >
        (max_size - sizeof(SharedAllocationHeader) - align_mask) /
            sizeof(ElementType))
      throw_bad_alloc(MemorySpace::name(), max_size, label);
  }

  // Calculate the total size of the memory, in bytes, and make sure it is
  // byte-aligned
  const std::size_t alloc_size =
      (required_span_size * sizeof(ElementType) + align_mask) & ~align_mask;

  auto initialize = [&](record_type& record, void* data) {
    auto* ptr = static_cast<ElementType*>(data);
    auto functor =
        exec_space ? functor_type(*exec_space, ptr, required_span_size,
                                  std::string{label})
                   : functor_type(ptr, required_span_size, std::string{label});
    if constexpr (Initialize) {
      if (alloc_size != 0) {
        static_cast<functor_type&>(record.m_destroy) = std::move(functor);
        record.m_destroy.construct_shared_allocation();
      }
    }
  };

  if constexpr (Alignment != 0) {
    constexpr size_t required_alignment =
        Alignment > alignof(ElementType) ? Alignment : alignof(ElementType);
    constexpr size_t allocation_alignment =
        required_alignment > MEMORY_ALIGNMENT ? required_alignment
                                              : MEMORY_ALIGNMENT;
    if constexpr (std::is_same_v<MemorySpace, HostSpace>) {
      return record_type::template allocate_aligned<allocation_alignment>(
          memory_space, std::string{label}, alloc_size, initialize);
    } else {
      return record_type::template allocate_overaligned<allocation_alignment>(
          memory_space, std::string{label}, alloc_size,
          exec_space ? &*exec_space : nullptr, initialize);
    }
  } else {
    auto* record = exec_space
                       ? record_type::allocate(*exec_space, memory_space,
                                               std::string{label}, alloc_size)
                       : record_type::allocate(memory_space, std::string{label},
                                               alloc_size);
    if constexpr (Initialize && SequentialInit) {
      try {
        initialize(*record, record->data());
      } catch (...) {
        // The sequential initializer already destroyed the constructed prefix.
        record->m_destroy.n = 0;
        record_type::increment(record);
        record_type::decrement(record);
        throw;
      }
    } else {
      initialize(*record, record->data());
    }
    return record;
  }
}

}  // namespace Kokkos::Impl

#endif  // KOKKOS_VIEW_ALLOC_HPP
