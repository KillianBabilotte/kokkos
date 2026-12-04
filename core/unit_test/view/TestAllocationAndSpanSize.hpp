// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
import kokkos.core_impl;
#else
#include <Kokkos_Core.hpp>
#endif

#include <cstdint>
#include <stdexcept>

#include <gtest/gtest.h>

template <class ViewT, std::integral... Sizes>
void test_required_span_size_single_rank(size_t expected_size,
                                         std::string label, Sizes... sizes) {
  ViewT view(label, sizes...);
  // Lets get the required size two ways: based on mapping + accessor and using
  // the required_allocation_size
  size_t span_size = view.mapping().required_span_size();
  size_t span_size_based_bytes =
      span_size * sizeof(typename ViewT::element_type);
  ASSERT_EQ(span_size_based_bytes, expected_size);

  size_t req_allocation_size = ViewT::required_allocation_size(sizes...);
  ASSERT_EQ(req_allocation_size, expected_size);
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
  if constexpr (sizeof...(Sizes) == ViewT::rank()) {
    size_t req_allocation_size_extra =
        ViewT::required_allocation_size(sizes..., 3);
    ASSERT_EQ(req_allocation_size_extra, expected_size);
  }
#endif
}

template <class Layout>
void test_required_span_size_layout() {
  // 8 is the size of the element types we store.
  // While Foo::Bar uses float, the accessor and reference type associated
  // with Foo::Bar actually make the allocation store double!
  test_required_span_size_single_rank<
      Kokkos::View<double, Layout, TEST_EXECSPACE>>(8, "A");
  test_required_span_size_single_rank<
      Kokkos::View<double*, Layout, TEST_EXECSPACE>>(7 * 8, "A", 7);
  test_required_span_size_single_rank<
      Kokkos::View<double[7], Layout, TEST_EXECSPACE>>(7 * 8, "A", 7);
  test_required_span_size_single_rank<
      Kokkos::View<double[7], Layout, TEST_EXECSPACE>>(7 * 8, "A");
  test_required_span_size_single_rank<
      Kokkos::View<double**, Layout, TEST_EXECSPACE>>(7 * 11 * 8, "A", 7, 11);
  test_required_span_size_single_rank<
      Kokkos::View<double* [11], Layout, TEST_EXECSPACE>>(7 * 11 * 8, "A", 7,
                                                          11);
  test_required_span_size_single_rank<
      Kokkos::View<double* [11], Layout, TEST_EXECSPACE>>(7 * 11 * 8, "A", 7);
  test_required_span_size_single_rank<
      Kokkos::View<double*******, Layout, TEST_EXECSPACE>>(
      7 * 11 * 13 * 17 * 19 * 2 * 3 * 8, "A", 7, 11, 13, 17, 19, 2, 3);
  test_required_span_size_single_rank<
      Kokkos::View<double***** [2][3], Layout, TEST_EXECSPACE>>(
      7 * 11 * 13 * 17 * 19 * 2 * 3 * 8, "A", 7, 11, 13, 17, 19, 2, 3);
  test_required_span_size_single_rank<
      Kokkos::View<double***** [2][3], Layout, TEST_EXECSPACE>>(
      7 * 11 * 13 * 17 * 19 * 2 * 3 * 8, "A", 7, 11, 13, 17, 19);
}

TEST(TEST_CATEGORY, view_required_span_size) {
  test_required_span_size_layout<Kokkos::LayoutLeft>();
  test_required_span_size_layout<Kokkos::LayoutRight>();
}

namespace {

template <class View>
struct WriteAlignedView {
  View view;
  int offset;

  KOKKOS_FUNCTION void operator()(int i) const { view(i) = i + offset; }
};

using ExplicitAlignmentTraits =
    Kokkos::MemoryTraits<Kokkos::Unmanaged | Kokkos::Aligned, 128>;
using ExplicitAlignmentView =
    Kokkos::View<int*, Kokkos::HostSpace, ExplicitAlignmentTraits>;

static_assert(sizeof(ExplicitAlignmentView::data_handle_type) == sizeof(int*));
static_assert(std::is_same_v<ExplicitAlignmentView::pointer_type, int*>);
static_assert(!std::is_constructible_v<ExplicitAlignmentView,
                                       Kokkos::View<int*, Kokkos::HostSpace>>);

}  // namespace

TEST(TEST_CATEGORY, view_explicit_memory_alignment) {
  alignas(128) int values[8]{};
  ExplicitAlignmentView view(values, 8);
  EXPECT_EQ(view.data(), values);
  EXPECT_EQ(view.span(), 8u);

  using ExecutionSpace = std::conditional_t<
      std::is_same_v<typename TEST_EXECSPACE::memory_space, Kokkos::HostSpace>,
      TEST_EXECSPACE, Kokkos::DefaultHostExecutionSpace>;
  ExecutionSpace exec;
  Kokkos::parallel_for("explicit alignment", Kokkos::RangePolicy(exec, 0, 8),
                       WriteAlignedView<decltype(view)>{view, 0});
  exec.fence();

  ExplicitAlignmentView::const_type read_only = view;
  EXPECT_EQ(read_only(3), 3);
  using WeakerTraits =
      Kokkos::MemoryTraits<Kokkos::Unmanaged | Kokkos::Aligned, 64>;
  Kokkos::View<const int*, Kokkos::HostSpace, WeakerTraits> weaker = view;
  EXPECT_EQ(weaker(4), 4);
  static_assert(!std::is_constructible_v<ExplicitAlignmentView::const_type,
                                         decltype(weaker)>);

  using PlainTraits = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
  Kokkos::View<const int*, Kokkos::HostSpace, PlainTraits> plain = view;
  EXPECT_EQ(plain(2), 2);
  auto slice = Kokkos::subview(view, Kokkos::pair{1, 5});
  static_assert(!decltype(slice)::memory_traits::is_aligned);
  static_assert(decltype(slice)::memory_traits::is_unmanaged);
  EXPECT_EQ(slice.data(), values + 1);
  EXPECT_EQ(slice(0), 1);
  auto mdspan_slice = Kokkos::submdspan(view.to_mdspan(), Kokkos::pair{1, 5});
  EXPECT_EQ(mdspan_slice.data_handle(), values + 1);

  using AtomicTraits =
      Kokkos::MemoryTraits<Kokkos::Unmanaged | Kokkos::Aligned | Kokkos::Atomic,
                           128>;
  Kokkos::View<int*, Kokkos::HostSpace, AtomicTraits> atomic(values, 8);
  atomic(2) += 5;
  EXPECT_EQ(view(2), 7);
  auto atomic_slice = Kokkos::subview(atomic, Kokkos::pair{1, 5});
  static_assert(decltype(atomic_slice)::memory_traits::is_atomic);
  static_assert(!decltype(atomic_slice)::memory_traits::is_aligned);
  EXPECT_EQ(int(atomic_slice(1)), 7);

  Kokkos::deep_copy(view, 9);
  EXPECT_EQ(values[0], 9);
  EXPECT_EQ(values[7], 9);

  ExplicitAlignmentView empty(nullptr, 0);
  EXPECT_EQ(empty.data(), nullptr);
}

#if (defined(KOKKOS_ENABLE_DEBUG) ||               \
     defined(KOKKOS_ENABLE_DEBUG_BOUNDS_CHECK)) && \
    GTEST_HAS_DEATH_TEST
TEST(TEST_CATEGORY_DEATH, view_explicit_memory_alignment_rejects_bad_pointer) {
  alignas(128) int values[8]{};
  EXPECT_DEATH({ ExplicitAlignmentView view(values + 1, 7); },
               "pointer does not satisfy MemoryTraits alignment");
  ExplicitAlignmentView view(values, 8);
  EXPECT_DEATH(view.assign_data(values + 1),
               "pointer does not satisfy MemoryTraits alignment");
}
#endif

TEST(TEST_CATEGORY, view_managed_explicit_memory_alignment) {
  using Traits    = Kokkos::MemoryTraits<Kokkos::Aligned, 512>;
  using View      = Kokkos::View<int*, Kokkos::HostSpace, Traits>;
  using PlainView = Kokkos::View<int*, Kokkos::HostSpace>;
  static_assert(sizeof(View) == sizeof(PlainView));
  static_assert(!std::is_constructible_v<View, PlainView>);

  View view(Kokkos::view_alloc(Kokkos::DefaultHostExecutionSpace{},
                               "explicitly aligned owner"),
            7);
  Kokkos::fence();
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(view.data()) % Traits::alignment,
            0u);
  EXPECT_EQ(view.span(), 7u);
  EXPECT_EQ(view.label(), "explicitly aligned owner");
  EXPECT_EQ(view(1), 0);

  Kokkos::deep_copy(view, 4);
  Kokkos::resize(view, 12);
  View::const_type read_only = view;
  EXPECT_EQ(
      reinterpret_cast<std::uintptr_t>(read_only.data()) % Traits::alignment,
      0u);
  EXPECT_EQ(read_only(1), 4);

  using BorrowedTraits =
      Kokkos::MemoryTraits<Kokkos::Unmanaged | Kokkos::Aligned, 512>;
  Kokkos::View<const int*, Kokkos::HostSpace, BorrowedTraits> borrowed =
      read_only;
  EXPECT_EQ(borrowed.data(), view.data());

  auto slice = Kokkos::subview(read_only, Kokkos::pair{1, 5});
  static_assert(!decltype(slice)::memory_traits::is_aligned);
  static_assert(!decltype(slice)::memory_traits::is_unmanaged);
  EXPECT_EQ(slice.data(), view.data() + 1);
  view      = View{};
  read_only = View::const_type{};
  EXPECT_EQ(slice.use_count(), 1);
  EXPECT_EQ(slice(0), 4);

  using NativeAlignmentView =
      Kokkos::View<int*, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Aligned, 64>>;
  NativeAlignmentView native("native alignment", 1);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(native.data()) % 64u, 0u);

  View empty("empty aligned owner", 0);
  EXPECT_EQ(empty.size(), 0u);
}

TEST(TEST_CATEGORY, view_managed_explicit_alignment_element_lifetime) {
  struct Value {
    Value* initialized_at = this;
    int* destructions     = nullptr;

    Value()                        = default;
    Value(const Value&)            = delete;
    Value& operator=(const Value&) = delete;
    Value(Value&&)                 = delete;
    Value& operator=(Value&&)      = delete;

    ~Value() {
      if (destructions) ++*destructions;
    }
  };
  using View       = Kokkos::View<Value*, Kokkos::HostSpace,
                            Kokkos::MemoryTraits<Kokkos::Aligned, 512>>;
  int destructions = 0;
  {
    View view(Kokkos::view_alloc(Kokkos::SequentialHostInit, "aligned values"),
              3);
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(view(i).initialized_at, &view(i));
      view(i).destructions = &destructions;
    }
  }
  EXPECT_EQ(destructions, 3);
}

TEST(TEST_CATEGORY, view_managed_alignment_rolls_back_on_exception) {
  static int attempts;
  static int destroyed[4];
  static int destruction_count;
  static int fail_at;

  struct Value {
    int index = attempts++;
    Value() {
      if (index == fail_at) throw std::runtime_error("element construction");
    }
    Value(const Value&)            = delete;
    Value& operator=(const Value&) = delete;
    Value(Value&&)                 = delete;
    Value& operator=(Value&&)      = delete;

    ~Value() { destroyed[destruction_count++] = index; }
  };

  auto test = []<std::size_t Alignment>(
                  std::integral_constant<std::size_t, Alignment>) {
    using View = Kokkos::View<Value*, Kokkos::HostSpace,
                              Kokkos::MemoryTraits<Kokkos::Aligned, Alignment>>;
    auto props =
        Kokkos::view_alloc(Kokkos::SequentialHostInit, "aligned values");
    attempts = destruction_count = 0;
    fail_at                      = 2;
    EXPECT_THROW((View(props, 4)), std::runtime_error);
    EXPECT_EQ(attempts, 3);
    ASSERT_EQ(destruction_count, 2);
    EXPECT_EQ(destroyed[0], 1);
    EXPECT_EQ(destroyed[1], 0);

    attempts = destruction_count = 0;
    fail_at                      = -1;
    {
      View view(props, 4);
      EXPECT_EQ(reinterpret_cast<std::uintptr_t>(view.data()) % Alignment, 0u);
      EXPECT_EQ(view(3).index, 3);
    }
    EXPECT_EQ(destruction_count, 4);
  };

  test(std::integral_constant<std::size_t, 64>{});
  test(std::integral_constant<std::size_t, 512>{});
}

TEST(TEST_CATEGORY, view_explicit_alignment_on_execution_space) {
  constexpr std::size_t alignment = 4096;
  using View                      = Kokkos::View<int*, TEST_EXECSPACE,
                            Kokkos::MemoryTraits<Kokkos::Aligned, alignment>>;
  TEST_EXECSPACE exec;
  View view(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                               "backend aligned view"),
            9);
  ASSERT_EQ(reinterpret_cast<std::uintptr_t>(view.data()) % alignment, 0u);
  Kokkos::parallel_for("write backend aligned view",
                       Kokkos::RangePolicy(exec, 0, 9),
                       WriteAlignedView<decltype(view)>{view, 1});
  exec.fence();

  auto slice = Kokkos::subview(view, Kokkos::pair{1, 5});
  view       = View{};
  auto host  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, slice);
  for (int i = 0; i < 4; ++i) EXPECT_EQ(host(i), i + 2);

  View empty("empty backend aligned view", 0);
  EXPECT_EQ(empty.size(), 0u);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(empty.data()) % alignment, 0u);
}
