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

// Keep literal conversions out of template arguments. Some NVCC versions
// rewrite them as invalid casts when emitting the host C++.
constexpr std::size_t native_alignment = 64;
constexpr std::size_t host_alignment   = 512;
constexpr Kokkos::Alignment<native_alignment> native_alignment_property{};
constexpr Kokkos::Alignment<host_alignment> host_alignment_property{};

template <class View>
struct WriteAlignedView {
  View view;
  int offset;

  KOKKOS_FUNCTION void operator()(int i) const { view(i) = i + offset; }
};

}  // namespace

TEST(TEST_CATEGORY, view_managed_explicit_memory_alignment) {
  using View    = Kokkos::View<int*, Kokkos::HostSpace>;
  auto property = host_alignment_property;
  View view(Kokkos::view_alloc(Kokkos::DefaultHostExecutionSpace{},
                               "explicitly aligned owner", property),
            7);
  Kokkos::fence();
  auto is_aligned = [](const auto& v) {
    return reinterpret_cast<std::uintptr_t>(v.data()) % host_alignment == 0;
  };
  EXPECT_TRUE(is_aligned(view));
  EXPECT_EQ(view.span(), 7u);
  EXPECT_EQ(view.label(), "explicitly aligned owner");
  EXPECT_EQ(view(1), 0);

  Kokkos::deep_copy(view, 4);
  Kokkos::resize(Kokkos::view_alloc(property), view, 12);
  EXPECT_TRUE(is_aligned(view));
  EXPECT_EQ(view(1), 4);

  auto mirror = Kokkos::create_mirror(Kokkos::view_alloc(property), view);
  static_assert(std::is_same_v<decltype(mirror), View::host_mirror_type>);
  EXPECT_TRUE(is_aligned(mirror));
  EXPECT_NE(mirror.data(), view.data());
  Kokkos::realloc(Kokkos::view_alloc(property), mirror, 16);
  EXPECT_TRUE(is_aligned(mirror));
  EXPECT_EQ(mirror.extent(0), 16u);

  View::const_type read_only = view;
  auto slice                 = Kokkos::subview(read_only, Kokkos::pair{1, 5});
  static_assert(!decltype(slice)::memory_traits::is_aligned);
  static_assert(!decltype(slice)::memory_traits::is_unmanaged);
  EXPECT_EQ(slice.data(), view.data() + 1);
  view      = View{};
  read_only = View::const_type{};
  EXPECT_EQ(slice.use_count(), 1);
  EXPECT_EQ(slice(0), 4);

  View native(Kokkos::view_alloc("native alignment", native_alignment_property),
              1);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(native.data()) % native_alignment,
            0u);

  View empty(Kokkos::view_alloc("empty aligned owner", property), 0);
  EXPECT_TRUE(is_aligned(empty));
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
  using View       = Kokkos::View<Value*, Kokkos::HostSpace>;
  int destructions = 0;
  {
    View view(Kokkos::view_alloc(Kokkos::SequentialHostInit, "aligned values",
                                 host_alignment_property),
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
    using View = Kokkos::View<Value*, Kokkos::HostSpace>;
    auto props =
        Kokkos::view_alloc(Kokkos::SequentialHostInit, "aligned values",
                           Kokkos::Alignment<Alignment>{});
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

  test(std::integral_constant<std::size_t, native_alignment>{});
  test(std::integral_constant<std::size_t, host_alignment>{});
}

TEST(TEST_CATEGORY, view_explicit_alignment_on_execution_space) {
  constexpr std::size_t alignment = 4096;
  using View                      = Kokkos::View<int*, TEST_EXECSPACE>;
  TEST_EXECSPACE exec;
  View view(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                               "backend aligned view",
                               Kokkos::Alignment<alignment>{}),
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

  View empty(Kokkos::view_alloc("empty backend aligned view",
                                Kokkos::Alignment<alignment>{}),
             0);
  EXPECT_EQ(empty.size(), 0u);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(empty.data()) % alignment, 0u);
}
