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

TEST(TEST_CATEGORY, view_cache_line_aligned) {
  using View = Kokkos::View<int**, TEST_EXECSPACE>;
  TEST_EXECSPACE exec;
  auto props = Kokkos::view_alloc(exec, Kokkos::CacheLineAligned, "aligned");
  View view(props, 7, 11);
  const auto alignment = Kokkos::Impl::cache_line_alignment();
  EXPECT_EQ(reinterpret_cast<uintptr_t>(view.data()) % alignment, 0u);
  EXPECT_EQ(view.data_handle().get_record()->data(), view.data());
  EXPECT_EQ(view.span(), 77u);
  auto row  = Kokkos::subview(view, 1, Kokkos::ALL);
  view      = View{};
  auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, row);
  for (int i = 0; i < 11; ++i) EXPECT_EQ(host(i), 0);
  View empty(props, 0, 11);
  EXPECT_EQ(empty.size(), 0u);
}

TEST(TEST_CATEGORY, cache_line_aligned_view_element_lifetime) {
  struct Element {
    Element* constructed_at = this;
    int* destroyed          = nullptr;
    ~Element() {
      if (destroyed) ++*destroyed;
    }
  };
  int destroyed = 0;
  {
    Kokkos::View<Element*, Kokkos::HostSpace> view(
        Kokkos::view_alloc(Kokkos::CacheLineAligned, Kokkos::SequentialHostInit,
                           "element lifetime"),
        5);
    for (int i = 0; i < 5; ++i) {
      EXPECT_EQ(view(i).constructed_at, &view(i));
      view(i).destroyed = &destroyed;
    }
  }
  EXPECT_EQ(destroyed, 5);
}
