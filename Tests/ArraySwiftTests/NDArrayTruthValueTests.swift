//
//  NDArrayTruthValueTests.swift
//  ArraySwiftTests
//
//  Tests for logical operations, all, any, isnan and its kind: their dtype, and what
//  counts as true. Every expected value is what NumPy 2.5.5 gives for the call beside it.
//

import XCTest
@testable import ArraySwift

final class NDArrayTruthValueTests: XCTestCase {

    // MARK: - Logical operations

    func testLogicalOperationsGiveTruthValuesForEveryDtype() throws {
        for a in try zerosOfEveryDtype([2, 1]) {
            for b in try zerosOfEveryDtype([3]) {
                for result in try [a.logicalAnd(b), a.logicalOr(b), a.logicalXor(b)] {
                    assertSame(
                        result, .bools([0, 0, 0, 0, 0, 0], [2, 3]), "\(a.dtype) \(b.dtype)")
                }
            }
            if a.dtype != .date { assertSame(try a.logicalNot(), .bools([1, 1], [2, 1])) }
        }
        // np.logical_not(np.array(0.)), np.logical_not(np.zeros(0))
        assertSame(try NDArray.reals([0], []).logicalNot(), .bools([1], []))
        assertSame(try NDArray.reals([]).logicalNot(), .bools([]))
    }

    /// Everything but zero is true, also `NaN`, and a complex number with either part.
    func testTruthOfNumbers() throws {
        let nan = Double.nan
        // np.logical_and(np.array([[1j], [0]]), np.array([1., 0., nan]))
        assertSame(
            try NDArray.complexes([0, 0], [1, 0], [2, 1]).logicalAnd(.reals([1, 0, nan])),
            .bools([1, 0, 1, 0, 0, 0], [2, 3]))
        // np.logical_or(np.array([-2**63, 0]), np.array([0j, 1j]))
        assertSame(
            try NDArray.ints([.min, 0]).logicalOr(.complexes([0, 0], [0, 1])), .bools([1, 1]))
        // np.logical_xor(np.array([True, False]), np.array([5, 5]))
        assertSame(try NDArray.bools([1, 0]).logicalXor(.ints([5, 5])), .bools([0, 1]))
        // np.logical_xor(np.array([nan, 0.]), np.array([0., -0.]))
        assertSame(try NDArray.reals([nan, 0]).logicalXor(.reals([0, -0.0])), .bools([1, 0]))
        // np.logical_not(np.array([0j, 1j]))
        assertSame(try NDArray.complexes([0, 0], [0, 1]).logicalNot(), .bools([1, 0]))
        // np.logical_and(np.array([0, 5], "M8[s]"), np.array([1, 1]))
        assertSame(try NDArray.dates([0, 5]).logicalAnd(.ints([1, 1])), .bools([0, 1]))
    }

    // MARK: - all and any

    func testAllAndAnyOfTheWholeArray() {
        let nan = Double.nan
        let cases: [(NDArray, Bool, Bool)] = [
            // a.all(), a.any()
            (.complexes([0, 1], [1, 0]), true, true), (.complexes([0, 0], [0, 1]), false, true),
            (.complexes([0, 0], [0, 0]), false, false), (.reals([nan, 0]), false, true),
            (.reals([-0.0, 0]), false, false), (.ints([.min, 1]), true, true),
            (.ints([0, 5]), false, true), (.bools([1, 1]), true, true),
            (.bools([0, 0]), false, false), (.dates([100, 50]), true, true),
            (.dates([0, 0]), false, false), (.reals([]), true, false),
            (.complexes([], []), true, false), (.bools([1], []), true, true),
        ]
        for (a, all, any) in cases {
            XCTAssertEqual(a.all(), all, "\(a.storage)")
            XCTAssertEqual(a.any(), any, "\(a.storage)")
        }
    }

    func testAllAndAnyAlongAnAxis() throws {
        let nan = Double.nan
        // Each array with a.all(axis=0), a.all(axis=1), a.any(axis=0), a.any(axis=1)
        let cases: [(NDArray, [[UInt8]])] = [
            (
                .complexes([0, 0, 1, 0, 0, nan], [0, 1, 0, 0, 0, 0], [2, 3]),
                [[0, 0, 1], [0, 0], [0, 1, 1], [1, 1]]
            ),
            (.ints([.min, 0, 1, 1], [2, 2]), [[1, 0], [0, 1], [1, 1], [1, 1]]),
            (.reals([0, nan, -0.0, 0], [2, 2]), [[0, 0], [0, 0], [0, 1], [1, 0]]),
            (.bools([1, 0, 1, 1], [2, 2]), [[1, 0], [0, 1], [1, 1], [1, 1]]),
            (.dates([0, 5, 7, 8], [2, 2]), [[0, 1], [0, 1], [1, 1], [1, 1]]),
            (.reals([], [0, 3]), [[1, 1, 1], [], [0, 0, 0], []]),
        ]
        for (a, expected) in cases {
            assertSame(try a.all(axis: 0), .bools(expected[0]), "\(a.storage)")
            assertSame(try a.all(axis: -1), .bools(expected[1]), "\(a.storage)")
            assertSame(try a.any(axis: 0), .bools(expected[2]), "\(a.storage)")
            assertSame(try a.any(axis: 1), .bools(expected[3]), "\(a.storage)")
        }
    }

    // MARK: - NaN and infinity

    func testComplexNumbersAreNaNOrInfiniteIfEitherPartIs() {
        let (nan, inf) = (Double.nan, Double.infinity)
        let z = NDArray.complexes([nan, 0, inf, 0, inf, 1], [0, nan, 0, -inf, nan, 2])
        // np.isnan(z), np.isinf(z), np.isfinite(z)
        assertSame(z.isnan(), .bools([1, 1, 0, 0, 1, 0]))
        assertSame(z.isinf(), .bools([0, 0, 1, 1, 1, 0]))
        assertSame(z.isfinite(), .bools([0, 0, 0, 0, 0, 1]))
    }

    func testIntegersAndDatesWithNaNAndInfinity() {
        // np.isnan(np.array([2**63-1, 0])), and so on
        for a in [NDArray.ints([.max, 0]), .bools([1, 0]), .dates([5, 0])] {
            assertSame(a.isnan(), .bools([0, 0]))
            assertSame(a.isinf(), .bools([0, 0]))
            assertSame(a.isfinite(), .bools([1, 1]))
        }
        // The same for np.array(["NaT", 5], "M8[s]")
        let dates = NDArray.dates([.nan, 5])
        assertSame(dates.isnan(), .bools([1, 0]))
        assertSame(dates.isinf(), .bools([0, 0]))
        assertSame(dates.isfinite(), .bools([0, 1]))
    }
}
