//
//  NDArraySortingTests.swift
//  ArraySwiftTests
//
//  Tests for argsort, the median, percentiles and quantiles along an axis. Every expected
//  value is what NumPy 2.5.5 gives for the call beside it.
//

import XCTest
@testable import ArraySwift

final class NDArraySortingTests: XCTestCase {

    private let nan = Double.nan
    private let inf = Double.infinity

    /// np.array([[[5, 1], [3, 3], [0, 9]], [[4, 2], [7, 3], [1, 8]]])
    private let cube = NDArray.ints([5, 1, 3, 3, 0, 9, 4, 2, 7, 3, 1, 8], [2, 3, 2])

    // MARK: - argsort

    func testSortingAlongTheLastAxis() throws {
        // a = np.array([[3, 1, 2], [0, 5, 4]]); np.argsort(a)
        let a = NDArray.ints([3, 1, 2, 0, 5, 4], [2, 3])
        let rows = NDArray.ints([1, 2, 0, 0, 2, 1], [2, 3])
        assertSame(a.argsort(), rows)
        assertSame(argsort(a), rows)
        assertSame(try a.argsort(axis: 1), rows)
        assertSame(try a.argsort(axis: -1), rows)
        // np.argsort(a, axis=None)
        assertSame(a.flatten().argsort(), .ints([3, 1, 2, 0, 5, 4]))
    }

    func testSortingAlongOtherAxes() throws {
        // a = np.array([[3, 1, 2], [0, 5, 4]]); np.argsort(a, axis=0)
        let a = NDArray.ints([3, 1, 2, 0, 5, 4], [2, 3])
        assertSame(try a.argsort(axis: 0), .ints([1, 0, 0, 0, 1, 1], [2, 3]))
        assertSame(try argsort(a, axis: -2), .ints([1, 0, 0, 0, 1, 1], [2, 3]))
        // np.argsort(cube, axis=axis, kind="stable")
        let positions: [[Int64]] = [
            [1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0], [2, 0, 1, 1, 0, 2, 2, 0, 0, 1, 1, 2],
            [1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1],
        ]
        for (axis, want) in positions.enumerated() {
            assertSame(try cube.argsort(axis: axis), .ints(want, [2, 3, 2]), "axis \(axis)")
        }
    }

    /// In every slice `NaN` comes last, and equal elements stay in order.
    func testSortingEveryDtypeAlongAnAxis() throws {
        // np.argsort(a, axis=axis, kind="stable") for the axes 0 and 1
        let cases: [(NDArray, [Int64], [Int64])] = [
            (.reals([nan, 1, 0, 2, nan, nan], [2, 3]), [1, 0, 0, 0, 1, 1], [2, 1, 0, 0, 1, 2]),
            (
                .ints([(1 << 53) + 1, 1 << 53, 1 << 53, .max], [2, 2]), [1, 0, 0, 1],
                [1, 0, 0, 1]
            ),
            (.bools([1, 0, 1, 0, 0, 1], [2, 3]), [1, 0, 0, 0, 1, 1], [1, 0, 2, 0, 1, 2]),
            (.dates([100, nan, 50, 1, 3, 2], [2, 3]), [1, 1, 1, 0, 0, 0], [2, 0, 1, 0, 2, 1]),
            (
                .complexes([1, 1, nan, 3, 0, nan], [2, -1, 1, 0, nan, nan], [3, 2]),
                [0, 0, 2, 1, 1, 2], [1, 0, 1, 0, 0, 1]
            ),
        ]
        for (a, columns, rows) in cases {
            assertSame(try a.argsort(axis: 0), .ints(columns, a.shape), "\(a.storage)")
            assertSame(a.argsort(), .ints(rows, a.shape), "\(a.storage)")
        }
    }

    func testSortingNothingKeepsTheShape() throws {
        for dtype in ArrayDType.allCases {
            // np.argsort(np.zeros((2, 0, 3))), and along every axis
            let empty = try NDArray.zeros([2, 0, 3], dtype: dtype)
            assertSame(empty.argsort(), .ints([], [2, 0, 3]))
            for axis in -3..<3 { assertSame(try empty.argsort(axis: axis), .ints([], [2, 0, 3])) }
        }
        // np.argsort(np.zeros((2**40, 0))): the number of rows does not matter.
        assertSame(try NDArray.zeros([1 << 40, 0]).argsort(), .ints([], [1 << 40, 0]))
        assertSame(try NDArray.zeros([0, 1 << 40]).argsort(axis: 0), .ints([], [0, 1 << 40]))
    }

    /// A single number is sorted as an array of one element.
    func testSortingASingleNumber() throws {
        // np.argsort(np.array(5)), and with axis=0 and axis=-1
        let number = NDArray.ints([5], [])
        assertSame(number.argsort(), .ints([0]))
        for axis in [0, -1] { assertSame(try number.argsort(axis: axis), .ints([0])) }
        // np.argsort(np.array(5), axis=1): "axis 1 is out of bounds for array of dimension 1"
        assertRefused(try number.argsort(axis: 1), .invalidAxis(axis: 1, ndim: 1))
    }

    // MARK: - Median

    func testMediansAlongAnAxis() throws {
        // np.median(cube, axis=axis)
        assertSame(try cube.median(axis: 0), .reals([4.5, 1.5, 5, 3, 0.5, 8.5], [3, 2]))
        assertSame(try cube.median(axis: 1), .reals([3, 3, 4, 3], [2, 2]))
        assertSame(try cube.median(axis: -1), .reals([3, 3, 4.5, 3, 5, 4.5], [2, 3]))
        assertSame(try median(cube, axis: 1), .reals([3, 3, 4, 3], [2, 2]))
        // np.median(cube, axis=1, keepdims=True)
        assertSame(try cube.median(axis: 1, keepdims: true), .reals([3, 3, 4, 3], [2, 1, 2]))
        assertSame(try cube.median(axis: 1, keepdims: false), .reals([3, 3, 4, 3], [2, 2]))
        assertSame(try median(cube, axis: 1, keepdims: true), .reals([3, 3, 4, 3], [2, 1, 2]))
        // np.median(np.array([3, 1, 2, 10]), axis=0), and with keepdims=True
        assertSame(try NDArray.ints([3, 1, 2, 10]).median(axis: 0), .reals([2.5], []))
        assertSame(try NDArray.ints([3, 1, 2, 10]).median(axis: 0, keepdims: true), .reals([2.5]))
    }

    /// `NaN` decides the result of its own slice only.
    func testMediansOfEveryDtypeAlongAnAxis() throws {
        // np.median(np.array([[1, nan, 0], [2, 4, 3]]), axis=1)
        assertSame(
            try NDArray.reals([1, nan, 0, 2, 4, 3], [2, 3]).median(axis: 1), .reals([nan, 3]))
        // np.median(np.array([[True, False, True], [False, False, True]]), axis=0)
        assertSame(
            try NDArray.bools([1, 0, 1, 0, 0, 1], [2, 3]).median(axis: 0), .reals([0.5, 0, 1]))
        // np.median(np.array([[2**63 - 1, 2**63 - 1], [-2**63, 2**63 - 1]]), axis=1)
        assertSame(
            try NDArray.ints([.max, .max, .min, .max], [2, 2]).median(axis: 1),
            .reals([9.223372036854775807e18, 0]))
        // z = np.array([[1+2j, 1-1j], [complex(nan, 1), 3], [complex(0, nan), nan + nan*1j]])
        // np.median(z, axis=0), np.median(z, axis=1)
        let z = NDArray.complexes([1, 1, nan, 3, 0, nan], [2, -1, 1, 0, nan, nan], [3, 2])
        assertSame(try z.median(axis: 0), .complexes([nan, nan], [1, nan]))
        assertSame(try z.median(axis: 1), .complexes([1, nan, nan], [0.5, 1, nan]))
    }

    func testMediansOfNothingAlongAnAxis() throws {
        // np.median(np.zeros((2, 0)), axis=1), np.median(np.zeros((2, 0)), axis=0)
        assertSame(try NDArray.reals([], [2, 0]).median(axis: 1), .reals([nan, nan]))
        assertSame(try NDArray.reals([], [2, 0]).median(axis: 0), .reals([]))
        // np.median(np.zeros((2, 0), complex), axis=1)
        assertSame(
            try NDArray.complexes([], [], [2, 0]).median(axis: 1),
            .complexes([nan, nan], [nan, nan]))
    }

    // MARK: - Percentiles

    func testPercentilesAlongAnAxis() throws {
        // np.percentile(cube, 30, axis=axis)
        assertSame(try cube.percentile(30, axis: 0), .reals([4.3, 1.3, 4.2, 3, 0.3, 8.3], [3, 2]))
        assertSame(try cube.percentile(30, axis: 1), .reals([1.7999999999999998, 2.2, 2.8, 2.6], [2, 2]))
        assertSame(
            try cube.percentile(30, axis: -1), .reals([2.2, 3, 2.6999999999999997, 2.6, 4.2, 3.1], [2, 3]))
        // np.quantile(cube, 0.5, axis=1)
        assertSame(try cube.quantile(0.5, axis: 1), .reals([3, 3, 4, 3], [2, 2]))
        assertSame(try quantile(cube, 0.5, axis: 1), .reals([3, 3, 4, 3], [2, 2]))
        // a = np.array([[3, 1, 2], [0, 5, 4]]); np.percentile(a, 25, axis=1, keepdims=True)
        let a = NDArray.ints([3, 1, 2, 0, 5, 4], [2, 3])
        assertSame(try a.percentile(25, axis: 1, keepdims: true), .reals([1.5, 2], [2, 1]))
        assertSame(try a.quantile(0.25, axis: 1, keepdims: true), .reals([1.5, 2], [2, 1]))
        assertSame(try percentile(a, 25, axis: 1, keepdims: true), .reals([1.5, 2], [2, 1]))
        assertSame(try quantile(a, 0.25, axis: 1, keepdims: true), .reals([1.5, 2], [2, 1]))
        assertSame(try percentile(a, 25, axis: 1), .reals([1.5, 2]))
        // np.percentile(np.array([3, 1, 2, 10]), 50, axis=0)
        assertSame(try NDArray.ints([3, 1, 2, 10]).percentile(50, axis: 0), .reals([2.5], []))
    }

    func testPercentilesOfEveryDtypeAlongAnAxis() throws {
        // np.percentile(np.array([[nan, 1, 0], [2, 4, 3]]), 50, axis=1)
        assertSame(
            try NDArray.reals([nan, 1, 0, 2, 4, 3], [2, 3]).percentile(50, axis: 1),
            .reals([nan, 3]))
        // np.percentile(np.array([[1, inf], [-inf, 1]]), 75, axis=1)
        assertSame(
            try NDArray.reals([1, inf, -inf, 1], [2, 2]).percentile(75, axis: 1),
            .reals([nan, -inf]))
        // np.percentile(np.array([[2**53 + 1, 2**53], [2**53, 2**63 - 1]]), 30, axis=0)
        assertSame(
            try NDArray.ints([(1 << 53) + 1, 1 << 53, 1 << 53, .max], [2, 2])
                .percentile(30, axis: 0),
            .reals([9007199254740992, 2.773316650534751e18]))
        // np.quantile(np.array([[100, "NaT", 50], [1, 3, 2]], "M8[s]"), 0.5, axis=1)
        assertSame(
            try NDArray.dates([100, nan, 50, 1, 3, 2], [2, 3]).quantile(0.5, axis: 1),
            .dates([nan, 2]))
    }

    /// Slices without elements have no percentiles, but there can be no slices.
    func testPercentilesOfNothingAlongAnAxis() throws {
        // np.percentile(np.zeros((2, 0)), 50, axis=0), np.percentile(np.zeros((0, 3), "M8[s]"), 50, axis=1)
        assertSame(try NDArray.reals([], [2, 0]).percentile(50, axis: 0), .reals([]))
        assertSame(try NDArray.dates([], [0, 3]).percentile(50, axis: 1), .dates([]))
        assertSame(try NDArray.ints([], [2, 0, 3]).quantile(0.5, axis: 0), .reals([], [0, 3]))
    }

    // MARK: - Refusals

    /// "axis 0 is out of bounds for array of dimension 0". For `min` it is not.
    func testMediansAndPercentilesRefuseTheAxisOfASingleNumber() throws {
        let number = NDArray.reals([5], [])
        for axis in [0, -1] {
            // np.median(np.array(5.), axis=0), np.percentile(np.array(5.), 50, axis=0)
            assertRefused(try number.median(axis: axis), .invalidAxis(axis: axis, ndim: 0))
            assertRefused(
                try number.median(axis: axis, keepdims: true), .invalidAxis(axis: axis, ndim: 0))
            assertRefused(try number.percentile(50, axis: axis), .invalidAxis(axis: axis, ndim: 0))
            assertRefused(try number.quantile(0.5, axis: axis), .invalidAxis(axis: axis, ndim: 0))
        }
    }

    func testPercentilesAlongAnAxisRefuseBadPositionsAndDtypes() throws {
        let a = try NDArray.ones([2, 2])
        // np.percentile(a, 101, axis=0), np.percentile(a, nan, axis=0), np.quantile(a, -0.1, axis=0)
        for q in [101, nan] { assertInvalidArgument(try a.percentile(q, axis: 0), "percentile") }
        for q in [-0.1, nan] { assertInvalidArgument(try a.quantile(q, axis: 0), "quantile") }
        // np.percentile(np.zeros((0, 3)), 101, axis=1)
        assertInvalidArgument(try NDArray.zeros([0, 3]).percentile(101, axis: 1), "percentile")
        // np.percentile(np.ones((2, 2), complex), 50, axis=0), and with bool
        for dtype in [ArrayDType.complex128, .bool] {
            let a = try NDArray.ones([2, 2], dtype: dtype)
            assertRefused(
                try a.percentile(50, axis: 0),
                .unsupportedDtype(operation: "percentile", dtype: dtype))
            assertRefused(
                try a.quantile(0.5, axis: 0),
                .unsupportedDtype(operation: "quantile", dtype: dtype))
        }
    }
}
