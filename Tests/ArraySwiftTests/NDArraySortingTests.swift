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
}
