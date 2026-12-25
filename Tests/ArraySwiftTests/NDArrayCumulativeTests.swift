//
//  NDArrayCumulativeTests.swift
//  ArraySwiftTests
//
//  Tests for cumsum, cumprod and diff: their dtype, their values for whole numbers that do
//  not fit in a Double, and single numbers. Every expected value is what NumPy 2.5.5 gives
//  for the call beside it.
//

import XCTest
@testable import ArraySwift

final class NDArrayCumulativeTests: XCTestCase {

    // MARK: - cumsum and cumprod

    func testRunningTotalsOfWholeNumbersAreExactAndWrap() throws {
        // np.cumsum(np.array([2**63 - 1, 1, 1]))
        assertSame(try NDArray.ints([.max, 1, 1]).cumsum(), .ints([.max, .min, .min + 1]))
        // np.cumsum(np.array([2**53, 1, 1]))
        assertSame(
            try NDArray.ints([1 << 53, 1, 1]).cumsum(),
            .ints([1 << 53, (1 << 53) + 1, (1 << 53) + 2]))
        // np.cumprod(np.array([2**63 - 1, 2, 3]))
        assertSame(try NDArray.ints([.max, 2, 3]).cumprod(), .ints([.max, -2, -6]))
        // a = np.array([[1, 2], [3, 4]]); a.cumsum(axis=0), a.cumprod(axis=1)
        let a = NDArray.ints([1, 2, 3, 4], [2, 2])
        assertSame(try a.cumsum(axis: 0), .ints([1, 2, 4, 6], [2, 2]))
        assertSame(try a.cumprod(axis: -1), .ints([1, 2, 3, 12], [2, 2]))
    }

    func testRunningTotalsOfTruthValuesAreWholeNumbers() throws {
        let b = NDArray.bools([1, 0, 1])
        // np.cumsum(b), np.cumprod(b)
        assertSame(try b.cumsum(), .ints([1, 1, 2]))
        assertSame(try b.cumprod(), .ints([1, 0, 0]))
        // np.cumsum(np.array([[True, True], [True, False]]), axis=0)
        assertSame(
            try NDArray.bools([1, 1, 1, 0], [2, 2]).cumsum(axis: 0), .ints([1, 1, 2, 1], [2, 2]))
        // np.cumprod(np.zeros(0, bool)), np.cumsum(np.zeros((2, 0), int), axis=1)
        assertSame(try NDArray.bools([]).cumprod(), .ints([]))
        assertSame(try NDArray.ints([], [2, 0]).cumsum(axis: 1), .ints([], [2, 0]))
    }

    func testRunningTotalsOfComplexNumbers() throws {
        let z = NDArray.complexes([1, 3], [2, -1])
        // np.cumsum(z), np.cumprod(z), np.cumprod(np.zeros(0, complex))
        assertSame(try z.cumsum(), .complexes([1, 4], [2, 1]))
        assertSame(try z.cumprod(), .complexes([1, 5], [2, 5]))
        assertSame(try NDArray.complexes([], []).cumprod(), .complexes([], []))
        // np.cumprod(np.array([complex(np.inf, 2), 1])): the first element stays as it is.
        assertSame(
            try NDArray.complexes([.infinity, 1], [2, 0]).cumprod(),
            .complexes([.infinity, .infinity], [2, .nan]))
    }

    /// A single number becomes an array of one element.
    func testRunningTotalsOfASingleNumber() throws {
        // np.cumsum(np.array(5.)), and with axis=0 and axis=-1
        for result in try [
            NDArray.reals([5], []).cumsum(), NDArray.reals([5], []).cumsum(axis: 0),
            NDArray.reals([5], []).cumsum(axis: -1), NDArray.reals([5], []).cumprod(axis: 0),
        ] { assertSame(result, .reals([5])) }
        // np.cumsum(np.array(True), axis=0)
        assertSame(try NDArray.bools([1], []).cumsum(axis: 0), .ints([1]))
        // np.cumsum(np.array(5.), axis=1): "axis 1 is out of bounds for array of dimension 1"
        assertRefused(
            try NDArray.reals([5], []).cumsum(axis: 1), .invalidAxis(axis: 1, ndim: 1))
    }

    // MARK: - diff

    func testDifferencesOfWholeNumbersAreExactAndWrap() throws {
        // np.diff(np.array([2**53, 2**53 + 1])), np.diff(np.array([2**63 - 1, -2**63]))
        assertSame(try NDArray.ints([1 << 53, (1 << 53) + 1]).diff(), .ints([1]))
        assertSame(try NDArray.ints([.max, .min]).diff(), .ints([1]))
        // a = np.array([[1, 2, 4], [8, 16, 32]]); np.diff(a, axis=0), np.diff(a, n=2, axis=1)
        let a = NDArray.ints([1, 2, 4, 8, 16, 32], [2, 3])
        assertSame(try a.diff(axis: 0), .ints([7, 14, 28], [1, 3]))
        assertSame(try a.diff(n: 2, axis: 1), .ints([1, 8], [2, 1]))
        // np.diff(a.ravel(), n=2)
        assertSame(try a.diff(n: 2), .ints([1, 2, 4, 8]))
    }

    /// The difference of two truth values is whether they are not equal.
    func testDifferencesOfTruthValues() throws {
        let b = NDArray.bools([1, 0, 1, 1])
        // np.diff(b), np.diff(b, n=2)
        assertSame(try b.diff(), .bools([1, 1, 0]))
        assertSame(try b.diff(n: 2), .bools([0, 1]))
        // np.diff(np.array([[True, False], [False, False]]), axis=0)
        assertSame(
            try NDArray.bools([1, 0, 0, 0], [2, 2]).diff(axis: 0), .bools([1, 0], [1, 2]))
    }

    func testDifferencesInThreeDimensions() throws {
        // a = np.arange(12.).reshape(2, 3, 2) ** 2; np.diff(a, axis=0), axis=1 and axis=2
        let a = NDArray.reals((0..<12).map { Double($0 * $0) }, [2, 3, 2])
        assertSame(try a.diff(axis: 0), .reals([36, 48, 60, 72, 84, 96], [1, 3, 2]))
        assertSame(try a.diff(axis: 1), .reals([4, 8, 12, 16, 28, 32, 36, 40], [2, 2, 2]))
        assertSame(try a.diff(axis: 2), .reals([1, 5, 9, 13, 17, 21], [2, 3, 1]))
    }

    /// Dates differ by a number of seconds.
    func testDifferencesOfDates() throws {
        let dates = NDArray.dates([100, 50, 75])
        // np.diff(dates), np.diff(dates, n=2), np.diff(dates, n=0)
        assertSame(try dates.diff(), .reals([-50, 25]))
        assertSame(try dates.diff(n: 2), .reals([75]))
        assertSame(try dates.diff(n: 0), dates)
    }

    func testDifferencesOfTooFewElementsKeepTheDtype() throws {
        // np.diff(np.zeros(0, bool)), np.diff(np.array([7]))
        assertSame(try NDArray.bools([]).diff(), .bools([]))
        assertSame(try NDArray.ints([7]).diff(), .ints([]))
        // np.diff(np.zeros((0, 3), int), axis=1), np.diff(np.zeros((2, 3), bool), axis=0, n=5)
        assertSame(try NDArray.ints([], [0, 3]).diff(axis: 1), .ints([], [0, 2]))
        assertSame(
            try NDArray.zeros([2, 3], dtype: .bool).diff(n: 5, axis: 0), .bools([], [0, 3]))
        // np.diff(np.zeros((2, 3), "M8[s]"), axis=0, n=5)
        assertSame(
            try NDArray.zeros([2, 3], dtype: .date).diff(n: 5, axis: 0), .reals([], [0, 3]))
        assertSame(try NDArray.complexes([1], [2]).diff(), .complexes([], []))
    }

    func testDifferencesOfASingleNumber() throws {
        let number = NDArray.ints([5], [])
        // np.diff(np.array(5), n=0), np.diff(np.array(5), axis=0)
        assertSame(try number.diff(n: 0), number)
        assertInvalidArgument(try number.diff(axis: 0), "diff")
        assertInvalidArgument(try number.diff(), "diff")
    }
}
