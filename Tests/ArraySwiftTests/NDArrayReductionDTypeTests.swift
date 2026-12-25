//
//  NDArrayReductionDTypeTests.swift
//  ArraySwiftTests
//
//  Tests for the dtype and the shape of sums, products, means, all and any, and for values
//  that a Double cannot hold. Every expected value is what NumPy 2.5.5 gives for the call
//  beside it.
//

import XCTest
@testable import ArraySwift

final class NDArrayReductionDTypeTests: XCTestCase {

    // MARK: - Sums and products of a whole array

    func testSumsAndProductsHaveNoDimensions() throws {
        // np.sum(np.array([[1.5, 2.], [3., 4.]])), np.prod of the same
        let a = NDArray.reals([1.5, 2, 3, 4], [2, 2])
        assertSame(try a.sum(), .reals([10.5], []))
        assertSame(try a.prod(), .reals([36], []))
        assertSame(try sum(a), .reals([10.5], []))
        assertSame(try prod(a), .reals([36], []))
        // z = np.array([1+2j, 3-1j, 2j]); np.sum(z), np.prod(z)
        let z = NDArray.complexes([1, 3, 0], [2, -1, 2])
        assertSame(try z.sum(), .complexes([4], [3], []))
        assertSame(try z.prod(), .complexes([-10], [10], []))
        // np.sum(np.array(5.)), np.prod(np.array(True))
        assertSame(try NDArray.reals([5], []).sum(), .reals([5], []))
        assertSame(try NDArray.bools([1], []).prod(), .ints([1], []))
    }

    func testSumsAndProductsOfWholeNumbersAreExactAndWrap() throws {
        // np.sum(np.array([2**53 + 1, 0])), np.sum(np.array([2**63 - 1, 1]))
        assertSame(try NDArray.ints([(1 << 53) + 1, 0]).sum(), .ints([(1 << 53) + 1], []))
        assertSame(try NDArray.ints([.max, 1]).sum(), .ints([.min], []))
        // np.prod(np.array([2**53 + 1, 3])), np.prod(np.array([2**63 - 1, 2]))
        assertSame(try NDArray.ints([(1 << 53) + 1, 3]).prod(), .ints([27021597764222979], []))
        assertSame(try NDArray.ints([.max, 2]).prod(), .ints([-2], []))
        // b = np.array([True, False, True]); np.sum(b), np.prod(b)
        assertSame(try NDArray.bools([1, 0, 1]).sum(), .ints([2], []))
        assertSame(try NDArray.bools([1, 0, 1]).prod(), .ints([0], []))
    }

    func testSumsAndProductsOfNothing() throws {
        // np.sum(np.zeros(0, dtype)), np.prod(np.zeros(0, dtype))
        assertSame(try NDArray.reals([]).sum(), .reals([0], []))
        assertSame(try NDArray.reals([]).prod(), .reals([1], []))
        for a in [NDArray.ints([]), .bools([]), .ints([], [2, 0])] {
            assertSame(try a.sum(), .ints([0], []))
            assertSame(try a.prod(), .ints([1], []))
        }
        assertSame(try NDArray.complexes([], []).sum(), .complexes([0], [0], []))
        assertSame(try NDArray.complexes([], []).prod(), .complexes([1], [0], []))
    }

    /// NumPy multiplies by 1 first, and infinity times the imaginary part of that is `NaN`.
    func testProductOfComplexInfinities() throws {
        // np.prod(np.array([complex(np.inf, 2)])), np.prod(np.array([complex(np.inf, 2), 1]))
        assertSame(
            try NDArray.complexes([.infinity], [2]).prod(),
            .complexes([.infinity], [.nan], []))
        assertSame(
            try NDArray.complexes([.infinity, 1], [2, 0]).prod(),
            .complexes([.nan], [.nan], []))
    }

    // MARK: - Sums and products along an axis

    func testSumsAndProductsAlongAnAxisKeepWholeNumbers() throws {
        // a = np.array([[2**53, 1], [1, 2**63 - 1]])
        let a = NDArray.ints([1 << 53, 1, 1, .max], [2, 2])
        // a.sum(axis=0), a.sum(axis=1), a.prod(axis=0)
        assertSame(try a.sum(axis: 0), .ints([(1 << 53) + 1, .min]))
        assertSame(try a.sum(axis: -1), .ints([(1 << 53) + 1, .min]))
        assertSame(try a.prod(axis: 0), .ints([1 << 53, .max]))
        // b = np.array([[True, True], [False, True]]); b.sum(axis=0), b.prod(axis=1)
        let b = NDArray.bools([1, 1, 0, 1], [2, 2])
        assertSame(try b.sum(axis: 0), .ints([1, 2]))
        assertSame(try b.prod(axis: 1), .ints([1, 0]))
        assertSame(try b.sum(axis: 1, keepdims: true), .ints([2, 1], [2, 1]))
        // np.zeros((2, 0), int).sum(axis=1), .prod(axis=1), .sum(axis=0)
        let empty = NDArray.ints([], [2, 0])
        assertSame(try empty.sum(axis: 1), .ints([0, 0]))
        assertSame(try empty.prod(axis: 1), .ints([1, 1]))
        assertSame(try empty.sum(axis: 0), .ints([]))
    }

    /// Without its only axis, an array has no dimensions left.
    func testReducingTheOnlyAxis() throws {
        // np.sum(np.array([1, 2, 3]), axis=0), and its kind
        let a = NDArray.ints([1, 2, 3])
        assertSame(try a.sum(axis: 0), .ints([6], []))
        assertSame(try a.prod(axis: -1), .ints([6], []))
        assertSame(try a.mean(axis: 0), .reals([2], []))
        assertSame(try a.variance(axis: 0, ddof: 1), .reals([1], []))
        assertSame(try a.std(axis: 0, ddof: 1), .reals([1], []))
        assertSame(try a.all(axis: 0), .bools([1], []))
        assertSame(try a.any(axis: 0), .bools([1], []))
        // np.sum(np.array([1, 2, 3]), axis=0, keepdims=True)
        assertSame(try a.sum(axis: 0, keepdims: true), .ints([6]))
        assertSame(try a.mean(axis: 0, keepdims: true), .reals([2]))
        // np.all(np.zeros(0), axis=0), np.any(np.zeros(0), axis=0)
        assertSame(try NDArray.reals([]).all(axis: 0), .bools([1], []))
        assertSame(try NDArray.reals([]).any(axis: 0), .bools([0], []))
    }

    func testTruthAlongAnAxisThatStays() throws {
        // a = np.array([[3, 0, 2], [0, 0, 4]]); np.all(a, axis=0, keepdims=True)
        let a = NDArray.ints([3, 0, 2, 0, 0, 4], [2, 3])
        assertSame(try a.all(axis: 0, keepdims: true), .bools([0, 0, 1], [1, 3]))
        assertSame(try a.any(axis: 0, keepdims: true), .bools([1, 0, 1], [1, 3]))
        // np.any(a, axis=1, keepdims=True)
        assertSame(try any(a, axis: 1, keepdims: true), .bools([1, 1], [2, 1]))
        assertSame(try all(a, axis: 1, keepdims: true), .bools([0, 0], [2, 1]))
        assertSame(try a.all(axis: 0, keepdims: false), .bools([0, 0, 1]))
        assertSame(try any(a, axis: 0), .bools([1, 0, 1]))
        assertSame(try all(a, axis: 0), .bools([0, 0, 1]))
        // np.all(np.array(5), axis=0, keepdims=True), np.any(np.zeros((2, 0)), axis=1, keepdims=True)
        assertSame(try NDArray.ints([5], []).all(axis: 0, keepdims: true), .bools([1], []))
        assertSame(
            try NDArray.reals([], [2, 0]).any(axis: 1, keepdims: true), .bools([0, 0], [2, 1]))
    }

    /// NumPy accepts axis 0 and -1 of a single number, except where it computes a mean.
    func testAxisOfASingleNumber() throws {
        for axis in [0, -1] {
            // np.sum(np.array(5), axis=axis), and its kind
            let number = NDArray.ints([5], [])
            assertSame(try number.sum(axis: axis), .ints([5], []))
            assertSame(try number.prod(axis: axis), .ints([5], []))
            assertSame(try number.all(axis: axis), .bools([1], []))
            assertSame(try number.any(axis: axis), .bools([1], []))
            assertSame(try number.sum(axis: axis, keepdims: true), .ints([5], []))
            assertSame(
                try NDArray.complexes([1], [2], []).prod(axis: axis), .complexes([1], [2], []))
            // np.mean(np.array(5), axis=axis): "axis 0 is out of bounds for array of dimension 0"
            assertRefused(try number.mean(axis: axis), .invalidAxis(axis: axis, ndim: 0))
            assertRefused(try number.variance(axis: axis), .invalidAxis(axis: axis, ndim: 0))
            assertRefused(try number.std(axis: axis), .invalidAxis(axis: axis, ndim: 0))
        }
        // np.sum(np.array(5), axis=1)
        for axis in [1, -2, .max, .min] {
            assertRefused(
                try NDArray.ints([5], []).sum(axis: axis), .invalidAxis(axis: axis, ndim: 0))
        }
    }

    // MARK: - Means

    func testMeansAreDecimalOrComplex() throws {
        // np.mean(np.array([7, -7, 5])), np.mean(np.array([True, False, True, True]))
        assertSame(try NDArray.ints([7, -7, 5]).mean(), .reals([1.6666666666666667], []))
        assertSame(try NDArray.bools([1, 0, 1, 1]).mean(), .reals([0.75], []))
        // The sum of whole numbers does not wrap here: np.mean(np.array([2**63 - 1, 2**63 - 1]))
        assertSame(try NDArray.ints([.max, .max]).mean(), .reals([9.223372036854775807e18], []))
        // np.mean(np.array([1+2j, 5+5j, 2+2j]))
        let z = NDArray.complexes([1, 5, 2], [2, 5, 2])
        assertSame(try z.mean(), .complexes([2.6666666666666665], [3], []))
        assertSame(try mean(z), .complexes([2.6666666666666665], [3], []))
        let pair = try z.complexMean()
        XCTAssertEqual([pair.real, pair.imag], [2.6666666666666665, 3])
        // np.mean(np.array([complex(np.inf, 1)]))
        assertSame(
            try NDArray.complexes([.infinity], [1]).mean(),
            .complexes([.infinity], [.nan], []))
        // np.mean(np.zeros(0, int)), np.mean(np.zeros(0, complex))
        assertSame(try NDArray.ints([]).mean(), .reals([.nan], []))
        assertSame(try NDArray.complexes([], []).mean(), .complexes([.nan], [.nan], []))
    }

    /// The result of a reduction goes into further arithmetic with any shape.
    func testReductionsInAFormula() throws {
        let a = NDArray.reals([1, 2, 3, 6], [2, 2])
        // a - a.mean(), a / a.sum()
        assertSame(try a - a.mean(), .reals([-2, -1, 0, 3], [2, 2]))
        assertSame(try a / a.sum(), .reals([1.0 / 12, 1.0 / 6, 0.25, 0.5], [2, 2]))
        // z = np.array([1+1j, 3+3j]); z - z.mean()
        let z = NDArray.complexes([1, 3], [1, 3])
        assertSame(try z - z.mean(), .complexes([-1, 1], [-1, 1]))
        // i = np.array([1, 2, 6]); i - i.sum(), i - i.mean()
        let i = NDArray.ints([1, 2, 6])
        assertSame(try i - i.sum(), .ints([-8, -7, -3]))
        assertSame(try i - i.mean(), .reals([-2, -1, 3]))
    }

    // MARK: - The pairs of numbers

    /// `complexSum` and its kind return numbers, also for arrays that are not complex.
    func testComplexSumsOfRealArrays() throws {
        let i = NDArray.ints([3, 4])
        for (pair, want) in try [
            (i.complexSum(), 7.0), (i.complexProd(), 12), (i.complexMean(), 3.5),
            (NDArray.reals([.infinity]).complexProd(), .infinity),
        ] { XCTAssertEqual([pair.real, pair.imag], [want, 0]) }
        // A product of whole numbers does not wrap here, because the result is a Double.
        XCTAssertEqual(try NDArray.ints([.max, 2]).complexProd().real, 1.8446744073709552e19)
    }
}
