//
//  NDArrayOrderTests.swift
//  ArraySwiftTests
//
//  Tests for min, max, ptp, argmin, argmax, argsort, median, percentile and quantile: the
//  order of complex numbers and NaN, whole numbers that a Double cannot hold, and the dtype
//  and shape of the results. Every expected value is what NumPy 2.5.5 gives for the call
//  beside it.
//

import XCTest
@testable import ArraySwift

final class NDArrayOrderTests: XCTestCase {

    private let nan = Double.nan
    private let inf = Double.infinity

    // MARK: - Smallest and largest

    func testExtremesKeepTheDtypeAndHaveNoDimensions() throws {
        // np.min(a), np.max(a)
        let cases: [(NDArray, NDArray, NDArray)] = [
            (.reals([2, -1.5, 3]), .reals([-1.5], []), .reals([3], [])),
            (.ints([(1 << 53) + 1, 1 << 53]), .ints([1 << 53], []), .ints([(1 << 53) + 1], [])),
            (.ints([0, .min, .max]), .ints([.min], []), .ints([.max], [])),
            (.bools([1, 0, 1]), .bools([0], []), .bools([1], [])),
            (.dates([100, 50, 75]), .dates([50], []), .dates([100], [])),
            (
                .complexes([1, 1, 0], [2, -1, 5]), .complexes([0], [5], []),
                .complexes([1], [2], [])
            ),
            (.ints([5], []), .ints([5], []), .ints([5], [])),
            (.reals([1, 2, 3, 4], [2, 2]), .reals([1], []), .reals([4], [])),
        ]
        for (a, smallest, largest) in cases {
            assertSame(try a.min(), smallest, "\(a.storage)")
            assertSame(try a.max(), largest, "\(a.storage)")
            assertSame(try min(a), smallest, "\(a.storage)")
            assertSame(try max(a), largest, "\(a.storage)")
        }
    }

    /// The result goes into a formula as it is, and keeps the dtype there.
    func testExtremesInAFormula() throws {
        // a = np.array([[1., 2.], [3., 6.]]); a / a.max()
        let a = NDArray.reals([1, 2, 3, 6], [2, 2])
        assertSame(try a / a.max(), .reals([1.0 / 6, 1.0 / 3, 0.5, 1], [2, 2]))
        // i = np.array([1, 2, 6]); (i - i.min()) * i.max()
        let i = NDArray.ints([1, 2, 6])
        assertSame(try (i - i.min()) * i.max(), .ints([0, 6, 30]))
    }

    func testExtremesAlongAnAxis() throws {
        // a = np.array([[2**53 + 1, 5], [2**53, 7]]); a.min(axis=0), a.max(axis=1)
        let a = NDArray.ints([(1 << 53) + 1, 5, 1 << 53, 7], [2, 2])
        assertSame(try a.min(axis: 0), .ints([1 << 53, 5]))
        assertSame(try a.max(axis: 1), .ints([(1 << 53) + 1, 1 << 53]))
        assertSame(try a.max(axis: 1, keepdims: true), .ints([(1 << 53) + 1, 1 << 53], [2, 1]))
        // z = np.array([[1+2j, 3], [1-1j, 3+1j]]); z.min(axis=0), z.max(axis=1)
        let z = NDArray.complexes([1, 3, 1, 3], [2, 0, -1, 1], [2, 2])
        assertSame(try z.min(axis: 0), .complexes([1, 3], [-1, 0]))
        assertSame(try z.max(axis: 1), .complexes([3, 3], [0, 1]))
        // np.array([[True, False], [True, True]]).min(axis=0)
        assertSame(try NDArray.bools([1, 0, 1, 1], [2, 2]).min(axis: 0), .bools([1, 0]))
        // np.array([[5, 1], [2, 9]], "M8[s]").max(axis=0)
        assertSame(try NDArray.dates([5, 1, 2, 9], [2, 2]).max(axis: 0), .dates([5, 9]))
        // np.array([3, 1, 2]).min(axis=0), and with keepdims=True
        assertSame(try NDArray.ints([3, 1, 2]).min(axis: 0), .ints([1], []))
        assertSame(try NDArray.ints([3, 1, 2]).min(axis: 0, keepdims: true), .ints([1]))
        // np.min(np.array(5, "M8[s]"), axis=0), np.ptp(np.array(5), axis=-1)
        assertSame(try NDArray.dates([5], []).min(axis: 0), .dates([5], []))
        assertSame(try NDArray.ints([5], []).ptp(axis: -1), .ints([0], []))
        // np.min(np.zeros((0, 3), int), axis=1)
        assertSame(try NDArray.ints([], [0, 3]).min(axis: 1), .ints([]))
    }

    /// A complex number is `NaN` if either part is, and the first such number is the result.
    func testExtremesOfComplexNumbersWithNaN() throws {
        // z = np.array([1+2j, complex(5, nan), complex(nan, 1), 1j])
        let z = NDArray.complexes([1, 5, nan, 0], [2, nan, 1, 1])
        assertSame(try z.min(), .complexes([5], [nan], []))
        assertSame(try z.max(), .complexes([5], [nan], []))
        XCTAssertEqual(try [z.argmin(), z.argmax()], [1, 1])
        assertSame(try z.ptp(), .complexes([0], [nan], []))
        // np.max(z.reshape(2, 2), axis=0)
        assertSame(
            try NDArray.complexes([1, 5, nan, 0], [2, nan, 1, 1], [2, 2]).max(axis: 0),
            .complexes([nan, 5], [1, nan]))
    }

    func testExtremesOfDatesWithNaT() throws {
        // N = np.array([100, "NaT", 50], "M8[s]"); np.min(N), np.max(N), np.argmin(N)
        let dates = NDArray.dates([100, nan, 50])
        assertSame(try dates.min(), .dates([nan], []))
        assertSame(try dates.max(), .dates([nan], []))
        XCTAssertEqual(try [dates.argmin(), dates.argmax()], [1, 1])
        assertSame(try dates.ptp(), .reals([nan], []))
    }

    func testRangeFromSmallestToLargest() throws {
        // np.ptp(np.array([7, -7, 5])), np.ptp(np.array([-2**63, 2**63 - 1]))
        assertSame(try NDArray.ints([7, -7, 5]).ptp(), .ints([14], []))
        assertSame(try NDArray.ints([.min, .max]).ptp(), .ints([-1], []))
        // np.ptp(np.array([1+2j, 1-1j, 5j])), np.ptp(np.array([inf, inf]))
        assertSame(
            try NDArray.complexes([1, 1, 0], [2, -1, 5]).ptp(), .complexes([1], [-3], []))
        assertSame(try NDArray.reals([inf, inf]).ptp(), .reals([nan], []))
        // np.ptp(np.array([100, 50, 75], "M8[s]"))
        assertSame(try NDArray.dates([100, 50, 75]).ptp(), .reals([50], []))
        // np.ptp(np.array([[1+2j, 3], [1-1j, 3+1j]]), axis=0)
        assertSame(
            try NDArray.complexes([1, 3, 1, 3], [2, 0, -1, 1], [2, 2]).ptp(axis: 0),
            .complexes([0, 0], [3, 1]))
        // np.ptp(np.array([[2**53 + 1, 1], [2**53, 7]]), axis=0)
        assertSame(
            try NDArray.ints([(1 << 53) + 1, 1, 1 << 53, 7], [2, 2]).ptp(axis: 0), .ints([1, 6]))
    }

    func testRangesAlongAnAxisThatStays() throws {
        // a = np.array([[3, 1, 2], [0, 5, 4]]); np.ptp(a, axis=0, keepdims=True), and axis=1
        let a = NDArray.ints([3, 1, 2, 0, 5, 4], [2, 3])
        assertSame(try a.ptp(axis: 0, keepdims: true), .ints([3, 4, 2], [1, 3]))
        assertSame(try ptp(a, axis: 1, keepdims: true), .ints([2, 5], [2, 1]))
        assertSame(try ptp(a, axis: 1), .ints([2, 5]))
        assertSame(try a.ptp(axis: 1, keepdims: false), .ints([2, 5]))
        // np.ptp(np.array(5), axis=0, keepdims=True)
        assertSame(try NDArray.ints([5], []).ptp(axis: 0, keepdims: true), .ints([0], []))
    }

    // MARK: - Positions

    func testPositionsOfTheSmallestAndLargest() throws {
        // np.argmin(a), np.argmax(a)
        let cases: [(NDArray, Int, Int)] = [
            (.ints([(1 << 53) + 1, 1 << 53, (1 << 53) + 1]), 1, 0),
            (.bools([0, 1, 1]), 0, 1), (.dates([100, 50, 75]), 1, 0),
            (.complexes([1, 1, 0], [2, -1, 5]), 2, 0),
            (.complexes([1, 1, 1], [1, 0, 0]), 1, 0), (.complexes([1, 2, 2], [1, 0, 0]), 0, 1),
            (.complexes([1, inf, nan], [0, nan, 0]), 1, 1), (.reals([5], []), 0, 0),
        ]
        for (a, smallest, largest) in cases {
            XCTAssertEqual(try a.argmin(), smallest, "\(a.storage)")
            XCTAssertEqual(try a.argmax(), largest, "\(a.storage)")
            assertSame(try a.argminArray(), .ints([Int64(smallest)], []))
            assertSame(try a.argmaxArray(), .ints([Int64(largest)], []))
        }
    }

    func testPositionsAlongAnAxis() throws {
        // a = np.array([[[5, 1], [3, 3], [0, 9]], [[4, 2], [7, 3], [1, 8]]])
        let a = NDArray.ints([5, 1, 3, 3, 0, 9, 4, 2, 7, 3, 1, 8], [2, 3, 2])
        // np.argmin(a, axis=axis), np.argmax(a, axis=axis)
        let cases: [([Int64], [Int64], [Int])] = [
            ([1, 0, 0, 0, 0, 1], [0, 1, 1, 0, 1, 0], [3, 2]), ([2, 0, 2, 0], [0, 2, 1, 2], [2, 2]),
            ([1, 0, 0, 1, 1, 0], [0, 0, 1, 0, 0, 1], [2, 3]),
        ]
        for (axis, (smallest, largest, shape)) in cases.enumerated() {
            for axis in [axis, axis - 3] {
                assertSame(try a.argmin(axis: axis), .ints(smallest, shape), "axis \(axis)")
                assertSame(try a.argmax(axis: axis), .ints(largest, shape), "axis \(axis)")
                assertSame(try argmin(a, axis: axis), .ints(smallest, shape), "axis \(axis)")
                assertSame(try argmax(a, axis: axis), .ints(largest, shape), "axis \(axis)")
            }
        }
        // np.argmin(np.array([3, 1, 2, 10]), axis=0)
        assertSame(try NDArray.reals([3, 1, 2, 10]).argmin(axis: 0), .ints([1], []))
        // np.argmin(np.array(5.), axis=0), np.argmax(np.array(5.), axis=-1)
        assertSame(try NDArray.reals([5], []).argmin(axis: 0), .ints([0], []))
        assertSame(try NDArray.reals([5], []).argmax(axis: -1), .ints([0], []))
        // np.argmin(np.zeros((0, 3)), axis=1), np.argmax(np.zeros((2, 0, 3)), axis=0)
        assertSame(try NDArray.reals([], [0, 3]).argmin(axis: 1), .ints([]))
        assertSame(try NDArray.reals([], [2, 0, 3]).argmax(axis: 0), .ints([], [0, 3]))
    }

    func testPositionsAlongAnAxisThatStays() throws {
        // a = np.array([[3, 1, 2], [0, 5, 4]])
        let a = NDArray.ints([3, 1, 2, 0, 5, 4], [2, 3])
        // np.argmin(a, axis=0, keepdims=True), np.argmax(a, axis=-1, keepdims=True)
        assertSame(try a.argmin(axis: 0, keepdims: true), .ints([1, 0, 0], [1, 3]))
        assertSame(try a.argmax(axis: -1, keepdims: true), .ints([0, 1], [2, 1]))
        assertSame(try a.argmax(axis: -1, keepdims: false), .ints([0, 1]))
        assertSame(try argmin(a, axis: 0, keepdims: true), .ints([1, 0, 0], [1, 3]))
        assertSame(try argmax(a, axis: -1, keepdims: true), .ints([0, 1], [2, 1]))
        // np.argmin(np.array(5), axis=0, keepdims=True)
        assertSame(try NDArray.ints([5], []).argmin(axis: 0, keepdims: true), .ints([0], []))
    }

    /// The first `NaN` of a slice counts, and the first of equal elements.
    func testPositionsAlongAnAxisOfEveryDtype() throws {
        // np.argmin(a, axis=axis), np.argmax(a, axis=axis) for the axes 0 and 1
        let cases: [(NDArray, [[Int64]], [[Int64]])] = [
            (.reals([nan, 1, 0, 2, nan, nan], [2, 3]), [[0, 1, 1], [0, 1]], [[0, 1, 1], [0, 1]]),
            (
                .ints([(1 << 53) + 1, 1 << 53, 1 << 53, .max], [2, 2]), [[1, 0], [1, 0]],
                [[0, 1], [0, 1]]
            ),
            (.bools([1, 0, 1, 0, 0, 1], [2, 3]), [[1, 0, 0], [1, 0]], [[0, 0, 0], [0, 2]]),
            (.dates([100, nan, 50, 1, 3, 2], [2, 3]), [[1, 0, 1], [1, 0]], [[0, 0, 0], [1, 1]]),
            (
                .complexes([1, 1, nan, 3, 0, nan], [2, -1, 1, 0, nan, nan], [3, 2]),
                [[1, 2], [1, 0, 0]], [[1, 2], [0, 0, 0]]
            ),
        ]
        for (a, smallest, largest) in cases {
            for axis in 0..<2 {
                assertSame(try a.argmin(axis: axis), .ints(smallest[axis]), "\(a.storage) \(axis)")
                assertSame(try a.argmax(axis: axis), .ints(largest[axis]), "\(a.storage) \(axis)")
            }
        }
    }

    func testSortingPositions() {
        // np.argsort(a, kind="stable")
        let cases: [(NDArray, [Int64])] = [
            (.reals([nan, 1, nan, 0]), [3, 1, 0, 2]), (.reals([1.5, nan, -2]), [2, 0, 1]),
            (.reals([0, -0.0]), [0, 1]), (.reals([inf, nan, -inf]), [2, 0, 1]),
            (.ints([.max, .max - 1, .min]), [2, 1, 0]), (.bools([1, 0, 1, 0]), [1, 3, 0, 2]),
            (.dates([100, nan, 50]), [2, 0, 1]), (.complexes([1, 1, 0], [2, -1, 5]), [2, 1, 0]),
            // Without NaN first, then with NaN in the imaginary part, the real one, and both.
            (
                .complexes([nan, nan, nan, 3, 1, 2, 2, inf], [nan, 2, 1, nan, nan, 1, 0, 0]),
                [6, 5, 7, 4, 3, 2, 1, 0]
            ),
            (.reals([]), []), (.reals([5], []), [0]),
            // np.argsort(np.array([[3, 1], [2, 0]]), axis=None)
            (NDArray.ints([3, 1, 2, 0], [2, 2]).flatten(), [3, 1, 2, 0]),
        ]
        for (a, positions) in cases {
            assertSame(a.argsort(), .ints(positions), "\(a.storage)")
        }
        // np.argsort(np.array([[3, 1], [2, 0]]))
        assertSame(NDArray.ints([3, 1, 2, 0], [2, 2]).argsort(), .ints([1, 0, 1, 0], [2, 2]))
    }

    // MARK: - Median

    func testMedians() throws {
        // np.median(a)
        let cases: [(NDArray, NDArray)] = [
            (.reals([3, 1, 2, 10]), .reals([2.5], [])), (.ints([7, -7, 5]), .reals([5], [])),
            (.ints([.min, .max]), .reals([0], [])), (.bools([1, 0]), .reals([0.5], [])),
            (.bools([1], []), .reals([1], [])), (.reals([inf, inf]), .reals([inf], [])),
            (.reals([-inf, inf]), .reals([nan], [])), (.reals([]), .reals([nan], [])),
            (.reals([1e308, 1.7e308]), .reals([inf], [])),
            (.reals([1.7e308]), .reals([1.7e308], [])),
            (.complexes([1, 1, 1], [2, -4, 0]), .complexes([1], [0], [])),
            (.complexes([1, 3], [2, 4]), .complexes([2], [3], [])),
            (.complexes([], []), .complexes([nan], [nan], [])),
            // The NaN that sorts last is the result.
            (.complexes([1, 5], [2, nan]), .complexes([5], [nan], [])),
            (.complexes([nan, 5], [3, nan]), .complexes([nan], [3], [])),
        ]
        for (a, want) in cases {
            assertSame(try a.median(), want, "\(a.storage)")
            assertSame(try median(a), want, "\(a.storage)")
        }
    }

    // MARK: - Percentiles

    func testPercentilesHaveNoDimensions() throws {
        // np.percentile(np.array([1, 2, 4, 8]), 30), np.quantile of the same and 0.3
        let a = NDArray.ints([8, 1, 4, 2])
        assertSame(try a.percentile(30), .reals([1.9], []))
        assertSame(try a.quantile(0.3), .reals([1.9], []))
        assertSame(try percentile(a, 30), .reals([1.9], []))
        assertSame(try quantile(a, 0.3), .reals([1.9], []))
        // np.percentile(np.array([0.1, 0.7, 0.3]), 33)
        assertSame(
            try NDArray.reals([0.1, 0.7, 0.3]).percentile(33), .reals([0.23199999999999998], []))
        // np.percentile(np.array(5.), 50)
        assertSame(try NDArray.reals([5], []).percentile(50), .reals([5], []))
    }

    /// Between an infinity and its neighbour, NumPy computes with their difference.
    func testPercentilesBesideAnInfinity() throws {
        // np.percentile(np.array(values), q)
        let cases: [([Double], Double, Double)] = [
            ([1, inf], 0, nan), ([1, inf], 75, nan), ([1, inf], 100, nan), ([inf], 0, nan),
            ([1, 2, inf], 25, 1.5), ([1, 2, inf], 40, 1.8), ([1, 2, inf], 50, nan),
            ([1, 2, inf], 75, nan), ([-inf, 1], 25, nan), ([-inf, 1], 75, -inf),
            ([-inf, 1], 100, 1), ([-inf, 1, 2], 25, -inf), ([-inf, 1, 2], 50, 1),
            ([-inf, 1, 2], 75, 1.5), ([-inf, -inf, 1], 25, nan), ([-inf, inf], 50, nan),
        ]
        for (values, q, want) in cases {
            assertSame(try NDArray(values).percentile(q), .reals([want], []), "\(q) of \(values)")
        }
    }

    /// Sorting is exact. The difference of two neighbours wraps, as in NumPy.
    func testPercentilesOfLargeWholeNumbers() throws {
        // np.percentile(np.array([2**63 - 1, 2**63 - 2]), 100)
        assertSame(
            try NDArray.ints([.max, .max - 1]).percentile(100),
            .reals([9.223372036854775807e18], []))
        // np.percentile(np.array([-2**63, 2**63 - 1]), 50)
        assertSame(
            try NDArray.ints([.min, .max]).percentile(50), .reals([9.223372036854775807e18], []))
    }

    func testPercentilesOfDatesAreDates() throws {
        // D = np.array([100, 50, 75], "M8[s]"); np.percentile(D, 50), np.quantile(D, 0.2)
        let dates = NDArray.dates([100, 50, 75])
        assertSame(try dates.percentile(50), .dates([75], []))
        assertSame(try dates.quantile(0.2), .dates([60], []))
        // np.percentile(np.array([100, "NaT", 50], "M8[s]"), 50)
        assertSame(try NDArray.dates([100, nan, 50]).percentile(50), .dates([nan], []))
        // np.percentile(np.array([0, 1_000_000], "M8[us]"), 50) is half a second.
        assertSame(try NDArray.dates([0, 1]).percentile(50), .dates([0.5], []))
    }
}
