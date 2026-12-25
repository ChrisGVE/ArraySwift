//
//  NDArrayIntScalarTests.swift
//  ArraySwiftTests
//
//  Tests for arrays with one whole number: it keeps int64 arrays exact, where a `Double`
//  turns them into float64. Every expected value is what NumPy 2.5.5 gives for the call
//  beside it.
//

import XCTest
@testable import ArraySwift

final class NDArrayIntScalarTests: XCTestCase {

    private let nan = Double.nan
    private let inf = Double.infinity

    // ii = np.array([-2**63, 2**63-1, 2**53+1, 0, -7, 7])
    private let ii = NDArray.ints([.min, .max, 1 << 53 + 1, 0, -7, 7])
    // b = np.array([True, False, True]); f = np.array([1.5, nan, -2.])
    private let b = NDArray.bools([1, 0, 1])
    private let f = NDArray.reals([1.5, .nan, -2])
    // z = np.array([1+2j, 1-1j, 5j]); d = np.array([100, 50, 75], "M8[s]")
    private let z = NDArray.complexes([1, 1, 0], [2, -1, 5])
    private let d = NDArray.dates([100, 50, 75])

    // MARK: - Overloads

    /// Every way to write a number picks one form without help from the reader.
    func testLiteralsAndVariablesPickTheirForm() throws {
        let a = NDArray.ints([1, 2])
        let (whole, fraction): (Int, Double) = (3, 1.5)

        assertSame(try a + 1, .ints([2, 3]))
        assertSame(try 1 + a, .ints([2, 3]))
        assertSame(try a - 1, .ints([0, 1]))
        assertSame(try 1 - a, .ints([0, -1]))
        assertSame(try a * 2, .ints([2, 4]))
        assertSame(try 2 * a, .ints([2, 4]))
        assertSame(try a / 2, .reals([0.5, 1]))
        assertSame(try 2 / a, .reals([2, 1]))
        assertSame(try a + -1, .ints([0, 1]))
        assertSame(try a - 1.5, .reals([-0.5, 0.5]))
        assertSame(try 1.0 + a, .reals([2, 3]))
        assertSame(try a * .pi, .reals([.pi, 2 * .pi]))
        assertSame(try a * whole, .ints([3, 6]))
        assertSame(try whole * a, .ints([3, 6]))
        assertSame(try a * fraction, .reals([1.5, 3]))
        assertSame(try fraction * a, .reals([1.5, 3]))
        assertSame(try a * Double(whole), .reals([3, 6]))
        assertSame(try a + 2 * 3, .ints([7, 8]))
        assertSame(try (2 * a + 1) * 3 - a, .ints([8, 13]))
        assertSame(try (a - 1) / 2 + 0.5, .reals([0.5, 1]))

        assertSame(try a.add(-1), .ints([0, 1]))
        assertSame(try a.add(-1.0), .reals([0, 1]))
        assertSame(try a.subtract(whole), .ints([-2, -1]))
        assertSame(try a.multiply(2), .ints([2, 4]))
        assertSame(try a.divide(2), .reals([0.5, 1]))
        assertSame(try a.scalarDivide(2), .reals([2, 1]))
        assertSame(try a.power(2), .ints([1, 4]))
        assertSame(try a.power(2.0), .reals([1, 4]))
        assertSame(try a.power(whole), .ints([1, 8]))
        assertSame(try a.equal(0), .bools([0, 0]))
        assertSame(try a.equal(1.0), .bools([1, 0]))
        assertSame(try a.greater(whole), .bools([0, 0]))
        assertSame(try a.less(fraction), .bools([1, 0]))

        var c = a
        try c += 1
        try c *= whole
        try c -= 2
        assertSame(c, .ints([4, 7]))
        try c.set(5, at: 0)
        try c.set(6.9, at: [1])
        try c.set(whole, at: -1)
        assertSame(c, .ints([5, 3]))
    }

    // MARK: - Arithmetic

    func testIntegersStayExactAndWrap() throws {
        assertSame(
            try ii + 1, .ints([.min + 1, .min, 9_007_199_254_740_994, 1, -6, 8]))  // ii + 1
        assertSame(try ii - 1, .ints([.max, .max - 1, 1 << 53, -1, -8, 6]))  // ii - 1
        assertSame(try 1 - ii, .ints([-.max, .min + 2, -(1 << 53), 1, 8, -6]))  // 1 - ii
        assertSame(try ii * 2, .ints([0, -2, 18_014_398_509_481_986, 0, -14, 14]))  // ii * 2
        // np.array([7, -7, 5]) / 0, np.array([2**53+1]) / 3, 2 / np.array([0, -7])
        assertSame(try NDArray.ints([7, -7, 5]) / 0, .reals([inf, -inf, inf]))
        assertSame(try NDArray.ints([1 << 53 + 1]) / 3, .reals([3_002_399_751_580_330.5]))
        assertSame(try 2 / .ints([0, -7]), .reals([inf, -0.2857142857142857]))
        // np.array(5) + 1, np.zeros(0, int) + 1
        assertSame(try NDArray.ints([5], []) + 1, .ints([6], []))
        assertSame(try NDArray.ints([]) + 1, .ints([]))
    }

    func testTruthValuesBecomeIntegers() throws {
        assertSame(try b + 1, .ints([2, 1, 2]))  // b + 1
        assertSame(try b - 1, .ints([0, -1, 0]))  // b - 1
        assertSame(try 1 - b, .ints([0, 1, 0]))  // 1 - b
        assertSame(try b * 3, .ints([3, 0, 3]))  // b * 3
        assertSame(try b / 2, .reals([0.5, 0, 0.5]))  // b / 2
        assertSame(try 2 / b, .reals([2, inf, 2]))  // 2 / b
    }

    func testDoublesAndComplexNumbersKeepTheirDtype() throws {
        assertSame(try f + 1, .reals([2.5, nan, -1]))  // f + 1
        assertSame(try 1 - f, .reals([-0.5, nan, 3]))  // 1 - f
        assertSame(try f * 2, .reals([3, nan, -4]))  // f * 2
        assertSame(try f / 2, .reals([0.75, nan, -1]))  // f / 2
        assertSame(try 2 / f, .reals([1.3333333333333333, nan, -1]))  // 2 / f
        assertSame(try z + 1, .complexes([2, 2, 1], [2, -1, 5]))  // z + 1
        assertSame(try 1 - z, .complexes([0, 0, 1], [-2, 1, -5]))  // 1 - z
        assertSame(try z * 2, .complexes([2, 2, 0], [4, -2, 10]))  // z * 2
        assertSame(try z / 2, .complexes([0.5, 0.5, 0], [1, -0.5, 2.5]))  // z / 2
        assertSame(try 2 / z, .complexes([0.4, 1, 0], [-0.8, 1, -0.4]))  // 2 / z
    }

    // MARK: - Powers

    func testPowersKeepIntegers() throws {
        assertSame(try ii.power(3), .ints([0, .max, 27_021_597_764_222_977, 0, -343, 343]))
        assertSame(try b.power(2), .ints([1, 0, 1]))  // np.power(b, 2)
        assertSame(try f.power(2), .reals([2.25, nan, 4]))  // np.power(f, 2)
        assertSame(try NDArray.reals([3, 2]).power(-1), .reals([0.3333333333333333, 0.5]))
        assertSame(try z.power(2), .complexes([-3, 0, -25], [4, -2, 0]))  // np.power(z, 2)
        assertSame(try NDArray.ints([3], []).power(2), .ints([9], []))  // np.power(np.array(3), 2)
        // np.power(ii, -1) raises, but not for an empty array.
        assertInvalidArgument(try ii.power(-1), "power")
        assertInvalidArgument(try b.power(-1), "power")
        assertSame(try NDArray.ints([]).power(-1), .ints([]))
    }

    // MARK: - Comparisons

    private let comparisons: [(NDArray, Int) throws -> NDArray] = [
        { try $0.equal($1) }, { try $0.notEqual($1) }, { try $0.less($1) },
        { try $0.lessEqual($1) }, { try $0.greater($1) }, { try $0.greaterEqual($1) },
    ]

    func testComparisonsWithAnIntAreExact() throws {
        let limit: Int = 1 << 53
        // Each array and number with ==, !=, <, <=, > and >=
        let cases: [(NDArray, Int, [[UInt8]])] = [
            (  // np.array([-2**63, 2**63-1, 2**53+1, 2**53, 0]) against 2**53
                .ints([.min, .max, 1 << 53 + 1, 1 << 53, 0]), limit,
                [
                    [0, 0, 0, 1, 0], [1, 1, 1, 0, 1], [1, 0, 0, 0, 1], [1, 0, 0, 1, 1],
                    [0, 1, 1, 0, 0], [0, 1, 1, 1, 0],
                ]
            ),
            (  // np.array([True, False]) against 2
                .bools([1, 0]), 2, [[0, 0], [1, 1], [1, 1], [1, 1], [0, 0], [0, 0]]
            ),
            (  // np.array([2.**53, nan]) against 2**53+1, which counts as a Double here
                .reals([0x1p53, nan]), limit + 1,
                [[1, 0], [0, 1], [0, 0], [1, 0], [0, 0], [1, 0]]
            ),
            (  // np.array([1+2j, 1-1j, 5j, 1]) against 1
                .complexes([1, 1, 0, 1], [2, -1, 5, 0]), 1,
                [
                    [0, 0, 0, 1], [1, 1, 1, 0], [0, 1, 1, 0], [0, 1, 1, 1], [1, 0, 0, 0],
                    [1, 0, 0, 1],
                ]
            ),
        ]
        for (a, number, table) in cases {
            for (compare, expected) in zip(comparisons, table) {
                assertSame(try compare(a, number), .bools(expected), "\(a.dtype) \(number)")
            }
        }
    }

    // MARK: - In-place operators

    func testInPlaceOperatorsWithAnInt() throws {
        var i = NDArray.ints([7, -7, 5])
        try i += 1  // i += 1
        try i *= 2  // i *= 2
        try i -= 1  // i -= 1
        assertSame(i, .ints([15, -13, 11]))
        // i /= 2: "Cannot cast ufunc 'divide' output"
        assertRefused(try i /= 2, .dtypeMismatch(operation: "/=", lhs: .int64, rhs: .float64))
        assertSame(i, .ints([15, -13, 11]))

        var flags = b
        // b += 1, b -= 1, b *= 1 and b /= 1
        assertRefused(try flags += 1, .dtypeMismatch(operation: "+=", lhs: .bool, rhs: .int64))
        assertRefused(try flags -= 1, .dtypeMismatch(operation: "-=", lhs: .bool, rhs: .int64))
        assertRefused(try flags *= 1, .dtypeMismatch(operation: "*=", lhs: .bool, rhs: .int64))
        assertRefused(try flags /= 1, .dtypeMismatch(operation: "/=", lhs: .bool, rhs: .float64))
        assertSame(flags, b)

        var x = f
        try x += 1
        try x *= 2
        try x -= 1
        try x /= 2
        assertSame(x, .reals([2, nan, -1.5]))  // ((f + 1) * 2 - 1) / 2

        var w = z
        try w *= 2
        try w -= 1
        try w /= 2
        try w += 1
        assertSame(w, .complexes([1.5, 1.5, 0.5], [2, -1, 5]))  // (z * 2 - 1) / 2 + 1
    }

    // MARK: - Dates

    func testDatesMoveByAnInt() throws {
        assertSame(try d + 1, .dates([101, 51, 76]))  // d + 1
        assertSame(try 1 + d, .dates([101, 51, 76]))  // 1 + d
        assertSame(try d - 1, .dates([99, 49, 74]))  // d - 1
        assertSame(try d.add(-1), .dates([99, 49, 74]))
        assertSame(try d.subtract(-1), .dates([101, 51, 76]))
        assertSame(try NDArray.dates([]) + 1, .dates([]))  // np.zeros(0, "M8[s]") + 1
        var moved = d
        try moved += 60  // d += 60
        try moved -= 1  // d -= 1
        assertSame(moved, .dates([159, 109, 134]))
    }

    // MARK: - Writing elements

    func testSetKeepsEveryDigitOfAnInt() throws {
        var i = NDArray.ints([0, 0, 0, 0, 0, 0, 0, 0], [2, 2, 2])
        try i.set(.max, at: 0)  // i.flat[0] = 2**63-1
        try i.set(.min, at: 1, 1, 1)  // i[1, 1, 1] = -2**63
        try i.set(1 << 53 + 1, at: [0, -1, 0])  // i[0, -1, 0] = 2**53+1
        assertSame(i, .ints([.max, 0, 1 << 53 + 1, 0, 0, 0, 0, .min], [2, 2, 2]))
        var matrix = NDArray.ints([1, 2, 3, 4], [2, 2])
        try matrix.set(9, at: -1, 0)
        assertSame(matrix, .ints([1, 2, 9, 4], [2, 2]))
    }

    func testSetAnIntInEveryDtype() throws {
        for (before, after) in [
            (f, NDArray.reals([1.5, nan, 2])), (b, .bools([1, 0, 1])),
            (z, .complexes([1, 1, 2], [2, -1, 0])), (d, .dates([100, 50, 2])),
        ] {
            var a = before
            try a.set(2, at: 2)  // a[2] = 2
            assertSame(a, after)
        }
        var flags = b
        try flags.set(0, at: 0)  // b[0] = 0
        assertSame(flags, .bools([0, 0, 1]))
    }

    func testSetAnIntRefusesPositionsThatDoNotExist() throws {
        var a = NDArray.ints([1, 2, 3, 4], [2, 2])
        let before = a
        assertRefused(try a.set(5, at: 4), .indexOutOfBounds(index: 4, size: 4))
        assertRefused(try a.set(5, at: 0, 2), .indexOutOfBounds(index: 2, size: 2))
        assertInvalidArgument(try a.set(5, at: 0, 0, 0), "set")
        assertInvalidArgument(try a.set(5, at: 0, 0, 0, 0), "set")
        assertInvalidArgument(try a.set(5, at: [0]), "set")
        XCTAssertEqual(a, before)
    }
}
