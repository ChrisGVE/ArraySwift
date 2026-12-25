//
//  NDArrayArithmeticDTypeTests.swift
//  ArraySwiftTests
//
//  Tests for the dtype and the values of + - * / with bool arrays, dates, complex numbers
//  and a `Double`. Every expected value is what NumPy 2.5.5 gives for the call beside it.
//

import XCTest
@testable import ArraySwift

final class NDArrayArithmeticDTypeTests: XCTestCase {

    private let nan = Double.nan
    private let inf = Double.infinity

    // b = np.array([True, False, True]); t = np.array([True, True, False])
    private let b = NDArray.bools([1, 0, 1])
    private let t = NDArray.bools([1, 1, 0])
    // i = np.array([7, -7, 5]); z = np.array([1+2j, 1-1j, 5j])
    private let i = NDArray.ints([7, -7, 5])
    private let z = NDArray.complexes([1, 1, 0], [2, -1, 5])
    // d = np.array([100, 50, 75], "M8[s]")
    private let d = NDArray.dates([100, 50, 75])

    // MARK: - Truth values

    func testSumAndProductOfTruthValues() throws {
        assertSame(try b + t, .bools([1, 1, 1]))  // b + t is "or"
        assertSame(try b * t, .bools([1, 0, 0]))  // b * t is "and"
        assertSame(try b / t, .reals([1, 0, inf]))  // b / t
        // b[:, None] + t, b[:, None] * t
        let column = try b.reshape([3, 1])
        assertSame(try column + t, .bools([1, 1, 1, 1, 1, 0, 1, 1, 1], [3, 3]))
        assertSame(try column * t, .bools([1, 1, 0, 0, 0, 0, 1, 1, 0], [3, 3]))
        // np.array(True) + np.array(True), np.zeros(0, bool) * np.zeros(0, bool)
        assertSame(try NDArray.bools([1], []) + .bools([1], []), .bools([1], []))
        assertSame(try NDArray.bools([]) * .bools([]), .bools([]))
        // With numbers they count as 0 and 1: b + i, b * z
        assertSame(try b + i, .ints([8, -7, 6]))
        assertSame(try b * z, .complexes([1, 0, 0], [2, 0, 5]))
    }

    func testInPlaceOperatorsOnTruthValues() throws {
        var a = b
        try a += t  // b += t
        assertSame(a, .bools([1, 1, 1]))
        try a *= t  // b *= t
        assertSame(a, .bools([1, 1, 0]))
    }

    // MARK: - A Double and an array

    func testDoubleWithIntegersAndTruthValues() throws {
        assertSame(try i * 2.0, .reals([14, -14, 10]))  // i * 2.0
        assertSame(try i - 0.5, .reals([6.5, -7.5, 4.5]))  // i - 0.5
        assertSame(try 0.5 - i, .reals([-6.5, 7.5, -4.5]))  // 0.5 - i
        assertSame(try i / 2.0, .reals([3.5, -3.5, 2.5]))  // i / 2.0
        assertSame(try 2.0 / i, .reals([0.2857142857142857, -0.2857142857142857, 0.4]))
        assertSame(try b + 0.5, .reals([1.5, 0.5, 1.5]))  // b + 0.5
        assertSame(try b - 0.5, .reals([0.5, -0.5, 0.5]))  // b - 0.5
        assertSame(try 2.5 - b, .reals([1.5, 2.5, 1.5]))  // 2.5 - b
        assertSame(try 1.0 / b, .reals([1, inf, 1]))  // 1.0 / b
    }

    /// The imaginary part used to be lost.
    func testDoubleWithComplexNumbers() throws {
        assertSame(try z + 1.5, .complexes([2.5, 2.5, 1.5], [2, -1, 5]))  // z + 1.5
        assertSame(try 1.5 + z, .complexes([2.5, 2.5, 1.5], [2, -1, 5]))  // 1.5 + z
        assertSame(try z - 1.5, .complexes([-0.5, -0.5, -1.5], [2, -1, 5]))  // z - 1.5
        assertSame(try 1.5 - z, .complexes([0.5, 0.5, 1.5], [-2, 1, -5]))  // 1.5 - z
        assertSame(try z * 2.0, .complexes([2, 2, 0], [4, -2, 10]))  // z * 2.0
        assertSame(try z / 2.0, .complexes([0.5, 0.5, 0], [1, -0.5, 2.5]))  // z / 2.0
        assertSame(try 2.0 / z, .complexes([0.4, 1, 0], [-0.8, 1, -0.4]))  // 2.0 / z
        // np.array(1+2j) * 2.0
        assertSame(try NDArray.complexes([1], [2], []) * 2.0, .complexes([2], [4], []))
    }

    func testMethodsWithADoubleGiveWhatTheOperatorsGive() throws {
        for a in [b, i, z, .reals([1.5, nan, -2], [3, 1])] {
            assertSame(try a.add(1.5), try a + 1.5)
            assertSame(try a.subtract(1.5), try a - 1.5)
            assertSame(try a.multiply(1.5), try a * 1.5)
            assertSame(try a.divide(1.5), try a / 1.5)
            assertSame(try a.scalarDivide(1.5), try 1.5 / a)
        }
    }

    func testInPlaceOperatorsWithADoubleKeepTheDtype() throws {
        typealias InPlace = (inout NDArray, Double) throws -> Void
        let operators: [(String, InPlace)] = [
            ("+=", { try $0 += $1 }), ("-=", { try $0 -= $1 }),
            ("*=", { try $0 *= $1 }), ("/=", { try $0 /= $1 }),
        ]
        for (name, operation) in operators {
            // i += 1.0, b += 1.0: "Cannot cast ufunc output"
            for before in [i, b] {
                var a = before
                assertRefused(
                    try operation(&a, 2),
                    .dtypeMismatch(operation: name, lhs: before.dtype, rhs: .float64), name)
                XCTAssertEqual(a, before, "changed by a refused \(name)")
            }
            for before in [z, .reals([1.5, 2, 3])] {
                var a = before
                try operation(&a, 2)
                XCTAssertEqual(a.dtype, before.dtype)
            }
        }
        var a = z
        try a += 1.5  // z += 1.5
        assertSame(a, .complexes([2.5, 2.5, 1.5], [2, -1, 5]))
    }

    // MARK: - Dates

    func testDatesMoveByWholeSeconds() throws {
        assertSame(try d + i, .dates([107, 43, 80]))  // d + i
        assertSame(try i + d, .dates([107, 43, 80]))  // i + d
        assertSame(try d - i, .dates([93, 57, 70]))  // d - i
        assertSame(try d + b, .dates([101, 50, 76]))  // d + b
        assertSame(try d - b, .dates([99, 50, 74]))  // d - b
        // d + np.array([[1], [2]])
        assertSame(try d + .ints([1, 2], [2, 1]), .dates([101, 51, 76, 102, 52, 77], [2, 3]))
        // np.array(["NaT"], "M8[s]") + np.array([1])
        assertSame(try NDArray.dates([.nan]) + .ints([1]), .dates([.nan]))
        // d - d has the dtype timedelta64 in NumPy.
        assertSame(try d - d, .reals([0, 0, 0]))
    }

    func testInPlaceOperatorsMoveDates() throws {
        var a = d
        try a += i  // d += i
        assertSame(a, .dates([107, 43, 80]))
        try a -= b  // d -= b
        assertSame(a, .dates([106, 43, 79]))
        // d -= d: "Cannot cast ufunc 'subtract' output"
        assertRefused(try a -= d, .dtypeMismatch(operation: "-=", lhs: .date, rhs: .float64))
        assertSame(a, .dates([106, 43, 79]))
    }

    // MARK: - Complex division

    func testComplexDivisionByZeroAndInfinity() throws {
        let values = NDArray.complexes([1, -3, inf, 0, -0.0], [2, 0.5, 1, 0, 0])
        // np.array([1+2j, -3+0.5j, inf+1j, 0, complex(-0., 0.)]) / 0.0
        assertSame(
            try values / 0.0,
            .complexes([inf, -inf, inf, nan, nan], [inf, inf, inf, nan, nan]))
        // 1.0 / np.array([1+2j, inf+1j, 1+infj, 0, nan+1j])
        assertSame(
            try 1.0 / .complexes([1, inf, 1, 0, nan], [2, 1, inf, 0, 1]),
            .complexes([0.2, 0, 0, inf, nan], [-0.4, 0, -0.0, nan, nan]))
        // np.array([1+2j, inf+1j]) / inf
        assertSame(try NDArray.complexes([1, inf], [2, 1]) / inf, .complexes([0, nan], [0, nan]))
    }

    /// The squared modulus of these divisors is too large or too small for a `Double`.
    func testComplexDivisionByLargeAndSmallNumbers() throws {
        let w = NDArray.complexes([1e200, 1e-200], [-1e200, 1e-200])
        assertSame(try 1.0 / w, .complexes([5e-201, 5e199], [5e-201, -5e199]))  // 1.0 / w
        assertSame(try w / w, .complexes([1, 1], [0, 0]))  // w / w
        // w / 3.0
        assertSame(
            try w / 3.0,
            .complexes(
                [3.333333333333333e+199, 3.333333333333333e-201],
                [-3.333333333333333e+199, 3.333333333333333e-201]))
    }
}
