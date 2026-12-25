//
//  NDArrayIntegerPowerTests.swift
//  ArraySwiftTests
//
//  Tests for the remainders and powers of whole numbers, which stay exact int64 values,
//  and for the remainders of `Double` values. Every expected value is what NumPy 2.5.5
//  gives for the call beside it.
//

import XCTest
@testable import ArraySwift

final class NDArrayIntegerPowerTests: XCTestCase {

    private let nan = Double.nan
    private let inf = Double.infinity

    // ii = np.array([-2**63, 2**63-1, 2**53+1, 0, -7, 7])
    private let ii = NDArray.ints([.min, .max, 1 << 53 + 1, 0, -7, 7])
    // i = np.array([7, -7, 5]); b = np.array([True, False, True])
    private let i = NDArray.ints([7, -7, 5])
    private let b = NDArray.bools([1, 0, 1])
    // t = np.array([True, True, False])
    private let t = NDArray.bools([1, 1, 0])

    // MARK: - Remainders of integers

    func testRemaindersOfIntegersAreExact() throws {
        let zeros = NDArray.ints([0, 0, 0, 0, 0, 0])
        // np.mod(ii, n) and np.fmod(ii, n)
        let cases: [(Int64, NDArray, NDArray)] = [
            (-1, zeros, zeros), (0, zeros, zeros),
            (7, .ints([6, 0, 5, 0, 0, 0]), .ints([-1, 0, 5, 0, 0, 0])),
            (-7, .ints([-1, 0, -2, 0, 0, 0]), .ints([-1, 0, 5, 0, 0, 0])),
            (
                .min, .ints([0, -1, -9_214_364_837_600_034_815, 0, -7, .min + 7]),
                .ints([0, .max, 1 << 53 + 1, 0, -7, 7])
            ),
            (
                .max, .ints([.max - 1, 0, 1 << 53 + 1, 0, .max - 7, 7]),
                .ints([-1, 0, 1 << 53 + 1, 0, -7, 7])
            ),
        ]
        for (divisor, floored, truncated) in cases {
            assertSame(try ii.floorMod(.ints([divisor])), floored, "floorMod \(divisor)")
            assertSame(try ii.mod(.ints([divisor])), truncated, "mod \(divisor)")
        }
        // np.mod(ii, ii[::-1]), np.fmod(ii, ii[::-1])
        assertSame(try ii.floorMod(ii.flip()), .ints([6, 0, 0, 0, .max - 7, .min + 7]))
        assertSame(try ii.mod(ii.flip()), .ints([-1, 0, 0, 0, -7, 7]))
        // np.mod(i[:, None], np.array([3, -3])), and np.fmod
        let column = try i.reshape([3, 1])
        assertSame(try column.floorMod(.ints([3, -3])), .ints([1, -2, 2, -1, 2, -1], [3, 2]))
        assertSame(try column.mod(.ints([3, -3])), .ints([1, 1, -1, -1, 2, 2], [3, 2]))
        // np.mod(np.zeros(0, int), 0)
        assertSame(try NDArray.ints([]).floorMod(.ints([0])), .ints([]))
    }

    /// NumPy gives int8 for two bool arrays, which does not exist here.
    func testRemaindersOfTruthValuesAreIntegers() throws {
        for remainder in [NDArray.mod, NDArray.floorMod] {
            assertSame(try remainder(b)(t), .ints([0, 0, 0]))  // np.mod(b, t)
            assertSame(try remainder(b)(i), .ints([1, 0, 1]))  // np.mod(b, i)
            assertSame(try remainder(i)(b), .ints([0, 0, 0]))  // np.mod(i, b)
        }
    }

    // MARK: - Remainders of Double values

    func testRemaindersOfDoubles() throws {
        // np.mod(i, np.array([2., 2., -2.])), np.fmod(i, np.array([2., 2., -2.]))
        assertSame(try i.floorMod(.reals([2, 2, -2])), .reals([1, 1, -1]))
        assertSame(try i.mod(.reals([2, 2, -2])), .reals([1, -1, 1]))

        // x = np.array([-4., 4., 0., -0., 5., -5., nan, inf])
        let x = NDArray.reals([-4, 4, 0, -0.0, 5, -5, nan, inf])
        // np.mod(x, n): a remainder of zero has the sign of n.
        let cases: [(Double, [Double])] = [
            (2, [0, 0, 0, 0, 1, 1, nan, nan]), (-2, [-0.0, -0.0, -0.0, -0.0, -1, -1, nan, nan]),
            (inf, [inf, 4, 0, 0, 5, inf, nan, nan]),
            (-inf, [-4, -inf, -0.0, -0.0, -inf, -5, nan, nan]),
            (0, [nan, nan, nan, nan, nan, nan, nan, nan]),
        ]
        for (divisor, expected) in cases {
            assertSame(try x.floorMod(.reals([divisor])), .reals(expected), "\(divisor)")
        }
        // np.fmod(x, 2.)
        assertSame(try x.mod(.reals([2])), .reals([-0.0, 0, 0, -0.0, 1, -1, nan, nan]))
    }

    // MARK: - Powers

    func testPowersOfIntegersAreExactAndWrap() throws {
        // np.power(ii, 2), np.power(ii, 3)
        assertSame(
            try ii.power(.ints([2])), .ints([0, 1, 18_014_398_509_481_985, 0, 49, 49]))
        assertSame(
            try ii.power(.ints([3])), .ints([0, .max, 27_021_597_764_222_977, 0, -343, 343]))
        // np.power(np.array([2, 3, -2, 0, 1, -1, -1, 3]),
        //          np.array([63, 41, 63, 0, 2**63-1, 2**63-1, 2**63-2, 2**63-1]))
        assertSame(
            try NDArray.ints([2, 3, -2, 0, 1, -1, -1, 3])
                .power(.ints([63, 41, 63, 0, .max, .max, .max - 1, .max])),
            .ints([.min, -420_491_770_248_316_829, .min, 1, 1, -1, 1, -6_148_914_691_236_517_205]))
        // np.power(i[:, None], np.array([0, 1, 2]))
        assertSame(
            try i.reshape([3, 1]).power(.ints([0, 1, 2])),
            .ints([1, 7, 49, 1, -7, 49, 1, 5, 25], [3, 3]))
    }

    func testPowersOfTruthValuesAreIntegers() throws {
        assertSame(try b.power(t), .ints([1, 0, 1]))  // np.power(b, t) is int8 in NumPy
        assertSame(try i.power(b), .ints([7, 1, 5]))  // np.power(i, b)
        assertSame(try b.power(.ints([1])), .ints([1, 0, 1]))  // np.power(b, np.array([1]))
    }

    func testPowersWithADoubleAreDoubles() throws {
        assertSame(try i.power(2.0), .reals([49, 49, 25]))  // np.power(i, 2.0)
        assertSame(try b.power(0.5), .reals([1, 0, 1]))  // np.power(b, 0.5)
        assertSame(try NDArray.reals([3], []).power(2.0), .reals([9], []))
    }

    func testNegativePowersOfNothing() throws {
        // np.power(np.zeros((0, 2), int), np.array([-1, 2]))
        assertSame(try NDArray.ints([], [0, 2]).power(.ints([-1, 2])), .ints([], [0, 2]))
    }
}
