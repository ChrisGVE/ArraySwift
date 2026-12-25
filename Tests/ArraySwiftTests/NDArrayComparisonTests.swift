//
//  NDArrayComparisonTests.swift
//  ArraySwiftTests
//
//  Tests for the dtype of comparisons, the order of complex numbers and exact int64
//  comparisons. Every expected value is what NumPy 2.5.5 gives for the call beside it.
//

import XCTest
@testable import ArraySwift

final class NDArrayComparisonTests: XCTestCase {

    /// The results of `==`, `!=`, `<`, `<=`, `>` and `>=`, in this order.
    private typealias Table = [[UInt8]]

    private let ofArrays: [(String, (NDArray, NDArray) throws -> NDArray)] = [
        ("equal", { try $0.equal($1) }), ("notEqual", { try $0.notEqual($1) }),
        ("less", { try $0.less($1) }), ("lessEqual", { try $0.lessEqual($1) }),
        ("greater", { try $0.greater($1) }), ("greaterEqual", { try $0.greaterEqual($1) }),
    ]
    private let ofDouble: [(String, (NDArray, Double) throws -> NDArray)] = [
        ("equal", { try $0.equal($1) }), ("notEqual", { try $0.notEqual($1) }),
        ("less", { try $0.less($1) }), ("lessEqual", { try $0.lessEqual($1) }),
        ("greater", { try $0.greater($1) }), ("greaterEqual", { try $0.greaterEqual($1) }),
    ]

    private func check(
        _ a: NDArray, _ b: NDArray, _ table: Table,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        for ((name, compare), row) in zip(ofArrays, table) {
            assertSame(try compare(a, b), .bools(row, a.shape), name, file: file, line: line)
        }
    }

    private func check(
        _ a: NDArray, _ scalar: Double, _ table: Table,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        for ((name, compare), row) in zip(ofDouble, table) {
            assertSame(try compare(a, scalar), .bools(row, a.shape), name, file: file, line: line)
        }
    }

    // MARK: - Dtype and shape

    func testComparisonsGiveTruthValuesForEveryDtype() throws {
        for a in try zerosOfEveryDtype([2, 1]) {
            for b in try zerosOfEveryDtype([3]) where (a.dtype == .date) == (b.dtype == .date) {
                for ((name, compare), holds) in zip(ofArrays, [1, 0, 0, 1, 0, 1] as [UInt8]) {
                    assertSame(
                        try compare(a, b), .bools([UInt8](repeating: holds, count: 6), [2, 3]),
                        "\(a.dtype) \(name) \(b.dtype)")
                }
            }
            if a.dtype == .date { continue }
            for ((name, compare), holds) in zip(ofDouble, [1, 0, 0, 1, 0, 1] as [UInt8]) {
                assertSame(
                    try compare(a, 0.0), .bools([holds, holds], [2, 1]), "\(a.dtype) \(name)")
            }
        }
        // np.less(np.array(5), 6.0), np.less(np.zeros(0), 1.0)
        assertSame(try NDArray.ints([5], []).less(6.0), .bools([1], []))
        assertSame(try NDArray.reals([]).less(1.0), .bools([]))
        // np.less(np.array(5), np.array([6]))
        assertSame(try NDArray.ints([5], []).less(.ints([6])), .bools([1]))
    }

    func testAComparisonIsAMask() throws {
        let a = NDArray.ints([5, -2, 7])
        XCTAssertEqual(try a[mask: a.greater(0.0)].int64Data, [5, 7])
    }

    // MARK: - Complex numbers

    /// The real parts decide, and the imaginary parts if those are equal.
    func testComplexNumbersHaveAnOrder() throws {
        // np.array([1+2j, 1-1j, 5j, 1+2j]) against np.array([1+2j, 5j, 1-1j, 1-1j])
        check(
            .complexes([1, 1, 0, 1], [2, -1, 5, 2]), .complexes([1, 0, 1, 1], [2, 5, -1, -1]),
            [[1, 0, 0, 0], [0, 1, 1, 1], [0, 0, 1, 0], [1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 1]])
        let z = NDArray.complexes([1, 1, 0, 1], [2, -1, 5, 0])
        // z against 1.0
        let withOne: Table = [
            [0, 0, 0, 1], [1, 1, 1, 0], [0, 1, 1, 0], [0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 1],
        ]
        check(z, 1.0, withOne)
        check(z, .reals([1, 1, 1, 1]), withOne)
        // z against np.array([1., 2., 0., 1.])
        check(
            z, .reals([1, 2, 0, 1]),
            [[0, 0, 0, 1], [1, 1, 1, 0], [0, 1, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0], [1, 0, 1, 1]])
        // np.array([[1+2j], [5j]]) < np.array([1., 0.])
        assertSame(
            try NDArray.complexes([1, 0], [2, 5], [2, 1]).less(.reals([1, 0])),
            .bools([0, 0, 1, 0], [2, 2]))
    }

    func testComplexNumbersWithNaNHaveNoOrder() throws {
        let nan = Double.nan
        // np.array([1+2j, nan+1j, nanj, nanj, 1+nanj]) against np.array([1+2j, 2+1j, 1, nanj, 0])
        check(
            .complexes([1, nan, 0, 0, 1], [2, 1, nan, nan, nan]),
            .complexes([1, 2, 1, 0, 0], [2, 1, 0, nan, 0]),
            [
                [1, 0, 0, 0, 0], [0, 1, 1, 1, 1], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0], [1, 0, 0, 0, 0],
            ])
        // np.array([2+1j, 1, 0]) against np.array([nan+1j, nanj, 1+nanj])
        check(
            .complexes([2, 1, 0], [1, 0, 0]), .complexes([nan, 0, 1], [1, nan, nan]),
            [[0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
    }

    // MARK: - Integers and truth values

    /// 2^53 is the last whole number up to which every one has a `Double` of its own.
    private let limit: Int64 = 1 << 53

    func testIntegersCompareExactly() throws {
        // np.array([-2**63, 2**63-1, 2**53+1, 2**63-2]) against
        // np.array([2**63-1, -2**63, 2**53, 2**63-1])
        check(
            .ints([.min, .max, limit + 1, .max - 1]), .ints([.max, .min, limit, .max]),
            [[0, 0, 0, 0], [1, 1, 1, 1], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0], [0, 1, 1, 0]])
    }

    func testIntegersCompareWithDoublesAsDoubles() throws {
        // np.array([2**53+1, 2**63-1, 3]) against np.array([2.**53, 2.**63, 2.5])
        check(
            .ints([limit + 1, .max, 3]), .reals([0x1p53, 0x1p63, 2.5]),
            [[1, 1, 0], [0, 0, 1], [0, 0, 0], [1, 1, 0], [0, 0, 1], [1, 1, 1]])
        // np.array([-2**63, 2**63-1, 2**53+1, 2**53, 0]) against 2.**53
        check(
            .ints([.min, .max, limit + 1, limit, 0]), 0x1p53,
            [
                [0, 0, 1, 1, 0], [1, 1, 0, 0, 1], [1, 0, 0, 0, 1], [1, 0, 1, 1, 1],
                [0, 1, 0, 0, 0], [0, 1, 1, 1, 0],
            ])
    }

    func testTruthValuesCompareAsZeroAndOne() throws {
        // np.array([True, False, True, False]) against np.array([True, True, False, False])
        check(
            .bools([1, 0, 1, 0]), .bools([1, 1, 0, 0]),
            [[1, 0, 0, 1], [0, 1, 1, 0], [0, 1, 0, 0], [1, 1, 0, 1], [0, 0, 1, 0], [1, 0, 1, 1]])
        // np.array([True, False]) against 0.5
        check(
            .bools([1, 0]), 0.5, [[0, 0], [1, 1], [0, 1], [0, 1], [1, 0], [1, 0]])
    }

    // MARK: - Dates

    func testDatesCompareWithDates() throws {
        // np.array(["NaT", 5, 6], "M8[s]") against np.array(["NaT", 6, 6], "M8[s]")
        check(
            .dates([.nan, 5, 6]), .dates([.nan, 6, 6]),
            [[0, 0, 1], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 0], [0, 0, 1]])
    }
}
