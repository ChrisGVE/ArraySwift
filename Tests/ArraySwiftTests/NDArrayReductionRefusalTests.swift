//
//  NDArrayReductionRefusalTests.swift
//  ArraySwiftTests
//
//  Tests for what the reductions refuse, and for arguments that NumPy only warns about.
//

import XCTest
@testable import ArraySwift

final class NDArrayReductionRefusalTests: XCTestCase {

    // MARK: - Dates

    /// numpy.sum(dates), numpy.mean(dates), numpy.cumsum(dates): dates cannot be added.
    func testReductionsThatAddOrMultiplyRefuseDates() throws {
        let functions: [(String, (NDArray) throws -> Any)] = [
            ("sum", { try $0.sum() }), ("sum", { try sum($0) }), ("sum", { try $0.sum(axis: 0) }),
            ("sum", { try sum($0, axis: 0) }), ("sum", { try $0.sum(axis: 0, keepdims: true) }),
            ("complexSum", { try $0.complexSum() }), ("prod", { try $0.prod() }),
            ("prod", { try prod($0) }), ("prod", { try $0.prod(axis: 0) }),
            ("complexProd", { try $0.complexProd() }), ("mean", { try $0.mean() }),
            ("mean", { try mean($0) }), ("mean", { try $0.mean(axis: 0) }),
            ("complexMean", { try $0.complexMean() }), ("variance", { try $0.variance() }),
            ("variance", { try variance($0) }), ("variance", { try $0.variance(axis: 0) }),
            ("std", { try $0.std() }), ("std", { try std($0) }), ("std", { try $0.std(axis: 0) }),
            ("cumsum", { try $0.cumsum() }), ("cumsum", { try cumsum($0) }),
            ("cumsum", { try $0.cumsum(axis: 0) }), ("cumprod", { try $0.cumprod() }),
            ("cumprod", { try cumprod($0) }), ("cumprod", { try $0.cumprod(axis: 0) }),
            ("median", { try $0.median() }), ("median", { try median($0) }),
            ("median", { try $0.median(axis: 0) }),
        ]
        for shape in [[3], [0], [2, 0]] {
            let dates = try NDArray.zeros(shape, dtype: .date)
            for (name, function) in functions {
                assertRefused(
                    try function(dates), .unsupportedDtype(operation: name, dtype: .date), name)
            }
        }
    }

    /// Dates have an order, so these are fine in NumPy too.
    func testReductionsByOrderAcceptDates() throws {
        let dates = try NDArray(shape: [3], dateIntervals: [30, 10, 20])
        XCTAssertEqual(try [dates.min(), dates.max(), dates.ptp()].map { try $0.item() }, [10, 30, 20])
        XCTAssertEqual(try [dates.argmin(), dates.argmax()], [1, 0])
        XCTAssertEqual(try dates.percentile(50).item(), 20)
        XCTAssertEqual(try dates.diff().real, [-20, 10])
        XCTAssertEqual(dates.argsort().int64Data, [1, 2, 0])
        XCTAssertEqual(try dates.max(axis: 0).real, [30])
    }

    // MARK: - Nothing to choose from

    /// "zero-size array to reduction operation minimum which has no identity"
    func testOrderStatisticsRefuseEmptyArrays() throws {
        let functions: [(String, (NDArray) throws -> Any)] = [
            ("min", { try $0.min() }), ("min", { try min($0) }), ("max", { try $0.max() }),
            ("max", { try max($0) }), ("argmin", { try $0.argmin() }),
            ("argmin", { try argmin($0) }), ("argmin", { try $0.argminArray() }),
            ("argmax", { try $0.argmax() }), ("argmax", { try argmax($0) }),
            ("argmax", { try $0.argmaxArray() }), ("ptp", { try $0.ptp() }),
            ("percentile", { try $0.percentile(50) }), ("percentile", { try percentile($0, 50) }),
            ("quantile", { try $0.quantile(0.5) }), ("quantile", { try quantile($0, 0.5) }),
        ]
        for shape in [[0], [2, 0], [0, 2]] {
            let empty = try NDArray.zeros(shape)
            for (name, function) in functions { assertEmpty(try function(empty), name) }
        }
    }

    func testOrderStatisticsRefuseAnAxisWithoutElements() throws {
        let functions: [(String, (NDArray, Int) throws -> NDArray)] = [
            ("min", { try $0.min(axis: $1) }), ("min", { try $0.min(axis: $1, keepdims: true) }),
            ("max", { try $0.max(axis: $1) }), ("max", { try $0.max(axis: $1, keepdims: true) }),
            ("ptp", { try $0.ptp(axis: $1) }), ("ptp", { try ptp($0, axis: $1) }),
            ("argmin", { try $0.argmin(axis: $1) }), ("argmin", { try argmin($0, axis: $1) }),
            ("argmax", { try $0.argmax(axis: $1) }), ("argmax", { try argmax($0, axis: $1) }),
        ]
        for dtype in [ArrayDType.float64, .int64, .complex128, .date] {
            for (name, function) in functions {
                // numpy.min(numpy.zeros((2, 0)), axis=1), numpy.min(numpy.zeros((0, 0)), axis=1)
                for (shape, axis) in [([2, 0], 1), ([2, 0], -1), ([0, 2], 0), ([0, 0], 1), ([0], 0)] {
                    assertEmpty(try function(NDArray.zeros(shape, dtype: dtype), axis), name)
                }
                // numpy.min(numpy.zeros((2, 0)), axis=0).shape
                let result = try function(NDArray.zeros([2, 0], dtype: dtype), 0)
                XCTAssertEqual(result.size, 0, name)
            }
        }
    }

    /// "index -1 is out of bounds for axis 0 with size 0"
    func testPercentilesRefuseAnAxisWithoutElements() throws {
        let functions: [(String, (NDArray, Int) throws -> NDArray)] = [
            ("percentile", { try $0.percentile(50, axis: $1) }),
            ("percentile", { try percentile($0, 50, axis: $1) }),
            ("quantile", { try $0.quantile(0.5, axis: $1) }),
            ("quantile", { try quantile($0, 0.5, axis: $1) }),
        ]
        for dtype in [ArrayDType.float64, .int64, .date] {
            for (name, function) in functions {
                // numpy.percentile(numpy.zeros((2, 0)), 50, axis=1)
                for (shape, axis) in [([2, 0], 1), ([2, 0], -1), ([0, 2], 0), ([0, 0], 1), ([0], 0)] {
                    assertEmpty(try function(NDArray.zeros(shape, dtype: dtype), axis), name)
                }
            }
        }
    }

    /// numpy.sum of nothing is 0, numpy.prod 1, and numpy.mean warns and gives NaN.
    func testOtherReductionsOfNothing() throws {
        let empty = try NDArray.zeros([2, 0])
        XCTAssertEqual(try empty.sum().item(), 0)
        XCTAssertEqual(try empty.prod().item(), 1)
        for value in try [
            empty.mean().item(), empty.variance(), empty.std(), empty.median().item(),
            empty.complexMean().real,
        ] { XCTAssertTrue(value.isNaN) }
        XCTAssertEqual(try empty.sum(axis: 1).real, [0, 0])
        XCTAssertEqual(try empty.prod(axis: 1).real, [1, 1])
        XCTAssertEqual(try empty.all(axis: 1).real, [1, 1])
        XCTAssertEqual(try empty.any(axis: 1).real, [0, 0])
        XCTAssertTrue(try empty.mean(axis: 1).real.allSatisfy { $0.isNaN })
        XCTAssertTrue(try empty.variance(axis: 1).real.allSatisfy { $0.isNaN })
        XCTAssertEqual(try empty.mean(axis: 0).shape, [0])
        XCTAssertEqual(try empty.cumsum(axis: 1).shape, [2, 0])
    }

    // MARK: - Arguments

    /// NumPy warns about too few degrees of freedom and divides by 0.
    func testAnyDdofGivesAValue() throws {
        let (inf, nan) = (Double.infinity, Double.nan)
        // numpy.var(values, ddof=ddof)
        let cases: [([Double], Int, Double)] = [
            ([0, 1, 2], 3, inf), ([0, 1, 2], 5, inf), ([0, 1, 2], .max, inf), ([1, 1], 2, nan),
            ([0, 1, 2], -1, 0.5), ([0, 1, 2], .min, 0), ([], 1, nan), ([], -1, 0),
        ]
        for (values, ddof, want) in cases {
            let a = NDArray(values)
            for got in try [
                a.variance(ddof: ddof), a.std(ddof: ddof) * a.std(ddof: ddof),
                a.variance(axis: 0, ddof: ddof).real[0],
                a.promoteToComplex().variance(ddof: ddof),
                a.promoteToComplex().variance(axis: 0, ddof: ddof).real[0],
            ] {
                XCTAssertTrue(
                    Swift.abs(got - want) < 1e-15 || got == want || got.isNaN && want.isNaN,
                    "ddof \(ddof) of \(values): \(got)")
            }
        }
    }

    /// "Percentiles must be in the range [0, 100]"
    func testPercentileRefusesPositionsOutsideTheRange() throws {
        let a = NDArray([1.0, 2.0])
        for q in [-0.1, 100.1, .nan, .infinity, -.infinity] {
            assertInvalidArgument(try a.percentile(q), "percentile")
            assertInvalidArgument(try percentile(a, q), "percentile")
        }
        for q in [-0.001, 1.001, 50, .nan, .infinity] {
            assertInvalidArgument(try a.quantile(q), "quantile")
            assertInvalidArgument(try quantile(a, q), "quantile")
        }
        XCTAssertEqual(
            try [a.percentile(-0.0), a.percentile(100), a.quantile(1)].map { try $0.item() },
            [1, 2, 2])
    }

    /// numpy.percentile(z, 50) and numpy.ptp(bools) raise.
    func testOrderStatisticsRefuseDtypesWithoutDistances() throws {
        for dtype in [ArrayDType.complex128, .bool] {
            let a = try NDArray.ones([2], dtype: dtype)
            assertRefused(
                try a.percentile(50), .unsupportedDtype(operation: "percentile", dtype: dtype))
            assertRefused(
                try a.quantile(0.5), .unsupportedDtype(operation: "quantile", dtype: dtype))
        }
        let bools = try NDArray.ones([2], dtype: .bool)
        assertRefused(try bools.ptp(), .unsupportedDtype(operation: "ptp", dtype: .bool))
        assertRefused(try bools.ptp(axis: 0), .unsupportedDtype(operation: "ptp", dtype: .bool))
    }

    func testDiffRefusesANegativeOrder() throws {
        let a = try NDArray(shape: [2, 2], int64Data: [1, 2, 4, 8])
        for n in [-1, .min] {
            // numpy.diff(a, n=-1): "order must be non-negative but got -1"
            assertInvalidArgument(try a.diff(n: n), "diff")
            assertInvalidArgument(try a.diff(n: n, axis: 0), "diff")
            assertInvalidArgument(try diff(a, n: n), "diff")
            assertInvalidArgument(try diff(a, n: n, axis: 0), "diff")
        }
        // numpy.diff(a, n=0) gives a back, before it looks at the axis.
        XCTAssertEqual(try a.diff(n: 0, axis: 7), a)
        XCTAssertEqual(try a.diff(n: 0), a.flatten())
        // numpy.diff(a, n=1 << 62, axis=0).shape
        XCTAssertEqual(try a.diff(n: .max, axis: 0).shape, [0, 2])
        XCTAssertEqual(try a.diff(n: .max).shape, [0])
        // numpy.diff(numpy.array(1.0)): "diff requires input that is at least one dimensional"
        assertInvalidArgument(try NDArray(shape: [], data: [1]).diff(), "diff")
    }

    func testAllcloseRefusals() throws {
        let (two, three) = (NDArray([1.0, 2.0]), NDArray([1.0, 2.0, 3.0]))
        // numpy.allclose(numpy.ones(2), numpy.ones(3))
        assertRefused(
            try NDArray.allclose(two, three), .broadcastFailure(shapes: [[2], [3]]))
        assertRefused(try allclose(three, two), .broadcastFailure(shapes: [[3], [2]]))
        let dates = try NDArray.ones([2], dtype: .date)
        for (a, b) in [(dates, dates), (two, dates), (dates, two)] {
            assertRefused(
                try NDArray.allclose(a, b), .unsupportedDtype(operation: "allclose", dtype: .date))
        }
    }

    // MARK: - Helpers

    private func assertEmpty<T>(
        _ expression: @autoclosure () throws -> T, _ operation: String, line: UInt = #line
    ) {
        XCTAssertThrowsError(try expression(), operation, line: line) { error in
            guard case NDArrayError.insufficientSize(operation, 0, _) = error else {
                return XCTFail("\(operation): \(error)", line: line)
            }
        }
    }

    // MARK: - Empty arrays with a long axis

    /// numpy.zeros((1 << 59, 0)).sum(axis=1) raises MemoryError.
    func testReductionsRefuseResultsThatAreTooLarge() throws {
        let reductions: [(String, (NDArray) throws -> NDArray)] = [
            ("sum(axis:)", { try $0.sum(axis: 1) }), ("prod(axis:)", { try $0.prod(axis: 1) }),
            ("mean(axis:)", { try $0.mean(axis: 1) }),
            ("variance(axis:ddof:)", { try $0.variance(axis: 1) }),
            ("variance(axis:ddof:)", { try $0.std(axis: -1) }),
            ("all(axis:)", { try $0.all(axis: 1) }), ("any(axis:)", { try $0.any(axis: 1) }),
            ("sum(axis:)", { try $0.sum(axis: 1, keepdims: true) }),
        ]
        for dtype in [ArrayDType.float64, .complex128, .int64, .bool] {
            let a = try NDArray.zeros([1 << 59, 0], dtype: dtype)
            for (name, reduce) in reductions {
                assertInvalidArgument(try reduce(a), name, "\(dtype) \(name)")
            }
            XCTAssertEqual(try a.sum(axis: 0).shape, [0])
        }
    }

    /// The work must depend on the elements, of which there are none.
    func testLongEmptyArraysTakeNoTime() throws {
        for dtype in ArrayDType.allCases {
            let rows = try NDArray.zeros([1 << 40, 0], dtype: dtype)
            try XCTAssertEqual(rows[0..<(1 << 40), 0..<0].shape, [1 << 40, 0])
        }
        let (long, none) = try (NDArray.zeros([1 << 40, 0]), NDArray.zeros([0, 0]))
        try XCTAssertEqual(long.inner(none).shape, [1 << 40, 0])
        try XCTAssertEqual(long.dot(none).shape, [1 << 40, 0])
        try XCTAssertEqual(NDArray.zeros([1 << 40, 1, 0]).dot(none).shape, [1 << 40, 1, 0])
        let a = try NDArray.zeros([0, 1 << 40])
        try XCTAssertEqual(a.diff(n: (1 << 40) - 1, axis: 1).shape, [0, 1])
        try XCTAssertEqual(a.diff(n: 2, axis: 1).shape, [0, (1 << 40) - 2])
        try XCTAssertEqual(a.diff(n: 1, axis: 0).shape, [0, 1 << 40])
    }
}
