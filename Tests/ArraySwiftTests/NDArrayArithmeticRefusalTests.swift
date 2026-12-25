//
//  NDArrayArithmeticRefusalTests.swift
//  ArraySwiftTests
//
//  Tests for what arithmetic, operators, comparisons and products refuse.
//

import XCTest
@testable import ArraySwift

final class NDArrayArithmeticRefusalTests: XCTestCase {

    private typealias Binary = (NDArray, NDArray) throws -> NDArray

    /// Every function of two arrays that broadcasts.
    private let broadcasting: [(String, Binary)] = [
        ("add", { try $0.add($1) }), ("subtract", { try $0.subtract($1) }),
        ("multiply", { try $0.multiply($1) }), ("divide", { try $0.divide($1) }),
        ("power", { try $0.power($1) }), ("floorDivide", { try $0.floorDivide($1) }),
        ("mod", { try $0.mod($1) }), ("floorMod", { try $0.floorMod($1) }),
        ("arctan2", { try $0.arctan2($1) }), ("arctan2", { try arctan2($0, $1) }),
        ("+", { try $0 + $1 }), ("-", { try $0 - $1 }),
        ("*", { try $0 * $1 }), ("/", { try $0 / $1 }),
        ("equal", { try $0.equal($1) }), ("notEqual", { try $0.notEqual($1) }),
        ("less", { try $0.less($1) }), ("lessEqual", { try $0.lessEqual($1) }),
        ("greater", { try $0.greater($1) }), ("greaterEqual", { try $0.greaterEqual($1) }),
        ("equal", { try equal($0, $1) }), ("notEqual", { try notEqual($0, $1) }),
        ("less", { try less($0, $1) }), ("lessEqual", { try lessEqual($0, $1) }),
        ("greater", { try greater($0, $1) }), ("greaterEqual", { try greaterEqual($0, $1) }),
        ("logicalAnd", { try $0.logicalAnd($1) }), ("logicalOr", { try $0.logicalOr($1) }),
        ("logicalXor", { try $0.logicalXor($1) }), ("logicalAnd", { try logicalAnd($0, $1) }),
        ("logicalOr", { try logicalOr($0, $1) }), ("logicalXor", { try logicalXor($0, $1) }),
    ]

    // MARK: - Shapes

    /// numpy.add(a, b) and all others: "operands could not be broadcast together".
    func testIncompatibleShapesThrow() throws {
        for (name, operation) in broadcasting {
            for dtype in [ArrayDType.float64, .int64, .complex128] {
                let realOnly = ["floorDivide", "mod", "floorMod", "arctan2"].contains(name)
                if dtype == .complex128 && realOnly { continue }
                for shapes in [[[2], [3]], [[2, 3], [2]], [[2, 3], [3, 2]], [[0], [2]]] {
                    let a = try NDArray.ones(shapes[0], dtype: dtype)
                    let b = try NDArray.ones(shapes[1], dtype: dtype)
                    assertRefused(try operation(a, b), .broadcastFailure(shapes: shapes), name)
                    assertRefused(
                        try operation(b, a), .broadcastFailure(shapes: shapes.reversed()), name)
                }
            }
        }
        let bools = try NDArray.ones([2], dtype: .bool)
        assertRefused(
            try bools.logicalAnd(NDArray.ones([3], dtype: .bool)),
            .broadcastFailure(shapes: [[2], [3]]))
        let (two, three) = (NDArray([1.0, 2.0]), NDArray([1.0, 2.0, 3.0]))
        assertRefused(
            try NDArray.where(two, two, three), .broadcastFailure(shapes: [[2], [2], [3]]))
        assertRefused(
            try NDArray.where(three, two, two), .broadcastFailure(shapes: [[3], [2], [2]]))
    }

    /// numpy.ones((1 << 40, 1, 0)) + numpy.ones((1, 1 << 40, 0)): "array is too big".
    func testResultsTooLargeForMemoryThrow() throws {
        let a = try NDArray.zeros([1 << 40, 1, 0])
        let b = try NDArray.zeros([1, 1 << 40, 0])
        assertInvalidArgument(try a + b, "broadcast")
        let tall = try NDArray.zeros([1 << 40, 0])
        let wide = try NDArray.zeros([0, 1 << 40])
        assertInvalidArgument(try tall.matmul(wide), "matmul")
        assertInvalidArgument(try tall.inner(tall), "inner")
        assertInvalidArgument(
            try NDArray.zeros([1 << 40, 1, 0]).dot(NDArray.zeros([1, 0, 1 << 40])), "dot")
        let long = try NDArray.zeros([1 << 25])
        assertInvalidArgument(try long.outer(long), "outer")
    }

    // MARK: - Dates

    func testDatesHaveNoProductsOrPowers() throws {
        let refused: [(String, Binary)] = [
            ("multiply", { try $0 * $1 }), ("divide", { try $0 / $1 }),
            ("power", { try $0.power($1) }), ("floorDivide", { try $0.floorDivide($1) }),
            ("mod", { try $0.mod($1) }), ("floorMod", { try $0.floorMod($1) }),
            ("arctan2", { try $0.arctan2($1) }), ("dot", { try $0.dot($1) }),
            ("matmul", { try $0.matmul($1) }), ("inner", { try $0.inner($1) }),
            ("outer", { try $0.outer($1) }), ("cross", { try $0.cross($1) }),
            ("dot", { try dot($0, $1) }), ("matmul", { try matmul($0, $1) }),
            ("inner", { try inner($0, $1) }), ("outer", { try outer($0, $1) }),
            ("cross", { try cross($0, $1) }),
        ]
        for shape in [[1, 3], [0]] {
            let dates = try NDArray.zeros(shape, dtype: .date)
            // numpy.zeros(3, "M8[s]") * other raises for other of any dtype.
            for (name, operation) in refused {
                for other in try zerosOfEveryDtype(shape) {
                    let refusal = NDArrayError.unsupportedDtype(operation: name, dtype: .date)
                    assertRefused(try operation(dates, other), refusal, name)
                    if other.dtype == .complex128 { continue }  // refused first by some
                    assertRefused(try operation(other, dates), refusal, name)
                }
            }
        }
    }

    /// A date moves by whole seconds, and two dates have a distance.
    func testSumsAndDifferencesOfDates() throws {
        let dates = try NDArray(shape: [2], dateIntervals: [10, 20])
        assertRefused(try dates + dates, .unsupportedDtype(operation: "add", dtype: .date))
        for other in try zerosOfEveryDtype([2]) where other.dtype != .date {
            let mixed = { NDArrayError.dtypeMismatch(operation: $0, lhs: $1, rhs: $2) }
            if other.dtype.isInteger {
                XCTAssertEqual(try dates + other, dates)
                XCTAssertEqual(try other + dates, dates)
                XCTAssertEqual(try dates - other, dates)
            } else {
                assertRefused(try dates + other, mixed("add", .date, other.dtype))
                assertRefused(try other + dates, mixed("add", other.dtype, .date))
                assertRefused(try dates - other, mixed("subtract", .date, other.dtype))
            }
            assertRefused(try other - dates, mixed("subtract", other.dtype, .date))
        }
        XCTAssertEqual(try (dates - dates).real, [0, 0])
        assertRefused(
            try dates.addArray(dates),
            .dtypeMismatch(operation: "addArray", lhs: .date, rhs: .date))
    }

    func testScalarsDoNotCombineWithDates() throws {
        var dates = try NDArray(shape: [2], dateIntervals: [10, 20])
        let before = dates
        let refused: [(String, () throws -> Any)] = [
            // An Int moves a date by whole seconds, a Double does not.
            ("add", { try dates + 1.0 }), ("add", { try 1.0 + dates }),
            ("subtract", { try dates - 1.0 }), ("subtract", { try 1 - dates }),
            ("subtract", { try 1.0 - dates }),
            ("multiply", { try dates * 2 }), ("multiply", { try 2 * dates }),
            ("divide", { try dates / 2 }), ("scalarDivide", { try 2 / dates }),
            ("add", { try dates.add(1.0) }), ("subtract", { try dates.subtract(1.0) }),
            ("multiply", { try dates.multiply(1) }), ("divide", { try dates.divide(1) }),
            ("scalarDivide", { try dates.scalarDivide(1) }), ("power", { try dates.power(2) }),
            ("add", { try dates += 1.0 }), ("subtract", { try dates -= 1.0 }),
            ("multiply", { try dates *= 1 }), ("divide", { try dates /= 1 }),
            ("equal", { try dates.equal(1) }), ("notEqual", { try dates.notEqual(1) }),
            ("less", { try dates.less(1) }), ("lessEqual", { try dates.lessEqual(1) }),
            ("greater", { try dates.greater(1) }),
            ("greaterEqual", { try dates.greaterEqual(1) }),
            ("multiply", { try dates * 2.0 }), ("divide", { try dates / 2.0 }),
            ("scalarDivide", { try 2.0 / dates }), ("power", { try dates.power(2.0) }),
            ("equal", { try dates.equal(1.0) }), ("notEqual", { try dates.notEqual(1.0) }),
            ("less", { try dates.less(1.0) }), ("lessEqual", { try dates.lessEqual(1.0) }),
            ("greater", { try dates.greater(1.0) }),
            ("greaterEqual", { try dates.greaterEqual(1.0) }),
        ]
        for (name, operation) in refused {
            assertRefused(try operation(), .unsupportedDtype(operation: name, dtype: .date), name)
        }
        XCTAssertEqual(dates, before)
    }

    /// Dates only compare with dates: numpy.zeros(3, "M8[s]") < numpy.zeros(3) raises.
    func testDatesOnlyCompareWithDates() throws {
        let dates = try NDArray.zeros([2], dtype: .date)
        for (name, compare) in broadcasting
        where name.hasSuffix("qual") || name.hasPrefix("less") || name.hasPrefix("greater") {
            for other in try zerosOfEveryDtype([2]) where other.dtype != .date {
                assertRefused(
                    try compare(dates, other),
                    .dtypeMismatch(operation: name, lhs: .date, rhs: other.dtype))
                assertRefused(
                    try compare(other, dates),
                    .dtypeMismatch(operation: name, lhs: other.dtype, rhs: .date))
            }
            XCTAssertNoThrow(try compare(dates, dates))
        }
        // numpy.where(condition, dates, numbers)
        for other in try zerosOfEveryDtype([2]) where other.dtype != .date {
            assertRefused(
                try NDArray.where(dates, dates, other),
                .dtypeMismatch(operation: "where", lhs: .date, rhs: other.dtype))
            assertRefused(
                try NDArray.where(dates, other, dates),
                .dtypeMismatch(operation: "where", lhs: other.dtype, rhs: .date))
            XCTAssertNoThrow(try NDArray.where(dates, other, other))
        }
    }

    // MARK: - Other dtypes

    func testComplexNumbersHaveNoRemainderOrAngleBetweenThem() throws {
        let refused: [(String, Binary)] = [
            ("floorDivide", { try $0.floorDivide($1) }), ("mod", { try $0.mod($1) }),
            ("floorMod", { try $0.floorMod($1) }), ("arctan2", { try $0.arctan2($1) }),
        ]
        let z = try NDArray.ones([2], dtype: .complex128)
        for (name, operation) in refused {
            for other in [NDArray([1.0, 2.0]), z] {
                let refusal = NDArrayError.unsupportedDtype(operation: name, dtype: .complex128)
                assertRefused(try operation(z, other), refusal)
                assertRefused(try operation(other, z), refusal)
            }
        }
    }

    /// numpy.negative(bools), bools - bools and numpy.cross(bools, bools) raise.
    func testTruthValuesHaveNoDifference() throws {
        let bools = try NDArray.ones([3], dtype: .bool)
        assertRefused(try -bools, .unsupportedDtype(operation: "negated", dtype: .bool))
        assertRefused(try bools.negated(), .unsupportedDtype(operation: "negated", dtype: .bool))
        assertRefused(try bools - bools, .unsupportedDtype(operation: "subtract", dtype: .bool))
        assertRefused(try bools.cross(bools), .unsupportedDtype(operation: "cross", dtype: .bool))
        // With anything else they count as numbers.
        XCTAssertEqual(try (bools - 1).real, [0, 0, 0])
        XCTAssertEqual(try (3 - bools).real, [2, 2, 2])
        XCTAssertEqual(try (bools - NDArray.ones([3], dtype: .int64)).int64Data, [0, 0, 0])

        let dates = try NDArray.ones([3], dtype: .date)
        assertRefused(try -dates, .unsupportedDtype(operation: "negated", dtype: .date))
        assertRefused(try dates.logicalNot(), .unsupportedDtype(operation: "logicalNot", dtype: .date))
        assertRefused(try logicalNot(dates), .unsupportedDtype(operation: "logicalNot", dtype: .date))
    }

    /// numpy.array([2]) ** numpy.array([-1]): "Integers to negative integer powers are not
    /// allowed".
    func testIntegersRefuseNegativeIntegerPowers() throws {
        let exponents = try NDArray(shape: [3], int64Data: [1, 0, -2])
        for dtype in [ArrayDType.int64, .bool] {
            let base = try NDArray.ones([3], dtype: dtype)
            assertInvalidArgument(try base.power(exponents), "power")
            XCTAssertEqual(try base.power(exponents.multiply(1.0)).real, [1, 1, 1])
            XCTAssertEqual(try base.power(-1.0).real, [1, 1, 1])
            XCTAssertEqual(
                try NDArray.ones([0, 1], dtype: dtype).power(exponents).shape, [0, 3])
        }
        XCTAssertEqual(try NDArray([2.0, 2, 2]).power(exponents).real, [2, 1, 0.25])
    }

    /// numpy.isposinf raises for complex numbers and dates.
    func testSignOfInfinityNeedsRealNumbers() throws {
        for dtype in [ArrayDType.complex128, .date] {
            let a = try NDArray.ones([2], dtype: dtype)
            assertRefused(try a.isposinf(), .unsupportedDtype(operation: "isposinf", dtype: dtype))
            assertRefused(try a.isneginf(), .unsupportedDtype(operation: "isneginf", dtype: dtype))
        }
    }

    func testPromoteRefusesDatesWithNumbers() throws {
        // numpy.promote_types("M8[s]", "f8")
        for dtype in ArrayDType.allCases where dtype != .date {
            assertRefused(
                try ArrayDType.promote(.date, dtype),
                .dtypeMismatch(operation: "promote", lhs: .date, rhs: dtype))
            assertRefused(
                try ArrayDType.promote(dtype, .date),
                .dtypeMismatch(operation: "promote", lhs: dtype, rhs: .date))
        }
        XCTAssertEqual(try ArrayDType.promote(.date, .date), .date)
    }

    // MARK: - In-place operators

    private typealias InPlace = (inout NDArray, NDArray) throws -> Void

    private let inPlace: [(String, InPlace)] = [
        ("+=", { try $0 += $1 }), ("-=", { try $0 -= $1 }),
        ("*=", { try $0 *= $1 }), ("/=", { try $0 /= $1 }),
    ]

    /// "non-broadcastable output operand" in NumPy
    func testInPlaceOperatorsKeepTheShape() throws {
        // a = numpy.ones(first); a += numpy.ones(second)
        let refused: [([Int], [Int], [Int])] = [
            ([2], [2, 1], [2, 2]), ([2], [1, 2], [1, 2]), ([1], [2], [2]), ([1], [0], [0]),
            ([], [1], [1]), ([3, 1], [3, 2], [3, 2]),
        ]
        for (name, operation) in inPlace {
            for (first, second, result) in refused {
                var a = try NDArray.ones(first)
                assertRefused(
                    try operation(&a, NDArray.ones(second)),
                    .shapeMismatch(operation: name, shapes: [first, result]), name)
                XCTAssertEqual(a, try NDArray.ones(first), "changed by a refused \(name)")
            }
            for (first, second) in [([2, 3], [3]), ([2, 3], [2, 1]), ([2], []), ([0], [1])] {
                var a = try NDArray.ones(first)
                XCTAssertNoThrow(try operation(&a, NDArray.ones(second)), name)
                XCTAssertEqual(a.shape, first)
            }
            var a = try NDArray.ones([2])
            assertRefused(
                try operation(&a, NDArray.ones([3])), .broadcastFailure(shapes: [[2], [3]]))
        }
    }

    /// "Cannot cast ufunc output" in NumPy
    func testInPlaceOperatorsKeepTheDtype() throws {
        let refused: [(ArrayDType, ArrayDType, [String])] = [
            (.int64, .float64, ["+=", "-=", "*=", "/="]), (.int64, .int64, ["/="]),
            (.int64, .bool, ["/="]), (.bool, .int64, ["+=", "-=", "*=", "/="]),
            (.bool, .float64, ["+=", "-=", "*=", "/="]), (.bool, .bool, ["/="]),
            (.float64, .complex128, ["+=", "-=", "*=", "/="]), (.float64, .int64, []),
            (.complex128, .float64, []), (.date, .date, ["-="]), (.date, .int64, []),
        ]
        for (left, right, names) in refused {
            for (name, operation) in inPlace {
                var a = try NDArray.ones([2], dtype: left)
                let b = try NDArray.ones([2], dtype: right)
                if names.contains(name) {
                    XCTAssertThrowsError(try operation(&a, b), "\(left) \(name) \(right)") {
                        guard case NDArrayError.dtypeMismatch(name, left, _) = $0 else {
                            return XCTFail("\(left) \(name) \(right): \($0)")
                        }
                    }
                    XCTAssertEqual(a, try NDArray.ones([2], dtype: left), "changed by \(name)")
                } else if hasNoResult(left, name, right) {
                    let refusals = ["+=": "add", "-=": "subtract", "*=": "multiply", "/=": "divide"]
                    assertRefused(
                        try operation(&a, b),
                        .unsupportedDtype(operation: refusals[name] ?? "", dtype: left))
                    XCTAssertEqual(a, try NDArray.ones([2], dtype: left), "changed by \(name)")
                } else {
                    XCTAssertNoThrow(try operation(&a, b), "\(left) \(name) \(right)")
                    XCTAssertEqual(a.dtype, left)
                }
            }
        }
    }

    /// Whether the operation is refused for any array on the left: a difference of truth
    /// values, a sum of dates, and a product or quotient with dates.
    private func hasNoResult(_ left: ArrayDType, _ name: String, _ right: ArrayDType) -> Bool {
        switch (left, name) {
        case (.bool, "-="): return true
        case (.date, "+="), (.date, "-="): return right == .date
        case (.date, _): return true
        default: return false
        }
    }

    // MARK: - Products

    func testProductsRefuseLengthsThatDiffer() throws {
        let cases: [(String, Binary, [Int], [Int])] = [
            // numpy.dot(numpy.ones(first), numpy.ones(second))
            ("dot", dot, [2], [3]), ("dot", dot, [2, 3], [2]), ("dot", dot, [2], [3, 2]),
            ("matmul", dot, [2, 3], [2, 3]), ("dot", dot, [2, 3, 4], [3, 4]),
            ("dot", dot, [2, 3, 4], [3]), ("dot", dot, [3], [2, 4, 3]),
            // numpy.matmul
            ("matmul", matmul, [2, 3], [2, 3]), ("matmul", matmul, [2, 0], [2, 0]),
            // numpy.inner
            ("inner", inner, [2], [3]), ("inner", inner, [2, 3], [3, 2]),
            ("inner", inner, [2, 3], [2]),
            // numpy.cross
            ("cross", cross, [3], [4]), ("cross", cross, [2, 2], [2, 2]),
            ("cross", cross, [3, 1], [3, 1]), ("cross", cross, [1], [3]),
        ]
        for (name, product, first, second) in cases {
            for dtype in [ArrayDType.float64, .complex128] {
                assertRefused(
                    try product(NDArray.ones(first, dtype: dtype), NDArray.ones(second)),
                    .shapeMismatch(operation: name, shapes: [first, second]))
            }
        }
    }

    func testProductsWithASingleNumber() throws {
        let number = try NDArray(shape: [], data: [2])
        let m = try NDArray(shape: [2, 2], data: [1, 2, 3, 4])
        // numpy.dot(numpy.array(2.0), m), numpy.inner(m, numpy.array(2.0))
        for product in [try number.dot(m), try m.dot(number), try number.inner(m), try m.inner(number)] {
            XCTAssertEqual(product, try m.multiply(2))
        }
        // numpy.matmul refuses them, and here it takes matrices only.
        assertInvalidArgument(try number.matmul(m), "matmul")
        assertInvalidArgument(try m.matmul(NDArray([1.0, 2.0])), "matmul")
    }

    // MARK: - Long runs

    /// vForce counts in Int32, so a run is handed over in pieces of at most that length.
    func testVForcePiecesCoverTheRun() {
        for (count, limit) in [(0, 4), (3, 4), (4, 4), (9, 4), (12, 4)] {
            var covered: [Int] = []
            inVForcePieces(of: count, limit: limit) { start, length in
                XCTAssertTrue((1...Int32(limit)).contains(length))
                covered += start..<(start + Int(length))
            }
            XCTAssertEqual(covered, Array(0..<count))
        }
    }
}
