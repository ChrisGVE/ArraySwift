//
//  NDArrayElementwiseKernelTests.swift
//  ArraySwiftTests
//
//  Tests for the element-wise kernels that are not plain float64 arithmetic:
//  logical, int64 and complex operations and `where`, with and without broadcasting.
//

import XCTest
@testable import ArraySwift

final class NDArrayElementwiseKernelTests: XCTestCase {

    // MARK: - Logical operations on bool arrays

    /// Three rows against three columns: the element counts agree, the shapes do not.
    func testBoolLogicalOperationsBroadcastEqualCounts() throws {
        let column = try NDArray(shape: [3, 1], boolData: [true, false, true])
        let row = try NDArray(shape: [1, 3], boolData: [true, true, false])

        // np.logical_and([[1], [0], [1]], [[1, 1, 0]]).astype(int)
        try assertBool(column.logicalAnd(row), [3, 3], [1, 1, 0, 0, 0, 0, 1, 1, 0])
        // np.logical_or([[1], [0], [1]], [[1, 1, 0]]).astype(int)
        try assertBool(column.logicalOr(row), [3, 3], [1, 1, 1, 1, 1, 0, 1, 1, 1])
        // np.logical_xor([[1], [0], [1]], [[1, 1, 0]]).astype(int)
        try assertBool(column.logicalXor(row), [3, 3], [0, 0, 1, 1, 1, 0, 0, 0, 1])
    }

    func testBoolLogicalOperationsBroadcastSingleElement() throws {
        let one = try NDArray(shape: [1], boolData: [true])
        let vector = try NDArray(shape: [3], boolData: [true, false, true])

        // np.logical_and([True], [True, False, True]).astype(int), and so on
        try assertBool(one.logicalAnd(vector), [3], [1, 0, 1])
        try assertBool(vector.logicalAnd(one), [3], [1, 0, 1])
        try assertBool(one.logicalOr(vector), [3], [1, 1, 1])
        try assertBool(one.logicalXor(vector), [3], [0, 1, 0])
    }

    // MARK: - int64 division

    func testInt64DivisionKeepsTheFraction() throws {
        let a = try NDArray(shape: [4], int64Data: [7, -7, 7, -7])
        let b = try NDArray(shape: [4], int64Data: [2, 2, -2, -2])
        // np.array([7, -7, 7, -7]) / np.array([2, 2, -2, -2])
        for result in try [a / b, a.flip().flip() / b] {
            XCTAssertEqual(result.dtype, .float64)
            XCTAssertEqual(result.real, [3.5, -3.5, -3.5, 3.5])
        }
        // The array on the left keeps its dtype, so it has to be .float64 already.
        var inPlace = try NDArray(shape: [4], data: [7, -7, 7, -7])
        try inPlace /= b
        XCTAssertEqual(inPlace.real, [3.5, -3.5, -3.5, 3.5])
        // np.array([-2**63, 2**63 - 1]) / -1
        let limits = try NDArray(shape: [2], int64Data: [.min, .max])
        try XCTAssertEqual(
            (limits / NDArray(shape: [1], int64Data: [-1])).real, [0x1p63, -0x1p63])
        // np.array([3, 4]) / np.array([True, False])
        let byBool = try NDArray(shape: [2], int64Data: [3, 4])
            / NDArray(shape: [2], boolData: [true, false])
        XCTAssertEqual(byBool.real, [3, .infinity])
    }

    /// A zero divisor gives what float64 gives, for each kind of run.
    func testInt64DivisionByZero() throws {
        let a = try NDArray(shape: [3], int64Data: [7, -7, 0])
        let zero = try NDArray(shape: [1], int64Data: [0])
        // np.array([7, -7, 0]) / 0
        for result in try [a / zero, a / NDArray(shape: [3], int64Data: [0, 0, 0])] {
            XCTAssertEqual(result.real[0], .infinity)
            XCTAssertEqual(result.real[1], -.infinity)
            XCTAssertTrue(result.real[2].isNaN)
        }
        // 0 / np.array([7, -7, 0])
        let quotient = try (zero / a).real
        XCTAssertEqual(quotient[0], 0)
        XCTAssertEqual(quotient[1], 0)
        XCTAssertTrue(quotient[2].isNaN)
    }

    // MARK: - Floor division

    func testFloorDivideInt64() throws {
        let a = try NDArray(shape: [6], int64Data: [7, -7, 7, -7, 6, -6])
        let b = try NDArray(shape: [6], int64Data: [2, 2, -2, -2, 3, 3])
        // np.array([7, -7, 7, -7, 6, -6]) // np.array([2, 2, -2, -2, 3, 3])
        XCTAssertEqual(try a.floorDivide(b).int64Data, [3, -4, -4, 3, 2, -2])
        // np.array([7, -7, 0]) // 0
        XCTAssertEqual(
            try NDArray(shape: [3], int64Data: [7, -7, 0])
                .floorDivide(NDArray(shape: [1], int64Data: [0])).int64Data, [0, 0, 0])
        // np.array([-2**63, -2**63, 2**63 - 1]) // np.array([-1, 2, -1])
        XCTAssertEqual(
            try NDArray(shape: [3], int64Data: [.min, .min, .max])
                .floorDivide(NDArray(shape: [3], int64Data: [-1, 2, -1])).int64Data,
            [.min, -4_611_686_018_427_387_904, -.max])
    }

    /// NumPy gives int8 for two bool arrays; int64 is the only integer dtype here.
    func testFloorDivideBool() throws {
        let a = try NDArray(shape: [3], boolData: [true, false, true])
        let b = try NDArray(shape: [3], boolData: [true, true, false])
        XCTAssertEqual(try a.floorDivide(b).int64Data, [1, 0, 0])
        XCTAssertEqual(
            try a.floorDivide(NDArray(shape: [1], int64Data: [-1])).int64Data, [-1, 0, -1])
    }

    func testFloorDivideFloat64() throws {
        let (inf, nan) = (Double.infinity, Double.nan)
        let a = [7, -7, 7, -7, 1, 0, -0.0, 1, -1, 0, inf, -inf, 1, -1, nan, 1, 0.3, .leastNonzeroMagnitude, 1e308]
        let b = [2, 2, -2, -2, 0.1, 3, 3, 0, 0, 0, 2, 2, inf, inf, 1, nan, 0.1, 1, 1e-10]
        // np.array(a) // np.array(b)
        let expected = [
            3, -4, -4, 3, 9, 0, -0.0, inf, -inf, nan, nan, nan, 0, -1, nan, nan, 2, 0, inf,
        ]
        let result = try NDArray(a).floorDivide(NDArray(b))
        XCTAssertEqual(result.dtype, .float64)
        for (i, (value, wanted)) in zip(result.real, expected).enumerated() {
            XCTAssertTrue(
                wanted.isNaN
                    ? value.isNaN : value == wanted && value.sign == wanted.sign,
                "\(a[i]) // \(b[i]) gave \(value), not \(wanted)")
        }
        // np.array([7, -7]) // np.array([2.])
        let mixed = try NDArray(shape: [2], int64Data: [7, -7]).floorDivide(NDArray([2.0]))
        XCTAssertEqual(mixed.dtype, .float64)
        XCTAssertEqual(mixed.real, [3, -4])
    }

    func testFloorDivideRefusals() throws {
        let real = NDArray([1.0, 2.0])
        let refused: [(NDArray, ArrayDType)] = try [
            (NDArray.complexArray(shape: [2], real: [1, 2], imag: [1, 0]), .complex128),
            (NDArray(shape: [2], storage: .date([0, 1])), .date),
        ]
        for (array, dtype) in refused {
            for operation in [{ try array.floorDivide(real) }, { try real.floorDivide(array) }] {
                XCTAssertThrowsError(try operation()) { error in
                    guard case NDArrayError.unsupportedDtype("floorDivide", dtype) = error else {
                        return XCTFail("\(error)")
                    }
                }
            }
        }
        XCTAssertThrowsError(try real.floorDivide(NDArray([1.0, 2.0, 3.0]))) { error in
            guard case NDArrayError.broadcastFailure(shapes: [[2], [3]]) = error else {
                return XCTFail("\(error)")
            }
        }
    }

    // MARK: - Three dimensions, against NumPy

    // z = np.array([[[1+3j, 2+4j]], [[3+1j, 4+2j]]]), shape (2, 1, 2)
    private let z = try! NDArray.complexArray(shape: [2, 1, 2], real: [1, 2, 3, 4], imag: [3, 4, 1, 2])
    // w = np.array([[1+1j], [2j], [2-2j]]), shape (3, 1)
    private let w = try! NDArray.complexArray(shape: [3, 1], real: [1, 0, 2], imag: [1, 2, -2])

    func testComplexArithmeticBroadcastsInThreeDimensions() throws {
        // z + w
        try assertComplex(
            z.add(w), [2, 3, 2], [2, 3, 1, 2, 3, 4, 4, 5, 3, 4, 5, 6],
            [4, 5, 5, 6, 1, 2, 2, 3, 3, 4, -1, 0])
        // z - w
        try assertComplex(
            z.subtract(w), [2, 3, 2], [0, 1, 1, 2, -1, 0, 2, 3, 3, 4, 1, 2],
            [2, 3, 1, 2, 5, 6, 0, 1, -1, 0, 3, 4])
        // z * w
        try assertComplex(
            z.multiply(w), [2, 3, 2], [-2, -2, -6, -8, 8, 12, 2, 2, -2, -4, 8, 12],
            [4, 6, 2, 4, 4, 4, 4, 6, 6, 8, -4, -4])
        // z / w
        try assertComplex(
            z.divide(w), [2, 3, 2], [2, 3, 1.5, 2, -0.5, -0.5, 2, 3, 0.5, 1, 0.5, 0.5],
            [1, 1, -0.5, -1, 1, 1.5, -1, -1, -1.5, -2, 1, 1.5])
        // np.array([[1], [2], [4]]) - z
        try assertComplex(
            NDArray(shape: [3, 1], int64Data: [1, 2, 4]).subtract(z), [2, 3, 2],
            [0, -1, 1, 0, 3, 2, -2, -3, -1, -2, 1, 0],
            [-3, -4, -3, -4, -3, -4, -1, -2, -1, -2, -1, -2])
    }

    func testComplexPowerAndEqualityBroadcastInThreeDimensions() throws {
        // np.power(z, [[1], [2], [0]])
        try assertComplex(
            z.power(NDArray(shape: [3, 1], data: [1, 2, 0])), [2, 3, 2],
            [1, 2, -8, -12, 1, 1, 3, 4, 8, 12, 1, 1], [3, 4, 6, 16, 0, 0, 1, 2, 6, 16, 0, 0])

        let other = try NDArray.complexArray(shape: [3, 1], real: [1, 2, 0], imag: [3, 4, 0])
        // (z == np.array([[1+3j], [2+4j], [0]])).astype(float)
        let equal: [Double] = [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        try XCTAssertEqual(z.equal(other).shape, [2, 3, 2])
        try XCTAssertEqual(z.equal(other).real, equal)
        try XCTAssertEqual(z.notEqual(other).real, equal.map { 1 - $0 })
    }

    func testInt64ArithmeticBroadcastsInThreeDimensions() throws {
        let a = try NDArray(shape: [2, 1, 2], int64Data: [10, 20, 30, 40])
        let b = try NDArray(shape: [3, 1], int64Data: [1, 2, 4])
        try XCTAssertEqual(a.add(b).shape, [2, 3, 2])
        // a + b, a - b, a * b, a // b, a / b
        try XCTAssertEqual(a.add(b).int64Data, [11, 21, 12, 22, 14, 24, 31, 41, 32, 42, 34, 44])
        try XCTAssertEqual(a.subtract(b).int64Data, [9, 19, 8, 18, 6, 16, 29, 39, 28, 38, 26, 36])
        try XCTAssertEqual(a.multiply(b).int64Data, [10, 20, 20, 40, 40, 80, 30, 40, 60, 80, 120, 160])
        XCTAssertEqual(
            try a.floorDivide(b).int64Data, [10, 20, 5, 10, 2, 5, 30, 40, 15, 20, 7, 10])
        try XCTAssertEqual(
            a.divide(b).real, [10, 20, 5, 10, 2.5, 5, 30, 40, 15, 20, 7.5, 10])
        // (b * 10) // (a // 10)
        let tens = try NDArray(shape: [3, 1], int64Data: [10, 20, 40])
        let units = try NDArray(shape: [2, 1, 2], int64Data: [1, 2, 3, 4])
        XCTAssertEqual(
            try tens.floorDivide(units).int64Data, [10, 5, 20, 10, 40, 20, 3, 2, 6, 5, 13, 10])
    }

    func testComparisonsOfIntegersAndBoolsInThreeDimensions() throws {
        // a = np.array([[[1, 2]], [[3, 0]]]); b = np.array([[1], [2], [0]])
        let a = try NDArray(shape: [2, 1, 2], int64Data: [1, 2, 3, 0])
        let isOne = try NDArray(shape: [2, 1, 2], boolData: [true, false, false, false])
        let b = try NDArray(shape: [3, 1], int64Data: [1, 2, 0])
        let comparisons: [((NDArray, NDArray) throws -> NDArray, [Double], [Double])] = [
            // a == b, then (a == 1) == b
            ({ try $0.equal($1) }, [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1]),
            // a != b, then (a == 1) != b
            ({ try $0.notEqual($1) }, [0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0]),
            // a < b, then (a == 1) < b
            ({ try $0.less($1) }, [0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0]),
            // a <= b, then (a == 1) <= b
            ({ try $0.lessEqual($1) }, [1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]),
            // a > b, then (a == 1) > b
            ({ try $0.greater($1) }, [0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]),
            // a >= b, then (a == 1) >= b
            ({ try $0.greaterEqual($1) }, [1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1], [1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1]),
        ]
        for (compare, integers, bools) in comparisons {
            try XCTAssertEqual(compare(a, b).shape, [2, 3, 2])
            try XCTAssertEqual(compare(a, b).real, integers)
            try XCTAssertEqual(compare(isOne, b).real, bools)
        }
    }

    func testBoolOperationsBroadcastInThreeDimensions() throws {
        let p = try NDArray(shape: [2, 1, 2], boolData: [true, false, false, false])
        let q = try NDArray(shape: [3, 1], boolData: [true, false, true])
        // np.logical_and(p, q), np.logical_or(p, q), np.logical_xor(p, q)
        try assertBool(p.logicalAnd(q), [2, 3, 2], [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
        try assertBool(p.logicalOr(q), [2, 3, 2], [1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1])
        try assertBool(p.logicalXor(q), [2, 3, 2], [0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1])
    }

    func testWhereBroadcastsThreeOperands() throws {
        let p = try NDArray(shape: [2, 1, 2], boolData: [true, false, false, false])
        let y = NDArray([-1.0, -2.0])
        // np.where(p, w, [-1., -2.])
        try assertComplex(
            NDArray.where(p, w, y), [2, 3, 2], [1, -2, 0, -2, 2, -2, -1, -2, -1, -2, -1, -2],
            [1, 0, 2, 0, -2, 0, 0, 0, 0, 0, 0, 0])
        // Only the last operand has the leading dimension:
        // np.where([1, 0], [[1.], [2.]], np.arange(4.).reshape(2, 1, 2))
        let r = try NDArray.where(
            NDArray([1.0, 0.0]), NDArray(shape: [2, 1], data: [1, 2]),
            NDArray(shape: [2, 1, 2], data: [0, 1, 2, 3]))
        XCTAssertEqual(r.dtype, .float64)
        XCTAssertEqual(r.shape, [2, 2, 2])
        XCTAssertEqual(r.real, [1, 1, 2, 1, 1, 3, 2, 3])
    }

    // MARK: - Every shape and dtype, against an index-by-index reference

    /// Pairs covering each kind of run: equal shapes, a repeated element on either
    /// side, both sides repeating, merged and unmergeable dimensions, and no elements.
    private let shapePairs: [([Int], [Int])] = [
        ([24], [24]), ([4, 3, 2], [4, 3, 2]), ([4, 3, 2], [1]), ([1], [4, 3, 2]), ([1], [1, 1]),
        ([4, 3, 2], [2]), ([2], [4, 3, 2]), ([4, 3, 2], [3, 1]), ([4, 3, 2], [4, 1, 2]),
        ([4, 1, 2], [1, 3, 1]), ([5, 1], [7]), ([7], [5, 1]), ([3, 1], [1, 3]),
        ([2, 1, 3, 1], [4, 1, 5]), ([0, 3], [3]), ([1, 3], [0, 1]),
    ]

    func testInt64AndLogicalOperationsMatchReference() throws {
        for (shapeA, shapeB) in shapePairs {
            let (shape, pairs) = reference(shapeA, shapeB)
            for (a, b) in try [
                (integers(shapeA, 7), integers(shapeB, 3)), (flags(shapeA, 3), integers(shapeB, 5)),
                (integers(shapeA, 5), flags(shapeB, 1)),
            ] {
                // Bools count as 0 and 1.
                let (ia, ib) = (a.real.map { Int64($0) }, b.real.map { Int64($0) })
                let context = "\(a.dtype) \(shapeA), \(b.dtype) \(shapeB)"
                let expected: [(NDArray, [Int64])] = try [
                    (a.add(b), pairs.map { ia[$0] &+ ib[$1] }),
                    (a.subtract(b), pairs.map { ia[$0] &- ib[$1] }),
                    (a.multiply(b), pairs.map { ia[$0] &* ib[$1] }),
                    (
                        try a.floorDivide(b),
                        pairs.map { ib[$1] == 0 ? 0 : Int64((a.real[$0] / b.real[$1]).rounded(.down)) }
                    ),
                ]
                for (result, values) in expected {
                    XCTAssertEqual(result.shape, shape, context)
                    XCTAssertEqual(result.int64Data, values, context)
                }
                let quotient = try a.divide(b)
                XCTAssertEqual(quotient.shape, shape, context)
                XCTAssertEqual(quotient.dtype, .float64, context)
                XCTAssertEqual(quotient.real, pairs.map { a.real[$0] / b.real[$1] }, context)
            }

            for a in try operands(shapeA, 1) {
                for b in try operands(shapeB, 2) {
                    let context = "\(a.dtype) \(shapeA), \(b.dtype) \(shapeB)"
                    let and = try pairs.map { try a.isNonZero(at: $0) && b.isNonZero(at: $1) }
                    let or = try pairs.map { try a.isNonZero(at: $0) || b.isNonZero(at: $1) }
                    let xor = try pairs.map { try a.isNonZero(at: $0) != b.isNonZero(at: $1) }
                    let dtype: ArrayDType = a.dtype == .bool && b.dtype == .bool ? .bool : .float64
                    for (result, truth) in try [
                        (a.logicalAnd(b), and), (a.logicalOr(b), or), (a.logicalXor(b), xor),
                    ] {
                        XCTAssertEqual(result.dtype, dtype, context)
                        XCTAssertEqual(result.shape, shape, context)
                        XCTAssertEqual(result.real, truth.map { $0 ? 1 : 0 }, context)
                    }
                }
            }
        }
    }

    /// Broadcasting gives the same bits as expanding the operands first.
    func testComplexOperationsMatchExpandedOperands() throws {
        let operations: [(String, (NDArray, NDArray) throws -> NDArray)] = [
            ("+", { try $0.add($1) }), ("-", { try $0.subtract($1) }), ("*", { try $0.multiply($1) }),
            ("/", { try $0.divide($1) }), ("**", { try $0.power($1) }), ("==", { try $0.equal($1) }),
            ("!=", { try $0.notEqual($1) }),
        ]
        for (shapeA, shapeB) in shapePairs {
            let (shape, pairs) = reference(shapeA, shapeB)
            for a in try operands(shapeA, 1) {
                for b in try operands(shapeB, 2) where a.isComplex || b.isComplex {
                    if a.dtype == .date || b.dtype == .date { continue }  // refused
                    let expandedA = try gather(a, pairs.map { $0.0 }, shape)
                    let expandedB = try gather(b, pairs.map { $0.1 }, shape)
                    for (name, operation) in operations {
                        let context = "\(a.dtype) \(shapeA) \(name) \(b.dtype) \(shapeB)"
                        try assertSameBits(operation(a, b), operation(expandedA, expandedB), context)
                    }
                }
            }
        }
    }

    /// Whole numbers and divisors of modulus² 2 keep the textbook formulas exact.
    func testComplexArithmeticMatchesFormulas() throws {
        for (shapeA, shapeB) in shapePairs {
            let (_, pairs) = reference(shapeA, shapeB)
            let a = try NDArray.complexArray(
                shape: shapeA, real: integers(shapeA, 7).real, imag: integers(shapeA, 4).real)
            let b = try NDArray.complexArray(
                shape: shapeB, real: flags(shapeB, 1).real.map { 1 - 2 * $0 },
                imag: flags(shapeB, 2).real.map { 2 * $0 - 1 })
            let (ar, ai, br, bi) = (a.real, a.imag!, b.real, b.imag!)
            func assertParts(
                _ result: NDArray, _ value: (Double, Double, Double, Double) -> (Double, Double)
            ) {
                let expected = pairs.map { value(ar[$0], ai[$0], br[$1], bi[$1]) }
                XCTAssertEqual(result.real, expected.map { $0.0 }, "\(shapeA), \(shapeB)")
                XCTAssertEqual(result.imag, expected.map { $0.1 }, "\(shapeA), \(shapeB)")
            }
            try assertParts(a.add(b)) { ($0 + $2, $1 + $3) }
            try assertParts(a.subtract(b)) { ($0 - $2, $1 - $3) }
            try assertParts(a.multiply(b)) { ($0 * $2 - $1 * $3, $0 * $3 + $1 * $2) }
            try assertParts(a.divide(b)) { (($0 * $2 + $1 * $3) / 2, ($1 * $2 - $0 * $3) / 2) }
        }
    }

    func testWhereMatchesReference() throws {
        let thirdShapes = [[1], [2], [3, 1], [4, 1, 2], [4, 3, 2]]
        for (shapeC, shapeX) in shapePairs {
            // Broadcast the first two, then pair every result element with y.
            let (partial, first) = reference(shapeC, shapeX)
            for shapeY in thirdShapes where [[4, 3, 2], [1, 1]].contains(partial) {
                let (shape, second) = reference(partial, shapeY)
                for condition in try operands(shapeC, 1) {
                    for x in try operands(shapeX, 2) {
                        for y in try operands(shapeY, 3)
                        where (x.dtype == .date) == (y.dtype == .date) {
                            let picks = try second.map { pair in
                                try condition.isNonZero(at: first[pair.0].0)
                                    ? x.getComplex(at: first[pair.0].1) : y.getComplex(at: pair.1)
                            }
                            let r = try NDArray.where(condition, x, y)
                            let context = "\(condition.dtype) \(shapeC), \(x.dtype) \(shapeX), "
                                + "\(y.dtype) \(shapeY)"
                            let complex = x.isComplex || y.isComplex
                            XCTAssertEqual(r.dtype, complex ? .complex128 : .float64, context)
                            XCTAssertEqual(r.shape, shape, context)
                            XCTAssertEqual(r.real, picks.map { $0.re }, context)
                            XCTAssertEqual(r.imag, complex ? picks.map { $0.im } : nil, context)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Helpers

    /// The broadcast shape, and for each result element the flat index in either operand.
    private func reference(_ a: [Int], _ b: [Int]) -> (shape: [Int], pairs: [(Int, Int)]) {
        let rank = max(a.count, b.count)
        let paddedA = Array(repeating: 1, count: rank - a.count) + a
        let paddedB = Array(repeating: 1, count: rank - b.count) + b
        let shape = zip(paddedA, paddedB).map { $0 == 1 ? $1 : $0 }
        let pairs = (0..<shape.reduce(1, *)).map { flat -> (Int, Int) in
            var (rest, indexA, indexB, stepA, stepB) = (flat, 0, 0, 1, 1)
            for d in (0..<rank).reversed() {
                let position = rest % shape[d]
                rest /= shape[d]
                indexA += paddedA[d] == 1 ? 0 : position * stepA
                indexB += paddedB[d] == 1 ? 0 : position * stepB
                stepA *= paddedA[d]
                stepB *= paddedB[d]
            }
            return (indexA, indexB)
        }
        return (shape, pairs)
    }

    /// Non-zero integers of both signs.
    private func integers(_ shape: [Int], _ seed: Int) throws -> NDArray {
        try NDArray(
            shape: shape,
            int64Data: (0..<shape.reduce(1, *)).map { i in
                let value = Int64((i * 37 + seed * 11) % 19) - 9
                return value == 0 ? 10 : value
            })
    }

    /// Bools of which every third is false.
    private func flags(_ shape: [Int], _ seed: Int) throws -> NDArray {
        try NDArray(shape: shape, boolData: (0..<shape.reduce(1, *)).map { ($0 + seed) % 3 != 0 })
    }

    /// One array of `shape` per dtype, with fractions, negatives and zeros where it can.
    private func operands(_ shape: [Int], _ seed: Int) throws -> [NDArray] {
        let re = (0..<shape.reduce(1, *)).map { i -> Double in
            (i + seed) % 4 == 0 ? 0 : sin(Double(i * 7 + seed)) * 10
        }
        let im = re.indices.map { i in (i + seed) % 3 == 0 ? 0 : cos(Double(i * 5 + seed)) * 3 }
        return try [
            NDArray(shape: shape, data: re), NDArray(shape: shape, int64Data: re.map { Int64($0) }),
            flags(shape, seed), NDArray.complexArray(shape: shape, real: re, imag: im),
            NDArray(shape: shape, dateIntervals: re),
        ]
    }

    private func gather(_ a: NDArray, _ indices: [Int], _ shape: [Int]) throws -> NDArray {
        try a[indices: indices].reshape(shape)
    }

    private func assertSameBits(
        _ a: NDArray, _ b: NDArray, _ message: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.dtype, b.dtype, message, file: file, line: line)
        XCTAssertEqual(a.shape, b.shape, message, file: file, line: line)
        XCTAssertEqual(
            a.real.map { $0.bitPattern }, b.real.map { $0.bitPattern }, message, file: file,
            line: line)
        XCTAssertEqual(
            a.imag?.map { $0.bitPattern }, b.imag?.map { $0.bitPattern }, message, file: file,
            line: line)
    }

    private func assertComplex(
        _ result: NDArray, _ shape: [Int], _ real: [Double], _ imag: [Double],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(result.shape, shape, file: file, line: line)
        XCTAssertEqual(result.real, real, file: file, line: line)
        XCTAssertEqual(result.imag, imag, file: file, line: line)
    }

    private func assertBool(
        _ result: NDArray, _ shape: [Int], _ values: [UInt8],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(result.shape, shape, file: file, line: line)
        XCTAssertEqual(result.boolData, values, file: file, line: line)
    }
}
