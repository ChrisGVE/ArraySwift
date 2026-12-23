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
    func testBoolLogicalOperationsBroadcastEqualCounts() {
        let column = NDArray(shape: [3, 1], boolData: [true, false, true])
        let row = NDArray(shape: [1, 3], boolData: [true, true, false])

        // np.logical_and([[1], [0], [1]], [[1, 1, 0]]).astype(int)
        assertBool(column.logicalAnd(row), [3, 3], [1, 1, 0, 0, 0, 0, 1, 1, 0])
        // np.logical_or([[1], [0], [1]], [[1, 1, 0]]).astype(int)
        assertBool(column.logicalOr(row), [3, 3], [1, 1, 1, 1, 1, 0, 1, 1, 1])
        // np.logical_xor([[1], [0], [1]], [[1, 1, 0]]).astype(int)
        assertBool(column.logicalXor(row), [3, 3], [0, 0, 1, 1, 1, 0, 0, 0, 1])
    }

    func testBoolLogicalOperationsBroadcastSingleElement() {
        let one = NDArray(shape: [1], boolData: [true])
        let vector = NDArray(shape: [3], boolData: [true, false, true])

        // np.logical_and([True], [True, False, True]).astype(int), and so on
        assertBool(one.logicalAnd(vector), [3], [1, 0, 1])
        assertBool(vector.logicalAnd(one), [3], [1, 0, 1])
        assertBool(one.logicalOr(vector), [3], [1, 1, 1])
        assertBool(one.logicalXor(vector), [3], [0, 1, 0])
    }

    // MARK: - int64 division

    /// The one quotient that does not fit in an Int64 wraps, like the other operations.
    func testInt64DivisionOverflowWraps() {
        let a = NDArray(shape: [4], int64Data: [.min, .min, .max, -7])
        // np.array([-2**63, -2**63, 2**63 - 1, -7]) // -1
        XCTAssertEqual(
            a.divide(NDArray(shape: [4], int64Data: [-1, -1, -1, -1])).int64Data,
            [.min, .min, -.max, 7])
        XCTAssertEqual(
            a.divide(NDArray(shape: [1], int64Data: [-1])).int64Data, [.min, .min, -.max, 7])
    }

    // MARK: - Three dimensions, against NumPy

    // z = np.array([[[1+3j, 2+4j]], [[3+1j, 4+2j]]]), shape (2, 1, 2)
    private let z = NDArray.complexArray(shape: [2, 1, 2], real: [1, 2, 3, 4], imag: [3, 4, 1, 2])
    // w = np.array([[1+1j], [2j], [2-2j]]), shape (3, 1)
    private let w = NDArray.complexArray(shape: [3, 1], real: [1, 0, 2], imag: [1, 2, -2])

    func testComplexArithmeticBroadcastsInThreeDimensions() {
        // z + w
        assertComplex(
            z.add(w), [2, 3, 2], [2, 3, 1, 2, 3, 4, 4, 5, 3, 4, 5, 6],
            [4, 5, 5, 6, 1, 2, 2, 3, 3, 4, -1, 0])
        // z - w
        assertComplex(
            z.subtract(w), [2, 3, 2], [0, 1, 1, 2, -1, 0, 2, 3, 3, 4, 1, 2],
            [2, 3, 1, 2, 5, 6, 0, 1, -1, 0, 3, 4])
        // z * w
        assertComplex(
            z.multiply(w), [2, 3, 2], [-2, -2, -6, -8, 8, 12, 2, 2, -2, -4, 8, 12],
            [4, 6, 2, 4, 4, 4, 4, 6, 6, 8, -4, -4])
        // z / w
        assertComplex(
            z.divide(w), [2, 3, 2], [2, 3, 1.5, 2, -0.5, -0.5, 2, 3, 0.5, 1, 0.5, 0.5],
            [1, 1, -0.5, -1, 1, 1.5, -1, -1, -1.5, -2, 1, 1.5])
        // np.array([[1], [2], [4]]) - z
        assertComplex(
            NDArray(shape: [3, 1], int64Data: [1, 2, 4]).subtract(z), [2, 3, 2],
            [0, -1, 1, 0, 3, 2, -2, -3, -1, -2, 1, 0],
            [-3, -4, -3, -4, -3, -4, -1, -2, -1, -2, -1, -2])
    }

    func testComplexPowerAndEqualityBroadcastInThreeDimensions() {
        // np.power(z, [[1], [2], [0]])
        assertComplex(
            z.power(NDArray(shape: [3, 1], data: [1, 2, 0])), [2, 3, 2],
            [1, 2, -8, -12, 1, 1, 3, 4, 8, 12, 1, 1], [3, 4, 6, 16, 0, 0, 1, 2, 6, 16, 0, 0])

        let other = NDArray.complexArray(shape: [3, 1], real: [1, 2, 0], imag: [3, 4, 0])
        // (z == np.array([[1+3j], [2+4j], [0]])).astype(float)
        let equal: [Double] = [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        XCTAssertEqual(z.equal(other).shape, [2, 3, 2])
        XCTAssertEqual(z.equal(other).real, equal)
        XCTAssertEqual(z.notEqual(other).real, equal.map { 1 - $0 })
    }

    func testInt64ArithmeticBroadcastsInThreeDimensions() {
        let a = NDArray(shape: [2, 1, 2], int64Data: [10, 20, 30, 40])
        let b = NDArray(shape: [3, 1], int64Data: [1, 2, 4])
        XCTAssertEqual(a.add(b).shape, [2, 3, 2])
        // a + b, a - b, a * b, a // b
        XCTAssertEqual(a.add(b).int64Data, [11, 21, 12, 22, 14, 24, 31, 41, 32, 42, 34, 44])
        XCTAssertEqual(a.subtract(b).int64Data, [9, 19, 8, 18, 6, 16, 29, 39, 28, 38, 26, 36])
        XCTAssertEqual(a.multiply(b).int64Data, [10, 20, 20, 40, 40, 80, 30, 40, 60, 80, 120, 160])
        XCTAssertEqual(a.divide(b).int64Data, [10, 20, 5, 10, 2, 5, 30, 40, 15, 20, 7, 10])
        // (b * 10) // (a // 10)
        let tens = NDArray(shape: [3, 1], int64Data: [10, 20, 40])
        let units = NDArray(shape: [2, 1, 2], int64Data: [1, 2, 3, 4])
        XCTAssertEqual(tens.divide(units).int64Data, [10, 5, 20, 10, 40, 20, 3, 2, 6, 5, 13, 10])
    }

    func testComparisonsOfIntegersAndBoolsInThreeDimensions() {
        // a = np.array([[[1, 2]], [[3, 0]]]); b = np.array([[1], [2], [0]])
        let a = NDArray(shape: [2, 1, 2], int64Data: [1, 2, 3, 0])
        let isOne = NDArray(shape: [2, 1, 2], boolData: [true, false, false, false])
        let b = NDArray(shape: [3, 1], int64Data: [1, 2, 0])
        let comparisons: [((NDArray, NDArray) -> NDArray, [Double], [Double])] = [
            // a == b, then (a == 1) == b
            ({ $0.equal($1) }, [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1]),
            // a != b, then (a == 1) != b
            ({ $0.notEqual($1) }, [0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0]),
            // a < b, then (a == 1) < b
            ({ $0.less($1) }, [0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0]),
            // a <= b, then (a == 1) <= b
            ({ $0.lessEqual($1) }, [1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]),
            // a > b, then (a == 1) > b
            ({ $0.greater($1) }, [0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]),
            // a >= b, then (a == 1) >= b
            ({ $0.greaterEqual($1) }, [1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1], [1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1]),
        ]
        for (compare, integers, bools) in comparisons {
            XCTAssertEqual(compare(a, b).shape, [2, 3, 2])
            XCTAssertEqual(compare(a, b).real, integers)
            XCTAssertEqual(compare(isOne, b).real, bools)
        }
    }

    func testBoolOperationsBroadcastInThreeDimensions() {
        let p = NDArray(shape: [2, 1, 2], boolData: [true, false, false, false])
        let q = NDArray(shape: [3, 1], boolData: [true, false, true])
        // np.logical_and(p, q), np.logical_or(p, q), np.logical_xor(p, q)
        assertBool(p.logicalAnd(q), [2, 3, 2], [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
        assertBool(p.logicalOr(q), [2, 3, 2], [1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1])
        assertBool(p.logicalXor(q), [2, 3, 2], [0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1])
    }

    func testWhereBroadcastsThreeOperands() {
        let p = NDArray(shape: [2, 1, 2], boolData: [true, false, false, false])
        let y = NDArray([-1.0, -2.0])
        // np.where(p, w, [-1., -2.])
        assertComplex(
            NDArray.where(p, w, y), [2, 3, 2], [1, -2, 0, -2, 2, -2, -1, -2, -1, -2, -1, -2],
            [1, 0, 2, 0, -2, 0, 0, 0, 0, 0, 0, 0])
        // Only the last operand has the leading dimension:
        // np.where([1, 0], [[1.], [2.]], np.arange(4.).reshape(2, 1, 2))
        let r = NDArray.where(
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

    func testInt64AndLogicalOperationsMatchReference() {
        for (shapeA, shapeB) in shapePairs {
            let (shape, pairs) = reference(shapeA, shapeB)
            for (a, b) in [
                (integers(shapeA, 7), integers(shapeB, 3)), (flags(shapeA, 3), integers(shapeB, 5)),
                (integers(shapeA, 5), flags(shapeB, 1)),
            ] {
                // Bools count as 0 and 1; a zero divisor would stop the program.
                let divisor = b.dtype == .int64 ? b : NDArray(
                    shape: shapeB, boolData: [Bool](repeating: true, count: b.size))
                let (ia, ib) = (a.real.map { Int64($0) }, b.real.map { Int64($0) })
                let id = divisor.real.map { Int64($0) }
                let context = "\(a.dtype) \(shapeA), \(b.dtype) \(shapeB)"
                let expected: [(NDArray, [Int64])] = [
                    (a.add(b), pairs.map { ia[$0] &+ ib[$1] }),
                    (a.subtract(b), pairs.map { ia[$0] &- ib[$1] }),
                    (a.multiply(b), pairs.map { ia[$0] &* ib[$1] }),
                    (a.divide(divisor), pairs.map { ia[$0] / id[$1] }),
                ]
                for (result, values) in expected {
                    XCTAssertEqual(result.shape, shape, context)
                    XCTAssertEqual(result.int64Data, values, context)
                }
            }

            for a in operands(shapeA, 1) {
                for b in operands(shapeB, 2) {
                    let context = "\(a.dtype) \(shapeA), \(b.dtype) \(shapeB)"
                    let and = pairs.map { a.isNonZero(at: $0) && b.isNonZero(at: $1) }
                    let or = pairs.map { a.isNonZero(at: $0) || b.isNonZero(at: $1) }
                    let xor = pairs.map { a.isNonZero(at: $0) != b.isNonZero(at: $1) }
                    let dtype: ArrayDType = a.dtype == .bool && b.dtype == .bool ? .bool : .float64
                    for (result, truth) in [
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
    func testComplexOperationsMatchExpandedOperands() {
        let operations: [(String, (NDArray, NDArray) -> NDArray)] = [
            ("+", { $0.add($1) }), ("-", { $0.subtract($1) }), ("*", { $0.multiply($1) }),
            ("/", { $0.divide($1) }), ("**", { $0.power($1) }), ("==", { $0.equal($1) }),
            ("!=", { $0.notEqual($1) }),
        ]
        for (shapeA, shapeB) in shapePairs {
            let (shape, pairs) = reference(shapeA, shapeB)
            for a in operands(shapeA, 1) {
                for b in operands(shapeB, 2) where a.isComplex || b.isComplex {
                    let expandedA = gather(a, pairs.map { $0.0 }, shape)
                    let expandedB = gather(b, pairs.map { $0.1 }, shape)
                    for (name, operation) in operations {
                        let context = "\(a.dtype) \(shapeA) \(name) \(b.dtype) \(shapeB)"
                        assertSameBits(operation(a, b), operation(expandedA, expandedB), context)
                    }
                }
            }
        }
    }

    /// Whole numbers and divisors of modulus² 2 keep the textbook formulas exact.
    func testComplexArithmeticMatchesFormulas() {
        for (shapeA, shapeB) in shapePairs {
            let (_, pairs) = reference(shapeA, shapeB)
            let a = NDArray.complexArray(
                shape: shapeA, real: integers(shapeA, 7).real, imag: integers(shapeA, 4).real)
            let b = NDArray.complexArray(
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
            assertParts(a.add(b)) { ($0 + $2, $1 + $3) }
            assertParts(a.subtract(b)) { ($0 - $2, $1 - $3) }
            assertParts(a.multiply(b)) { ($0 * $2 - $1 * $3, $0 * $3 + $1 * $2) }
            assertParts(a.divide(b)) { (($0 * $2 + $1 * $3) / 2, ($1 * $2 - $0 * $3) / 2) }
        }
    }

    func testWhereMatchesReference() {
        let thirdShapes = [[1], [2], [3, 1], [4, 1, 2], [4, 3, 2]]
        for (shapeC, shapeX) in shapePairs {
            // Broadcast the first two, then pair every result element with y.
            let (partial, first) = reference(shapeC, shapeX)
            for shapeY in thirdShapes where [[4, 3, 2], [1, 1]].contains(partial) {
                let (shape, second) = reference(partial, shapeY)
                for condition in operands(shapeC, 1) {
                    for x in operands(shapeX, 2) {
                        for y in operands(shapeY, 3) {
                            let picks = second.map { pair in
                                condition.isNonZero(at: first[pair.0].0)
                                    ? x.getComplex(at: first[pair.0].1) : y.getComplex(at: pair.1)
                            }
                            let r = NDArray.where(condition, x, y)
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
    private func integers(_ shape: [Int], _ seed: Int) -> NDArray {
        NDArray(
            shape: shape,
            int64Data: (0..<shape.reduce(1, *)).map { i in
                let value = Int64((i * 37 + seed * 11) % 19) - 9
                return value == 0 ? 10 : value
            })
    }

    /// Bools of which every third is false.
    private func flags(_ shape: [Int], _ seed: Int) -> NDArray {
        NDArray(shape: shape, boolData: (0..<shape.reduce(1, *)).map { ($0 + seed) % 3 != 0 })
    }

    /// One array of `shape` per dtype, with fractions, negatives and zeros where it can.
    private func operands(_ shape: [Int], _ seed: Int) -> [NDArray] {
        let re = (0..<shape.reduce(1, *)).map { i -> Double in
            (i + seed) % 4 == 0 ? 0 : sin(Double(i * 7 + seed)) * 10
        }
        let im = re.indices.map { i in (i + seed) % 3 == 0 ? 0 : cos(Double(i * 5 + seed)) * 3 }
        return [
            NDArray(shape: shape, data: re), NDArray(shape: shape, int64Data: re.map { Int64($0) }),
            flags(shape, seed), NDArray.complexArray(shape: shape, real: re, imag: im),
            NDArray(shape: shape, dateIntervals: re),
        ]
    }

    private func gather(_ a: NDArray, _ indices: [Int], _ shape: [Int]) -> NDArray {
        a[indices: indices].reshape(shape)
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
