//
//  NDArrayBroadcastTests.swift
//  ArraySwiftTests
//
//  Tests for strided broadcasting and element-wise power.
//

import XCTest
@testable import ArraySwift

final class NDArrayBroadcastTests: XCTestCase {

    // MARK: - Shapes

    func testRowColumnAndScalarBroadcast() throws {
        let m = try NDArray(shape: [2, 3], data: [1, 2, 3, 4, 5, 6])
        let row = NDArray([10.0, 20.0, 30.0])
        let column = try NDArray(shape: [2, 1], data: [100, 200])
        let scalar = try NDArray(shape: [1], data: [2])

        try XCTAssertEqual(m.add(row).real, [11, 22, 33, 14, 25, 36])
        try XCTAssertEqual(m.add(column).real, [101, 102, 103, 204, 205, 206])
        try XCTAssertEqual(m.multiply(scalar).real, [2, 4, 6, 8, 10, 12])
    }

    func testNonCommutativeOperationsBroadcastEitherSide() throws {
        let m = try NDArray(shape: [2, 2], data: [1, 2, 4, 8])
        let row = NDArray([8.0, 16.0])
        let column = try NDArray(shape: [2, 1], data: [8, 16])

        try XCTAssertEqual(m.subtract(row).real, [-7, -14, -4, -8])
        try XCTAssertEqual(row.subtract(m).real, [7, 14, 4, 8])
        try XCTAssertEqual(m.subtract(column).real, [-7, -6, -12, -8])
        try XCTAssertEqual(column.subtract(m).real, [7, 6, 12, 8])
        try XCTAssertEqual(m.divide(column).real, [0.125, 0.25, 0.25, 0.5])
        try XCTAssertEqual(column.divide(m).real, [8, 4, 4, 2])
    }

    func testBothOperandsExpand() throws {
        let a = try NDArray(shape: [2, 1, 2], data: [1, 2, 3, 4])
        let b = try NDArray(shape: [3, 1], data: [10, 20, 30])
        let r = try a.add(b)
        XCTAssertEqual(r.shape, [2, 3, 2])
        XCTAssertEqual(r.real, [11, 12, 21, 22, 31, 32, 13, 14, 23, 24, 33, 34])
    }

    func testBroadcastMatchesIndexArithmetic() throws {
        let shapes: [([Int], [Int])] = [
            ([4, 3, 2], [2]), ([4, 3, 2], [3, 1]), ([4, 1, 2], [1, 3, 1]),
            ([1, 1], [4, 3]), ([4, 3, 2], [4, 1, 2]), ([2], [4, 3, 2]), ([1], [1, 1]),
        ]
        for (sa, sb) in shapes {
            let a = try NDArray(shape: sa, data: (0..<sa.reduce(1, *)).map { Double($0) + 1 })
            let b = try NDArray(shape: sb, data: (0..<sb.reduce(1, *)).map { Double($0) * 100 + 7 })
            let r = try a.subtract(b)
            let nd = max(sa.count, sb.count)
            let pa = Array(repeating: 1, count: nd - sa.count) + sa
            let pb = Array(repeating: 1, count: nd - sb.count) + sb
            XCTAssertEqual(r.shape, zip(pa, pb).map { max($0, $1) })
            for flat in 0..<r.size {
                var rest = flat
                var ia = 0
                var ib = 0
                var stepA = 1
                var stepB = 1
                for d in stride(from: nd - 1, through: 0, by: -1) {
                    let c = rest % r.shape[d]
                    rest /= r.shape[d]
                    ia += (pa[d] == 1 ? 0 : c) * stepA
                    ib += (pb[d] == 1 ? 0 : c) * stepB
                    stepA *= pa[d]
                    stepB *= pb[d]
                }
                XCTAssertEqual(r.real[flat], a.real[ia] - b.real[ib], "\(sa) - \(sb) at \(flat)")
            }
        }
    }

    func testBroadcastWithEmptyDimension() throws {
        let r = try NDArray(shape: [0, 3], data: []).add(NDArray([1.0, 2.0, 3.0]))
        XCTAssertEqual(r.shape, [0, 3])
        XCTAssertEqual(r.size, 0)
    }

    // MARK: - Dtypes

    func testInt64BroadcastKeepsDtype() throws {
        let m = try NDArray(shape: [2, 2], int64Data: [1, 2, 3, 4])
        let row = try NDArray(shape: [2], int64Data: [10, 20])
        let r = try m.add(row)
        XCTAssertEqual(r.dtype, .int64)
        XCTAssertEqual(r.int64Data, [11, 22, 13, 24])
        try XCTAssertEqual(row.subtract(m).int64Data, [9, 18, 7, 16])
    }

    func testComparisonModAndWhereBroadcast() throws {
        let m = try NDArray(shape: [2, 2], data: [1, 5, 7, 2])
        let row = NDArray([3.0, 4.0])
        try XCTAssertEqual(m.less(row).real, [1, 0, 0, 1])
        try XCTAssertEqual(m.greaterEqual(row).real, [0, 1, 1, 0])
        try XCTAssertEqual(NDArray.where(m.less(row), m, row).real, [1, 4, 3, 2])
        try XCTAssertEqual(m.mod(row).real, [1, 1, 1, 2])
    }

    func testArctan2Broadcasts() throws {
        let y = try NDArray(shape: [2, 2], data: [1, 0, -1, 2])
        let x = try NDArray(shape: [1], data: [1])
        let r = try y.arctan2(x)
        XCTAssertEqual(r.shape, [2, 2])
        for (got, want) in zip(r.real, [atan2(1.0, 1), 0, atan2(-1.0, 1), atan2(2.0, 1)]) {
            XCTAssertEqual(got, want, accuracy: 1e-15)
        }
    }

    // MARK: - Power

    func testRealPowerMatchesLibm() throws {
        let bases: [Double] = [-2, -1, -0.5, 0, 0.5, 1, 2, 10, .infinity, .nan]
        for exponent in [-2.0, -1, 0, 0.5, 1, 2, 3, 0.1] {
            let r = try NDArray(bases).power(exponent).real
            for (base, got) in zip(bases, r) {
                assertSame(got, pow(base, exponent), "\(base) ** \(exponent)")
            }
        }
    }

    func testArrayPowerBroadcasts() throws {
        let base = try NDArray(shape: [2, 2], data: [1, 2, 3, 4])
        try XCTAssertEqual(base.power(NDArray([2.0, 3.0])).real, [1, 8, 9, 64])
        try XCTAssertEqual(NDArray(shape: [0], data: []).power(2).size, 0)
    }

    /// Whole-number powers must not lose the last digit to a fast approximation.
    func testWholeNumberPowersAreExact() throws {
        let bases = (0...200).map(Double.init)
        for exponent in 0...12 {
            let e = Double(exponent)
            let want = bases.map { pow($0, e) }
            try XCTAssertEqual(NDArray(bases).power(e).real, want, "scalar exponent \(exponent)")
            let exponents = NDArray([Double](repeating: e, count: bases.count))
            try XCTAssertEqual(NDArray(bases).power(exponents).real, want, "array exponent \(exponent)")
        }
    }

    func testArrayOfFractionalPowersMatchesLibm() throws {
        let bases: [Double] = [0, 0.5, 1, 2, 10, -2, .infinity]
        let exponents: [Double] = [0.5, 1.5, -0.5, 0.1, 2.5, 0.5, -1.5]
        let r = try NDArray(bases).power(NDArray(exponents)).real
        for i in bases.indices {
            assertSame(r[i], pow(bases[i], exponents[i]), "\(bases[i]) ** \(exponents[i])")
        }
    }

    func testComplexPower() throws {
        let z = try NDArray.complexArray(shape: [1], real: [1], imag: [2])
        try assertComplex(z.power(2), -3, 4)
        try assertComplex(z.power(-1), 0.2, -0.4)
        try assertComplex(z.power(0), 1, 0)
        try assertComplex(z.power(0.5), 1.272019649514069, 0.7861513777574233)

        let w = try NDArray.complexArray(shape: [1], real: [1], imag: [1])
        try assertComplex(w.power(w), 0.2739572538301211, 0.5837007587586147)
        // A real base with a complex exponent promotes: 2 ** 1j
        try assertComplex(
            NDArray([2.0]).power(NDArray.complexArray(shape: [1], real: [0], imag: [1])),
            0.7692389013639721, 0.6389612763136348)
    }

    func testComplexZeroPower() throws {
        let zero = try NDArray.complexArray(shape: [1], real: [0], imag: [0])
        try assertComplex(zero.power(0), 1, 0)
        try assertComplex(zero.power(2), 0, 0)
        try assertComplex(zero.power(0.5), 0, 0)
    }

    // MARK: - Exact division

    /// Dividing by one repeated number must round as any other division does: a
    /// multiplication by its reciprocal is off by one unit in the last place.
    func testDivisionByRepeatedElementRoundsCorrectly() throws {
        let tiny = Double.leastNonzeroMagnitude
        // np.array([8.3, 8.3]) / 3.0
        try XCTAssertEqual((NDArray([8.3, 8.3]) / NDArray([3.0])).real, [8.3 / 3.0, 8.3 / 3.0])
        try XCTAssertEqual((NDArray([8.3, 8.3]) / 3.0).real, [8.3 / 3.0, 8.3 / 3.0])
        // np.array([0, 5e-324]) / 5e-324
        try XCTAssertEqual((NDArray([0.0, tiny]) / NDArray([tiny])).real, [0, 1])
        try XCTAssertEqual((NDArray([0.0, tiny]) / tiny).real, [0, 1])
        // 5e-324 / np.array([5e-324, 1])
        try XCTAssertEqual((NDArray([tiny]) / NDArray([tiny, 1.0])).real, [1, tiny])
        try XCTAssertEqual((tiny / NDArray([tiny, 1.0])).real, [1, tiny])

        let values = (0..<1000).map { Double($0 * 7919 % 1000) / 10 - 50 }
        for number in [3.0, 0.1, -7.3, 1e-300, 49.0] {
            try XCTAssertEqual((NDArray(values) / number).real, values.map { $0 / number })
            try XCTAssertEqual(
                (NDArray(values) / NDArray([number])).real, values.map { $0 / number })
            let divisors = values.map { $0 == 0 ? 1 : $0 }
            try XCTAssertEqual((number / NDArray(divisors)).real, divisors.map { number / $0 })
            try XCTAssertEqual(
                (NDArray([number]) / NDArray(divisors)).real, divisors.map { number / $0 })
        }
    }

    // MARK: - Helpers

    private func assertSame(
        _ got: Double, _ want: Double, _ message: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        if want.isNaN {
            XCTAssertTrue(got.isNaN, message, file: file, line: line)
        } else if want.isInfinite || want == 0 {
            XCTAssertEqual(got, want, message, file: file, line: line)
        } else {
            XCTAssertEqual(got, want, accuracy: abs(want) * 1e-14, message, file: file, line: line)
        }
    }

    private func assertComplex(
        _ a: NDArray, _ re: Double, _ im: Double,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.dtype, .complex128, file: file, line: line)
        XCTAssertEqual(a.real[0], re, accuracy: 1e-12, file: file, line: line)
        XCTAssertEqual(a.imag?[0] ?? .nan, im, accuracy: 1e-12, file: file, line: line)
    }
}
