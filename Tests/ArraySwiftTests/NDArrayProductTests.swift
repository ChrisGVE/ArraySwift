//
//  NDArrayProductTests.swift
//  ArraySwiftTests
//
//  Tests for products of vectors, matrices and N-D arrays, for modulo, and for
//  comparisons with a scalar. Every expected value is NumPy's; the operands are small
//  whole numbers, so all results are exact.
//

import XCTest
@testable import ArraySwift

final class NDArrayProductTests: XCTestCase {

    // m = np.arange(1, 7).reshape(2, 3); z = m + 1j * m[::-1]
    private let m = try! NDArray(shape: [2, 3], data: [1, 2, 3, 4, 5, 6])
    private let z = try! NDArray.complexArray(
        shape: [2, 3], real: [1, 2, 3, 4, 5, 6], imag: [4, 5, 6, 1, 2, 3])
    // v2 = np.array([2, -1]); v3 = np.array([1, -2, 3])
    private let v2 = NDArray([2.0, -1.0])
    private let v3 = NDArray([1.0, -2.0, 3.0])
    // w2 = np.array([1+1j, 2-1j]); w3 = np.array([1+1j, -2j, 2+3j])
    private let w2 = try! NDArray.complexArray(shape: [2], real: [1, 2], imag: [1, -1])
    private let w3 = try! NDArray.complexArray(shape: [3], real: [1, 0, 2], imag: [1, -2, 3])

    // MARK: - Matrix and vector

    func testMatrixVectorProducts() throws {
        try assertEqual(m.dot(v3), [2], [6, 12])  // m.dot(v3)
        try assertEqual(v2.dot(m), [3], [-2, -1, 0])  // v2.dot(m)
        try assertEqual(int64(m).dot(int64(v3)), [2], [6, 12])
        try assertEqual(int64(v2).dot(m), [3], [-2, -1, 0])
        // np.array([1, 0]).dot(m)
        try assertEqual(NDArray(shape: [2], boolData: [true, false]).dot(m), [3], [1, 2, 3])
    }

    func testComplexMatrixVectorProducts() throws {
        try assertEqual(z.dot(w3), [2], [-5, 10], [22, 19])  // z.dot(w3)
        try assertEqual(z.dot(v3), [2], [6, 12], [12, 6])  // z.dot(v3)
        try assertEqual(m.dot(w3), [2], [7, 16], [6, 12])  // m.dot(w3)
        try assertEqual(w2.dot(z), [3], [6, 9, 12], [3, 6, 9])  // w2.dot(z)
        try assertEqual(v2.dot(z), [3], [-2, -1, 0], [7, 8, 9])  // v2.dot(z)
        try assertEqual(w2.dot(m), [3], [9, 12, 15], [-3, -3, -3])  // w2.dot(m)
    }

    func testComplexVectorProducts() throws {
        try assertEqual(w3.dot(w3), [1], [-9], [14])  // w3.dot(w3)
        try assertEqual(w3.dot(v3), [1], [7], [14])  // w3.dot(v3)
        try assertEqual(w3.inner(v3), [1], [7], [14])  // np.inner(w3, v3)
    }

    func testComplexMatrixProducts() throws {
        // z.T @ z
        try assertEqual(
            z.transpose().matmul(z), [3, 3], [Double](repeating: 0, count: 9),
            [16, 26, 36, 26, 40, 54, 36, 54, 72])
        // z @ m.T
        try assertEqual(z.matmul(m.transpose()), [2, 2], [14, 32, 32, 77], [32, 77, 14, 32])
    }

    /// A dimension of length 0 leaves nothing to sum, or nothing to fill.
    func testMatrixProductsWithEmptyDimensions() throws {
        for convert in [{ $0 }, { $0.promoteToComplex() }] as [(NDArray) throws -> NDArray] {
            func product(_ m: Int, _ k: Int, _ n: Int) throws -> NDArray {
                try convert(NDArray.ones([m, k])).matmul(convert(NDArray.ones([k, n])))
            }
            let zeros = [Double](repeating: 0, count: 6)
            let imag = try convert(NDArray.ones([1])).isComplex
            // np.ones((2, 0)) @ np.ones((0, 3))
            try assertEqual(product(2, 0, 3), [2, 3], zeros, imag ? zeros : nil)
            // np.ones((2, 3)) @ np.ones((3, 0)), and np.ones((0, 3)) @ np.ones((3, 2))
            try assertEqual(product(2, 3, 0), [2, 0], [], imag ? [] : nil)
            try assertEqual(product(0, 3, 2), [0, 2], [], imag ? [] : nil)
        }
    }

    // MARK: - N-D products

    func testHigherDimensionalDot() throws {
        let a = try NDArray(shape: [2, 2, 3], data: (0..<12).map(Double.init))
        // a.dot(np.arange(1, 7).reshape(3, 2))
        try assertEqual(
            a.dot(NDArray(shape: [3, 2], data: [1, 2, 3, 4, 5, 6])), [2, 2, 2],
            [13, 16, 40, 52, 67, 88, 94, 124])
        // a.dot(np.arange(12).reshape(2, 3, 2))
        let expected: [Double] = [
            10, 13, 28, 31, 28, 40, 100, 112, 46, 67, 172, 193, 64, 94, 244, 274,
        ]
        let c = try NDArray(shape: [2, 3, 2], data: (0..<12).map(Double.init))
        try assertEqual(a.dot(c), [2, 2, 2, 2], expected)
        try assertEqual(int64(a).dot(int64(c)), [2, 2, 2, 2], expected)
        // a.dot(v3)
        try assertEqual(a.dot(v3), [2, 2], [4, 10, 16, 22])
    }

    func testHigherDimensionalInner() throws {
        let a = try NDArray(shape: [2, 2, 3], data: (0..<12).map(Double.init))
        // np.inner(m, m[::-1] + 1)
        try assertEqual(
            m.inner(NDArray(shape: [2, 3], data: [5, 6, 7, 2, 3, 4])), [2, 2], [38, 20, 92, 47])
        // np.inner(a, m)
        try assertEqual(a.inner(int64(m)), [2, 2, 2], [8, 17, 26, 62, 44, 107, 62, 152])
    }

    func testOuterFlattensItsOperands() throws {
        // np.outer(m, v2)
        let expected: [Double] = [2, -1, 4, -2, 6, -3, 8, -4, 10, -5, 12, -6]
        try assertEqual(m.outer(v2), [6, 2], expected)
        try assertEqual(int64(m).outer(int64(v2)), [6, 2], expected)
    }

    // MARK: - Modulo

    func testModuloSigns() throws {
        let dividend = try NDArray(shape: [1, 3], data: [7, -7, 7.5])
        let divisor = try NDArray(shape: [2, 1], data: [3, -3])
        // np.mod([[7, -7, 7.5]], [[3], [-3]])
        try assertEqual(dividend.floorMod(divisor), [2, 3], [1, 2, 1.5, -2, -1, -1.5])
        // np.fmod([[7, -7, 7.5]], [[3], [-3]])
        try assertEqual(dividend.mod(divisor), [2, 3], [1, -1, 1.5, 1, -1, 1.5])
    }

    // MARK: - Comparison with a scalar

    func testScalarComparisonsForEachDtype() throws {
        let arrays = try [
            NDArray([0.0, 1, 2]), NDArray(shape: [3], int64Data: [0, 1, 2]),
            NDArray(shape: [3], dateIntervals: [0, 1, 2]),
        ]
        for a in arrays {
            assertEqual(a.equal(1), [3], [0, 1, 0])  // (np.arange(3) == 1).astype(float)
            assertEqual(a.notEqual(1), [3], [1, 0, 1])
            if a.dtype == .date { continue }  // no order between dates and numbers
            try assertEqual(a.less(1), [3], [1, 0, 0])
            try assertEqual(a.lessEqual(1), [3], [1, 1, 0])
            try assertEqual(a.greater(1), [3], [0, 0, 1])
            try assertEqual(a.greaterEqual(1), [3], [0, 1, 1])
        }
        let flags = try NDArray(shape: [1, 2], boolData: [false, true])
        assertEqual(flags.equal(1), [1, 2], [0, 1])  // (np.array([[False, True]]) == 1)
        try assertEqual(flags.less(1), [1, 2], [1, 0])
        // NaN differs from everything: (np.array([np.nan]) == np.nan), and so on
        let nan = NDArray([Double.nan])
        assertEqual(nan.equal(.nan), [1], [0])
        assertEqual(nan.notEqual(.nan), [1], [1])
        try assertEqual(nan.lessEqual(0), [1], [0])
        try assertEqual(nan.greaterEqual(0), [1], [0])
    }

    // MARK: - Helpers

    private func int64(_ a: NDArray) throws -> NDArray {
        try NDArray(shape: a.shape, int64Data: a.real.map { Int64($0) })
    }

    private func assertEqual(
        _ result: NDArray, _ shape: [Int], _ real: [Double], _ imag: [Double]? = nil,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(result.shape, shape, file: file, line: line)
        XCTAssertEqual(result.real, real, file: file, line: line)
        XCTAssertEqual(result.imag, imag, file: file, line: line)
    }
}
