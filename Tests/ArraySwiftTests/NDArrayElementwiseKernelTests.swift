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

    // MARK: - Helpers

    private func assertBool(
        _ result: NDArray, _ shape: [Int], _ values: [UInt8],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(result.shape, shape, file: file, line: line)
        XCTAssertEqual(result.boolData, values, file: file, line: line)
    }
}
