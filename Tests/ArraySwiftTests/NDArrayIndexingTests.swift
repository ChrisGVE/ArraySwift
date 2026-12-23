//
//  NDArrayIndexingTests.swift
//  ArraySwiftTests
//
//  Tests for negative-index normalisation, boolean indexing, and fancy indexing.
//

import XCTest
@testable import ArraySwift

final class NDArrayIndexingTests: XCTestCase {

    // MARK: - Negative-index normalisation (element subscript)

    func testNegativeIndexSingleElement() throws {
        let a = NDArray([10.0, 20.0, 30.0, 40.0, 50.0])
        try XCTAssertEqual(a[-1], 50.0)
        try XCTAssertEqual(a[-2], 40.0)
        try XCTAssertEqual(a[-5], 10.0)
    }

    func testNegativeIndexSet() throws {
        var a = NDArray([1.0, 2.0, 3.0])
        try a.set(99.0, at: -1)
        try XCTAssertEqual(a[2], 99.0)
    }

    func testNegativeIndex2D() throws {
        let m = try NDArray(shape: [2, 3], data: [1, 2, 3, 4, 5, 6])
        try XCTAssertEqual(m[-1, -1], 6.0)
        try XCTAssertEqual(m[-2, -1], 3.0)
        try XCTAssertEqual(m[-1, 0], 4.0)
    }

    func testNormaliseIndexHelper() throws {
        let a = NDArray([0.0, 1.0, 2.0, 3.0])
        try XCTAssertEqual(a.normalizeIndex(-1, size: 4), 3)
        try XCTAssertEqual(a.normalizeIndex(-4, size: 4), 0)
        try XCTAssertEqual(a.normalizeIndex(0, size: 4), 0)
        try XCTAssertEqual(a.normalizeIndex(3, size: 4), 3)
    }

    // MARK: - Boolean indexing (getter via subscript(mask:))

    func testBooleanIndexingBasic() throws {
        let a = NDArray([10.0, 20.0, 30.0, 40.0, 50.0])
        let mask = try NDArray(shape: [5], boolData: [true, false, true, false, true])
        let result = try a[mask: mask]
        XCTAssertEqual(result.shape, [3])
        XCTAssertEqual(result.real, [10.0, 30.0, 50.0])
    }

    func testBooleanIndexingAllFalse() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let mask = try NDArray(shape: [3], boolData: [false, false, false])
        let result = try a[mask: mask]
        XCTAssertEqual(result.shape, [0])
        XCTAssertEqual(result.size, 0)
    }

    func testBooleanIndexingAllTrue() throws {
        let a = NDArray([7.0, 8.0, 9.0])
        let mask = try NDArray(shape: [3], boolData: [true, true, true])
        let result = try a[mask: mask]
        XCTAssertEqual(result.real, [7.0, 8.0, 9.0])
    }

    func testBooleanIndexingInt64() throws {
        let a = try NDArray(shape: [4], int64Data: [10, 20, 30, 40])
        let mask = try NDArray(shape: [4], boolData: [false, true, false, true])
        let result = try a[mask: mask]
        XCTAssertEqual(result.dtype, .int64)
        XCTAssertEqual(result.int64Data, [20, 40])
    }

    func testBooleanIndexingComplex() throws {
        let a = try NDArray.complexArray(shape: [3], real: [1, 2, 3], imag: [4, 5, 6])
        let mask = try NDArray(shape: [3], boolData: [true, false, true])
        let result = try a[mask: mask]
        XCTAssertEqual(result.dtype, .complex128)
        XCTAssertEqual(result.real, [1.0, 3.0])
        XCTAssertEqual(result.imag, [4.0, 6.0])
    }

    // MARK: - Boolean indexing (setter via maskSet / booleanSetInt64)

    func testBooleanIndexingSetterFloat64() throws {
        var a = NDArray([1.0, 2.0, 3.0, 4.0, 5.0])
        let mask = try NDArray(shape: [5], boolData: [false, true, false, true, false])
        try a.maskSet(mask, value: 99.0)
        XCTAssertEqual(a.real, [1.0, 99.0, 3.0, 99.0, 5.0])
    }

    func testBooleanIndexingSetterInt64() throws {
        var a = try NDArray(shape: [4], int64Data: [1, 2, 3, 4])
        let mask = try NDArray(shape: [4], boolData: [true, false, false, true])
        try a.booleanSetInt64(mask, to: 0)
        XCTAssertEqual(a.int64Data, [0, 2, 3, 0])
    }

    // MARK: - Fancy indexing ([Int])

    func testFancyIndexingBasic() throws {
        let a = NDArray([10.0, 20.0, 30.0, 40.0, 50.0])
        let result = try a[indices: [0, 2, 4]]
        XCTAssertEqual(result.real, [10.0, 30.0, 50.0])
    }

    func testFancyIndexingNegative() throws {
        let a = NDArray([10.0, 20.0, 30.0, 40.0, 50.0])
        let result = try a[indices: [-1, -3, 0]]
        XCTAssertEqual(result.real, [50.0, 30.0, 10.0])
    }

    func testFancyIndexingRepeat() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let result = try a[indices: [0, 0, 2, 2]]
        XCTAssertEqual(result.real, [1.0, 1.0, 3.0, 3.0])
    }

    func testFancyIndexingInt64() throws {
        let a = try NDArray(shape: [4], int64Data: [10, 20, 30, 40])
        let result = try a[indices: [3, 1]]
        XCTAssertEqual(result.dtype, .int64)
        XCTAssertEqual(result.int64Data, [40, 20])
    }

    func testFancyIndexingComplex() throws {
        let a = try NDArray.complexArray(shape: [3], real: [1, 2, 3], imag: [4, 5, 6])
        let result = try a[indices: [2, 0]]
        XCTAssertEqual(result.dtype, .complex128)
        XCTAssertEqual(result.real, [3.0, 1.0])
        XCTAssertEqual(result.imag, [6.0, 4.0])
    }

    func testFancyIndexingEmptyResult() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        let result = try a[indices: []]
        XCTAssertEqual(result.shape, [0])
    }

    // MARK: - Fancy indexing with NDArray of int64

    func testFancyIndexingNDArray() throws {
        let a = NDArray([10.0, 20.0, 30.0, 40.0])
        let idx = try NDArray(shape: [3], int64Data: [3, 0, 2])
        let result = try a[ndIndices: idx]
        XCTAssertEqual(result.real, [40.0, 10.0, 30.0])
    }
}
