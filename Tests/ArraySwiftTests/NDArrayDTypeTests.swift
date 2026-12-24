//
//  NDArrayDTypeTests.swift
//  ArraySwiftTests
//
//  Tests for multi-dtype support: int64, bool, date
//

import XCTest
@testable import ArraySwift

final class NDArrayDTypeTests: XCTestCase {

    // MARK: - ArrayDType Tests

    func testDTypeEnum() {
        XCTAssertEqual(ArrayDType.float64.rawValue, "float64")
        XCTAssertEqual(ArrayDType.complex128.rawValue, "complex128")
        XCTAssertEqual(ArrayDType.int64.rawValue, "int64")
        XCTAssertEqual(ArrayDType.bool.rawValue, "bool")
        XCTAssertEqual(ArrayDType.date.rawValue, "date")
    }

    func testDTypeBytesPerElement() {
        XCTAssertEqual(ArrayDType.float64.bytesPerElement, 8)
        XCTAssertEqual(ArrayDType.complex128.bytesPerElement, 16)
        XCTAssertEqual(ArrayDType.int64.bytesPerElement, 8)
        XCTAssertEqual(ArrayDType.bool.bytesPerElement, 1)
        XCTAssertEqual(ArrayDType.date.bytesPerElement, 8)
    }

    func testDTypeIsComplex() {
        XCTAssertFalse(ArrayDType.float64.isComplex)
        XCTAssertTrue(ArrayDType.complex128.isComplex)
        XCTAssertFalse(ArrayDType.int64.isComplex)
        XCTAssertFalse(ArrayDType.bool.isComplex)
        XCTAssertFalse(ArrayDType.date.isComplex)
    }

    func testDTypeIsInteger() {
        XCTAssertFalse(ArrayDType.float64.isInteger)
        XCTAssertFalse(ArrayDType.complex128.isInteger)
        XCTAssertTrue(ArrayDType.int64.isInteger)
        XCTAssertTrue(ArrayDType.bool.isInteger)
        XCTAssertFalse(ArrayDType.date.isInteger)
    }

    func testDTypeInit() throws {
        try XCTAssertEqual(ArrayDType(from: "int64"), .int64)
        try XCTAssertEqual(ArrayDType(from: "bool"), .bool)
        try XCTAssertEqual(ArrayDType(from: "date"), .date)
        try XCTAssertEqual(ArrayDType(from: "float64"), .float64)
        try XCTAssertEqual(ArrayDType(from: "complex128"), .complex128)
        try XCTAssertEqual(ArrayDType(from: nil), .float64)
        try XCTAssertEqual(ArrayDType(from: "Float"), .float64)
        // The short names of NumPy
        for (name, dtype) in [
            ("f8", ArrayDType.float64), ("i8", .int64), ("b1", .bool), ("c16", .complex128),
        ] {
            try XCTAssertEqual(ArrayDType(from: name), dtype)
        }
        // NumPy has float32, ArraySwift does not.
        assertInvalidArgument(try ArrayDType(from: "float32"), "ArrayDType")
        // numpy.dtype("unknown") raises, and numpy.dtype(None) is float64.
        assertInvalidArgument(try ArrayDType(from: "unknown"), "ArrayDType")
        assertInvalidArgument(try ArrayDType(from: ""), "ArrayDType")
    }

    // MARK: - Dtype Promotion Tests

    func testPromotionTable() throws {
        try XCTAssertEqual(ArrayDType.promote(.bool, .bool), .bool)
        try XCTAssertEqual(ArrayDType.promote(.bool, .int64), .int64)
        try XCTAssertEqual(ArrayDType.promote(.bool, .float64), .float64)
        try XCTAssertEqual(ArrayDType.promote(.bool, .complex128), .complex128)
        try XCTAssertEqual(ArrayDType.promote(.int64, .int64), .int64)
        try XCTAssertEqual(ArrayDType.promote(.int64, .float64), .float64)
        try XCTAssertEqual(ArrayDType.promote(.int64, .complex128), .complex128)
        try XCTAssertEqual(ArrayDType.promote(.float64, .float64), .float64)
        try XCTAssertEqual(ArrayDType.promote(.float64, .complex128), .complex128)
        try XCTAssertEqual(ArrayDType.promote(.complex128, .complex128), .complex128)
    }

    func testPromotionSymmetry() throws {
        let types: [ArrayDType] = [.bool, .int64, .float64, .complex128]
        for a in types {
            for b in types {
                try XCTAssertEqual(ArrayDType.promote(a, b), ArrayDType.promote(b, a),
                               "Promotion not symmetric for \(a) and \(b)")
            }
        }
    }

    func testDatePromotionReturnsNil() {
        XCTAssertNil(ArrayDType.promoteOrNil(.date, .int64))
        XCTAssertNil(ArrayDType.promoteOrNil(.date, .float64))
        XCTAssertNil(ArrayDType.promoteOrNil(.date, .complex128))
        XCTAssertNil(ArrayDType.promoteOrNil(.date, .bool))
        // date+date is special (subtraction yields float64 duration), handled separately
    }

    // MARK: - Int64 NDArray Tests

    func testInt64Creation() throws {
        let arr = try NDArray(shape: [3], int64Data: [1, 2, 3])
        XCTAssertEqual(arr.dtype, .int64)
        XCTAssertEqual(arr.shape, [3])
        XCTAssertEqual(arr.size, 3)
        XCTAssertEqual(arr.int64Data, [1, 2, 3])
    }

    func testInt64RealAccessor() throws {
        let arr = try NDArray(shape: [3], int64Data: [10, 20, 30])
        XCTAssertEqual(arr.real, [10.0, 20.0, 30.0])
    }

    func testInt64ZerosFactory() throws {
        let arr = try NDArray.zeros([2, 3], dtype: .int64)
        XCTAssertEqual(arr.dtype, .int64)
        XCTAssertEqual(arr.int64Data, [Int64](repeating: 0, count: 6))
    }

    func testInt64OnesFactory() throws {
        let arr = try NDArray.ones([4], dtype: .int64)
        XCTAssertEqual(arr.dtype, .int64)
        XCTAssertEqual(arr.int64Data, [1, 1, 1, 1])
    }

    func testInt64Arithmetic() throws {
        let a = try NDArray(shape: [3], int64Data: [1, 2, 3])
        let b = try NDArray(shape: [3], int64Data: [4, 5, 6])
        let c = try a + b
        XCTAssertEqual(c.dtype, .int64)
        XCTAssertEqual(c.int64Data, [5, 7, 9])
    }

    func testInt64Subtract() throws {
        let a = try NDArray(shape: [3], int64Data: [10, 20, 30])
        let b = try NDArray(shape: [3], int64Data: [1, 2, 3])
        let c = try a - b
        XCTAssertEqual(c.dtype, .int64)
        XCTAssertEqual(c.int64Data, [9, 18, 27])
    }

    func testInt64Multiply() throws {
        let a = try NDArray(shape: [3], int64Data: [2, 3, 4])
        let b = try NDArray(shape: [3], int64Data: [3, 4, 5])
        let c = try a * b
        XCTAssertEqual(c.dtype, .int64)
        XCTAssertEqual(c.int64Data, [6, 12, 20])
    }

    func testInt64PromotedToFloat64() throws {
        let a = try NDArray(shape: [3], int64Data: [1, 2, 3])
        let b = try NDArray(shape: [3], data: [1.5, 2.5, 3.5])
        let c = try a + b
        XCTAssertEqual(c.dtype, .float64)
        XCTAssertEqual(c.real, [2.5, 4.5, 6.5])
    }

    func testInt64PromotedToComplex() throws {
        let a = try NDArray(shape: [2], int64Data: [1, 2])
        let b = try NDArray(shape: [2], dtype: .complex128, real: [1.0, 2.0], imag: [3.0, 4.0])
        let c = try a + b
        XCTAssertEqual(c.dtype, .complex128)
        XCTAssertEqual(c.real, [2.0, 4.0])
        XCTAssertEqual(c.imag, [3.0, 4.0])
    }

    func testArgmaxArrayReturnsInt64() throws {
        let arr = try NDArray(shape: [5], data: [3.0, 1.0, 4.0, 1.0, 5.0])
        let idx = try arr.argmaxArray()
        XCTAssertEqual(idx.dtype, .int64)
        XCTAssertEqual(idx.int64Data, [4])
    }

    func testArgminArrayReturnsInt64() throws {
        let arr = try NDArray(shape: [5], data: [3.0, 1.0, 4.0, 0.5, 5.0])
        let idx = try arr.argminArray()
        XCTAssertEqual(idx.dtype, .int64)
        XCTAssertEqual(idx.int64Data, [3])
    }

    func testArgsortReturnsInt64() throws {
        let arr = try NDArray(shape: [5], data: [3.0, 1.0, 4.0, 1.0, 5.0])
        let indices = arr.argsort()
        XCTAssertEqual(indices.dtype, .int64)
        // Values at positions 1,3 are both 1.0; positions depend on stable sort
        XCTAssertEqual(indices.size, 5)
        // Verify sorted order is correct
        let sorted = indices.int64Data!.map { arr.real[Int($0)] }
        for i in 0..<sorted.count - 1 {
            XCTAssertLessThanOrEqual(sorted[i], sorted[i + 1])
        }
    }

    // MARK: - Bool NDArray Tests

    func testBoolCreation() throws {
        let arr = try NDArray(shape: [4], boolData: [true, false, true, false])
        XCTAssertEqual(arr.dtype, .bool)
        XCTAssertEqual(arr.shape, [4])
        XCTAssertEqual(arr.boolData, [1, 0, 1, 0])
    }

    func testBoolRealAccessor() throws {
        let arr = try NDArray(shape: [3], boolData: [true, false, true])
        XCTAssertEqual(arr.real, [1.0, 0.0, 1.0])
    }

    func testBoolLogicalAnd() throws {
        let a = try NDArray(shape: [4], boolData: [true, true, false, false])
        let b = try NDArray(shape: [4], boolData: [true, false, true, false])
        let c = try a.logicalAnd(b)
        XCTAssertEqual(c.dtype, .bool)
        XCTAssertEqual(c.boolData, [1, 0, 0, 0])
    }

    func testBoolLogicalOr() throws {
        let a = try NDArray(shape: [4], boolData: [true, true, false, false])
        let b = try NDArray(shape: [4], boolData: [true, false, true, false])
        let c = try a.logicalOr(b)
        XCTAssertEqual(c.dtype, .bool)
        XCTAssertEqual(c.boolData, [1, 1, 1, 0])
    }

    func testBoolLogicalNot() throws {
        let a = try NDArray(shape: [3], boolData: [true, false, true])
        let c = try a.logicalNot()
        XCTAssertEqual(c.dtype, .bool)
        XCTAssertEqual(c.boolData, [0, 1, 0])
    }

    func testBoolLogicalXor() throws {
        let a = try NDArray(shape: [4], boolData: [true, true, false, false])
        let b = try NDArray(shape: [4], boolData: [true, false, true, false])
        let c = try a.logicalXor(b)
        XCTAssertEqual(c.dtype, .bool)
        XCTAssertEqual(c.boolData, [0, 1, 1, 0])
    }

    func testIsnaNReturnsBool() throws {
        let arr = try NDArray(shape: [4], data: [1.0, Double.nan, 3.0, Double.nan])
        let result = arr.isnan()
        XCTAssertEqual(result.dtype, .bool)
        XCTAssertEqual(result.boolData, [0, 1, 0, 1])
    }

    func testIsinfReturnsBool() throws {
        let arr = try NDArray(shape: [3], data: [1.0, Double.infinity, -Double.infinity])
        let result = arr.isinf()
        XCTAssertEqual(result.dtype, .bool)
        XCTAssertEqual(result.boolData, [0, 1, 1])
    }

    func testIsfiniteReturnsBool() throws {
        let arr = try NDArray(shape: [3], data: [1.0, Double.infinity, Double.nan])
        let result = arr.isfinite()
        XCTAssertEqual(result.dtype, .bool)
        XCTAssertEqual(result.boolData, [1, 0, 0])
    }

    func testBoolPromotedToInt64() throws {
        let a = try NDArray(shape: [3], boolData: [true, false, true])
        let b = try NDArray(shape: [3], int64Data: [2, 3, 4])
        let c = try a + b
        XCTAssertEqual(c.dtype, .int64)
        XCTAssertEqual(c.int64Data, [3, 3, 5])
    }

    func testBoolPromotedToFloat64() throws {
        let a = try NDArray(shape: [3], boolData: [true, false, true])
        let b = try NDArray(shape: [3], data: [1.5, 2.5, 3.5])
        let c = try a + b
        XCTAssertEqual(c.dtype, .float64)
        XCTAssertEqual(c.real, [2.5, 2.5, 4.5])
    }

    // MARK: - Complex128 Regression Tests

    func testComplexRealImagStiillWork() throws {
        let arr = try NDArray(shape: [2], dtype: .complex128, real: [1.0, 3.0], imag: [2.0, 4.0])
        XCTAssertEqual(arr.real, [1.0, 3.0])
        XCTAssertEqual(arr.imag, [2.0, 4.0])
        XCTAssertTrue(arr.isComplex)
    }

    func testComplexAbsStillWorks() throws {
        let arr = try NDArray.complexArray(shape: [2], real: [3.0, 0.0], imag: [4.0, 5.0])
        let absArr = try arr.abs()
        XCTAssertEqual(absArr.real[0], 5.0, accuracy: 1e-10)
        XCTAssertEqual(absArr.real[1], 5.0, accuracy: 1e-10)
    }

    func testComplexConj() throws {
        let arr = try NDArray(shape: [2], dtype: .complex128, real: [1.0, 3.0], imag: [2.0, -4.0])
        let conj = try arr.conjugate()
        XCTAssertEqual(conj.real, [1.0, 3.0])
        XCTAssertEqual(conj.imag, [-2.0, 4.0])
    }

    // MARK: - Date NDArray Tests

    func testDateCreation() throws {
        let ref = Date(timeIntervalSinceReferenceDate: 0)
        let d1 = Date(timeIntervalSinceReferenceDate: 86400)
        let arr = try NDArray(shape: [2], dates: [ref, d1])
        XCTAssertEqual(arr.dtype, .date)
        XCTAssertEqual(arr.dateIntervals, [0.0, 86400.0])
    }

    func testDateRealAccessor() throws {
        let arr = try NDArray(shape: [2], dateIntervals: [1000.0, 2000.0])
        XCTAssertEqual(arr.dtype, .date)
        XCTAssertEqual(arr.real, [1000.0, 2000.0])
    }

    func testDateAddInterval() throws {
        let arr = try NDArray(shape: [3], dateIntervals: [0.0, 1000.0, 2000.0])
        // add 500 seconds to each date
        let shifted = try! arr.addInterval(500.0)
        XCTAssertEqual(shifted.dtype, .date)
        XCTAssertEqual(shifted.dateIntervals!, [500.0, 1500.0, 2500.0])
    }

    func testDateSubtractDates() throws {
        let a = try NDArray(shape: [3], dateIntervals: [1000.0, 2000.0, 3000.0])
        let b = try NDArray(shape: [3], dateIntervals: [0.0, 500.0, 1000.0])
        let diff = try a.subtractDates(b)
        XCTAssertEqual(diff.dtype, .float64)
        XCTAssertEqual(diff.real, [1000.0, 1500.0, 2000.0])
    }

    func testDateCompare() throws {
        let a = try NDArray(shape: [3], dateIntervals: [1000.0, 2000.0, 3000.0])
        let b = try NDArray(shape: [3], dateIntervals: [1000.0, 1999.0, 4000.0])
        let eq = try a.equal(b)
        XCTAssertEqual(eq.real, [1.0, 0.0, 0.0])
        let lt = try a.less(b)
        XCTAssertEqual(lt.real, [0.0, 0.0, 1.0])
    }

    func testDateInvalidMixThrows() throws {
        let dateArr = try NDArray(shape: [2], dateIntervals: [1.0, 2.0])
        let complexArr = try NDArray(shape: [2], dtype: .complex128, real: [1.0, 2.0], imag: [0.0, 0.0])
        XCTAssertThrowsError(try dateArr.addArray(complexArr))
    }

    func testDateInvalidIntMixThrows() throws {
        let dateArr = try NDArray(shape: [2], dateIntervals: [1.0, 2.0])
        let intArr = try NDArray(shape: [2], int64Data: [1, 2])
        XCTAssertThrowsError(try dateArr.addArray(intArr))
    }

    // MARK: - Float64/Complex128 backward compat

    func testFloat64BackwardCompat() throws {
        let arr = try NDArray(shape: [3], data: [1.0, 2.0, 3.0])
        XCTAssertEqual(arr.dtype, .float64)
        XCTAssertEqual(arr.real, [1.0, 2.0, 3.0])
        XCTAssertNil(arr.imag)
        XCTAssertFalse(arr.isComplex)
    }

    func testComplex128BackwardCompat() throws {
        let arr = try NDArray(shape: [2], dtype: .complex128, real: [1.0, 2.0], imag: [3.0, 4.0])
        XCTAssertEqual(arr.dtype, .complex128)
        XCTAssertEqual(arr.real, [1.0, 2.0])
        XCTAssertEqual(arr.imag, [2.0: 4.0].isEmpty ? [3.0, 4.0] : [3.0, 4.0])
        XCTAssertTrue(arr.isComplex)
    }

    func testDataAliasBackwardCompat() throws {
        let arr = try NDArray(shape: [3], data: [1.0, 2.0, 3.0])
        XCTAssertEqual(arr.data, arr.real)
    }

    func testFloat64ArithmeticUnchanged() throws {
        let a = try NDArray(shape: [3], data: [1.0, 2.0, 3.0])
        let b = try NDArray(shape: [3], data: [4.0, 5.0, 6.0])
        let c = try a + b
        XCTAssertEqual(c.dtype, .float64)
        XCTAssertEqual(c.real, [5.0, 7.0, 9.0])
    }

    func testIsNonZeroWithInt64() throws {
        let arr = try NDArray(shape: [3], int64Data: [0, 1, -1])
        try XCTAssertFalse(arr.isNonZero(at: 0))
        try XCTAssertTrue(arr.isNonZero(at: 1))
        try XCTAssertTrue(arr.isNonZero(at: 2))
    }

    func testIsNonZeroWithBool() throws {
        let arr = try NDArray(shape: [2], boolData: [false, true])
        try XCTAssertFalse(arr.isNonZero(at: 0))
        try XCTAssertTrue(arr.isNonZero(at: 1))
    }
}
