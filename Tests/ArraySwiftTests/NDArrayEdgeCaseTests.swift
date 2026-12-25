//
//  NDArrayEdgeCaseTests.swift
//  ArraySwiftTests
//
//  Tests for inputs at the edge of an operation's domain: scalar writes into
//  non-float64 arrays, very short transforms, empty arrays, and negative axes.
//

import XCTest
@testable import ArraySwift

final class NDArrayEdgeCaseTests: XCTestCase {

    // MARK: - Scalar writes preserve dtype and data

    func testScalarWriteKeepsComplex() throws {
        var a = try NDArray.complexArray(shape: [3], real: [1, 2, 3], imag: [4, 5, 6])
        try a.set(9.0, at: 1)
        XCTAssertEqual(a.dtype, .complex128)
        XCTAssertEqual(a.real, [1, 9, 3])
        XCTAssertEqual(a.imag, [4, 0, 6], "Assigning a real scalar sets that element to 9+0i only")
    }

    func testMultiDimensionalScalarWritesKeepComplex() throws {
        let source = try NDArray.complexArray(
            shape: [1, 2, 2], real: [1, 2, 3, 4], imag: [5, 6, 7, 8])
        var a = source
        try a.set(9.0, at: 0, 1, 0)
        XCTAssertEqual(a.real, [1, 2, 9, 4])
        XCTAssertEqual(a.imag, [5, 6, 0, 8])

        var b = source
        try b.set(9.0, at: [0, 1, 1])
        XCTAssertEqual(b.real, [1, 2, 3, 9])
        XCTAssertEqual(b.imag, [5, 6, 7, 0])

        var c = try source.reshape([2, 2])
        try c.set(9.0, at: 0, 1)
        XCTAssertEqual(c.real, [1, 9, 3, 4])
        XCTAssertEqual(c.imag, [5, 0, 7, 8])
    }

    func testSetRealKeepsImaginaryPart() throws {
        var a = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 4])
        try a.setReal(at: 0, value: 7)
        XCTAssertEqual(a.dtype, .complex128)
        XCTAssertEqual(a.real, [7, 2])
        XCTAssertEqual(a.imag, [3, 4], "setReal replaces the real component only")
    }

    func testScalarWriteKeepsInt64() throws {
        var a = try NDArray(shape: [3], int64Data: [1, 2, 3])
        try a.set(7.0, at: 0)
        try a.set(-2.9, at: -1)
        XCTAssertEqual(a.dtype, .int64)
        XCTAssertEqual(a.int64Data, [7, 2, -2], "Fractions truncate toward zero, as in NumPy")
    }

    func testScalarWriteKeepsBool() throws {
        var a = NDArray(shape: [3], storage: .bool([0, 1, 0]))
        try a.set(5.0, at: 0)
        try a.set(0.0, at: 1)
        XCTAssertEqual(a.dtype, .bool)
        XCTAssertEqual(a.real, [1, 0, 0])
    }

    func testMaskWritesPreserveDtype() throws {
        let mask = NDArray(shape: [3], storage: .bool([1, 0, 1]))

        var c = try NDArray.complexArray(shape: [3], real: [1, 2, 3], imag: [4, 5, 6])
        try c.booleanSet(mask, to: 9)
        XCTAssertEqual(c.dtype, .complex128)
        XCTAssertEqual(c.real, [9, 2, 9])
        XCTAssertEqual(c.imag, [0, 5, 0])

        var i = try NDArray(shape: [3], int64Data: [1, 2, 3])
        try i.maskSet(mask, value: 9)
        XCTAssertEqual(i.dtype, .int64)
        XCTAssertEqual(i.int64Data, [9, 2, 9])

        var b = NDArray(shape: [3], storage: .bool([0, 0, 0]))
        try b.booleanSet(mask, to: 1)
        XCTAssertEqual(b.dtype, .bool)
        XCTAssertEqual(b.real, [1, 0, 1])
    }

    // MARK: - Transform lengths below the vDSP minimum

    func testFFTLengthOne() throws {
        let x = try NDArray.complexArray(shape: [1], real: [3], imag: [-2])
        let y = try NDArray.fft(x)
        XCTAssertEqual(y.real, [3])
        XCTAssertEqual(y.imag, [-2])
        try XCTAssertEqual(NDArray.ifft(y).real, [3])
    }

    func testFFTLengthTwo() throws {
        let x = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 5])
        let y = try NDArray.fft(x)
        assertClose(y.real, [3, -1])
        assertClose(y.imag!, [8, -2])
        let z = try NDArray.ifft(y)
        assertClose(z.real, [1, 2])
        assertClose(z.imag!, [3, 5])
    }

    func testFFTLengthThree() throws {
        let x = try NDArray.complexArray(shape: [3], real: [1, 2, 3], imag: [0, 0, 0])
        let y = try NDArray.fft(x)
        assertClose(y.real, [6, -1.5, -1.5])
        assertClose(y.imag!, [0, 0.8660254037844386, -0.8660254037844386])
    }

    func testRFFTLengthTwo() throws {
        let y = try NDArray.rfft(NDArray([1.0, 2.0]))
        assertClose(y.real, [3, -1])
        assertClose(y.imag!, [0, 0])
    }

    // MARK: - Empty-array reductions

    func testMeanOfEmptyArrayIsNaN() throws {
        try XCTAssertTrue(NDArray(shape: [0], data: []).mean().item().isNaN)
        let mean = try NDArray.complexArray(shape: [0], real: [], imag: []).complexMean()
        XCTAssertTrue(mean.real.isNaN)
        XCTAssertTrue(mean.imag.isNaN)
    }

    func testVarianceOfEmptyArrayIsNaN() throws {
        let empty = try NDArray(shape: [0], data: [])
        try XCTAssertTrue(empty.variance().isNaN)
        try XCTAssertTrue(empty.std().isNaN)
    }

    func testSumAndProdOfEmptyArray() throws {
        let empty = try NDArray(shape: [0], data: [])
        try XCTAssertEqual(empty.sum().item(), 0)
        try XCTAssertEqual(empty.prod().item(), 1)
    }

    // MARK: - Axis handling

    func testSwapaxesNegativeAxes() throws {
        let a = try NDArray(shape: [2, 1, 3], data: [1, 2, 3, 4, 5, 6])
        let swapped = try a.swapaxes(0, -1)
        XCTAssertEqual(swapped.shape, [3, 1, 2])
        XCTAssertEqual(swapped.real, [1, 4, 2, 5, 3, 6])
        try XCTAssertEqual(a.swapaxes(1, 1).shape, [2, 1, 3])
    }

    func testMoveaxisNegativeDestination() throws {
        let a = try NDArray(shape: [2, 1, 3], data: [1, 2, 3, 4, 5, 6])
        let moved = try a.moveaxis(source: 0, destination: -1)
        XCTAssertEqual(moved.shape, [1, 3, 2])
        XCTAssertEqual(moved.real, [1, 4, 2, 5, 3, 6])
    }

    // MARK: - Complex arctanh

    func testComplexArctanhKeepsImaginaryPart() throws {
        // numpy.arctanh([0.5+0.5j, 0+1j])
        let z = try NDArray.complexArray(shape: [2], real: [0.5, 0], imag: [0.5, 1])
        let r = try z.arctanh()
        XCTAssertEqual(r.dtype, .complex128)
        assertClose(r.real, [0.40235947810852507, 0])
        assertClose(r.imag ?? [], [0.5535743588970452, Double.pi / 4])
    }

    // MARK: - Cumulative operations

    func testCumulativeOperationsOnEveryAxisOf3D() throws {
        let a = try NDArray(shape: [2, 2, 3], data: (1...12).map(Double.init))
        try XCTAssertEqual(a.cumsum(axis: 0).real, [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18])
        try XCTAssertEqual(a.cumsum(axis: 1).real, [1, 2, 3, 5, 7, 9, 7, 8, 9, 17, 19, 21])
        try XCTAssertEqual(a.cumsum(axis: 2).real, [1, 3, 6, 4, 9, 15, 7, 15, 24, 10, 21, 33])
        try XCTAssertEqual(a.cumprod(axis: 0).real, [1, 2, 3, 4, 5, 6, 7, 16, 27, 40, 55, 72])
        try XCTAssertEqual(a.cumprod(axis: -1).real, [1, 2, 6, 4, 20, 120, 7, 56, 504, 10, 110, 1320])
    }

    func testCumulativeAlongEmptyAxis() throws {
        let a = try NDArray(shape: [2, 0], data: [])
        try XCTAssertEqual(a.cumsum(axis: 1).shape, [2, 0])
        try XCTAssertEqual(a.cumprod(axis: 1).shape, [2, 0])
    }

    // MARK: - Helpers

    private func assertClose(
        _ actual: [Double], _ expected: [Double], accuracy: Double = 1e-12,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, file: file, line: line)
        for (x, y) in zip(actual, expected) {
            XCTAssertEqual(x, y, accuracy: accuracy, file: file, line: line)
        }
    }
}
