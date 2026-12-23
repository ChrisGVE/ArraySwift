//
//  NDArrayCreationTests.swift
//  ArraySwiftTests
//
//  Values, shapes and dtypes of the creation functions. Expected values come from
//  NumPy 2.5.5; the expression stands beside each.
//

import XCTest
@testable import ArraySwift

final class NDArrayCreationTests: XCTestCase {

    // MARK: - Constant arrays

    func testFullComplex() {
        // numpy.full((2, 2), 1.5-2j)
        let a = NDArray.full([2, 2], real: 1.5, imag: -2)
        XCTAssertEqual(a.shape, [2, 2])
        XCTAssertEqual(a.dtype, .complex128)
        XCTAssertEqual(a.real, [1.5, 1.5, 1.5, 1.5])
        XCTAssertEqual(a.imag, [-2, -2, -2, -2])
    }

    func testLikeFunctionsKeepShapeAndDtype() {
        for dtype in ArrayDType.allCases {
            let a = NDArray.zeros([2, 3], dtype: dtype)
            // numpy.zeros_like(a), numpy.ones_like(a), numpy.full_like(a, 1), numpy.empty_like(a)
            XCTAssertEqual(NDArray.zerosLike(a), a)
            XCTAssertEqual(NDArray.onesLike(a), NDArray.ones([2, 3], dtype: dtype))
            XCTAssertEqual(NDArray.onesLike(a).real, [1, 1, 1, 1, 1, 1])
            XCTAssertEqual(NDArray.fullLike(a, value: 1), NDArray.onesLike(a))
            for empty in [NDArray.emptyLike(a), NDArray.empty([2, 3], dtype: dtype)] {
                XCTAssertEqual(empty.shape, [2, 3])
                XCTAssertEqual(empty.dtype, dtype)
                XCTAssertEqual(empty.size, 6)
            }
        }
    }

    // MARK: - Ranges

    func testLinspaceWithoutEndpoint() {
        // numpy.linspace(0, 1, 4, endpoint=False)
        XCTAssertEqual(
            NDArray.linspace(start: 0, stop: 1, num: 4, endpoint: false).real, [0, 0.25, 0.5, 0.75])
        // numpy.linspace(2, 9, 1, endpoint=False), numpy.linspace(2, 9, 0)
        XCTAssertEqual(NDArray.linspace(start: 2, stop: 9, num: 1, endpoint: false).real, [2])
        XCTAssertEqual(NDArray.linspace(start: 2, stop: 9, num: 0).shape, [0])
    }

    func testLogspace() {
        // numpy.logspace(0, 3, 4)
        assertClose(NDArray.logspace(start: 0, stop: 3, num: 4).real, [1, 10, 100, 1000])
        // numpy.logspace(0, 3, 4, base=2)
        assertClose(NDArray.logspace(start: 0, stop: 3, num: 4, base: 2).real, [1, 2, 4, 8])
    }

    // MARK: - Random integers

    func testRandintStaysInRange() {
        let a = NDArray.randint(low: -2, high: 3, shape: [20, 50])
        XCTAssertEqual(a.shape, [20, 50])
        XCTAssertTrue(a.real.allSatisfy { $0 >= -2 && $0 < 3 && $0 == $0.rounded() })
        // Each of the five values is missing with a probability of 0.8 ** 1000.
        XCTAssertEqual(Set(a.real), [-2, -1, 0, 1, 2])
    }

    // MARK: - Complex arrays from parts

    func testComplexArrayFromTwoArrays() {
        // numpy.array([[1, 2]]) + 1j * numpy.array([[3, 4]])
        let a = NDArray.complexArray(
            real: NDArray(shape: [1, 2], int64Data: [1, 2]), imag: NDArray(shape: [1, 2], data: [3, 4]))
        XCTAssertEqual(a, NDArray.complexArray(shape: [1, 2], real: [1, 2], imag: [3, 4]))
    }

    func testFromPolar() {
        let magnitude = NDArray(shape: [3], int64Data: [2, 1, 0])
        let phase = NDArray([Double.pi / 3, -Double.pi / 2, 1])
        // [2, 1, 0] * numpy.exp(1j * numpy.array([numpy.pi / 3, -numpy.pi / 2, 1]))
        let z = NDArray.fromPolar(magnitude: magnitude, phase: phase)
        XCTAssertEqual(z.dtype, .complex128)
        assertClose(z.real, [1, 0, 0])
        assertClose(z.imag!, [1.7320508075688772, -1, 0])
        assertClose(z.abs().real, [2, 1, 0])
    }

    // MARK: - Meshgrid

    func testMeshgridInBothConventions() {
        let y = NDArray([10.0, 20.0])
        for x in [NDArray([1.0, 2.0, 3.0]), NDArray(shape: [3], int64Data: [1, 2, 3])] {
            // numpy.meshgrid([1, 2, 3], [10, 20])
            let (gridX, gridY) = NDArray.meshgrid(x: x, y: y)
            XCTAssertEqual(gridX.shape, [2, 3])
            XCTAssertEqual(gridY.shape, [2, 3])
            XCTAssertEqual(gridX.real, [1, 2, 3, 1, 2, 3])
            XCTAssertEqual(gridY.real, [10, 10, 10, 20, 20, 20])
            // numpy.meshgrid([1, 2, 3], [10, 20], indexing="ij")
            let (rowsX, rowsY) = NDArray.meshgrid(x: x, y: y, indexing: "ij")
            XCTAssertEqual(rowsX, gridX.transpose())
            XCTAssertEqual(rowsY, gridY.transpose())
        }
    }

    // MARK: - Helpers

    private func assertClose(
        _ actual: [Double], _ want: [Double], file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, want.count, file: file, line: line)
        for (x, y) in zip(actual, want) {
            XCTAssertEqual(x, y, accuracy: 1e-15 * max(1, abs(y)), file: file, line: line)
        }
    }
}
