//
//  NDArrayElementRefusalTests.swift
//  ArraySwiftTests
//
//  Tests for the errors of the element subscripts and of the methods that write elements.
//

import XCTest
@testable import ArraySwift

final class NDArrayElementRefusalTests: XCTestCase {

    private func matrix() throws -> NDArray {
        try NDArray.complexArray(
            shape: [2, 3], real: [0, 1, 2, 3, 4, 5], imag: [6, 7, 8, 9, 10, 11])
    }

    /// Every way to read or write the element at two indices.
    private let accesses: [(String, (inout NDArray, Int, Int) throws -> Void)] = [
        ("[r, c]", { _ = try $0[$1, $2] }), ("[[r, c]]", { _ = try $0[[$1, $2]] }),
        ("[complex: r, c]", { _ = try $0[complex: $1, $2] }),
        ("set", { try $0.set(1, at: $1, $2) }), ("set list", { try $0.set(1, at: [$1, $2]) }),
        ("setComplex", { try $0.setComplex(at: $1, $2, re: 1, im: 2) }),
        ("setComplex list", { try $0.setComplex(at: [$1, $2], re: 1, im: 2) }),
    ]

    func testIndicesOutsideTheArrayThrow() throws {
        let original = try matrix()
        var a = original
        for (name, access) in accesses {
            for row in [2, -3, .max, .min] {
                assertRefused(try access(&a, row, 0), .indexOutOfBounds(index: row, size: 2), name)
            }
            for col in [3, -4, .max, .min] {
                assertRefused(try access(&a, 0, col), .indexOutOfBounds(index: col, size: 3), name)
            }
        }
        for i in [6, -7, .max, .min] {
            let refusal = NDArrayError.indexOutOfBounds(index: i, size: 6)
            assertRefused(try a[i], refusal)
            assertRefused(try a[complex: i], refusal)
            assertRefused(try a.set(1, at: i), refusal)
            assertRefused(try a.setComplex(at: i, re: 1, im: 2), refusal)
        }
        XCTAssertEqual(a, original, "a refused write leaves the array as it was")
    }

    func testWrongNumbersOfIndicesThrow() throws {
        var a = try matrix()
        assertInvalidArgument(try a[0, 0, 0], "[d0, d1, d2]")
        assertInvalidArgument(try a[[0]], "[indices]")
        assertInvalidArgument(try a[[]], "[indices]")
        assertInvalidArgument(try a.set(1, at: 0, 0, 0), "set")
        assertInvalidArgument(try a.set(1, at: [0]), "set")
        assertInvalidArgument(try a.set(1, at: []), "set")
        assertInvalidArgument(try a.setComplex(at: 0, 0, 0, re: 1, im: 2), "setComplex")
        assertInvalidArgument(try a.setComplex(at: [0], re: 1, im: 2), "setComplex")
        var cube = try a.reshape([1, 2, 3])
        for (name, access) in accesses {
            XCTAssertThrowsError(try access(&cube, 0, 0), name) {
                guard case NDArrayError.invalidArgument = $0 else { return XCTFail("\($0)") }
            }
        }
        XCTAssertEqual(try cube.reshape([2, 3]), a)
    }

    func testEmptyArraysHaveNoElements() throws {
        var a = try NDArray.zeros([0, 3])
        for i in [0, -1] {
            assertRefused(try a[i], .indexOutOfBounds(index: i, size: 0))
            assertRefused(try a[i, 0], .indexOutOfBounds(index: i, size: 0))
            assertRefused(try a.set(1, at: i), .indexOutOfBounds(index: i, size: 0))
            assertRefused(try a.set(1, at: i, 0), .indexOutOfBounds(index: i, size: 0))
        }
    }

    /// numpy.zeros(2, int)[0] = float("nan") raises.
    func testRefusedValuesLeaveInt64ArraysAlone() throws {
        let original = try NDArray(shape: [1, 2], int64Data: [3, 4])
        var a = original
        for value in [Double.nan, .infinity, -.infinity, 0x1p63, -0x1.0000000000001p63] {
            assertInvalidArgument(try a.set(value, at: 0), "set")
            assertInvalidArgument(try a.set(value, at: 0, 1), "set")
            assertInvalidArgument(try a.set(value, at: [0, 1]), "set")
        }
        XCTAssertEqual(a, original)
    }

    func testWritesReachTheElement() throws {
        var a = try matrix()
        try a.set(-1, at: 0, 1)
        try a.set(-2, at: -1, -3)
        try a.set(-3, at: [1, 1])
        try a.set(-4, at: -1)
        XCTAssertEqual(a.real, [0, -1, 2, -2, -3, -4])
        XCTAssertEqual(a.imag, [6, 0, 8, 0, 0, 0])
        try a.setComplex(at: 0, -1, re: 20, im: 21)
        try a.setComplex(at: [-1, 0], re: 22, im: 23)
        XCTAssertEqual(try a[complex: 0, 2].imag, 21)
        XCTAssertEqual(try a[complex: 3].real, 22)

        // numpy.array(1.0)[()] = 2
        var number = try NDArray(shape: [], data: [1])
        try number.set(2, at: [])
        XCTAssertEqual(try number[[]], 2)
        try number.set(3, at: 0)
        XCTAssertEqual(number.real, [3])
    }
}
