//
//  NDArrayElementAccessTests.swift
//  ArraySwiftTests
//
//  Tests for reading and writing single elements, and for the conversions between
//  storage layouts.
//

import XCTest
@testable import ArraySwift

final class NDArrayElementAccessTests: XCTestCase {

    /// One 2×3 array per dtype, with values each dtype can hold.
    private let samples: [NDArray] = [
        NDArray(shape: [2, 3], data: [1, 0, -3, 4, 5.5, 6]),
        NDArray(shape: [2, 3], int64Data: [1, 0, -3, 4, 5, 6]),
        NDArray(shape: [2, 3], boolData: [true, false, true, true, false, false]),
        NDArray.complexArray(
            shape: [2, 3], real: [1, 0, -3, 4, 5.5, 6], imag: [-1, 2, 0, 0.5, 7, 8]),
        NDArray(shape: [2, 3], dateIntervals: [1, 0, -3, 4, 5.5, 6]),
    ]

    // MARK: - Writes happen in place

    /// Writing one element must not copy the array: the buffers keep their address.
    func testElementWritesDoNotCopyTheBuffers() {
        let writes: [(String, (inout NDArray) -> Void)] = [
            ("[i]", { $0[4] = 1 }),
            ("[r, c]", { $0[1, 1] = 0 }),
            ("[[...]]", { $0[[1, 2]] = 1 }),
            ("setReal", { $0.setReal(at: 2, value: 1) }),
            ("setComplex", { $0.setComplex(at: 3, re: 1, im: 2) }),
            ("[complex: i]", { $0[complex: 3] = (real: 0, imag: 1) }),
            ("[complex: r, c]", { $0[complex: 1, 0] = (real: 1, imag: 0) }),
        ]
        for sample in samples {
            var a = sample
            a[0] = 1  // `a` shares its buffers with `sample` until the first write
            let before = bufferAddresses(a)
            for (name, write) in writes {
                write(&a)
                XCTAssertEqual(bufferAddresses(a), before, "\(name) copied a \(a.dtype) array")
            }
            XCTAssertEqual(a.dtype, sample.dtype)
        }
    }

    /// Writing in place must never show through in another array with the same buffers.
    func testElementWritesLeaveCopiesAlone() {
        for sample in samples {
            let original = sample.real
            let originalImag = sample.imag
            var a = sample
            a[0] = 0
            a.setReal(at: 1, value: 1)
            a.setComplex(at: 2, re: 0, im: 9)
            XCTAssertEqual(sample.real, original, "\(sample.dtype)")
            XCTAssertEqual(sample.imag, originalImag, "\(sample.dtype)")
        }
    }

    func testComplexWritesReplaceTheChosenParts() {
        var a = NDArray.complexArray(shape: [2, 2], real: [1, 2, 3, 4], imag: [5, 6, 7, 8])
        a.setComplex(at: 0, re: -1, im: -5)
        a.setReal(at: -1, value: -4)
        a[complex: 0, 1] = (real: -2, imag: -6)
        a[complex: 2] = (real: -3, imag: -7)
        XCTAssertEqual(a.real, [-1, -2, -3, -4])
        XCTAssertEqual(a.imag, [-5, -6, -7, 8])
    }

    /// Without an imaginary part to store, only the real component is written.
    func testComplexWritesIntoRealArrays() {
        var a = NDArray(shape: [3], int64Data: [1, 2, 3])
        a.setComplex(at: 1, re: 9, im: 4)
        a[complex: 2] = (real: 7, imag: 4)
        a.setReal(at: 0, value: 5)
        XCTAssertEqual(a.int64Data, [5, 9, 7])
    }

    // MARK: - Helpers

    private func bufferAddresses(_ a: NDArray) -> [UnsafeRawPointer?] {
        func address<T>(_ d: [T]) -> UnsafeRawPointer? {
            d.withUnsafeBufferPointer { UnsafeRawPointer($0.baseAddress) }
        }
        switch a.storage {
        case .float64(let d), .date(let d): return [address(d)]
        case .int64(let d): return [address(d)]
        case .bool(let d): return [address(d)]
        case .complex128(let re, let im): return [address(re), address(im)]
        }
    }
}
