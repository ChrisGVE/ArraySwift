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
    private let samples: [NDArray] = try! [
        NDArray(shape: [2, 3], data: [1, 0, -3, 4, 5.5, 6]),
        NDArray(shape: [2, 3], int64Data: [1, 0, -3, 4, 5, 6]),
        NDArray(shape: [2, 3], boolData: [true, false, true, true, false, false]),
        NDArray.complexArray(
            shape: [2, 3], real: [1, 0, -3, 4, 5.5, 6], imag: [-1, 2, 0, 0.5, 7, 8]),
        NDArray(shape: [2, 3], dateIntervals: [1, 0, -3, 4, 5.5, 6]),
    ]

    // MARK: - Writes happen in place

    /// Writing one element must not copy the array: the buffers keep their address.
    func testElementWritesDoNotCopyTheBuffers() throws {
        let writes: [(String, (inout NDArray) throws -> Void)] = [
            ("[i]", { try $0.set(1, at: 4) }),
            ("[r, c]", { try $0.set(0, at: 1, 1) }),
            ("[[...]]", { try $0.set(1, at: [1, 2]) }),
            ("setReal", { try $0.setReal(at: 2, value: 1) }),
            ("setComplex", { try $0.setComplex(at: 3, re: 1, im: 2) }),
            ("[complex: i]", { try $0.setComplex(at: 3, re: 0, im: 1) }),
            ("[complex: r, c]", { try $0.setComplex(at: 1, 0, re: 1, im: 0) }),
        ]
        for sample in samples {
            var a = sample
            try a.set(1, at: 0)  // `a` shares its buffers with `sample` until the first write
            let before = bufferAddresses(a)
            // Only a complex array can store a complex element.
            for (name, write) in writes where a.isComplex || !name.contains("omplex") {
                try write(&a)
                XCTAssertEqual(bufferAddresses(a), before, "\(name) copied a \(a.dtype) array")
            }
            XCTAssertEqual(a.dtype, sample.dtype)
        }
    }

    /// Writing in place must never show through in another array with the same buffers.
    func testElementWritesLeaveCopiesAlone() throws {
        for sample in samples {
            let original = sample.real
            let originalImag = sample.imag
            var a = sample
            try a.set(0, at: 0)
            try a.setReal(at: 1, value: 1)
            if a.isComplex { try a.setComplex(at: 2, re: 0, im: 9) }
            XCTAssertEqual(sample.real, original, "\(sample.dtype)")
            XCTAssertEqual(sample.imag, originalImag, "\(sample.dtype)")
        }
    }

    func testComplexWritesReplaceTheChosenParts() throws {
        var a = try NDArray.complexArray(shape: [2, 2], real: [1, 2, 3, 4], imag: [5, 6, 7, 8])
        try a.setComplex(at: 0, re: -1, im: -5)
        try a.setReal(at: -1, value: -4)
        try a.setComplex(at: 0, 1, re: -2, im: -6)
        try a.setComplex(at: 2, re: -3, im: -7)
        XCTAssertEqual(a.real, [-1, -2, -3, -4])
        XCTAssertEqual(a.imag, [-5, -6, -7, 8])
    }

    // MARK: - Reads

    /// Every way of reading an element agrees with the converted buffer, for each dtype.
    func testElementReadsMatchTheBuffer() throws {
        for a in try samples + samples.map({ try $0.reshape([1, 2, 3]) }) {
            let (re, im) = (a.real, a.imag ?? [Double](repeating: 0, count: a.size))
            for i in 0..<a.size {
                try XCTAssertEqual(a[i], re[i], "\(a.dtype)")
                try XCTAssertEqual(a[i - a.size], re[i], "\(a.dtype)")
                try XCTAssertEqual(a.getReal(at: i), re[i], "\(a.dtype)")
                try XCTAssertEqual(a.getComplex(at: i).re, re[i], "\(a.dtype)")
                try XCTAssertEqual(a.getComplex(at: i).im, im[i], "\(a.dtype)")
                try XCTAssertEqual(a[complex: i].real, re[i], "\(a.dtype)")
                try XCTAssertEqual(a[complex: i].imag, im[i], "\(a.dtype)")

                let (row, col) = (i / 3, i % 3)
                if a.ndim == 2 {
                    try XCTAssertEqual(a[row, col], re[i], "\(a.dtype)")
                    try XCTAssertEqual(a[row - 2, col - 3], re[i], "\(a.dtype)")
                    try XCTAssertEqual(a[[row - 2, col]], re[i], "\(a.dtype)")
                    try XCTAssertEqual(a[complex: row, col].real, re[i], "\(a.dtype)")
                    try XCTAssertEqual(a[complex: row, col].imag, im[i], "\(a.dtype)")
                } else {
                    try XCTAssertEqual(a[0, row, col], re[i], "\(a.dtype)")
                    try XCTAssertEqual(a[-1, row - 2, col - 3], re[i], "\(a.dtype)")
                    try XCTAssertEqual(a[[0, row, col - 3]], re[i], "\(a.dtype)")
                }
            }
        }
    }

    /// The position of an index tuple is its dot product with the strides.
    func testFlatIndexMatchesStrides() throws {
        for shape in [[], [5], [2, 3], [4, 1, 3], [2, 3, 4, 5], [1, 1]] {
            let a = try NDArray.zeros(shape)
            for last in 0...shape.count {
                // The last element along the first dimensions, the first along the others
                let indices = shape.enumerated().map { $0.offset < last ? $0.element - 1 : 0 }
                let expected = zip(indices, a.strides).reduce(0) { $0 + $1.0 * $1.1 }
                try XCTAssertEqual(a.flatIndex(indices), expected, "\(indices) in \(shape)")
            }
        }
    }

    func testThreeDimensionalSubscriptOrder() throws {
        var a = try NDArray.zeros([2, 3, 4])
        for i in 0..<24 { try a.set(Double(i), at: i) }
        // np.arange(24).reshape(2, 3, 4)[1, 2, 3], [1, 0, 2], [0, -1, 1], [-1, -2, -3]
        try XCTAssertEqual([a[1, 2, 3], a[1, 0, 2], a[0, -1, 1], a[-1, -2, -3]], [23, 14, 9, 17])
        try a.set(-1, at: 1, -1, 0)
        try XCTAssertEqual(a[20], -1)
    }

    // MARK: - Storage layouts

    func testInterleavedRoundTrip() throws {
        let interleaved: [Double] = [1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6]
        let a = try NDArray.fromInterleaved(shape: [2, 3], interleaved: interleaved)
        // np.array(interleaved).view(complex).reshape(2, 3)
        XCTAssertEqual(a.shape, [2, 3])
        XCTAssertEqual(a.dtype, .complex128)
        XCTAssertEqual(a.real, [1, 2, 3, 4, 5, 6])
        XCTAssertEqual(a.imag, [-1, -2, -3, -4, -5, -6])
        XCTAssertEqual(a.toInterleaved(), interleaved)
        XCTAssertNil(NDArray([1.0, 2.0]).toInterleaved())
    }

    func testInterleavedSingleElement() throws {
        let a = try NDArray.fromInterleaved(shape: [1], interleaved: [3, 4])
        try XCTAssertEqual(a[complex: 0].real, 3)
        try XCTAssertEqual(a[complex: 0].imag, 4)
        XCTAssertEqual(a.toInterleaved(), [3, 4])
    }

    func testTypedFactories() throws {
        let real = try NDArray.realArray(shape: [2, 1], data: [1.5, 2])
        XCTAssertEqual(real.dtype, .float64)
        try XCTAssertEqual(real, NDArray(shape: [2, 1], data: [1.5, 2]))

        let bool = try NDArray.boolArray(shape: [3], values: [true, false, true])
        XCTAssertEqual(bool.boolData, [1, 0, 1])

        let int = try NDArray.int64Array(shape: [1, 2], values: [.max, .min])
        XCTAssertEqual(int.shape, [1, 2])
        XCTAssertEqual(int.int64Data, [.max, .min])
    }

    func testPromoteToComplex() {
        for a in samples {
            let z = a.promoteToComplex()
            XCTAssertEqual(z.dtype, .complex128)
            XCTAssertEqual(z.shape, a.shape)
            XCTAssertEqual(z.real, a.real, "\(a.dtype)")
            XCTAssertEqual(z.imag, a.imag ?? [Double](repeating: 0, count: a.size), "\(a.dtype)")
        }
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
