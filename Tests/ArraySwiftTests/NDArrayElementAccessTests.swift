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

    func testComplexWritesReplaceTheChosenParts() throws {
        var a = try NDArray.complexArray(shape: [2, 2], real: [1, 2, 3, 4], imag: [5, 6, 7, 8])
        a.setComplex(at: 0, re: -1, im: -5)
        a.setReal(at: -1, value: -4)
        a[complex: 0, 1] = (real: -2, imag: -6)
        a[complex: 2] = (real: -3, imag: -7)
        XCTAssertEqual(a.real, [-1, -2, -3, -4])
        XCTAssertEqual(a.imag, [-5, -6, -7, 8])
    }

    /// Without an imaginary part to store, only the real component is written.
    func testComplexWritesIntoRealArrays() throws {
        var a = try NDArray(shape: [3], int64Data: [1, 2, 3])
        a.setComplex(at: 1, re: 9, im: 4)
        a[complex: 2] = (real: 7, imag: 4)
        a.setReal(at: 0, value: 5)
        XCTAssertEqual(a.int64Data, [5, 9, 7])
    }

    // MARK: - Reads

    /// Every way of reading an element agrees with the converted buffer, for each dtype.
    func testElementReadsMatchTheBuffer() {
        for a in samples + samples.map({ $0.reshape([1, 2, 3]) }) {
            let (re, im) = (a.real, a.imag ?? [Double](repeating: 0, count: a.size))
            for i in 0..<a.size {
                XCTAssertEqual(a[i], re[i], "\(a.dtype)")
                XCTAssertEqual(a[i - a.size], re[i], "\(a.dtype)")
                XCTAssertEqual(a.getReal(at: i), re[i], "\(a.dtype)")
                XCTAssertEqual(a.getComplex(at: i).re, re[i], "\(a.dtype)")
                XCTAssertEqual(a.getComplex(at: i).im, im[i], "\(a.dtype)")
                XCTAssertEqual(a[complex: i].real, re[i], "\(a.dtype)")
                XCTAssertEqual(a[complex: i].imag, im[i], "\(a.dtype)")

                let (row, col) = (i / 3, i % 3)
                if a.ndim == 2 {
                    XCTAssertEqual(a[row, col], re[i], "\(a.dtype)")
                    XCTAssertEqual(a[row - 2, col - 3], re[i], "\(a.dtype)")
                    XCTAssertEqual(a[[row - 2, col]], re[i], "\(a.dtype)")
                    XCTAssertEqual(a[complex: row, col].real, re[i], "\(a.dtype)")
                    XCTAssertEqual(a[complex: row, col].imag, im[i], "\(a.dtype)")
                } else {
                    XCTAssertEqual(a[0, row, col], re[i], "\(a.dtype)")
                    XCTAssertEqual(a[-1, row - 2, col - 3], re[i], "\(a.dtype)")
                    XCTAssertEqual(a[[0, row, col - 3]], re[i], "\(a.dtype)")
                }
            }
        }
    }

    /// The position of an index tuple is its dot product with the strides.
    func testFlatIndexMatchesStrides() throws {
        for shape in [[5], [2, 3], [4, 1, 3], [2, 3, 4, 5], [1, 1], [3, 0, 2]] {
            let a = try NDArray.zeros(shape)
            // The empty tuple and leading indices alone address the start of a block.
            for length in 0...shape.count {
                let indices = shape.prefix(length).map { max($0 - 1, 0) }
                let expected = zip(indices, a.strides).reduce(0) { $0 + $1.0 * $1.1 }
                XCTAssertEqual(a.flatIndex(indices), expected, "\(indices) in \(shape)")
            }
        }
    }

    func testThreeDimensionalSubscriptOrder() throws {
        var a = try NDArray.zeros([2, 3, 4])
        for i in 0..<24 { a[i] = Double(i) }
        // np.arange(24).reshape(2, 3, 4)[1, 2, 3], [1, 0, 2], [0, -1, 1], [-1, -2, -3]
        XCTAssertEqual([a[1, 2, 3], a[1, 0, 2], a[0, -1, 1], a[-1, -2, -3]], [23, 14, 9, 17])
        a[1, -1, 0] = -1
        XCTAssertEqual(a[20], -1)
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
        XCTAssertEqual(a[complex: 0].real, 3)
        XCTAssertEqual(a[complex: 0].imag, 4)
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
