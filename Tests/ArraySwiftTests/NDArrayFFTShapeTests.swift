//
//  NDArrayFFTShapeTests.swift
//  ArraySwiftTests
//
//  Tests for transforms of odd length and of shapes that are neither square nor a
//  power of 2, against NumPy and against one-dimensional transforms.
//

import XCTest
@testable import ArraySwift

final class NDArrayFFTShapeTests: XCTestCase {

    // MARK: - Against NumPy

    func testRFFTOddLengths() throws {
        // np.fft.rfft([1, 2, 4, -1, 3])
        try assertClose(
            NDArray.rfft(NDArray([1.0, 2, 4, -1, 3])), [3],
            [9, 0.1180339887498949, -2.118033988749895],
            [0, -1.9878697451672123, 5.343067833768241])
        // np.fft.rfft([1, 2, 4])
        try assertClose(NDArray.rfft(NDArray([1.0, 2, 4])), [2], [7, -2], [0, 1.7320508075688772])
        // np.fft.rfft([7.])
        try assertClose(NDArray.rfft(NDArray([7.0])), [1], [7], [0])
    }

    // i = np.arange(12); values = i**2 % 7 + 1j * (i**3 % 5)
    private func values(_ shape: [Int]) throws -> NDArray {
        try NDArray.complexArray(
            shape: shape, real: [0, 1, 4, 2, 2, 4, 1, 0, 1, 4, 2, 2],
            imag: [0, 1, 3, 2, 4, 0, 1, 3, 2, 4, 0, 1])
    }

    func testTwoDimensionalTransformOfRectangle() throws {
        // np.fft.fft2(values.reshape(3, 4))
        try assertClose(
            NDArray.fft2(values([3, 4])), [3, 4],
            [
                23, -5, -3, -3, -0.1339745962155614, -5.866025403784438, 7.330127018922193,
                -0.401923788646684, -1.8660254037844386, -4.133974596215562, -1.3301270189221928,
                -5.598076211353316,
            ],
            [
                21, -3, -1, 7, 0.2320508075688772, 1.9641016151377544, -1.2320508075688772,
                -16.428203230275507, -3.232050807568877, -4.964101615137754, 2.232050807568877,
                -2.5717967697244912,
            ])
        // np.fft.ifft2(values.reshape(3, 4))
        try assertClose(
            NDArray.ifft2(values([3, 4])), [3, 4],
            [
                1.9166666666666665, -0.25, -0.25, -0.41666666666666663, -0.15550211698203653,
                -0.46650635094610965, -0.11084391824351605, -0.34449788301796347,
                -0.011164549684630116, -0.03349364905389033, 0.610843918243516,
                -0.48883545031536985,
            ],
            [
                1.75, 0.5833333333333333, -0.08333333333333333, -0.25, -0.26933756729740643,
                -0.21431639747704093, 0.1860042339640731, -0.41367513459481287,
                0.019337567297406433, -1.3690169358562922, -0.10267090063073976,
                0.16367513459481287,
            ])
    }

    func testThreeDimensionalTransforms() throws {
        // np.fft.fftn(values.reshape(2, 3, 2))
        try assertClose(
            NDArray.fftn(values([2, 3, 2])), [2, 3, 2],
            [
                23, -3, -3.303847577293369, -1.9641016151377546, -13.696152422706632,
                4.964101615137754, 3, 1, -4.964101615137754, -5.232050807568878,
                1.9641016151377544, -1.7679491924311224,
            ],
            [
                21, -1, -3.8660254037844384, -4.866025403784438, -2.1339745962155616,
                -3.1339745962155616, -1, 9, -3.1339745962155616, -9.06217782649107,
                -4.866025403784438, 3.0621778264910704,
            ])
        // np.fft.ifftn(values.reshape(2, 3, 2))
        try assertClose(
            NDArray.ifftn(values([2, 3, 2])), [2, 3, 2],
            [
                1.9166666666666665, -0.25, -1.1413460352255524, 0.41367513459481287,
                -0.27532063144111407, -0.16367513459481287, 0.25, 0.08333333333333333,
                0.1636751345948128, -0.1473290993692602, -0.41367513459481287,
                -0.43600423396407306,
            ],
            [
                1.75, -0.08333333333333331, -0.17783121635129676, -0.26116454968463015,
                -0.32216878364870316, -0.40550211698203653, -0.08333333333333337, 0.75,
                -0.40550211698203653, 0.2551814855409225, -0.2611645496846301,
                -0.7551814855409225,
            ])
    }

    // MARK: - Against one-dimensional transforms

    private let shapes = [
        [8], [5], [1], [4, 4], [3, 4], [16, 5], [1, 8], [8, 1], [2, 3, 4], [6, 1, 16], [2, 2, 3, 4],
    ]

    /// A transform over several axes is a series of one-dimensional ones, bit for bit.
    func testMultiDimensionalMatchesOneDimensionalTransforms() throws {
        for shape in shapes {
            let x = try signal(shape)
            for (name, whole, line) in try [
                ("fftn", NDArray.fftn(x), NDArray.fft), ("ifftn", NDArray.ifftn(x), NDArray.ifft),
            ] {
                try assertSameBits(whole, transformLines(x, line), "\(name) \(shape)")
            }
            if shape.count == 2 {
                try assertSameBits(NDArray.fft2(x), NDArray.fftn(x), "fft2 \(shape)")
                try assertSameBits(NDArray.ifft2(x), NDArray.ifftn(x), "ifft2 \(shape)")
            }
        }
    }

    func testInverseUndoesForwardForEachShape() throws {
        for shape in shapes {
            let x = try signal(shape)
            try assertClose(NDArray.ifftn(NDArray.fftn(x)), shape, x.real, x.imag!)
            try assertClose(NDArray.fftn(NDArray.ifftn(x)), shape, x.real, x.imag!)
        }
    }

    // MARK: - Helpers

    private func signal(_ shape: [Int]) throws -> NDArray {
        let positions = (0..<shape.reduce(1, *)).map(Double.init)
        return try NDArray.complexArray(
            shape: shape, real: positions.map { sin($0 * 1.7) * 5 + 1 },
            imag: positions.map { cos($0 * 0.9) * 3 - $0 / 7 })
    }

    /// Apply `transform` to every line of `x` along each axis in turn.
    private func transformLines(_ x: NDArray, _ transform: (NDArray) throws -> NDArray) throws -> NDArray {
        var result = x
        for axis in 0..<x.ndim {
            let (length, stride) = (x.shape[axis], x.strides[axis])
            for start in 0..<x.size where start / stride % length == 0 {
                let positions = (0..<length).map { start + $0 * stride }
                let line = try transform(result[indices: positions])
                for (k, position) in positions.enumerated() {
                    let value = try line.getComplex(at: k)
                    try result.setComplex(at: position, re: value.re, im: value.im)
                }
            }
        }
        return result
    }

    private func assertSameBits(
        _ a: NDArray, _ b: NDArray, _ message: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.shape, b.shape, message, file: file, line: line)
        XCTAssertEqual(
            a.real.map { $0.bitPattern }, b.real.map { $0.bitPattern }, message, file: file,
            line: line)
        XCTAssertEqual(
            a.imag?.map { $0.bitPattern }, b.imag?.map { $0.bitPattern }, message, file: file,
            line: line)
    }

    /// Compare within a few units of rounding: NumPy uses a different algorithm.
    private func assertClose(
        _ result: NDArray, _ shape: [Int], _ real: [Double], _ imag: [Double],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(result.shape, shape, file: file, line: line)
        XCTAssertEqual(result.dtype, .complex128, file: file, line: line)
        guard result.size == real.count, let resultImag = result.imag else {
            return XCTFail("\(result.size) elements, expected \(real.count)", file: file, line: line)
        }
        let resultReal = result.real
        for i in real.indices {
            XCTAssertEqual(resultReal[i], real[i], accuracy: 1e-13, "real \(i)", file: file, line: line)
            XCTAssertEqual(resultImag[i], imag[i], accuracy: 1e-13, "imag \(i)", file: file, line: line)
        }
    }
}
