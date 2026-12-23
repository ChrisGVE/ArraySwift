//
//  NDArrayNumPySemanticsTests.swift
//  ArraySwiftTests
//
//  Tests for inputs where an obvious implementation and NumPy disagree: unsorted
//  split points, empty arrays, NaN and infinity. The NumPy expression that gave each
//  expected value stands beside it.
//

import XCTest
@testable import ArraySwift

final class NDArrayNumPySemanticsTests: XCTestCase {

    // MARK: - split

    /// Every piece is the Python slice a[start:end], whatever the order of the indices.
    func testSplitPiecesAreSlices() {
        let a = NDArray.arange(stop: 9)
        let cases: [([Int], [[Double]])] = [
            // numpy.split(numpy.arange(9), [5, 3])
            ([5, 3], [[0, 1, 2, 3, 4], [], [3, 4, 5, 6, 7, 8]]),
            // numpy.split(numpy.arange(9), [2, 20])
            ([2, 20], [[0, 1], [2, 3, 4, 5, 6, 7, 8], []]),
            // numpy.split(numpy.arange(9), [0, 3])
            ([0, 3], [[], [0, 1, 2], [3, 4, 5, 6, 7, 8]]),
            // numpy.split(numpy.arange(9), [3, 3])
            ([3, 3], [[0, 1, 2], [], [3, 4, 5, 6, 7, 8]]),
            // numpy.split(numpy.arange(9), [-3, -20])
            ([-3, -20], [[0, 1, 2, 3, 4, 5], [], [0, 1, 2, 3, 4, 5, 6, 7, 8]]),
            // numpy.split(numpy.arange(9), [9])
            ([9], [[0, 1, 2, 3, 4, 5, 6, 7, 8], []]),
            // numpy.split(numpy.arange(9), [])
            ([], [[0, 1, 2, 3, 4, 5, 6, 7, 8]]),
        ]
        for (indices, want) in cases {
            let pieces = a.split(indices: indices)
            XCTAssertEqual(pieces.map { $0.real }, want, "\(indices)")
            XCTAssertEqual(pieces.map { $0.shape }, want.map { [$0.count] }, "\(indices)")
        }
    }

    func testSplitAlongInnerAxisKeepsEmptyPieces() {
        let a = NDArray(shape: [2, 3], int64Data: [1, 2, 3, 4, 5, 6])
        // numpy.split(numpy.array([[1, 2, 3], [4, 5, 6]]), [0, -1], axis=1)
        let pieces = a.split(indices: [0, -1], axis: 1)
        XCTAssertEqual(
            pieces,
            [
                NDArray(shape: [2, 0], int64Data: []),
                NDArray(shape: [2, 2], int64Data: [1, 2, 4, 5]),
                NDArray(shape: [2, 1], int64Data: [3, 6]),
            ])
    }

    // MARK: - tile

    func testTileZeroTimesIsEmpty() {
        // numpy.tile([1, 2], 0).shape == (0,)
        XCTAssertEqual(NDArray([1.0, 2.0]).tile([0]).shape, [0])
        // numpy.tile(numpy.ones((2, 3), int), (2, 0)).shape == (4, 0)
        XCTAssertEqual(
            NDArray.ones([2, 3], dtype: .int64).tile([2, 0]), NDArray.zeros([4, 0], dtype: .int64))
    }

    // MARK: - roll

    func testRollOfEmptyArray() {
        // numpy.roll([], 1)
        XCTAssertEqual(NDArray(shape: [0], data: []).roll(1).shape, [0])
        // numpy.roll(numpy.ones((2, 0)), 1, axis=1).shape == (2, 0)
        XCTAssertEqual(NDArray(shape: [2, 0], data: []).roll(1, axis: 1).shape, [2, 0])
    }

    // MARK: - geomspace

    func testGeomspaceWithNegativeBounds() {
        // numpy.geomspace(-1, -1000, 4)
        let r = NDArray.geomspace(start: -1, stop: -1000, num: 4)
        assertClose(r.real, [-1, -10, -100, -1000])
    }

    func testGeomspaceEndsExactly() {
        // The logarithm of a bound is rounded, so 10 to that power can miss the bound.
        for (start, stop) in [(3.0, 7.0), (0.1, 0.7), (-0.3, -11.0), (7.0, 1e-3), (1e-300, 1e300)] {
            for num in [2, 5, 50] {
                let r = NDArray.geomspace(start: start, stop: stop, num: num).real
                XCTAssertEqual(r.count, num)
                XCTAssertEqual(r.first, start, "\(start) to \(stop), \(num) values")
                XCTAssertEqual(r.last, stop, "\(start) to \(stop), \(num) values")
            }
            // numpy.geomspace(start, stop, 1) is [start]
            XCTAssertEqual(NDArray.geomspace(start: start, stop: stop, num: 1).real, [start])
        }
        // numpy.geomspace(3, 7, 5)
        assertClose(
            NDArray.geomspace(start: 3, stop: 7, num: 5).real,
            [3, 3.707792751067341, 4.58257569495584, 5.663746980991548, 7])
        XCTAssertEqual(NDArray.geomspace(start: 1, stop: 10, num: 0).shape, [0])
    }

    /// 10 to the power log10(5) is not exactly 5, and the same holds for 8.
    func testGeomspaceEndsExactlyWhereTheLogarithmRounds() {
        let r = NDArray.geomspace(start: 5, stop: 8, num: 3).real
        XCTAssertEqual(r.first, 5)
        XCTAssertEqual(r.last, 8)
    }

    /// Unchanged until the library has a rule for reporting misuse; NumPy raises an error
    /// for a zero bound and gives NaN between bounds of opposite sign.
    func testGeomspaceWithoutARealAnswerIsEmpty() {
        for (start, stop) in [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0), (1.0, -1.0)] {
            XCTAssertEqual(NDArray.geomspace(start: start, stop: stop, num: 4).shape, [0])
        }
    }

    // MARK: - arange

    /// The computed count can be one too many because the division rounds up. The slot
    /// that was not needed must not show as a trailing 0.
    func testArangeHasNoFalseLastElement() {
        // (1.3 - 1) / 0.1 is 3.0000000000000004, which rounds up to 4 values.
        XCTAssertEqual(NDArray.arange(start: 1, stop: 1.3, step: 0.1).real, [1, 1.1, 1.2])
        XCTAssertEqual(NDArray.arange(start: -1, stop: -1.3, step: -0.1).real, [-1, -1.1, -1.2])

        var overcounted = 0
        for first in 0..<20 {
            for last in 0..<40 {
                for tenths in [1, 2, 3, 6, 7, -1, -3, -7] {
                    let start = Double(first) / 10
                    let stop = Double(last) / 10 - 1
                    let step = Double(tenths) / 10
                    let count = Int(((stop - start) / step).rounded(.up))
                    let want = (0..<max(0, count)).map { start + Double($0) * step }
                        .filter { step > 0 ? $0 < stop : $0 > stop }
                    if want.count < count { overcounted += 1 }
                    XCTAssertEqual(
                        NDArray.arange(start: start, stop: stop, step: step).real, want,
                        "\(start) to \(stop) by \(step)")
                }
            }
        }
        XCTAssertGreaterThan(overcounted, 0, "The search must reach the case it is about")
    }

    // MARK: - eye and identity

    func testEyeHasTheRequestedDtype() {
        for dtype in ArrayDType.allCases {
            // numpy.eye(3, dtype=...)
            let r = NDArray.eye(3, dtype: dtype)
            XCTAssertEqual(r.dtype, dtype)
            XCTAssertEqual(r.shape, [3, 3])
            XCTAssertEqual(r.real, [1, 0, 0, 0, 1, 0, 0, 0, 1], "\(dtype)")
            XCTAssertEqual(r.imag, dtype == .complex128 ? [Double](repeating: 0, count: 9) : nil)
            XCTAssertEqual(NDArray.identity(3, dtype: dtype), r)
            XCTAssertEqual(NDArray.eye(0, dtype: dtype), NDArray.zeros([0, 0], dtype: dtype))
        }
    }

    // MARK: - allclose

    func testAllcloseWithNaNAndInfinity() {
        let inf = Double.infinity
        let cases: [(Double, Double, Bool)] = [
            // numpy.allclose(a, b)
            (.nan, .nan, false), (.nan, 1, false), (1, .nan, false),
            (inf, inf, true), (-inf, -inf, true), (inf, -inf, false),
            (1, inf, false), (inf, 1, false),
        ]
        for (a, b, want) in cases {
            XCTAssertEqual(NDArray.allclose(NDArray([a]), NDArray([b])), want, "\(a) and \(b)")
            // One pair that is not close decides for the whole array.
            XCTAssertEqual(
                NDArray.allclose(NDArray([0, a, 5]), NDArray([0, b, 5])), want, "\(a) and \(b)")
        }
    }

    func testAllcloseToleranceIsRelativeToSecondArray() {
        // numpy.allclose(100, 110, rtol=0.095, atol=0) and with the operands exchanged
        let a = NDArray([100.0])
        let b = NDArray([110.0])
        XCTAssertTrue(NDArray.allclose(a, b, rtol: 0.095, atol: 0))
        XCTAssertFalse(NDArray.allclose(b, a, rtol: 0.095, atol: 0))
        // numpy.allclose([1, 2], [1.5, 2], atol=0.5)
        XCTAssertTrue(
            allclose(NDArray(shape: [2], int64Data: [1, 2]), NDArray([1.5, 2]), atol: 0.5))
    }

    func testAllcloseComparesComplexByModulus() {
        func close(_ a: (Double, Double), _ b: (Double, Double)) -> Bool {
            NDArray.allclose(
                NDArray.complexArray(shape: [1], real: [a.0], imag: [a.1]),
                NDArray.complexArray(shape: [1], real: [b.0], imag: [b.1]), rtol: 1e-3, atol: 0)
        }
        let inf = Double.infinity
        // numpy.allclose(1000+0.5j, 1000+0j, rtol=1e-3, atol=0): 0.5 <= 1
        XCTAssertTrue(close((1000, 0.5), (1000, 0)))
        // numpy.allclose(1000.8+0.8j, 1000+0j, rtol=1e-3, atol=0): 1.13 > 1
        XCTAssertFalse(close((1000.8, 0.8), (1000, 0)))
        // numpy.allclose(complex(inf, 1), complex(inf, 1)), then other imaginary parts
        XCTAssertTrue(close((inf, 1), (inf, 1)))
        XCTAssertFalse(close((inf, 1), (inf, 2)))
        XCTAssertFalse(close((1, .nan), (1, .nan)))
        XCTAssertFalse(close((1, 1), (1, inf)))
        // A real array against a complex one: numpy.allclose(3, 3+0j), numpy.allclose(3, 3+1j)
        let real = NDArray([3.0])
        XCTAssertTrue(
            NDArray.allclose(real, NDArray.complexArray(shape: [1], real: [3], imag: [0])))
        XCTAssertFalse(
            NDArray.allclose(real, NDArray.complexArray(shape: [1], real: [3], imag: [1])))
    }

    // MARK: - sign

    func testSignOfRealSpecialValues() {
        // numpy.sign([-numpy.inf, -3, -0.0, 0, 5e-324, numpy.inf, numpy.nan])
        let r = NDArray(
            [-Double.infinity, -3, -0.0, 0, .leastNonzeroMagnitude, .infinity, .nan]
        ).sign().real
        XCTAssertEqual(Array(r.prefix(6)), [-1, -1, 0, 0, 1, 1])
        XCTAssertTrue(r[6].isNaN)
    }

    func testSignOfComplexSpecialValues() {
        let inf = Double.infinity
        let nan = Double.nan
        let cases: [(Double, Double, Double, Double)] = [
            // numpy.sign(complex(a, b)); two infinite parts, or a NaN, give nan+nanj
            (3, 4, 0.6, 0.8), (0, 0, 0, 0),
            (-inf, 2, -1, 0), (inf, -2, 1, 0), (2, -inf, 0, -1), (0, inf, 0, 1),
            (inf, inf, nan, nan), (inf, -inf, nan, nan),
            (nan, 1, nan, nan), (1, nan, nan, nan), (nan, nan, nan, nan),
            // An infinite part decides even beside a NaN: numpy.sign(complex(inf, nan)) is 1+0j
            (inf, nan, 1, 0), (nan, -inf, 0, -1),
        ]
        for (a, b, re, im) in cases {
            let r = NDArray.complexArray(shape: [1], real: [a], imag: [b]).sign()
            assertSame(r.real[0], re, "real part of sign(\(a), \(b))")
            assertSame(r.imag![0], im, "imaginary part of sign(\(a), \(b))")
        }
    }

    // MARK: - median, percentile, quantile

    func testQuantilesOfDataWithNaN() {
        // Sorting leaves a NaN wherever it stood, so its position must not matter.
        for data in [[Double.nan, 1, 2, 3], [1, .nan, 2], [1, 2, 3, .nan], [.nan]] {
            let a = NDArray(data)
            // numpy.median(data), numpy.percentile(data, q), numpy.quantile(data, q)
            XCTAssertTrue(a.median().isNaN, "\(data)")
            for q in [0.0, 25, 50, 100] {
                XCTAssertTrue(a.percentile(q).isNaN, "percentile \(q) of \(data)")
                XCTAssertTrue(a.quantile(q / 100).isNaN, "quantile \(q / 100) of \(data)")
            }
        }
        // numpy.median([1, 2, numpy.inf]): an infinity is an ordinary value
        XCTAssertEqual(NDArray([.infinity, 1, 2]).median(), 2)
    }

    // MARK: - Helpers

    private func assertSame(
        _ actual: Double, _ expected: Double, _ message: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        if expected.isNaN {
            XCTAssertTrue(actual.isNaN, "\(actual): \(message)", file: file, line: line)
        } else {
            XCTAssertEqual(actual, expected, accuracy: 1e-15, message, file: file, line: line)
        }
    }

    private func assertClose(
        _ actual: [Double], _ expected: [Double],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, file: file, line: line)
        for (x, y) in zip(actual, expected) {
            XCTAssertEqual(x, y, accuracy: 1e-13 * max(1, abs(y)), file: file, line: line)
        }
    }
}
