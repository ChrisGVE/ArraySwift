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

    // MARK: - Helpers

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
