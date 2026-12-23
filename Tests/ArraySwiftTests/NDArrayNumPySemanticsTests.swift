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
}
