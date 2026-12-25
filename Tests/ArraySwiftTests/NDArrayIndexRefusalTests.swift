//
//  NDArrayIndexRefusalTests.swift
//  ArraySwiftTests
//
//  Tests for what element access, slicing, masks and axis arguments refuse.
//

import XCTest
@testable import ArraySwift

final class NDArrayIndexRefusalTests: XCTestCase {

    /// One 2 × 3 array per dtype.
    private func matrices() throws -> [NDArray] { try zerosOfEveryDtype([2, 3]) }

    // MARK: - Indices

    func testNormalizeIndexRefusals() {
        let a = NDArray([1.0, 2.0])
        for index in [2, -3, .max, .min] {
            assertRefused(try a.normalizeIndex(index, size: 2), .indexOutOfBounds(index: index, size: 2))
        }
        for index in [0, -1] {
            assertRefused(try a.normalizeIndex(index, size: 0), .indexOutOfBounds(index: index, size: 0))
        }
        assertRefused(
            try a.normalizeIndex(.min, size: -1), .indexOutOfBounds(index: .min, size: -1))
    }

    /// a.flat[6] and a.flat[-7] raise for a 2 × 3 array.
    func testElementAccessRefusesIndicesOutOfBounds() throws {
        for var a in try matrices() {
            let before = a
            for index in [6, -7, .max, .min] {
                let refusal = NDArrayError.indexOutOfBounds(index: index, size: 6)
                assertRefused(try a.getReal(at: index), refusal)
                assertRefused(try a.getComplex(at: index), refusal)
                assertRefused(try a.isNonZero(at: index), refusal)
                assertRefused(try a.setReal(at: index, value: 1), refusal)
                assertRefused(try a.setComplex(at: index, re: 1, im: 2), refusal)
                assertRefused(try a[indices: [0, index]], refusal)
            }
            XCTAssertEqual(a, before, "\(a.dtype)")
        }
        for a in try zerosOfEveryDtype([0]) {
            assertRefused(try a.getReal(at: 0), .indexOutOfBounds(index: 0, size: 0))
        }
    }

    func testElementAccessCountsNegativeIndicesFromTheEnd() throws {
        var z = try NDArray.complexArray(shape: [3], real: [1, 2, 0], imag: [4, 5, 6])
        XCTAssertEqual(try z.getReal(at: -2), 2)
        XCTAssertEqual(try z.getComplex(at: -1).im, 6)
        XCTAssertTrue(try z.isNonZero(at: -1))
        try z.setComplex(at: -3, re: 7, im: 8)
        XCTAssertEqual(z.real, [7, 2, 0])
        XCTAssertEqual(z.imag, [8, 5, 6])
    }

    /// numpy.ravel_multi_index raises for these.
    func testFlatIndexRefusals() throws {
        let a = try NDArray.zeros([2, 3])
        assertRefused(try a.flatIndex([2, 0]), .indexOutOfBounds(index: 2, size: 2))
        assertRefused(try a.flatIndex([0, 3]), .indexOutOfBounds(index: 3, size: 3))
        assertRefused(try a.flatIndex([-1, 0]), .indexOutOfBounds(index: -1, size: 2))
        assertRefused(try a.flatIndex([.max, 0]), .indexOutOfBounds(index: .max, size: 2))
        for indices in [[], [0], [0, 0, 0]] {
            assertInvalidArgument(try a.flatIndex(indices), "flatIndex")
        }
        assertRefused(
            try NDArray.zeros([0]).flatIndex([1]), .indexOutOfBounds(index: 1, size: 0))
        assertRefused(
            try NDArray.zeros([0]).flatIndex([0]), .indexOutOfBounds(index: 0, size: 0))
    }

    // MARK: - Values that an array cannot store

    /// a[0] = nan and a[0] = 1e30 raise for an int64 array, and leave it as it was.
    func testInt64ArraysRefuseValuesThatDoNotFit() throws {
        var a = try NDArray(shape: [3], int64Data: [1, 2, 3])
        let mask = try NDArray(shape: [3], boolData: [true, false, true])
        let nothing = try NDArray(shape: [3], boolData: [false, false, false])
        for value in [Double.nan, .infinity, -.infinity, 1e30, 0x1p63] {
            assertInvalidArgument(try a.setReal(at: 0, value: value), "setReal", "\(value)")
            assertInvalidArgument(try a.booleanSet(mask, to: value), "booleanSet", "\(value)")
            assertInvalidArgument(try a.maskSet(mask, value: value), "booleanSet", "\(value)")
            assertInvalidArgument(try a.booleanSet(nothing, to: value), "booleanSet", "\(value)")
        }
        XCTAssertEqual(a.int64Data, [1, 2, 3])
        try a.setReal(at: 0, value: -0x1p63)
        XCTAssertEqual(a.int64Data, [.min, 2, 3])
    }

    /// numpy.array([1.0])[0] = 1 + 2j raises: there is no place for the imaginary part.
    func testOnlyComplexArraysStoreComplexElements() throws {
        for var a in try matrices() where !a.isComplex {
            let before = a
            assertRefused(
                try a.setComplex(at: 0, re: 1, im: 2),
                .unsupportedDtype(operation: "setComplex", dtype: a.dtype))
            XCTAssertEqual(a, before)
        }
    }

    // MARK: - Rows, columns and slices

    func testRowAndColumnRefusals() throws {
        for a in try matrices() {
            // a[2], a[-3], a[:, 3], a[:, -4]
            for row in [2, -3, .max, .min] {
                assertRefused(try a[row: row], .indexOutOfBounds(index: row, size: 2))
            }
            for col in [3, -4, .max, .min] {
                assertRefused(try a[col: col], .indexOutOfBounds(index: col, size: 3))
            }
        }
        for shape in [[6], [1, 2, 3], []] {
            let a = try NDArray.zeros(shape)
            assertInvalidArgument(try a[row: 0], "[row:]")
            assertInvalidArgument(try a[col: 0], "[col:]")
            assertInvalidArgument(try a[0..<1, 0..<1], "[rows, columns]")
        }
    }

    func testRowsAndColumnsCountFromTheEnd() throws {
        let a = try NDArray(shape: [2, 3], int64Data: [1, 2, 3, 4, 5, 6])
        XCTAssertEqual(try a[row: -1].int64Data, [4, 5, 6])
        XCTAssertEqual(try a[col: -3].int64Data, [1, 4])
    }

    /// A slice is never out of bounds in NumPy.
    func testRangesAreCutToTheArray() throws {
        for dtype in ArrayDType.allCases {
            let a = try NDArray.zeros([5], dtype: dtype)
            // numpy.arange(5)[lower:upper].size
            let cases: [(Range<Int>, Int)] = [
                (0..<5, 5), (3..<9, 2), (7..<9, 0), (-2..<5, 2), (-9..<3, 3), (-3..<(-1), 2),
                (-2..<0, 0), (.min..<(.max), 5), (2..<2, 0), (-1..<3, 0),
            ]
            for (range, count) in cases {
                XCTAssertEqual(a[range].shape, [count], "\(range)")
                XCTAssertEqual(a[range].dtype, dtype)
            }
            // numpy.zeros((2, 3))[0:9, -2:3].shape, [5:9, -9:9], [-1:1, 0:3]
            let m = try NDArray.zeros([2, 3], dtype: dtype)
            XCTAssertEqual(try m[0..<9, -2..<3].shape, [2, 2])
            XCTAssertEqual(try m[5..<9, -9..<9].shape, [0, 3])
            XCTAssertEqual(try m[-1..<1, 0..<3].shape, [0, 3])
        }
        let a = NDArray([0.0, 1, 2, 3, 4])
        XCTAssertEqual(a[-3..<(-1)].real, [2, 3])
        XCTAssertEqual(a[3..<9].real, [3, 4])
    }

    // MARK: - Masks and index lists

    func testMaskRefusals() throws {
        for var a in try matrices() {
            let before = a
            // Whole numbers select elements by position in NumPy, which is what [indices:] does.
            for mask in try matrices() where mask.dtype != .bool {
                let refusal = { NDArrayError.unsupportedDtype(operation: $0, dtype: mask.dtype) }
                assertRefused(try a.booleanIndex(mask), refusal("booleanIndex mask"))
                assertRefused(try a[mask: mask], refusal("booleanIndex mask"))
                assertRefused(try a.booleanSet(mask, to: 1), refusal("booleanSet mask"))
                assertRefused(try a.maskSet(mask, value: 1), refusal("booleanSet mask"))
                assertRefused(try a.booleanSetInt64(mask, to: 1), refusal("booleanSetInt64 mask"))
            }
            // a[numpy.ones(shape, bool)] raises for each of these shapes but [0]: NumPy lets a
            // mask cover the leading dimensions only.
            for shape in [[5], [7], [6], [3, 2], [2, 3, 1], [0]] {
                let mask = try NDArray.ones(shape, dtype: .bool)
                let refusal = { NDArrayError.shapeMismatch(operation: $0, shapes: [[2, 3], shape]) }
                assertRefused(try a.booleanIndex(mask), refusal("booleanIndex"))
                assertRefused(try a.booleanSet(mask, to: 1), refusal("booleanSet"))
                assertRefused(try a.booleanSetInt64(mask, to: 1), refusal("booleanSetInt64"))
            }
            if a.dtype != .int64 {
                assertRefused(
                    try a.booleanSetInt64(NDArray.ones([2, 3], dtype: .bool), to: 1),
                    .unsupportedDtype(operation: "booleanSetInt64", dtype: a.dtype))
            }
            XCTAssertEqual(a, before, "\(a.dtype)")
        }
    }

    func testIndexListRefusals() throws {
        let a = NDArray([1.0, 2.0, 3.0])
        // a[[0, 3]], a[[-4]], a[[1.0]]
        for index in [3, -4, .max, .min] {
            let list = try NDArray(shape: [2], int64Data: [0, Int64(index)])
            assertRefused(try a[ndIndices: list], .indexOutOfBounds(index: index, size: 3))
        }
        for dtype in ArrayDType.allCases where dtype != .int64 {
            assertRefused(
                try a[ndIndices: NDArray.zeros([1], dtype: dtype)],
                .unsupportedDtype(operation: "[ndIndices:]", dtype: dtype))
        }
    }

    // MARK: - Axes

    func testNormalizeAxisRefusals() throws {
        let a = try NDArray.zeros([2, 3])
        for axis in [2, -3, .max, .min] {
            assertRefused(try a.normalizeAxis(axis), .invalidAxis(axis: axis, ndim: 2))
        }
        assertRefused(try a.normalizeAxis(3, ndim: 3), .invalidAxis(axis: 3, ndim: 3))
        assertRefused(try a.normalizeAxis(.min, ndim: -1), .invalidAxis(axis: .min, ndim: -1))
    }

    /// NumPy raises an AxisError for each of these.
    func testFunctionsRefuseAnAxisThatDoesNotExist() throws {
        let functions: [(String, (NDArray, Int) throws -> NDArray)] = [
            ("sum", { try $0.sum(axis: $1) }), ("prod", { try $0.prod(axis: $1) }),
            ("mean", { try $0.mean(axis: $1) }), ("variance", { try $0.variance(axis: $1) }),
            ("std", { try $0.std(axis: $1) }), ("min", { try $0.min(axis: $1) }),
            ("max", { try $0.max(axis: $1) }), ("ptp", { try $0.ptp(axis: $1) }),
            ("cumsum", { try $0.cumsum(axis: $1) }), ("cumprod", { try $0.cumprod(axis: $1) }),
            ("diff", { try $0.diff(axis: $1) }), ("all", { try $0.all(axis: $1) }),
            ("any", { try $0.any(axis: $1) }),
            ("sum keepdims", { try $0.sum(axis: $1, keepdims: true) }),
            ("prod keepdims", { try $0.prod(axis: $1, keepdims: false) }),
            ("mean keepdims", { try $0.mean(axis: $1, keepdims: true) }),
            ("variance keepdims", { try $0.variance(axis: $1, keepdims: true) }),
            ("std keepdims", { try $0.std(axis: $1, keepdims: true) }),
            ("min keepdims", { try $0.min(axis: $1, keepdims: true) }),
            ("max keepdims", { try $0.max(axis: $1, keepdims: true) }),
            ("ptp keepdims", { try $0.ptp(axis: $1, keepdims: true) }),
            ("argmin keepdims", { try $0.argmin(axis: $1, keepdims: true) }),
            ("argmax keepdims", { try argmax($0, axis: $1, keepdims: true) }),
            ("median keepdims", { try $0.median(axis: $1, keepdims: true) }),
            ("all keepdims", { try $0.all(axis: $1, keepdims: true) }),
            ("any keepdims", { try any($0, axis: $1, keepdims: true) }),
            ("free sum", { try sum($0, axis: $1) }), ("free prod", { try prod($0, axis: $1) }),
            ("free mean", { try mean($0, axis: $1) }), ("free ptp", { try ptp($0, axis: $1) }),
            ("free cumsum", { try cumsum($0, axis: $1) }),
            ("free cumprod", { try cumprod($0, axis: $1) }),
            ("free diff", { try diff($0, axis: $1) }),
            ("argsort", { try $0.argsort(axis: $1) }), ("argsort", { try argsort($0, axis: $1) }),
            ("argmin", { try $0.argmin(axis: $1) }), ("argmax", { try $0.argmax(axis: $1) }),
            ("free argmin", { try argmin($0, axis: $1) }),
            ("free argmax", { try argmax($0, axis: $1) }),
            ("median", { try $0.median(axis: $1) }), ("median", { try median($0, axis: $1) }),
            ("swapaxes", { try $0.swapaxes(0, $1) }), ("swapaxes", { try $0.swapaxes($1, 0) }),
            ("moveaxis", { try $0.moveaxis(source: $1, destination: 0) }),
            ("moveaxis", { try $0.moveaxis(source: 0, destination: $1) }),
        ]
        for dtype in [ArrayDType.float64, .int64, .complex128] {
            let a = try NDArray.ones([2, 3], dtype: dtype)
            for (name, function) in functions {
                for axis in [2, -3, .max, .min] {
                    assertRefused(
                        try function(a, axis), .invalidAxis(axis: axis, ndim: 2),
                        "\(name) of \(dtype)")
                }
            }
        }
        // np.percentile(np.ones((2, 3)), 50, axis=2), np.quantile(np.ones((2, 3)), 0.5, axis=-3)
        let a = try NDArray.ones([2, 3])
        for axis in [2, -3, .max, .min] {
            assertRefused(try a.percentile(50, axis: axis), .invalidAxis(axis: axis, ndim: 2))
            assertRefused(try a.quantile(0.5, axis: axis), .invalidAxis(axis: axis, ndim: 2))
            assertRefused(
                try percentile(a, 50, axis: axis, keepdims: true),
                .invalidAxis(axis: axis, ndim: 2))
        }
        // A single number has no axis. NumPy accepts 0 and -1 for some functions, see
        // NDArrayReductionDTypeTests.
        let scalar = try NDArray(shape: [], data: [1])
        assertRefused(try scalar.mean(axis: 0), .invalidAxis(axis: 0, ndim: 0))
        assertRefused(try scalar.sum(axis: 1), .invalidAxis(axis: 1, ndim: 0))
    }
}
