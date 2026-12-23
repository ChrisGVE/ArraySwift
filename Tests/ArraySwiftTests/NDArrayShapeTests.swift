//
//  NDArrayShapeTests.swift
//  ArraySwiftTests
//
//  Tests for functions that only move elements: each result is compared with a
//  reference that computes the position of every element by index arithmetic, for
//  every dtype.
//

import XCTest
@testable import ArraySwift

final class NDArrayShapeTests: XCTestCase {

    /// Shapes from one to three dimensions, with length-1 and empty axes.
    private let shapes: [[Int]] = [[5], [1], [0], [2, 3], [4, 1], [2, 3, 4], [3, 1, 2], [2, 0, 3]]

    // MARK: - Every dtype, every axis

    func testTransposeMatchesReference() throws {
        try forEachSource { a in
            for axes in permutations(of: a.ndim) {
                let shape = axes.map { a.shape[$0] }
                let want = rebuild(a, shape: shape) { c in
                    var source = c
                    for (d, axis) in axes.enumerated() { source[axis] = c[d] }
                    return source
                }
                XCTAssertEqual(a.transpose(axes: axes), want, "\(a.dtype) \(a.shape) axes \(axes)")
            }
            XCTAssertEqual(
                a.transpose(), a.transpose(axes: (0..<a.ndim).reversed()), "\(a.dtype) \(a.shape)")
        }
    }

    func testSwapaxesAndMoveaxisKeepDtype() throws {
        try forEachSource { a in
            let last = a.ndim - 1
            try XCTAssertEqual(
                a.swapaxes(0, -1),
                rebuild(a, shape: swapped(a.shape, 0, last)) { swapped($0, 0, last) },
                "\(a.dtype) \(a.shape)")
            try XCTAssertEqual(
                a.moveaxis(source: 0, destination: -1),
                rebuild(a, shape: Array(a.shape.dropFirst()) + [a.shape[0]]) { c in
                    [c[last]] + c.dropLast()
                },
                "\(a.dtype) \(a.shape)")
        }
    }

    func testFlipMatchesReference() throws {
        try forEachSource { a in
            for axis in 0..<a.ndim {
                let want = rebuild(a, shape: a.shape) { c in
                    var source = c
                    source[axis] = a.shape[axis] - 1 - c[axis]
                    return source
                }
                XCTAssertEqual(a.flip(axis: axis), want, "\(a.dtype) \(a.shape) axis \(axis)")
                XCTAssertEqual(a.flip(axis: axis - a.ndim), want, "negative axis")
            }
            let reversed = rebuild(a, shape: a.shape) { c in zip(a.shape, c).map { $0 - 1 - $1 } }
            XCTAssertEqual(a.flip(), reversed, "\(a.dtype) \(a.shape)")
        }
    }

    func testRollMatchesReference() throws {
        try forEachSource { a in
            guard a.size > 0 else { return }
            for shift in [-7, -1, 0, 1, 2, 9] {
                for axis in 0..<a.ndim {
                    let n = a.shape[axis]
                    let want = rebuild(a, shape: a.shape) { c in
                        var source = c
                        source[axis] = ((c[axis] - shift) % n + n) % n
                        return source
                    }
                    XCTAssertEqual(
                        a.roll(shift, axis: axis), want, "\(a.dtype) \(a.shape) by \(shift) on \(axis)")
                }
                let flat = rebuild(a.flatten(), shape: [a.size]) { c in
                    [((c[0] - shift) % a.size + a.size) % a.size]
                }
                XCTAssertEqual(a.roll(shift), flat.reshape(a.shape), "\(a.dtype) \(a.shape) by \(shift)")
            }
        }
    }

    func testRepeatMatchesReference() throws {
        try forEachSource { a in
            for repeats in [0, 1, 3] {
                for axis in 0..<a.ndim {
                    var shape = a.shape
                    shape[axis] *= repeats
                    let want = rebuild(a, shape: shape) { c in
                        var source = c
                        source[axis] = c[axis] / repeats
                        return source
                    }
                    XCTAssertEqual(
                        a.repeat(repeats, axis: axis), want, "\(a.dtype) \(a.shape) x\(repeats) on \(axis)")
                }
                XCTAssertEqual(
                    a.repeat(repeats),
                    rebuild(a.flatten(), shape: [a.size * repeats]) { [$0[0] / repeats] },
                    "\(a.dtype) \(a.shape) x\(repeats)")
            }
        }
    }

    func testTileMatchesReference() throws {
        try forEachSource { a in
            for reps in [[], [1], [3], [2, 1], [2, 3], [2, 1, 3], [2, 1, 1, 2]] {
                let rank = max(reps.count, a.ndim)
                let paddedReps = Array(repeating: 1, count: rank - reps.count) + reps
                let paddedShape = Array(repeating: 1, count: rank - a.ndim) + a.shape
                let source = a.reshape(paddedShape)
                let want = rebuild(source, shape: zip(paddedShape, paddedReps).map(*)) { c in
                    zip(c, paddedShape).map { $0 % $1 }
                }
                XCTAssertEqual(a.tile(reps), want, "\(a.dtype) \(a.shape) reps \(reps)")
            }
        }
    }

    func testConcatenateMatchesReference() throws {
        try forEachSource { a in
            for axis in 0..<a.ndim {
                // Three pieces of different length along the axis, one of them empty.
                var longer = a.shape
                longer[axis] = a.shape[axis] + 1
                var empty = a.shape
                empty[axis] = 0
                let b = try sample(longer, a.dtype, seed: 50)
                let parts = try [a, sample(empty, a.dtype, seed: 0), b]

                var shape = a.shape
                shape[axis] = a.shape[axis] + longer[axis]
                let joined = joinReference(a, b, axis: axis, shape: shape)
                XCTAssertEqual(
                    NDArray.concatenate(parts, axis: axis), joined, "\(a.dtype) \(a.shape) on \(axis)")
                XCTAssertEqual(
                    NDArray.concatenate(parts, axis: axis - a.ndim), joined, "negative axis")
            }
        }
    }

    func testStackMatchesReference() throws {
        try forEachSource { a in
            let b = try sample(a.shape, a.dtype, seed: 50)
            for axis in 0...a.ndim {
                var shape = a.shape
                shape.insert(2, at: axis)
                var unit = a.shape
                unit.insert(1, at: axis)
                let want = joinReference(a.reshape(unit), b.reshape(unit), axis: axis, shape: shape)
                XCTAssertEqual(NDArray.stack([a, b], axis: axis), want, "\(a.dtype) \(a.shape) on \(axis)")
            }
            XCTAssertEqual(
                NDArray.stack([a, b], axis: -1), NDArray.stack([a, b], axis: a.ndim), "negative axis")
        }
    }

    func testSplitMatchesReference() throws {
        try forEachSource { a in
            for axis in 0..<a.ndim where a.shape[axis] >= 2 {
                let n = a.shape[axis]
                let parts = a.split(indices: [1], axis: axis)
                XCTAssertEqual(parts.count, 2)
                for (part, range) in zip(parts, [0..<1, 1..<n]) {
                    var shape = a.shape
                    shape[axis] = range.count
                    let want = rebuild(a, shape: shape) { c in
                        var source = c
                        source[axis] += range.lowerBound
                        return source
                    }
                    XCTAssertEqual(part, want, "\(a.dtype) \(a.shape) on \(axis)")
                }
                XCTAssertEqual(NDArray.concatenate(parts, axis: axis), a, "split then concatenate")
            }
        }
    }

    func testReshapingFunctionsKeepElementsAndDtype() throws {
        try forEachSource { a in
            let flat = [a.size]
            XCTAssertEqual(a.copy(), a)
            for (name, result, shape) in [
                ("reshape", a.reshape(flat), flat),
                ("flatten", a.flatten(), flat),
                ("ravel", a.ravel(), flat),
                ("squeeze", a.squeeze(), a.size == 1 ? [1] : a.shape.filter { $0 != 1 }),
                ("expandDims", a.expandDims(axis: -1), a.shape + [1]),
                ("squeeze(axis:)", a.expandDims(axis: 0).squeeze(axis: 0), a.shape),
            ] {
                XCTAssertEqual(result.shape, shape, "\(name) \(a.dtype) \(a.shape)")
                XCTAssertEqual(result.flatten(), a.flatten(), "\(name) \(a.dtype) \(a.shape)")
            }
        }
    }

    func testDiagKeepsDtypeOnEveryDiagonal() throws {
        for dtype in ArrayDType.allCases {
            let v = try sample([3], dtype, seed: 1)
            // The diagonal elements of v, then one zero to fill the rest of the matrix.
            let pool = try flatPool(v, NDArray.zeros([1], dtype: dtype))
            for k in -4...4 {
                let n = 3 + abs(k)
                let picks = (0..<(n * n)).map { i in
                    i % n - i / n == k ? min(i % n, i / n) : 3
                }
                let m = try NDArray.diag(v, k: k)
                XCTAssertEqual(m, pick(pool, picks, shape: [n, n]), "\(dtype) k \(k)")
                try XCTAssertEqual(NDArray.diag(m, k: k), v, "\(dtype) k \(k): extracting gives it back")
            }
            // numpy.diag(numpy.arange(6).reshape(2, 3), k) for k from -2 to 3
            let a = try sample([2, 3], dtype, seed: 1)
            for (k, picks) in [(-2, []), (-1, [3]), (0, [0, 4]), (1, [1, 5]), (2, [2]), (3, [])] {
                try XCTAssertEqual(
                    NDArray.diag(a, k: k), pick(a, picks, shape: [picks.count]), "\(dtype) k \(k)")
            }
        }
    }

    // MARK: - Mixed dtypes

    func testConcatenatePromotesMixedDtypes() throws {
        let bool = try NDArray(shape: [2], boolData: [true, false])
        let int = try NDArray(shape: [2], int64Data: [Int64.max, 7])
        let float = NDArray([0.5, 1.5])
        let date = try NDArray(shape: [2], dateIntervals: [10, 20])
        let complex = try NDArray.complexArray(shape: [2], real: [1, 2], imag: [3, 4])

        // numpy.concatenate([[True, False], [2**63 - 1, 7]]) is int64 and exact.
        try XCTAssertEqual(
            NDArray.concatenate([bool, int]),
            NDArray(shape: [4], int64Data: [1, 0, Int64.max, 7]))
        // numpy.concatenate([[True, False], [0.5, 1.5]]) is float64.
        XCTAssertEqual(NDArray.concatenate([bool, float]), NDArray([1, 0, 0.5, 1.5]))
        XCTAssertEqual(
            NDArray.concatenate([int, float]), NDArray([Double(Int64.max), 7, 0.5, 1.5]))
        // NumPy refuses to join dates with numbers; ArraySwift gives float64.
        XCTAssertEqual(NDArray.concatenate([date, float]), NDArray([10, 20, 0.5, 1.5]))
        XCTAssertEqual(
            NDArray.concatenate([date, int]), NDArray([10, 20, Double(Int64.max), 7]))
        // numpy.concatenate([[True, False], [1+3j, 2+4j], [0.5, 1.5]]) is complex128.
        try XCTAssertEqual(
            NDArray.concatenate([bool, complex, float]),
            NDArray.complexArray(
                shape: [6], real: [1, 0, 1, 2, 0.5, 1.5], imag: [0, 0, 3, 4, 0, 0]))
        // numpy.stack([[True, False], [2**63 - 1, 7]], axis=1)
        try XCTAssertEqual(
            NDArray.stack([bool, int], axis: 1),
            NDArray(shape: [2, 2], int64Data: [1, Int64.max, 0, 7]))
    }

    // MARK: - References

    /// Run `body` for every shape in every dtype.
    private func forEachSource(_ body: (NDArray) throws -> Void) throws {
        for shape in shapes {
            for dtype in ArrayDType.allCases { try body(sample(shape, dtype, seed: 1)) }
        }
    }

    /// An array whose elements differ, so that a misplaced element shows.
    ///
    /// The int64 values are too large for a `Double` to hold exactly, so a detour
    /// through the `real` accessor shows as well.
    private func sample(_ shape: [Int], _ dtype: ArrayDType, seed: Int) throws -> NDArray {
        let values = (0..<shape.reduce(1, *)).map { $0 + seed }
        switch dtype {
        case .float64: return try NDArray(shape: shape, data: values.map(Double.init))
        case .int64: return try NDArray(shape: shape, int64Data: values.map { Int64.max - Int64($0) })
        case .bool: return try NDArray(shape: shape, boolData: values.map { ($0 * $0 / 3) % 2 == 0 })
        case .date: return try NDArray(shape: shape, dateIntervals: values.map(Double.init))
        case .complex128:
            return try NDArray.complexArray(
                shape: shape, real: values.map(Double.init), imag: values.map { -10 * Double($0) })
        }
    }

    /// Build an array of `shape` by reading, for each position, the source element
    /// at the coordinates that `source` returns.
    private func rebuild(_ a: NDArray, shape: [Int], _ source: ([Int]) -> [Int]) -> NDArray {
        let picks = (0..<shape.reduce(1, *)).map { i in
            position(of: source(coordinates(of: i, in: shape)), in: a.shape)
        }
        return pick(a, picks, shape: shape)
    }

    /// Two arrays joined along `axis`, picked from the flat list of all their elements.
    private func joinReference(_ a: NDArray, _ b: NDArray, axis: Int, shape: [Int]) -> NDArray {
        let picks = (0..<shape.reduce(1, *)).map { i -> Int in
            var c = coordinates(of: i, in: shape)
            if c[axis] < a.shape[axis] { return position(of: c, in: a.shape) }
            c[axis] -= a.shape[axis]
            return a.size + position(of: c, in: b.shape)
        }
        return pick(flatPool(a, b), picks, shape: shape)
    }

    /// All elements of `a`, then all elements of `b`.
    private func flatPool(_ a: NDArray, _ b: NDArray) -> NDArray {
        let storage: ArrayStorage
        switch a.dtype {
        case .float64: storage = .float64(a.real + b.real)
        case .int64: storage = .int64(a.int64Data! + b.int64Data!)
        case .bool: storage = .bool(a.boolData! + b.boolData!)
        case .date: storage = .date(a.real + b.real)
        case .complex128: storage = .complex128(real: a.real + b.real, imag: a.imag! + b.imag!)
        }
        return NDArray(shape: [a.size + b.size], storage: storage)
    }

    /// The elements of `a` at the given flat indices.
    private func pick(_ a: NDArray, _ picks: [Int], shape: [Int]) -> NDArray {
        let storage: ArrayStorage
        switch a.storage {
        case .float64(let d): storage = .float64(picks.map { d[$0] })
        case .int64(let d): storage = .int64(picks.map { d[$0] })
        case .bool(let d): storage = .bool(picks.map { d[$0] })
        case .date(let d): storage = .date(picks.map { d[$0] })
        case .complex128(let r, let i):
            storage = .complex128(real: picks.map { r[$0] }, imag: picks.map { i[$0] })
        }
        return NDArray(shape: shape, storage: storage)
    }

    private func coordinates(of flat: Int, in shape: [Int]) -> [Int] {
        var rest = flat
        var result = [Int](repeating: 0, count: shape.count)
        for d in shape.indices.reversed() {
            result[d] = rest % shape[d]
            rest /= shape[d]
        }
        return result
    }

    private func position(of coordinates: [Int], in shape: [Int]) -> Int {
        zip(coordinates, shape).reduce(0) { $0 * $1.1 + $1.0 }
    }

    private func swapped(_ list: [Int], _ i: Int, _ j: Int) -> [Int] {
        var result = list
        result.swapAt(i, j)
        return result
    }

    private func permutations(of n: Int) -> [[Int]] {
        guard n > 0 else { return [[]] }
        return permutations(of: n - 1).flatMap { shorter in
            (0...shorter.count).map { position in
                var longer = shorter
                longer.insert(n - 1, at: position)
                return longer
            }
        }
    }
}
