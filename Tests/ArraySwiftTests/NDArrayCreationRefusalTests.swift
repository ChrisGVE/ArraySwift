//
//  NDArrayCreationRefusalTests.swift
//  ArraySwiftTests
//
//  Tests for what the initializers and creation functions refuse.
//

import XCTest
@testable import ArraySwift

final class NDArrayCreationRefusalTests: XCTestCase {

    // MARK: - Initializers

    /// numpy.array(data).reshape(shape) raises for each of these.
    func testInitializersRefuseAnotherElementCount() {
        for shape in [[2], [2, 2], [], [0], [3, 0]] {
            let refusal = NDArrayError.invalidShape(shape: shape, dataCount: 3)
            assertRefused(try NDArray(shape: shape, data: [1, 2, 3]), refusal)
            assertRefused(try NDArray(shape: shape, int64Data: [1, 2, 3]), refusal)
            assertRefused(try NDArray(shape: shape, boolData: [true, true, true]), refusal)
            assertRefused(try NDArray(shape: shape, dateIntervals: [1, 2, 3]), refusal)
            assertRefused(try NDArray(shape: shape, dates: [Date(), Date(), Date()]), refusal)
            assertRefused(try NDArray.realArray(shape: shape, data: [1, 2, 3]), refusal)
            assertRefused(try NDArray.int64Array(shape: shape, values: [1, 2, 3]), refusal)
            assertRefused(try NDArray.boolArray(shape: shape, values: [true, true, true]), refusal)
            assertRefused(
                try NDArray.complexArray(shape: shape, real: [1, 2, 3], imag: [1, 2, 3]), refusal)
            assertRefused(
                try NDArray(shape: shape, dtype: .float64, real: [1, 2, 3], imag: nil), refusal)
            assertRefused(
                try NDArray.fromInterleaved(shape: shape, interleaved: [1, 2, 3, 4, 5, 6]), refusal)
        }
    }

    /// The product of the lengths alone would accept the first, and overflow for the others.
    func testInitializersRefuseImpossibleShapes() {
        assertRefused(
            try NDArray(shape: [-2, -3], data: [1, 2, 3, 4, 5, 6]),
            .invalidShape(shape: [-2, -3], dataCount: 6))
        // numpy.zeros((0, 1 << 62, 1 << 62))
        for shape in [[0, 1 << 62, 1 << 62], [1 << 62, 1 << 62, 0], [1 << 32, 1 << 32], [0, -1]] {
            assertRefused(
                try NDArray(shape: shape, data: []), .invalidShape(shape: shape, dataCount: 0))
        }
        XCTAssertEqual(
            NDArrayError.invalidShape(shape: [-2, -3], dataCount: 6).description,
            "Shape [-2, -3] has a negative length or is too large")
        XCTAssertEqual(
            NDArrayError.invalidShape(shape: [2, 3], dataCount: 5).description,
            "Shape [2, 3] requires 6 elements but got 5")
    }

    func testComplexInitializersRefusePartsOfDifferentCount() {
        let operation = "NDArray(shape:dtype:real:imag:)"
        assertRefused(
            try NDArray(shape: [2], dtype: .complex128, real: [1, 2], imag: [1]),
            .shapeMismatch(operation: operation, shapes: [[2], [1]]))
        assertRefused(
            try NDArray.complexArray(shape: [2], real: [1, 2], imag: [1, 2, 3]),
            .shapeMismatch(operation: operation, shapes: [[2], [3]]))
        // Pairs need an even count.
        assertInvalidArgument(
            try NDArray.fromInterleaved(shape: [1], interleaved: [1, 2, 3]), "fromInterleaved")
    }

    /// This initializer used to ignore the request, and give `.float64` without a word.
    func testDtypeInitializerRefusesWhatItCannotStore() {
        let operation = "NDArray(shape:dtype:real:imag:)"
        for dtype in [ArrayDType.int64, .bool] {
            assertRefused(
                try NDArray(shape: [1], dtype: dtype, real: [1.5], imag: nil),
                .unsupportedDtype(operation: operation, dtype: dtype))
        }
        // numpy.array([1+2j], dtype=float)
        for dtype in [ArrayDType.float64, .date] {
            assertRefused(
                try NDArray(shape: [1], dtype: dtype, real: [1], imag: [2]),
                .unsupportedDtype(operation: operation, dtype: dtype))
        }
    }

    /// numpy.array([[1.], [1., 2.]]) raises, and so does a ragged third level.
    func testNestedInitializersRefuseRaggedData() {
        for rows in [[[1.0], [1.0, 2.0]], [[1.0, 2.0], [1.0]], [[], [1.0]]] {
            assertInvalidArgument(try NDArray(rows), "NDArray")
        }
        for planes in [[[[1.0]], [[1.0], [2.0]]], [[[1.0], [2.0]], [[1.0], [2.0, 3.0]]]] {
            assertInvalidArgument(try NDArray(planes), "NDArray")
        }
    }

    // MARK: - Shapes of new arrays

    func testCreationRefusesImpossibleShapes() {
        let creators: [(String, ([Int]) throws -> NDArray)] = [
            ("zeros", { try NDArray.zeros($0) }), ("ones", { try NDArray.ones($0, dtype: .bool) }),
            ("empty", { try NDArray.empty($0) }), ("full", { try NDArray.full($0, value: 2) }),
            ("full", { try NDArray.full($0, real: 1, imag: 2) }),
            ("random", { try NDArray.random($0) }), ("randn", { try NDArray.randn($0) }),
            ("randint", { try NDArray.randint(low: 0, high: 3, shape: $0) }),
        ]
        // numpy.zeros(shape) raises for each of these, and so do the others.
        let shapes = [
            [-1], [2, -3], [0, -3], [-2, -3], [1 << 40, 1 << 40], [0, 1 << 62, 1 << 62],
            [1 << 50], [.max], [.min],
        ]
        for (name, create) in creators {
            for shape in shapes { assertInvalidArgument(try create(shape), name, "\(shape)") }
        }
    }

    func testEyeAndDiagRefusals() throws {
        // numpy.eye(-1), numpy.identity(-1), numpy.eye(1 << 40)
        for n in [-1, .min, 1 << 40, .max] {
            assertInvalidArgument(try NDArray.eye(n), "eye")
            assertInvalidArgument(try NDArray.identity(n), "eye")
        }
        // numpy.diag of a 0-D and of a 3-D array
        for shape in [[], [1, 1, 1]] {
            assertInvalidArgument(try NDArray.diag(NDArray(shape: shape, data: [1])), "diag")
        }
        // numpy.diag([1, 2], k=1 << 62), numpy.diag([1, 2], k=-1 << 63)
        for k in [1 << 62, .max, .min] {
            assertInvalidArgument(try NDArray.diag(NDArray([1.0, 2.0]), k: k), "diag", "\(k)")
        }
        // numpy.diag(numpy.ones((2, 3)), k=100) is empty, not an error.
        for k in [3, 100, 1 << 62, .max, -2, -100, .min] {
            XCTAssertEqual(try NDArray.diag(NDArray.ones([2, 3]), k: k).shape, [0], "\(k)")
        }
    }

    // MARK: - Ranges

    func testArangeRefusals() throws {
        let (inf, nan) = (Double.infinity, Double.nan)
        // numpy.arange(start, stop, step) raises for each of these.
        let refused: [(Double, Double, Double)] = [
            (0, 5, 0), (0, 5, -0.0), (0, 5, nan), (0, nan, 1), (nan, 5, 1), (0, inf, 1),
            (inf, 0, 1), (0, inf, inf), (inf, inf, 1), (0, 1e30, 1), (0, 1, 1e-300),
            (0, 0x1p59, 1), (-inf, inf, 1), (0, -inf, 1), (0, -1e30, 1),
        ]
        for (start, stop, step) in refused {
            assertInvalidArgument(
                try NDArray.arange(start: start, stop: stop, step: step), "arange",
                "\(start), \(stop), \(step)")
        }
        // numpy.arange(0, 5, inf), numpy.arange(0, -5, inf), numpy.arange(5, 0)
        XCTAssertEqual(try NDArray.arange(stop: 5, step: inf).real, [0])
        XCTAssertEqual(try NDArray.arange(stop: -5, step: inf).real, [])
        XCTAssertEqual(try NDArray.arange(start: 5, stop: 0).real, [])
    }

    func testSampleCountRefusals() throws {
        // numpy.linspace(1, 2, -1), numpy.logspace(1, 2, 1 << 62), numpy.geomspace(1, 2, -1)
        for num in [-1, .min, 1 << 62] {
            assertInvalidArgument(try NDArray.linspace(start: 1, stop: 2, num: num), "linspace")
            assertInvalidArgument(try NDArray.logspace(start: 1, stop: 2, num: num), "logspace")
            assertInvalidArgument(try NDArray.geomspace(start: 1, stop: 2, num: num), "geomspace")
        }
        XCTAssertEqual(try NDArray.linspace(start: 1, stop: 2, num: 0).shape, [0])
        XCTAssertEqual(try NDArray.logspace(start: 1, stop: 2, num: 0).shape, [0])
    }

    func testGeomspaceRefusesZero() {
        // numpy.geomspace(start, stop, num) raises, whatever num is.
        for (start, stop) in [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0), (-0.0, 1.0)] {
            for num in [4, 0, -1] {
                assertInvalidArgument(
                    try NDArray.geomspace(start: start, stop: stop, num: num), "geomspace")
            }
        }
    }

    /// There is no real geometric sequence between these bounds, and NumPy only warns.
    func testGeomspaceWithoutARealAnswerIsNaNBetweenTheBounds() throws {
        let (inf, nan) = (Double.infinity, Double.nan)
        let cases: [(Double, Double, Int, [Double])] = [
            // numpy.geomspace(start, stop, num)
            (1, -1, 5, [1, nan, nan, nan, -1]), (-1, 1, 4, [-1, nan, nan, 1]),
            (1, -1000, 4, [1, nan, nan, -1000]), (1, -2, 2, [1, -2]), (1, -2, 1, [1]),
            (1, -2, 0, []), (-inf, inf, 4, [-inf, nan, nan, inf]), (inf, inf, 3, [inf, nan, inf]),
            (nan, 1, 3, [nan, nan, nan]), (1, nan, 3, [1, nan, nan]), (1, inf, 3, [1, inf, inf]),
        ]
        for (start, stop, num, want) in cases {
            let values = try NDArray.geomspace(start: start, stop: stop, num: num).real
            XCTAssertEqual(values.count, want.count)
            for (value, wanted) in zip(values, want) {
                XCTAssertTrue(
                    value == wanted || value.isNaN && wanted.isNaN,
                    "\(start) to \(stop), \(num) values: \(values)")
            }
        }
    }

    // MARK: - Fill values

    /// NumPy warns about these casts and returns them; it raises when an element is assigned.
    func testFullCastsLikeNumPy() throws {
        // numpy.full(1, value, dtype=numpy.int64)
        let cases: [(Double, Int64)] = [
            (1.7, 1), (-1.7, -1), (.nan, .min), (.infinity, .min), (-.infinity, .min),
            (1e30, .min), (0x1p63, .min), (-0x1p63, .min),
        ]
        for (value, want) in cases {
            XCTAssertEqual(
                try NDArray.full([1], value: value, dtype: .int64).int64Data, [want], "\(value)")
            let like = try NDArray(shape: [1], int64Data: [5])
            XCTAssertEqual(NDArray.fullLike(like, value: value).int64Data, [want], "\(value)")
        }
        // numpy.full(1, numpy.nan, dtype=bool)
        XCTAssertEqual(try NDArray.full([1], value: .nan, dtype: .bool).boolData, [1])
    }

    // MARK: - Random integers

    func testRandintRefusesAnEmptyInterval() {
        // numpy.random.randint(5, 5, 2), numpy.random.randint(5, 3, 2)
        for high in [5, 3, .min] {
            assertInvalidArgument(
                try NDArray.randint(low: 5, high: high, shape: [2]), "randint", "\(high)")
        }
        // numpy.random.randint(5, 5, (0, 3)) draws nothing.
        XCTAssertEqual(try NDArray.randint(low: 5, high: 5, shape: [0, 3]).shape, [0, 3])
    }

    // MARK: - Arrays made from two others

    func testComplexPartsMustMatch() throws {
        let (two, three) = (NDArray([1.0, 2.0]), NDArray([1.0, 2.0, 3.0]))
        let dates = try NDArray(shape: [2], dateIntervals: [1, 2])
        // numpy.ones(2) + 1j * numpy.ones(3)
        assertRefused(
            try NDArray.complexArray(real: two, imag: three),
            .shapeMismatch(operation: "complexArray", shapes: [[2], [3]]))
        assertRefused(
            try NDArray.fromPolar(magnitude: two, phase: three),
            .shapeMismatch(operation: "fromPolar", shapes: [[2], [3]]))
        // dates + 1j * numpy.ones(2)
        for (a, b) in [(two, dates), (dates, two)] {
            assertRefused(
                try NDArray.complexArray(real: a, imag: b),
                .unsupportedDtype(operation: "complexArray", dtype: .date))
            assertRefused(
                try NDArray.fromPolar(magnitude: a, phase: b),
                .unsupportedDtype(operation: "fromPolar", dtype: .date))
        }
    }

    func testMeshgridRefusesAnUnknownConvention() {
        // numpy.meshgrid([1, 2], [1, 2], indexing="yx")
        let x = NDArray([1.0, 2.0])
        for indexing in ["yx", "", "XY"] {
            assertInvalidArgument(
                try NDArray.meshgrid(x: x, y: x, indexing: indexing), "meshgrid", indexing)
        }
    }
}
