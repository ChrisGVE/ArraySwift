//
//  NDArrayShapeRefusalTests.swift
//  ArraySwiftTests
//
//  Tests for what shape functions, Fourier transforms and set operations refuse.
//

import XCTest
@testable import ArraySwift

final class NDArrayShapeRefusalTests: XCTestCase {

    // MARK: - Reshape, squeeze, expand

    func testReshapeRefusals() throws {
        let a = try NDArray.zeros([2, 3])
        // numpy.reshape(a, shape): "cannot reshape array of size 6 into shape"
        for shape in [[4], [2, 2], [], [0], [6, 6], [1 << 32, 1 << 32], [0, 1 << 62, 1 << 62]] {
            let refusal = NDArrayError.invalidShape(shape: shape, dataCount: 6)
            assertRefused(try a.reshape(shape), refusal)
            assertRefused(try reshape(a, shape), refusal)
        }
        // "can only specify one unknown dimension", and dimensions that do not divide 6
        for shape in [
            [-1, -1], [-1, -1, 6], [-1, 4], [4, -1], [-1, 0], [-1, 12], [-1, 1 << 62, 1 << 62],
        ] { assertInvalidArgument(try a.reshape(shape), "reshape", "\(shape)") }
        let empty = try NDArray.zeros([0, 3])
        assertInvalidArgument(try empty.reshape([-1, 0]), "reshape")
        assertInvalidArgument(try empty.reshape([-1, 1 << 62, 1 << 62]), "reshape")
    }

    /// Any negative number stands for the dimension to infer, not only -1.
    func testReshapeInfersADimension() throws {
        let a = try NDArray.zeros([2, 3])
        XCTAssertEqual(try a.reshape([-1]).shape, [6])
        XCTAssertEqual(try a.reshape([-2, 3]).shape, [2, 3])
        XCTAssertEqual(try a.reshape([.min, 2]).shape, [3, 2])
        XCTAssertEqual(try NDArray.zeros([0, 3]).reshape([-1, 3]).shape, [0, 3])
        XCTAssertEqual(try NDArray.zeros([0, 3]).reshape([0, 5]).shape, [0, 5])
        XCTAssertEqual(try NDArray(shape: [], data: [1]).reshape([-1]).shape, [1])
    }

    func testSqueezeRefusals() throws {
        let a = try NDArray.zeros([1, 3, 1])
        XCTAssertEqual(try a.squeeze(axis: -1).shape, [1, 3])
        // "cannot select an axis to squeeze out which has size not equal to one"
        assertInvalidArgument(try a.squeeze(axis: 1), "squeeze")
        assertInvalidArgument(try NDArray.zeros([0]).squeeze(axis: 0), "squeeze")
        for axis in [3, -4, .max, .min] {
            assertRefused(try a.squeeze(axis: axis), .invalidAxis(axis: axis, ndim: 3))
        }
    }

    func testExpandDimsRefusals() throws {
        let a = try NDArray.zeros([2, 3])
        XCTAssertEqual(try a.expandDims(axis: 2).shape, [2, 3, 1])
        XCTAssertEqual(try a.expandDims(axis: -3).shape, [1, 2, 3])
        // numpy.expand_dims(a, 3): the result has 3 dimensions.
        for axis in [3, -4, .max, .min] {
            assertRefused(try a.expandDims(axis: axis), .invalidAxis(axis: axis, ndim: 3))
            assertRefused(try expandDims(a, axis: axis), .invalidAxis(axis: axis, ndim: 3))
        }
    }

    // MARK: - Transpose

    func testTransposeRefusals() throws {
        let a = try NDArray.zeros([2, 3])
        XCTAssertEqual(try a.transpose(axes: [-1, 0]).shape, [3, 2])
        // "axes don't match array", "repeated axis in transpose"
        for axes in [[], [0], [0, 0], [1, -1], [0, 1, 1]] {
            assertInvalidArgument(try a.transpose(axes: axes), "transpose", "\(axes)")
        }
        for axis in [2, -3, .max, .min] {
            assertRefused(try a.transpose(axes: [0, axis]), .invalidAxis(axis: axis, ndim: 2))
        }
    }

    // MARK: - Joining

    /// "need at least one array to concatenate", "need at least one array to stack"
    func testJoiningNothingThrows() {
        assertInvalidArgument(try NDArray.concatenate([]), "concatenate")
        assertInvalidArgument(try concatenate([], axis: 1), "concatenate")
        assertInvalidArgument(try NDArray.stack([]), "stack")
        assertInvalidArgument(try stack([], axis: 1), "stack")
    }

    func testConcatenateRefusals() throws {
        let a = try NDArray.zeros([2, 3])
        for others in [[[2, 2]], [[2]], [[2, 3, 1]], [[2, 3], [2, 4]], [[]]] {
            let arrays = try [a] + others.map { try NDArray.zeros($0) }
            assertRefused(
                try NDArray.concatenate(arrays),
                .shapeMismatch(operation: "concatenate", shapes: [[2, 3]] + others))
        }
        for axis in [2, -3, .max, .min] {
            // A single array is no exception.
            for arrays in [[a], [a, a]] {
                assertRefused(
                    try NDArray.concatenate(arrays, axis: axis), .invalidAxis(axis: axis, ndim: 2))
            }
        }
        // "zero-dimensional arrays cannot be concatenated"
        let number = try NDArray(shape: [], data: [1])
        assertInvalidArgument(try NDArray.concatenate([number, number]), "concatenate")
        assertInvalidArgument(try NDArray.concatenate([number]), "concatenate")
        // The lengths add up to more than an Int.
        let long = try NDArray.zeros([1 << 59, 0])
        assertInvalidArgument(
            try NDArray.concatenate([NDArray](repeating: long, count: 16)), "concatenate")
    }

    func testStackRefusals() throws {
        let a = try NDArray.zeros([2, 3])
        for shape in [[3, 2], [2], [6], [1, 2, 3]] {
            assertRefused(
                try NDArray.stack([a, NDArray.zeros(shape)]),
                .shapeMismatch(operation: "stack", shapes: [[2, 3], shape]))
        }
        for axis in [3, -4, .max, .min] {
            for arrays in [[a], [a, a]] {
                assertRefused(
                    try NDArray.stack(arrays, axis: axis), .invalidAxis(axis: axis, ndim: 3))
            }
        }
        XCTAssertEqual(try NDArray.stack([a, a], axis: -1).shape, [2, 3, 2])
        let number = try NDArray(shape: [], data: [1])
        XCTAssertEqual(try NDArray.stack([number, number]).real, [1, 1])
    }

    /// "The DType DateTime64DType could not be promoted"
    func testDatesOnlyJoinWithDates() throws {
        let dates = try NDArray.zeros([2], dtype: .date)
        for other in try zerosOfEveryDtype([2]) where other.dtype != .date {
            assertRefused(
                try NDArray.concatenate([dates, other]),
                .dtypeMismatch(operation: "concatenate", lhs: .date, rhs: other.dtype))
            assertRefused(
                try NDArray.stack([other, other, dates]),
                .dtypeMismatch(operation: "stack", lhs: other.dtype, rhs: .date))
        }
        XCTAssertEqual(try NDArray.stack([dates, dates]).dtype, .date)
    }

    // MARK: - Splitting and repeating

    func testFunctionsRefuseAnAxisThatDoesNotExist() throws {
        let functions: [(String, (NDArray, Int) throws -> Any)] = [
            ("split", { try $0.split(indices: [1], axis: $1) }),
            ("repeat", { try $0.repeat(2, axis: $1) }), ("flip", { try $0.flip(axis: $1) }),
            ("flip", { try flip($0, axis: $1) }), ("roll", { try $0.roll(1, axis: $1) }),
            ("roll", { try roll($0, 1, axis: $1) }),
        ]
        for shape in [[2, 3], [0, 3], [2, 0]] {
            for (name, function) in functions {
                for axis in [2, -3, .max, .min] {
                    assertRefused(
                        try function(NDArray.zeros(shape), axis), .invalidAxis(axis: axis, ndim: 2),
                        name)
                }
            }
        }
        // numpy.flip(numpy.array(1.0)) and numpy.roll(numpy.array(1.0), 1) are fine.
        let number = try NDArray(shape: [], data: [1])
        XCTAssertEqual(try number.flip(), number)
        XCTAssertEqual(try number.roll(1), number)
        assertRefused(try number.split(indices: []), .invalidAxis(axis: 0, ndim: 0))
    }

    /// "negative dimensions are not allowed"
    func testRepeatingRefusesNegativeAndHugeCounts() throws {
        let a = try NDArray.zeros([2, 3])
        for count in [-1, .min, .max, 1 << 61] {
            assertInvalidArgument(try a.tile([count]), "tile")
            assertInvalidArgument(try a.tile([2, count, 1]), "tile")
            assertInvalidArgument(try tile(a, [count]), "tile")
            assertInvalidArgument(try a.repeat(count), "repeat")
            assertInvalidArgument(try a.repeat(count, axis: 1), "repeat")
        }
        XCTAssertEqual(try a.tile([]).shape, [2, 3])
        XCTAssertEqual(try a.tile([0]).shape, [2, 0])
        XCTAssertEqual(try a.repeat(0, axis: 0).shape, [0, 3])
        XCTAssertEqual(try NDArray.zeros([0]).tile([1 << 40]).shape, [0])
    }

    func testRollTakesAnyShift() throws {
        let a = NDArray([0.0, 1, 2, 3, 4])
        // numpy.roll(numpy.arange(5), shift)
        XCTAssertEqual(try a.roll(.max).real, [3, 4, 0, 1, 2])
        XCTAssertEqual(try a.roll(.min).real, [3, 4, 0, 1, 2])
        XCTAssertEqual(try a.split(indices: [.min, .max]).map { $0.size }, [0, 5, 0])
    }

    // MARK: - Fourier transforms

    func testTransformRefusals() throws {
        let transforms: [(String, (NDArray) throws -> NDArray, ArrayDType, Int?)] = [
            ("fft", NDArray.fft, .complex128, 1), ("ifft", NDArray.ifft, .complex128, 1),
            ("rfft", NDArray.rfft, .float64, 1), ("fft2", NDArray.fft2, .complex128, 2),
            ("ifft2", NDArray.ifft2, .complex128, 2), ("fftn", NDArray.fftn, .complex128, nil),
            ("ifftn", NDArray.ifftn, .complex128, nil),
        ]
        for (name, transform, required, ndim) in transforms {
            let shape = [Int](repeating: 2, count: ndim ?? 3)
            for a in try zerosOfEveryDtype(shape) where a.dtype != required {
                assertRefused(
                    try transform(a), .unsupportedDtype(operation: name, dtype: a.dtype), name)
            }
            for wrong in [[], [2], [2, 2], [2, 2, 2]] where ndim != nil && wrong.count != ndim {
                assertInvalidArgument(try transform(NDArray.ones(wrong, dtype: required)), name)
            }
            // "Invalid number of FFT data points (0) specified."
            for position in shape.indices {
                var empty = shape
                empty[position] = 0
                XCTAssertThrowsError(try transform(NDArray.zeros(empty, dtype: required))) {
                    guard case NDArrayError.insufficientSize(name, 0, _) = $0 else {
                        return XCTFail("\(name): \($0)")
                    }
                }
            }
        }
        let number = try NDArray.ones([], dtype: .complex128)
        XCTAssertEqual(try NDArray.fftn(number), number)
    }

    func testFftfreqRefusals() throws {
        // numpy.fft.fftfreq(n, d) raises for each of these.
        for (n, d) in [(0, 1.0), (-1, 1), (.min, 1), (.max, 1), (4, 0), (4, -0.0)] {
            assertInvalidArgument(try NDArray.fftfreq(n, d: d), "fftfreq", "\(n), \(d)")
        }
        XCTAssertEqual(try NDArray.fftfreq(2, d: .infinity).real, [0, 0])
        XCTAssertTrue(try NDArray.fftfreq(2, d: .nan).real.allSatisfy { $0.isNaN })
    }

    // MARK: - Set operations

    /// numpy.union1d(dates, numbers) raises.
    func testSetOperationsKeepDatesApart() throws {
        let operations: [(String, (NDArray, NDArray) throws -> NDArray)] = [
            ("intersect1d", NDArray.intersect1d), ("union1d", NDArray.union1d),
            ("setdiff1d", NDArray.setdiff1d), ("setxor1d", NDArray.setxor1d),
            ("in1d", NDArray.in1d),
        ]
        let dates = try NDArray.zeros([2], dtype: .date)
        for (name, operation) in operations {
            for other in try zerosOfEveryDtype([2]) where other.dtype != .date {
                assertRefused(
                    try operation(dates, other),
                    .dtypeMismatch(operation: name, lhs: .date, rhs: other.dtype))
                assertRefused(
                    try operation(other, dates),
                    .dtypeMismatch(operation: name, lhs: other.dtype, rhs: .date))
            }
            XCTAssertNoThrow(try operation(dates, dates))
        }
    }
}
