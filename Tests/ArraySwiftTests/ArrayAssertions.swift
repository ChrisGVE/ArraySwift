//
//  ArrayAssertions.swift
//  ArraySwiftTests
//
//  Shared by the tests that compare a result with an array written out by hand: short
//  ways to write such an array, and a comparison of dtype, shape and values.
//

import XCTest
@testable import ArraySwift

extension NDArray {

    /// A `.float64` array, 1-D unless a shape is given.
    static func reals(_ values: [Double], _ shape: [Int]? = nil) -> NDArray {
        NDArray(shape: shape ?? [values.count], storage: .float64(values))
    }

    /// An `.int64` array, 1-D unless a shape is given.
    static func ints(_ values: [Int64], _ shape: [Int]? = nil) -> NDArray {
        NDArray(shape: shape ?? [values.count], storage: .int64(values))
    }

    /// A `.bool` array of zeros and ones, 1-D unless a shape is given.
    static func bools(_ values: [UInt8], _ shape: [Int]? = nil) -> NDArray {
        NDArray(shape: shape ?? [values.count], storage: .bool(values))
    }

    /// A `.complex128` array, 1-D unless a shape is given.
    static func complexes(
        _ real: [Double], _ imag: [Double], _ shape: [Int]? = nil
    ) -> NDArray {
        NDArray(shape: shape ?? [real.count], storage: .complex128(real: real, imag: imag))
    }

    /// A `.date` array, 1-D unless a shape is given.
    static func dates(_ seconds: [Double], _ shape: [Int]? = nil) -> NDArray {
        NDArray(shape: shape ?? [seconds.count], storage: .date(seconds))
    }
}

/// Check that two arrays have the same dtype, the same shape and the same values.
///
/// Unlike `==`, two `NaN` agree here, and 0.0 differs from -0.0.
func assertSame(
    _ result: @autoclosure () throws -> NDArray, _ expected: NDArray, _ message: String = "",
    file: StaticString = #filePath, line: UInt = #line
) {
    XCTAssertEqual(
        try text(of: result()), text(of: expected), message, file: file, line: line)
}

/// Everything about an array, with all digits of its values.
private func text(of array: NDArray) -> String {
    // The sign of a NaN means nothing.
    "\(array.shape) \(array.storage)".replacingOccurrences(of: "-nan", with: "nan")
}
