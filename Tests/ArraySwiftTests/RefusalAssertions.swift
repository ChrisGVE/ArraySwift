//
//  RefusalAssertions.swift
//  ArraySwiftTests
//
//  Shared by the tests of what the library refuses. NumPy 2.5.5 decided every case:
//  the comment beside each one is the call that raises there.
//

import XCTest
@testable import ArraySwift

/// Check that `expression` throws exactly `expected`, with the same associated values.
func assertRefused<T>(
    _ expression: @autoclosure () throws -> T, _ expected: NDArrayError,
    _ message: String = "", file: StaticString = #filePath, line: UInt = #line
) {
    XCTAssertThrowsError(try expression(), message, file: file, line: line) { error in
        XCTAssertEqual(signature(error), signature(expected), message, file: file, line: line)
    }
}

/// Check that `expression` throws the case `invalidArgument` from `operation`, whatever
/// the reason says.
func assertInvalidArgument<T>(
    _ expression: @autoclosure () throws -> T, _ operation: String,
    _ message: String = "", file: StaticString = #filePath, line: UInt = #line
) {
    XCTAssertThrowsError(try expression(), message, file: file, line: line) { error in
        guard case NDArrayError.invalidArgument(operation, let reason) = error else {
            return XCTFail("\(error) \(message)", file: file, line: line)
        }
        XCTAssertFalse(reason.isEmpty, message, file: file, line: line)
    }
}

/// The case of an error and its associated values, as text.
private func signature(_ error: Error) -> String {
    guard let payload = Mirror(reflecting: error).children.first else { return "\(error)" }
    return "\(payload.label ?? ""): \(payload.value)"
}

/// One array of the given shape per dtype, with zeros for elements.
func zerosOfEveryDtype(_ shape: [Int]) throws -> [NDArray] {
    try ArrayDType.allCases.map { try NDArray.zeros(shape, dtype: $0) }
}
