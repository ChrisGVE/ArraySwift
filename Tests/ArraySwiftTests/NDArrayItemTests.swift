//
//  NDArrayItemTests.swift
//  ArraySwiftTests
//
//  Tests for reading one element as a Swift number. NumPy 2.5.5 gives the value, or raises,
//  for the call beside each one.
//

import XCTest
@testable import ArraySwift

final class NDArrayItemTests: XCTestCase {

    func testTheOnlyElementNeedsNoIndex() throws {
        // np.array(5.).item(), np.array([5.]).item(), np.array([[5.]]).item()
        for shape in [[], [1], [1, 1]] {
            XCTAssertEqual(try NDArray.reals([5], shape).item(), 5)
            XCTAssertEqual(try NDArray.reals([5], shape).item(0), 5)
            XCTAssertEqual(try NDArray.reals([5], shape).item(-1), 5)
            XCTAssertEqual(try NDArray.ints([5], shape).int64Item(), 5)
            XCTAssertEqual(try NDArray.complexes([5], [2], shape).complexItem().imag, 2)
        }
        // np.array([[1, 2], [3, 4]]).item(), np.array([]).item()
        for a in [NDArray.reals([1, 2, 3, 4], [2, 2]), .reals([])] {
            assertInvalidArgument(try a.item(), "item")
            assertInvalidArgument(try a.int64Item(), "int64Item")
            assertInvalidArgument(try a.complexItem(), "complexItem")
        }
    }

    func testIndices() throws {
        let a = NDArray.reals([1, 2, 3, 4], [2, 2])
        // a.item(3), a.item(-1), a.item(1, -2)
        XCTAssertEqual(try [a.item(3), a.item(-1), a.item(1, -2)], [4, 4, 3])
        // a.item(4), a.item(-5), a.item(0, 2), a.item(-3, 0), a.item(0, 0, 0)
        assertRefused(try a.item(4), .indexOutOfBounds(index: 4, size: 4))
        assertRefused(try a.item(-5), .indexOutOfBounds(index: -5, size: 4))
        assertRefused(try a.item(0, 2), .indexOutOfBounds(index: 2, size: 2))
        assertRefused(try a.item(-3, 0), .indexOutOfBounds(index: -3, size: 2))
        assertInvalidArgument(try a.item(0, 0, 0), "item")
        // np.array([5.]).item(0, 0), np.array([]).item(0)
        assertInvalidArgument(try NDArray.reals([5]).item(0, 0), "item")
        assertRefused(try NDArray.reals([]).item(0), .indexOutOfBounds(index: 0, size: 0))
        // np.arange(8).reshape(2, 2, 2).item(1, 0, 1)
        XCTAssertEqual(try NDArray.ints(Array(0..<8), [2, 2, 2]).int64Item(1, 0, 1), 5)
    }

    func testValuesOfEveryDtype() throws {
        // np.array([2**63 - 1]).item()
        XCTAssertEqual(try NDArray.ints([.max]).int64Item(), .max)
        XCTAssertEqual(try NDArray.ints([.max]).item(), 9.223372036854775807e18)
        XCTAssertEqual(try NDArray.bools([0, 1]).int64Item(1), 1)
        XCTAssertEqual(try NDArray.bools([0, 1]).item(1), 1)
        XCTAssertEqual(try NDArray.dates([5]).item(), 5)
        // np.array([[1 + 2j, 3 - 1j]]).item(0, 1)
        let z = try NDArray.complexes([1, 3], [2, -1], [1, 2]).complexItem(0, 1)
        XCTAssertEqual([z.real, z.imag], [3, -1])
        let real = try NDArray.ints([7]).complexItem()
        XCTAssertEqual([real.real, real.imag], [7, 0])
    }

    /// A reader refuses a dtype whose values it could only return in part.
    func testReadersRefuseDtypesTheyCannotHold() {
        assertRefused(
            try NDArray.complexes([1], [0]).item(),
            .unsupportedDtype(operation: "item", dtype: .complex128))
        for a in [NDArray.reals([1]), .complexes([1], [0]), .dates([1])] {
            assertRefused(
                try a.int64Item(), .unsupportedDtype(operation: "int64Item", dtype: a.dtype))
        }
    }
}
