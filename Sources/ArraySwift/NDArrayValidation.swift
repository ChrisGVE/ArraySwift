//
//  NDArrayValidation.swift
//  ArraySwift
//
//  Checks of what a caller supplies. Every public function refuses a mistake by
//  throwing an NDArrayError from here, before it touches any element. Code that runs
//  after these checks uses unchecked paths such as NDArray(shape:storage:).
//

import Foundation

// MARK: - Shapes

extension NDArray {

  /// The largest number of elements whose size in bytes still fits in an `Int`.
  private static let largestElementCount = Int.max / MemoryLayout<Double>.stride

  /// Results with more elements than this are checked against the available address space.
  private static let largeElementCount = 1 << 27

  /// The number of elements in an array of the given shape.
  ///
  /// Lengths of 0 do not hide the other ones: as in NumPy, `[0, 1 << 62, 1 << 62]` is not
  /// a valid shape. No product of lengths of a valid shape can therefore overflow, and
  /// strides and flat indices need no checks of their own.
  ///
  /// - Returns: The count, or `nil` if a length is negative or the array would be too large.
  internal static func elementCount(of shape: [Int]) -> Int? {
    var product = 1
    var isEmpty = false
    for length in shape {
      if length == 0 {
        isEmpty = true
        continue
      }
      let (next, overflow) = product.multipliedReportingOverflow(by: length)
      guard length > 0, !overflow, next <= largestElementCount else { return nil }
      product = next
    }
    return isEmpty ? 0 : product
  }

  /// The number of elements in a result of the given shape, which `operation` is about
  /// to allocate.
  ///
  /// - Throws: `NDArrayError.invalidArgument` if a length is negative or the array is too
  ///   large to allocate.
  @discardableResult
  internal static func checkedElementCount(
    of shape: [Int], operation: String
  ) throws -> Int {
    if let negative = shape.first(where: { $0 < 0 }) {
      throw NDArrayError.invalidArgument(
        operation: operation, reason: "negative length \(negative) in shape \(shape)")
    }
    guard let count = elementCount(of: shape), canAllocate(count) else {
      throw NDArrayError.invalidArgument(
        operation: operation, reason: "an array of shape \(shape) is too large")
    }
    return count
  }

  /// Whether the system would hand out a buffer for `count` elements.
  ///
  /// Swift stops the program when an allocation fails, so a very large one is tried
  /// first. Reserving addresses costs microseconds and uses no memory.
  private static func canAllocate(_ count: Int) -> Bool {
    guard count > largeElementCount else { return true }
    let byteCount = count * MemoryLayout<Double>.stride
    let block = mmap(nil, byteCount, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)
    guard let block, block != MAP_FAILED else { return false }
    munmap(block, byteCount)
    return true
  }

  /// Check that `shape` describes exactly `count` elements supplied by the caller.
  ///
  /// - Throws: `NDArrayError.invalidShape` if it does not.
  internal static func requireShape(_ shape: [Int], holds count: Int) throws {
    guard elementCount(of: shape) == count else {
      throw NDArrayError.invalidShape(shape: shape, dataCount: count)
    }
  }
}

// MARK: - Dtypes

extension NDArray {

  /// Check that the array has none of the dtypes for which `operation` has no meaning.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if it has one of them.
  internal func refuse(_ dtypes: ArrayDType..., operation: String) throws {
    guard !dtypes.contains(dtype) else {
      throw NDArrayError.unsupportedDtype(operation: operation, dtype: dtype)
    }
  }

  /// Check that two arrays either both hold dates, or neither does.
  ///
  /// - Throws: `NDArrayError.dtypeMismatch` if only one of them does.
  internal func requireDatesOnlyWithDates(_ other: NDArray, operation: String) throws {
    guard (dtype == .date) == (other.dtype == .date) else {
      throw NDArrayError.dtypeMismatch(operation: operation, lhs: dtype, rhs: other.dtype)
    }
  }
}

// MARK: - Dimensions and Positions

extension NDArray {

  /// Check that the array has the number of dimensions that `operation` needs.
  ///
  /// - Throws: `NDArrayError.invalidArgument` if it has not.
  internal func requireDimensions(_ count: Int, operation: String) throws {
    guard ndim == count else {
      throw NDArrayError.invalidArgument(
        operation: operation, reason: "needs a \(count)-D array, not one of shape \(shape)")
    }
  }

  /// The flat index of an element of a 2-D array. Both indices may be negative.
  internal func position(_ row: Int, _ col: Int) throws -> Int {
    try requireDimensions(2, operation: "[row, column]")
    let r = try normalizeIndex(row, size: shape[0])
    return try r * shape[1] + normalizeIndex(col, size: shape[1])
  }

  /// The flat index of an element of a 3-D array. The indices may be negative.
  internal func position(_ d0: Int, _ d1: Int, _ d2: Int) throws -> Int {
    try requireDimensions(3, operation: "[d0, d1, d2]")
    let i0 = try normalizeIndex(d0, size: shape[0])
    let i1 = try normalizeIndex(d1, size: shape[1])
    return try (i0 * shape[1] + i1) * shape[2] + normalizeIndex(d2, size: shape[2])
  }

  /// The flat index of the element at `indices`, one per dimension. They may be negative.
  internal func position(_ indices: [Int]) throws -> Int {
    guard indices.count == ndim else {
      throw NDArrayError.invalidArgument(
        operation: "[indices]",
        reason: "\(indices.count) indices for an array of shape \(shape)")
    }
    var position = 0
    for d in 0..<indices.count {
      position = try position * shape[d] + normalizeIndex(indices[d], size: shape[d])
    }
    return position
  }

  /// A bound of a Python slice of `count` elements as a position in `0...count`.
  ///
  /// A negative bound counts from the end, and one past either end stops there.
  internal static func sliceBound(_ bound: Int, count: Int) -> Int {
    Swift.max(0, Swift.min(bound < 0 ? bound + count : bound, count))
  }

  /// The positions of a Python slice of `count` elements, none if it ends before it starts.
  internal static func slice(_ range: Range<Int>, count: Int) -> Range<Int> {
    let start = sliceBound(range.lowerBound, count: count)
    return start..<Swift.max(start, sliceBound(range.upperBound, count: count))
  }
}

/// Run `body` for a subscript that cannot throw, and stop the program if it throws.
internal func trapping<T>(_ body: () throws -> T) -> T {
  do {
    return try body()
  } catch {
    preconditionFailure("\(error)")
  }
}

// MARK: - Conversions

extension Int64 {

  /// The whole number a cast to `.int64` gives, truncated toward zero.
  ///
  /// `NaN` and values out of range give `Int64.min`. NumPy only warns about them and
  /// returns whatever the processor gives, which is this value on x86-64.
  internal init(casting value: Double) {
    self = Int64(exactly: value.rounded(.towardZero)) ?? .min
  }
}
