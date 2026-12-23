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
