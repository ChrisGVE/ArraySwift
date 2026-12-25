//
//  NDArrayDType.swift
//  ArraySwift
//
//  Multi-dtype support: int64/bool arithmetic, date operations,
//  dtype-aware binary promotion, and dtype-specific reductions.
//

import Foundation

// MARK: - Dtype-aware binary arithmetic helpers

extension NDArray {

  // MARK: - Int64 element-wise operations

  /// The elements of an `.int64` or `.bool` array as whole numbers, in storage order.
  internal var wholeNumbers: [Int64] {
    switch storage {
    case .int64(let d): return d
    case .bool(let d): return d.map { Int64($0) }
    default: preconditionFailure("wholeNumbers requires an int64 or bool array")
    }
  }

  /// Apply an arithmetic operation to two `.int64` or `.bool` arrays, with broadcasting.
  ///
  /// Results that do not fit in an `Int64` wrap, as in NumPy. Division gives `.float64`.
  internal static func int64Arithmetic(
    _ operation: ArithmeticOperation, _ a: NDArray, _ b: NDArray
  ) throws -> NDArray {
    switch operation {
    case .add: return try broadcastWholeNumbers(a, b) { $0 &+ $1 }
    case .subtract: return try broadcastWholeNumbers(a, b) { $0 &- $1 }
    case .multiply: return try broadcastWholeNumbers(a, b) { $0 &* $1 }
    case .divide: return try broadcastArithmetic(operation, a, b)
    }
  }

  // MARK: - Bool element-wise operations

  /// Apply an arithmetic operation to two `.bool` arrays, with broadcasting.
  ///
  /// As in NumPy, a sum is true if either operand is, a product if both are, and there is
  /// no difference. A quotient is `.float64`.
  internal static func boolArithmetic(
    _ operation: ArithmeticOperation, _ a: NDArray, _ b: NDArray
  ) throws -> NDArray {
    guard case .bool(let da) = a.storage, case .bool(let db) = b.storage else {
      preconditionFailure("boolArithmetic requires both arrays to be bool")
    }
    switch operation {
    case .add, .multiply:
      let plan = try BroadcastPlan(a.shape, b.shape)
      let result = operation == .add ? combine(da, db, plan, |) : combine(da, db, plan, &)
      return NDArray(shape: plan.shape, storage: .bool(result))
    case .subtract:
      throw NDArrayError.unsupportedDtype(operation: operation.rawValue, dtype: .bool)
    case .divide:
      return try broadcastArithmetic(operation, a, b)
    }
  }

  // An element is true if it is not zero, which includes `NaN`. A complex number is true if
  // either part is not zero.

  /// Whether both elements are true. Equivalent to NumPy's `numpy.logical_and`.
  ///
  /// - Returns: A `.bool` array of the broadcast shape.
  /// - Throws: `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func logicalAnd(_ other: NDArray) throws -> NDArray {
    try logical(other, &)
  }

  /// Whether at least one element is true. Equivalent to NumPy's `numpy.logical_or`.
  ///
  /// - Returns: A `.bool` array of the broadcast shape.
  /// - Throws: `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func logicalOr(_ other: NDArray) throws -> NDArray {
    try logical(other, |)
  }

  /// Whether exactly one element is true. Equivalent to NumPy's `numpy.logical_xor`.
  ///
  /// - Returns: A `.bool` array of the broadcast shape.
  /// - Throws: `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func logicalXor(_ other: NDArray) throws -> NDArray {
    try logical(other, ^)
  }

  /// Combine the truth values of two arrays, which are 1 or 0, with broadcasting.
  @inline(__always)
  private func logical(
    _ other: NDArray, _ operation: (UInt8, UInt8) -> UInt8
  ) throws -> NDArray {
    let plan = try BroadcastPlan(shape, other.shape)
    let result: [UInt8]
    switch ArrayDType.higher(dtype, other.dtype) {
    case .complex128, .bool:
      result = combine(truthValues, other.truthValues, plan, operation)
    case .float64, .int64, .date:
      result = combine(real, other.real, plan) {
        operation($0 != 0 ? 1 : 0, $1 != 0 ? 1 : 0)
      }
    }
    return NDArray(shape: plan.shape, storage: .bool(result))
  }

  /// 1 for each element that is not zero and 0 for the others, in storage order. See
  /// ``isNonZero(at:)``.
  internal var truthValues: [UInt8] {
    switch storage {
    case .float64(let d), .date(let d): return d.map { $0 != 0 ? 1 : 0 }
    case .int64(let d): return d.map { $0 != 0 ? 1 : 0 }
    case .bool(let d): return d
    case .complex128(let re, let im): return zip(re, im).map { $0 != 0 || $1 != 0 ? 1 : 0 }
    }
  }

  /// Whether each element is zero. Equivalent to NumPy's `numpy.logical_not`.
  ///
  /// - Returns: A `.bool` array of the same shape.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func logicalNot() throws -> NDArray {
    try refuse(.date, operation: "logicalNot")
    return NDArray(shape: shape, storage: .bool(truthValues.map { 1 - $0 }))
  }

  // MARK: - Bool special-value checks

  /// Whether each element is `NaN`. Equivalent to NumPy's `numpy.isnan`.
  ///
  /// A complex number is if either part is.
  ///
  /// - Returns: A `.bool` array of the same shape.
  public func isnan() -> NDArray {
    test { $0.isNaN || $1.isNaN }
  }

  /// Whether each element is infinite. Equivalent to NumPy's `numpy.isinf`.
  ///
  /// A complex number is if either part is, also if the other one is `NaN`.
  ///
  /// - Returns: A `.bool` array of the same shape.
  public func isinf() -> NDArray {
    test { $0.isInfinite || $1.isInfinite }
  }

  /// Whether each element is neither infinite nor `NaN`. Equivalent to NumPy's
  /// `numpy.isfinite`.
  ///
  /// A complex number is if both parts are.
  ///
  /// - Returns: A `.bool` array of the same shape.
  public func isfinite() -> NDArray {
    test { $0.isFinite && $1.isFinite }
  }

  /// Test the real and the imaginary part of each element. The latter is 0 if there is none.
  @inline(__always)
  private func test(_ predicate: (Double, Double) -> Bool) -> NDArray {
    let result: [UInt8]
    if case .complex128(let re, let im) = storage {
      result = zip(re, im).map { predicate($0, $1) ? 1 : 0 }
    } else {
      result = real.map { predicate($0, 0) ? 1 : 0 }
    }
    return NDArray(shape: shape, storage: .bool(result))
  }

  /// Element-wise check for positive infinity.
  ///
  /// Returns a `.bool` NDArray with 1 where +inf, 0 otherwise.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array is complex or holds dates.
  public func isposinf() throws -> NDArray {
    try refuse(.complex128, .date, operation: "isposinf")
    let result: [UInt8] = real.map { ($0.isInfinite && $0 > 0) ? 1 : 0 }
    return NDArray(shape: shape, storage: .bool(result))
  }

  /// Element-wise check for negative infinity.
  ///
  /// Returns a `.bool` NDArray with 1 where -inf, 0 otherwise.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array is complex or holds dates.
  public func isneginf() throws -> NDArray {
    try refuse(.complex128, .date, operation: "isneginf")
    let result: [UInt8] = real.map { ($0.isInfinite && $0 < 0) ? 1 : 0 }
    return NDArray(shape: shape, storage: .bool(result))
  }

  // MARK: - Date operations

  /// Add a fixed time interval (in seconds) to each date element.
  ///
  /// - Parameter seconds: The number of seconds to add.
  /// - Returns: A new `.date` NDArray with the shifted values.
  /// - Throws: `NDArrayError.unsupportedDtype` if `self` is not `.date`.
  public func addInterval(_ seconds: Double) throws -> NDArray {
    guard case .date(let d) = storage else {
      throw NDArrayError.unsupportedDtype(operation: "addInterval", dtype: dtype)
    }
    return NDArray(shape: shape, storage: .date(d.map { $0 + seconds }))
  }

  /// Subtract another date array element-wise, returning durations in seconds.
  ///
  /// - Parameter other: Another `.date` array with the same shape.
  /// - Returns: A `.float64` NDArray of differences (seconds).
  /// - Throws: `NDArrayError.unsupportedDtype` if this array is not `.date`;
  ///   `NDArrayError.dtypeMismatch` if `other` is not; `NDArrayError.shapeMismatch` if the
  ///   shapes differ.
  public func subtractDates(_ other: NDArray) throws -> NDArray {
    guard case .date(let da) = storage else {
      throw NDArrayError.unsupportedDtype(operation: "subtractDates", dtype: dtype)
    }
    guard case .date(let db) = other.storage else {
      throw NDArrayError.dtypeMismatch(operation: "subtractDates", lhs: dtype, rhs: other.dtype)
    }
    guard shape == other.shape else {
      throw NDArrayError.shapeMismatch(operation: "subtractDates", shapes: [shape, other.shape])
    }
    let result = zip(da, db).map { $0 - $1 }
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Add another array element-wise, with dtype promotion.
  ///
  /// Unlike ``add(_:)-(NDArray)``, which moves dates by a number of seconds in an integer
  /// array, this function accepts no dates at all.
  ///
  /// - Parameter other: Array to add.
  /// - Returns: A new NDArray with the promoted dtype.
  /// - Throws: `NDArrayError.dtypeMismatch` if either array holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func addArray(_ other: NDArray) throws -> NDArray {
    if dtype == .date || other.dtype == .date {
      throw NDArrayError.dtypeMismatch(operation: "addArray", lhs: dtype, rhs: other.dtype)
    }
    return try add(other)
  }
}

// MARK: - Reductions producing int64

extension NDArray {

  /// Return the flat index of the maximum element as a scalar-shaped int64 NDArray.
  ///
  /// This is the array-returning complement of ``argmax()``.
  /// Equivalent to `numpy.argmax` when applied without an axis.
  ///
  /// - Returns: A shape-[1] `.int64` NDArray containing the index.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func argmaxArray() throws -> NDArray {
    let idx = try argmax()
    return NDArray(shape: [1], storage: .int64([Int64(idx)]))
  }

  /// Return the flat index of the minimum element as a scalar-shaped int64 NDArray.
  ///
  /// This is the array-returning complement of ``argmin()``.
  /// Equivalent to `numpy.argmin` when applied without an axis.
  ///
  /// - Returns: A shape-[1] `.int64` NDArray containing the index.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func argminArray() throws -> NDArray {
    let idx = try argmin()
    return NDArray(shape: [1], storage: .int64([Int64(idx)]))
  }

  /// Return the indices that would sort this array (ascending) as an int64 NDArray.
  ///
  /// Equivalent to NumPy's `numpy.argsort` applied to a flattened array.
  /// Uses a stable sort so equal elements retain their original order.
  ///
  /// - Returns: A 1-D `.int64` NDArray of indices.
  public func argsort() -> NDArray {
    let realVals = real
    let indices = (0..<size).sorted { realVals[$0] < realVals[$1] }
    return NDArray(shape: [size], storage: .int64(indices.map { Int64($0) }))
  }
}

