//
//  NDArrayCumulative.swift
//  ArraySwift
//
//  Functions that keep a running total along an axis, and their opposite, the differences
//  between neighbours.
//

import Foundation

extension NDArray {

  // MARK: - Cumulative Operations

  /// Cumulative sum of the flattened array. Equivalent to NumPy's `numpy.cumsum`.
  ///
  /// Use ``cumsum(axis:)`` to keep the shape.
  ///
  /// - Returns: A 1-D array of running sums: `.int64` for `.int64` and `.bool` arrays, where a
  ///   sum that does not fit wraps, and of the dtype of this array otherwise.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func cumsum() throws -> NDArray {
    try flatten().cumsum(axis: 0)
  }

  /// Cumulative product of the flattened array. Equivalent to NumPy's `numpy.cumprod`.
  ///
  /// Use ``cumprod(axis:)`` to keep the shape.
  ///
  /// - Returns: A 1-D array of running products: `.int64` for `.int64` and `.bool` arrays,
  ///   where a product that does not fit wraps, and of the dtype of this array otherwise.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func cumprod() throws -> NDArray {
    try flatten().cumprod(axis: 0)
  }

  /// Cumulative sum along an axis. Equivalent to NumPy's `numpy.cumsum(axis:)`.
  ///
  /// Each element along `axis` is replaced by the running sum up to that position.
  ///
  /// - Parameter axis: Axis along which to accumulate. Supports negative indexing.
  /// - Returns: An array of the same shape, with the dtype of ``cumsum()``. A single number
  ///   gives shape `[1]`, as in NumPy.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.unsupportedDtype` if the array holds dates.
  public func cumsum(axis: Int) throws -> NDArray {
    try refuse(.date, operation: "cumsum")
    guard ndim > 0 else { return try flatten().cumsum(axis: axis) }
    let axis = try normalizeAxis(axis)
    switch storage {
    case .float64(let d), .date(let d):
      return NDArray(shape: shape, storage: .float64(accumulate(d, axis: axis, +)))
    case .int64, .bool:
      return NDArray(shape: shape, storage: .int64(accumulate(wholeNumbers, axis: axis, &+)))
    case .complex128(let re, let im):
      return NDArray(
        shape: shape,
        storage: .complex128(
          real: accumulate(re, axis: axis, +), imag: accumulate(im, axis: axis, +)))
    }
  }

  /// Cumulative product along an axis. Equivalent to NumPy's `numpy.cumprod(axis:)`.
  ///
  /// Each element along `axis` is replaced by the running product up to that position.
  ///
  /// - Parameter axis: Axis along which to accumulate. Supports negative indexing.
  /// - Returns: An array of the same shape, with the dtype of ``cumprod()``. A single number
  ///   gives shape `[1]`, as in NumPy.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.unsupportedDtype` if the array holds dates.
  public func cumprod(axis: Int) throws -> NDArray {
    try refuse(.date, operation: "cumprod")
    guard ndim > 0 else { return try flatten().cumprod(axis: axis) }
    let axis = try normalizeAxis(axis)
    switch storage {
    case .float64(let d), .date(let d):
      return NDArray(shape: shape, storage: .float64(accumulate(d, axis: axis, *)))
    case .int64, .bool:
      return NDArray(shape: shape, storage: .int64(accumulate(wholeNumbers, axis: axis, &*)))
    case .complex128(var re, var im):
      forEachAccumulationStep(axis: axis) { i, previous in
        (re[i], im[i]) = complexProduct((re[previous], im[previous]), (re[i], im[i]))
      }
      return NDArray(shape: shape, storage: .complex128(real: re, imag: im))
    }
  }

  /// Combine every element with the total of those before it along `axis`.
  @inline(__always)
  private func accumulate<Element>(
    _ values: [Element], axis: Int, _ combine: (Element, Element) -> Element
  ) -> [Element] {
    guard strides[axis] == 1 else {
      var totals = values
      forEachAccumulationStep(axis: axis) { i, previous in
        totals[i] = combine(totals[previous], totals[i])
      }
      return totals
    }
    // Neighbours follow each other here. Keeping the total in a variable is twice as fast as
    // reading it back from the array, and a new buffer saves a copy of the values.
    return [Element](unsafeUninitializedCapacity: size) { totals, initialized in
      for start in stride(from: 0, to: size, by: Swift.max(shape[axis], 1)) {
        var total = values[start]
        totals.initializeElement(at: start, to: total)
        for i in (start + 1)..<(start + shape[axis]) {
          total = combine(total, values[i])
          totals.initializeElement(at: i, to: total)
        }
      }
      initialized = size
    }
  }

  /// Visit every element that has a predecessor along `axis`, in memory order.
  ///
  /// The predecessor is always visited first, so a body that folds it into the
  /// element computes a running total in a single pass over the array.
  ///
  /// - Parameters:
  ///   - axis: Axis to walk along (already normalised).
  ///   - body: Receives the flat index of the element and of its predecessor.
  @inline(__always)
  private func forEachAccumulationStep(axis: Int, _ body: (Int, Int) -> Void) {
    guard size > 0 else { return }
    let step = strides[axis]
    let block = step * shape[axis]
    for start in stride(from: 0, to: size, by: block) {
      for i in (start + step)..<(start + block) { body(i, i - step) }
    }
  }

  // MARK: - Differences

  /// Differences between neighbours along an axis. Equivalent to NumPy's `numpy.diff(axis:)`.
  ///
  /// ```swift
  /// let a = try NDArray(shape: [4], int64Data: [1, 2, 4, 7])
  /// try a.diff(axis: 0)        // [1, 2, 3], .int64
  /// try a.diff(n: 2, axis: 0)  // [1, 1], the differences of the differences
  /// ```
  ///
  /// - Parameters:
  ///   - n: How many times to take the differences (default 1).
  ///   - axis: Axis along which to compute differences. Supports negative indexing.
  /// - Returns: An array whose `axis` dimension is `shape[axis] - n`, or 0 if that is negative.
  ///   For `n = 0` this is the array itself. It has the dtype of this array, except that
  ///   dates differ by a number of seconds, which is `.float64`. An `.int64` difference that
  ///   does not fit wraps, and one of `.bool` elements is true where they are not equal.
  /// - Throws: `NDArrayError.invalidArgument` if `n` is negative, or if the array has no
  ///   dimensions; `NDArrayError.invalidAxis` if there is no such axis.
  public func diff(n: Int = 1, axis: Int) throws -> NDArray {
    guard n >= 0 else {
      throw NDArrayError.invalidArgument(
        operation: "diff", reason: "the order must not be negative, but is \(n)")
    }
    if n == 0 { return self }
    guard ndim > 0 else {
      throw NDArrayError.invalidArgument(
        operation: "diff", reason: "a single number has no neighbours")
    }
    let axis = try normalizeAxis(axis)
    var result = dtype == .date ? toFloat64() : self
    // Without elements, only the shape is left to compute, however large `n` is.
    guard size > 0, shape[axis] > n else {
      var emptyShape = shape
      emptyShape[axis] = Swift.max(0, shape[axis] - n)
      return result.gatherElements(at: [], shape: emptyShape)
    }
    for _ in 0..<n { result = result.neighbourDifferences(axis: axis) }
    return result
  }

  /// Differences between neighbours of the flattened array. Equivalent to NumPy's
  /// `numpy.diff` for a 1-D array.
  ///
  /// For `n = 1` this computes `a[1:] - a[:-1]`; for `n = 2` the operation is applied twice,
  /// etc.
  ///
  /// - Parameter n: How many times to take the differences (default `1`).
  /// - Returns: A 1-D array of length `max(0, size - n)`, with the dtype of
  ///   ``diff(n:axis:)``. For `n = 0` this is the flattened array.
  /// - Throws: `NDArrayError.invalidArgument` if `n` is negative, or if the array has no
  ///   dimensions.
  public func diff(n: Int = 1) throws -> NDArray {
    try (ndim == 0 ? self : flatten()).diff(n: n, axis: 0)
  }

  /// Subtract from every element its predecessor along `axis`, which must have length 1 or
  /// more.
  private func neighbourDifferences(axis: Int) -> NDArray {
    var shorter = shape
    shorter[axis] -= 1
    let step = strides[axis]
    let block = step * shape[axis]

    @inline(__always)
    func differences<Element>(
      _ values: [Element], _ subtract: (Element, Element) -> Element
    ) -> [Element] {
      [Element](unsafeUninitializedCapacity: size - size / shape[axis]) { result, initialized in
        for start in stride(from: 0, to: size, by: block) {
          guard let run = result.baseAddress.map({ $0 + initialized }) else { return }
          for i in 0..<(block - step) {
            (run + i).initialize(to: subtract(values[start + i + step], values[start + i]))
          }
          initialized += block - step
        }
      }
    }

    switch storage {
    case .float64(let d), .date(let d):
      return NDArray(shape: shorter, storage: .float64(differences(d, -)))
    case .int64(let d):
      return NDArray(shape: shorter, storage: .int64(differences(d, &-)))
    case .bool(let d):
      return NDArray(shape: shorter, storage: .bool(differences(d, ^)))
    case .complex128(let re, let im):
      return NDArray(
        shape: shorter,
        storage: .complex128(real: differences(re, -), imag: differences(im, -)))
    }
  }
}
