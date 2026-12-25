//
//  NDArrayOrder.swift
//  ArraySwift
//
//  Functions that depend on the order of the elements: the smallest and the largest one, and
//  their positions. The ones that sort all elements are in NDArraySorting.swift.
//
//  Complex numbers are ordered by their real parts, and by their imaginary parts if those
//  are equal. NaN sorts last, and is the smallest and the largest of any values it is among.
//

import Accelerate
import Foundation

// MARK: - Smallest and Largest

/// Which end of the order a search looks for.
private enum Extreme {
  case smallest, largest
}

extension AxisSlices {

  /// Search each slice for its smallest or largest element, or its first `NaN`. The slices
  /// must not be empty.
  ///
  /// - Parameters:
  ///   - element: The element at a flat index.
  ///   - isBefore: Whether the first of two elements is the smaller one. Neither is `NaN`.
  ///   - result: Receives the first such element of a slice, and its position in the slice.
  @inline(__always)
  fileprivate func search<Element, Value>(
    for extreme: Extreme, _ element: (Int) -> Element, isNaN: (Element) -> Bool,
    isBefore: (Element, Element) -> Bool, _ result: (Element, _ position: Int) -> Value
  ) -> [Value] {
    @inline(__always)
    func search(_ isBetter: (Element, Element) -> Bool) -> [Value] {
      map { first in
        var best = element(first)
        var position = 0
        if isNaN(best) { return result(best, position) }
        for i in 1..<count {
          let candidate = element(index(i, from: first))
          if isNaN(candidate) { return result(candidate, i) }
          if isBetter(candidate, best) {
            best = candidate
            position = i
          }
        }
        return result(best, position)
      }
    }
    switch extreme {
    case .smallest: return search { isBefore($0, $1) }
    case .largest: return search { isBefore($1, $0) }
    }
  }
}

extension NDArray {

  /// The smallest of all elements. Equivalent to NumPy's `numpy.min`.
  ///
  /// ```swift
  /// let lowest = try a.min().item()  // as a Double
  /// ```
  ///
  /// - Returns: An array without dimensions that holds the smallest element, or the first
  ///   `NaN` if there is one. It has the dtype of this array.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func min() throws -> NDArray {
    try extreme(.smallest, of: AxisSlices(whole: self), operation: "min")
  }

  /// The smallest elements along `axis`. Equivalent to NumPy's `numpy.min(axis:)`.
  ///
  /// A slice that contains `NaN` gives `NaN`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An array of the same dtype, without `axis`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.insufficientSize` if it has length 0;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func min(axis: Int) throws -> NDArray {
    let slices = try AxisSlices(of: self, along: axis, operation: "min(axis:)")
    return try extreme(.smallest, of: slices, operation: "min")
  }

  /// The largest of all elements. Equivalent to NumPy's `numpy.max`.
  ///
  /// ```swift
  /// let highest = try a.max().item()  // as a Double
  /// ```
  ///
  /// - Returns: An array without dimensions that holds the largest element, or the first
  ///   `NaN` if there is one. It has the dtype of this array.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func max() throws -> NDArray {
    try extreme(.largest, of: AxisSlices(whole: self), operation: "max")
  }

  /// The largest elements along `axis`. Equivalent to NumPy's `numpy.max(axis:)`.
  ///
  /// A slice that contains `NaN` gives `NaN`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An array of the same dtype, without `axis`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.insufficientSize` if it has length 0;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func max(axis: Int) throws -> NDArray {
    let slices = try AxisSlices(of: self, along: axis, operation: "max(axis:)")
    return try extreme(.largest, of: slices, operation: "max")
  }

  /// The largest element minus the smallest one. Equivalent to NumPy's `numpy.ptp`, which
  /// stands for "peak to peak".
  ///
  /// ```swift
  /// let range = try a.ptp().item()  // as a Double
  /// ```
  ///
  /// - Returns: An array without dimensions, with the dtype of this array. Dates differ by a
  ///   number of seconds, which is `.float64`. An `.int64` difference that does not fit wraps.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array is `.bool`;
  ///   `NDArrayError.insufficientSize` if the array is empty.
  public func ptp() throws -> NDArray {
    try refuse(.bool, operation: "ptp")
    return try range(of: AxisSlices(whole: self))
  }

  /// The largest element minus the smallest one along `axis`. Equivalent to NumPy's
  /// `numpy.ptp(axis:)`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An array without `axis`, with the dtype of ``ptp()``.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.insufficientSize` if it has length 0; `NDArrayError.unsupportedDtype` if
  ///   the array is `.bool`; `NDArrayError.invalidArgument` if the result would be too large.
  public func ptp(axis: Int) throws -> NDArray {
    try refuse(.bool, operation: "ptp")
    return try range(of: AxisSlices(of: self, along: axis, operation: "ptp(axis:)"))
  }

  /// The largest element of each slice minus the smallest one.
  private func range(of slices: AxisSlices) throws -> NDArray {
    try extreme(.largest, of: slices, operation: "ptp")
      - extreme(.smallest, of: slices, operation: "ptp")
  }

  /// The smallest or the largest element of each slice, or its first `NaN`.
  private func extreme(
    _ extreme: Extreme, of slices: AxisSlices, operation: String
  ) throws -> NDArray {
    try requireElements(slices.count, operation: operation)
    let result: ArrayStorage
    switch storage {
    case .float64(let d):
      result = .float64(NDArray.extremes(extreme, of: slices, in: d))
    case .date(let d):
      result = .date(NDArray.extremes(extreme, of: slices, in: d))
    case .int64(let d):
      result = .int64(
        slices.search(for: extreme, { d[$0] }, isNaN: { _ in false }, isBefore: <) { best, _ in
          best
        })
    case .bool(let d):
      result = .bool(
        slices.search(for: extreme, { d[$0] }, isNaN: { _ in false }, isBefore: <) { best, _ in
          best
        })
    case .complex128(let re, let im):
      let elements = slices.search(
        for: extreme, { (re: re[$0], im: im[$0]) }, isNaN: { $0.re.isNaN || $0.im.isNaN },
        isBefore: precedes
      ) { best, _ in best }
      result = .complex128(real: elements.map { $0.re }, imag: elements.map { $0.im })
    }
    return NDArray(shape: slices.shape, storage: result)
  }

  /// The smallest or the largest of the `values` in each slice, or `NaN` if there is one.
  private static func extremes(
    _ extreme: Extreme, of slices: AxisSlices, in values: [Double]
  ) -> [Double] {
    if slices.isSingleRun { return [vectorExtreme(extreme, of: values)] }
    return slices.search(for: extreme, { values[$0] }, isNaN: { $0.isNaN }, isBefore: <) {
      best, _ in best
    }
  }

  /// Check that there is something to choose the smallest or largest of.
  internal func requireElements(_ count: Int, operation: String) throws {
    guard count > 0 else {
      throw NDArrayError.insufficientSize(
        operation: operation, size: count, requirement: "size > 0")
    }
  }

  // MARK: - Positions of the Smallest and Largest

  /// Flat index of the smallest element. Equivalent to NumPy's `numpy.argmin`.
  ///
  /// - Returns: The zero-based flat index of the first of the smallest elements, or of the
  ///   first `NaN`.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func argmin() throws -> Int {
    try positions(of: .smallest, in: AxisSlices(whole: self), operation: "argmin")[0]
  }

  /// The positions of the smallest elements along `axis`. Equivalent to NumPy's
  /// `numpy.argmin(axis:)`.
  ///
  /// ```swift
  /// let a = try NDArray(shape: [2, 3], data: [3, 1, 2, 0, 5, 4])
  /// try a.argmin(axis: 1)  // [1, 0], one column for each row
  /// ```
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An `.int64` array without `axis`, with the zero-based position along `axis` of
  ///   the first of the smallest elements, or of the first `NaN`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.insufficientSize` if it has length 0;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func argmin(axis: Int) throws -> NDArray {
    try positions(of: .smallest, along: axis, operation: "argmin")
  }

  /// Flat index of the largest element. Equivalent to NumPy's `numpy.argmax`.
  ///
  /// - Returns: The zero-based flat index of the first of the largest elements, or of the
  ///   first `NaN`.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func argmax() throws -> Int {
    try positions(of: .largest, in: AxisSlices(whole: self), operation: "argmax")[0]
  }

  /// The positions of the largest elements along `axis`. Equivalent to NumPy's
  /// `numpy.argmax(axis:)`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An `.int64` array without `axis`, with the zero-based position along `axis` of
  ///   the first of the largest elements, or of the first `NaN`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.insufficientSize` if it has length 0;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func argmax(axis: Int) throws -> NDArray {
    try positions(of: .largest, along: axis, operation: "argmax")
  }

  /// ``argmin()`` as an array: an `.int64` one without dimensions.
  ///
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func argminArray() throws -> NDArray {
    NDArray(shape: [], storage: .int64([Int64(try argmin())]))
  }

  /// ``argmax()`` as an array: an `.int64` one without dimensions.
  ///
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func argmaxArray() throws -> NDArray {
    NDArray(shape: [], storage: .int64([Int64(try argmax())]))
  }

  /// The positions of the smallest or largest elements along `axis`, as an `.int64` array.
  private func positions(
    of extreme: Extreme, along axis: Int, operation: String
  ) throws -> NDArray {
    let slices = try AxisSlices(of: self, along: axis, operation: "\(operation)(axis:)")
    let positions = try positions(of: extreme, in: slices, operation: operation)
    return NDArray(shape: slices.shape, storage: .int64(positions.map { Int64($0) }))
  }

  /// The position in each slice of the first smallest or largest element, or of the first
  /// `NaN`.
  private func positions(
    of extreme: Extreme, in slices: AxisSlices, operation: String
  ) throws -> [Int] {
    try requireElements(slices.count, operation: operation)
    switch storage {
    case .float64(let d), .date(let d):
      if slices.isSingleRun { return [NDArray.vectorPosition(of: extreme, in: d)] }
      return slices.search(for: extreme, { d[$0] }, isNaN: { $0.isNaN }, isBefore: <) { $1 }
    case .int64(let d):
      return slices.search(for: extreme, { d[$0] }, isNaN: { _ in false }, isBefore: <) { $1 }
    case .bool(let d):
      return slices.search(for: extreme, { d[$0] }, isNaN: { _ in false }, isBefore: <) { $1 }
    case .complex128(let re, let im):
      return slices.search(
        for: extreme, { (re: re[$0], im: im[$0]) }, isNaN: { $0.re.isNaN || $0.im.isNaN },
        isBefore: precedes
      ) { $1 }
    }
  }

  // MARK: - vDSP Kernels

  // vDSP skips NaN, so these two look for it first.

  /// The smallest or largest value, or `NaN` if there is one.
  private static func vectorExtreme(_ extreme: Extreme, of values: [Double]) -> Double {
    if containsNaN(values) { return .nan }
    var result = 0.0
    switch extreme {
    case .smallest: vDSP_minvD(values, 1, &result, vDSP_Length(values.count))
    case .largest: vDSP_maxvD(values, 1, &result, vDSP_Length(values.count))
    }
    return result
  }

  /// The position of the first smallest or largest value, or of the first `NaN`.
  private static func vectorPosition(of extreme: Extreme, in values: [Double]) -> Int {
    if containsNaN(values), let first = values.firstIndex(where: { $0.isNaN }) { return first }
    var value = 0.0
    var position: vDSP_Length = 0
    switch extreme {
    case .smallest: vDSP_minviD(values, 1, &value, &position, vDSP_Length(values.count))
    case .largest: vDSP_maxviD(values, 1, &value, &position, vDSP_Length(values.count))
    }
    return Int(position)
  }

  /// Whether any value is `NaN`.
  internal static func containsNaN(_ values: [Double]) -> Bool {
    // A NaN makes the sum NaN, so an ordinary sum, which vDSP computes quickly, rules
    // it out. Opposite infinities do the same, so a NaN sum needs a closer look.
    vectorSum(values).isNaN && values.contains { $0.isNaN }
  }
}
