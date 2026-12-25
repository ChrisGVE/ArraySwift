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

  /// The smallest or the largest element of each slice, or its first `NaN`. The slices must
  /// not be empty.
  ///
  /// - Parameters:
  ///   - element: The element at a flat index.
  ///   - isBefore: Whether the first of two elements is the smaller one. Neither is `NaN`.
  @inline(__always)
  fileprivate func extremes<Element>(
    _ extreme: Extreme, _ element: (Int) -> Element, isNaN: (Element) -> Bool,
    isBefore: (Element, Element) -> Bool
  ) -> [Element] {
    @inline(__always)
    func search(_ isBetter: (Element, Element) -> Bool) -> [Element] {
      map { first in
        var best = element(first)
        if isNaN(best) { return best }
        for i in 1..<count {
          let candidate = element(index(i, from: first))
          if isNaN(candidate) { return candidate }
          if isBetter(candidate, best) { best = candidate }
        }
        return best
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
      result = .int64(slices.extremes(extreme, { d[$0] }, isNaN: { _ in false }) { $0 < $1 })
    case .bool(let d):
      result = .bool(slices.extremes(extreme, { d[$0] }, isNaN: { _ in false }) { $0 < $1 })
    case .complex128(let re, let im):
      let elements = slices.extremes(
        extreme, { (re: re[$0], im: im[$0]) }, isNaN: { $0.re.isNaN || $0.im.isNaN }
      ) { precedes($0, $1) }
      result = .complex128(real: elements.map { $0.re }, imag: elements.map { $0.im })
    }
    return NDArray(shape: slices.shape, storage: result)
  }

  /// The smallest or the largest of the `values` in each slice, or `NaN` if there is one.
  private static func extremes(
    _ extreme: Extreme, of slices: AxisSlices, in values: [Double]
  ) -> [Double] {
    if slices.isSingleRun { return [vectorExtreme(extreme, of: values)] }
    return slices.extremes(extreme, { values[$0] }, isNaN: { $0.isNaN }) { $0 < $1 }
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
    try position(of: .smallest, operation: "argmin")
  }

  /// Flat index of the largest element. Equivalent to NumPy's `numpy.argmax`.
  ///
  /// - Returns: The zero-based flat index of the first of the largest elements, or of the
  ///   first `NaN`.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func argmax() throws -> Int {
    try position(of: .largest, operation: "argmax")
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

  /// The flat index of the first smallest or largest element, or of the first `NaN`.
  private func position(of extreme: Extreme, operation: String) throws -> Int {
    try requireElements(size, operation: operation)
    if case .float64(let d) = storage { return NDArray.vectorPosition(of: extreme, in: d) }
    let best = try self.extreme(extreme, of: AxisSlices(whole: self), operation: operation)
    // If there is a NaN, `best` is one too, and is equal to nothing.
    let position: Int?
    switch (storage, best.storage) {
    case (.date(let d), .date(let value)):
      position = value[0].isNaN ? d.firstIndex { $0.isNaN } : d.firstIndex(of: value[0])
    case (.int64(let d), .int64(let value)): position = d.firstIndex(of: value[0])
    case (.bool(let d), .bool(let value)): position = d.firstIndex(of: value[0])
    case (.complex128(let re, let im), .complex128(let bestRe, let bestIm)):
      let value = (bestRe[0], bestIm[0])
      position = (0..<size).first { (re[$0], im[$0]) == value || re[$0].isNaN || im[$0].isNaN }
    default: position = nil
    }
    guard let position else { preconditionFailure("the smallest or largest element is missing") }
    return position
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
