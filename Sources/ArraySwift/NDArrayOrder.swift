//
//  NDArrayOrder.swift
//  ArraySwift
//
//  Functions that depend on the order of the elements: the smallest and the largest one,
//  their positions, sorting, the median and percentiles.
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
  private func requireElements(_ count: Int, operation: String) throws {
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
  private static func containsNaN(_ values: [Double]) -> Bool {
    // A NaN makes the sum NaN, so an ordinary sum, which vDSP computes quickly, rules
    // it out. Opposite infinities do the same, so a NaN sum needs a closer look.
    vectorSum(values).isNaN && values.contains { $0.isNaN }
  }

  // MARK: - Sorting

  /// The indices that would sort the flattened array in ascending order. Equivalent to
  /// NumPy's `numpy.argsort(axis: None)`.
  ///
  /// Equal elements keep their original order, and `NaN` comes last.
  ///
  /// - Returns: A 1-D `.int64` array of flat indices.
  public func argsort() -> NDArray {
    NDArray(shape: [size], storage: .int64(sortedPositions().map { Int64($0) }))
  }

  /// The flat indices of all elements in ascending order of the elements.
  private func sortedPositions() -> [Int] {
    let positions = 0..<size
    switch storage {
    case .float64(let d), .date(let d):
      return positions.sorted { sortsBefore(d[$0], d[$1]) }
    case .int64(let d): return positions.sorted { d[$0] < d[$1] }
    case .bool(let d): return positions.sorted { d[$0] < d[$1] }
    case .complex128(let re, let im):
      return positions.sorted { sortsBefore((re[$0], im[$0]), (re[$1], im[$1])) }
    }
  }

  // MARK: - Median and Percentiles

  /// The value in the middle of all elements in ascending order, or the mean of the two in the
  /// middle. Equivalent to NumPy's `numpy.median`.
  ///
  /// ```swift
  /// let middle = try a.median().item()  // as a Double
  /// ```
  ///
  /// - Returns: An array without dimensions: a `.complex128` one if this array is complex, and
  ///   a `.float64` one otherwise. It is `NaN` if this array is empty or contains `NaN`.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func median() throws -> NDArray {
    try refuse(.date, operation: "median")
    guard size > 0 else { return try mean() }
    let middle = (size - 1) / 2...size / 2
    if isComplex {
      let positions = sortedPositions()
      let last = gatherElements(at: [positions[size - 1]], shape: [])
      return last.isnan().any() ? last : try gatherElements(at: Array(positions[middle])).mean()
    }
    let values = real
    if NDArray.containsNaN(values) { return NDArray(shape: [], storage: .float64([.nan])) }
    return try NDArray(Array(values.sorted()[middle])).mean()
  }

  /// The value below which `q` percent of the elements lie. Equivalent to NumPy's
  /// `numpy.percentile` with its default method, linear interpolation.
  ///
  /// ```swift
  /// let upperQuartile = try a.percentile(75).item()  // as a Double
  /// ```
  ///
  /// - Parameter q: Percentile in the range `[0, 100]`.
  /// - Returns: An array without dimensions: a `.date` one if this array holds dates, and a
  ///   `.float64` one otherwise. It is `NaN` if this array contains `NaN`, and can be `NaN`
  ///   beside an infinity, as in NumPy.
  /// - Throws: `NDArrayError.invalidArgument` if `q` is outside its range or `NaN`;
  ///   `NDArrayError.insufficientSize` if the array is empty;
  ///   `NDArrayError.unsupportedDtype` if it is complex or `.bool`.
  public func percentile(_ q: Double) throws -> NDArray {
    try quantile(q, upTo: 100, operation: "percentile")
  }

  /// The value below which the fraction `q` of the elements lies. Equivalent to NumPy's
  /// `numpy.quantile`, which is ``percentile(_:)`` on a scale from 0 to 1.
  ///
  /// - Parameter q: Quantile in the range `[0, 1]`.
  /// - Returns: An array without dimensions, as from ``percentile(_:)``.
  /// - Throws: `NDArrayError.invalidArgument` if `q` is outside its range or `NaN`;
  ///   `NDArrayError.insufficientSize` if the array is empty;
  ///   `NDArrayError.unsupportedDtype` if it is complex or `.bool`.
  public func quantile(_ q: Double) throws -> NDArray {
    try quantile(q, upTo: 1, operation: "quantile")
  }

  /// The value at `q` on a scale that ends at `scale`.
  private func quantile(_ q: Double, upTo scale: Double, operation: String) throws -> NDArray {
    try refuse(.complex128, .bool, operation: operation)
    guard q >= 0 && q <= scale else {
      throw NDArrayError.invalidArgument(
        operation: operation, reason: "\(q) is not between 0 and \(Int(scale))")
    }
    try requireElements(size, operation: operation)
    let position = q / scale * Double(size - 1)
    let lower = Int(position)
    let upper = Swift.min(lower + 1, size - 1)
    let weight = position - Double(lower)

    if case .int64(let values) = storage {
      let sorted = values.sorted()
      let (a, b) = (sorted[lower], sorted[upper])
      let value = NDArray.interpolate(
        Double(a), Double(b), difference: Double(b &- a), weight: weight)
      return NDArray(shape: [], storage: .float64([value]))
    }
    let values = real
    var value = Double.nan
    if !NDArray.containsNaN(values) {
      let sorted = values.sorted()
      let (a, b) = (sorted[lower], sorted[upper])
      value = NDArray.interpolate(a, b, difference: b - a, weight: weight)
    }
    return NDArray(shape: [], storage: dtype == .date ? .date([value]) : .float64([value]))
  }

  /// The point between `a` and `b` at the fraction `weight` of their difference.
  ///
  /// As in NumPy, the nearer end is the starting point, which gives both ends exactly.
  private static func interpolate(
    _ a: Double, _ b: Double, difference: Double, weight: Double
  ) -> Double {
    weight < 0.5 ? a + difference * weight : b - difference * (1 - weight)
  }
}
