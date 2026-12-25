//
//  NDArraySorting.swift
//  ArraySwift
//
//  Functions that sort the elements of an array: the sorting positions, the median,
//  percentiles and quantiles. NDArrayOrder.swift says how complex numbers and NaN are
//  ordered.
//

import Foundation

extension NDArray {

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
