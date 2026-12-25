//
//  NDArraySorting.swift
//  ArraySwift
//
//  Functions that sort the elements of an array, or of each of its slices along an axis: the
//  sorting positions, the median, percentiles and quantiles. NDArrayOrder.swift says how
//  complex numbers and NaN are ordered.
//

import Foundation

// MARK: - Sorted Slices

extension AxisSlices {

  /// Visit the slices one after the other, each with its elements in ascending order.
  ///
  /// - Parameters:
  ///   - element: What to sort in the place of an element. Receives its flat index and its
  ///     position in the slice.
  ///   - isBefore: Whether the first of two elements comes first. Equal ones stay in order.
  ///   - body: Receives the flat index of the first element of the slice, before sorting, and
  ///     the sorted elements.
  @inline(__always)
  fileprivate func forEachSorted<Element>(
    _ element: (_ index: Int, _ position: Int) -> Element,
    by isBefore: (Element, Element) -> Bool,
    _ body: (_ first: Int, _ sorted: [Element]) -> Void
  ) {
    var elements = [Element]()
    forEach { first in
      elements.removeAll(keepingCapacity: true)
      elements.reserveCapacity(count)
      for i in 0..<count { elements.append(element(index(i, from: first), i)) }
      elements.sort(by: isBefore)
      body(first, elements)
    }
  }
}

extension NDArray {

  // MARK: - Sorting Positions

  /// The positions that would sort the array along its last axis in ascending order.
  /// Equivalent to NumPy's `numpy.argsort`.
  ///
  /// ```swift
  /// let a = try NDArray(shape: [2, 3], data: [3, 1, 2, 0, 5, 4])
  /// a.argsort()            // [[1, 2, 0], [0, 2, 1]], for each row
  /// a.flatten().argsort()  // [3, 1, 2, 0, 5, 4], NumPy's `axis=None`
  /// ```
  ///
  /// Equal elements keep their order, as with `kind="stable"` in NumPy, and `NaN` comes last.
  ///
  /// - Returns: An `.int64` array of the same shape, with positions along the last axis. A
  ///   single number gives shape `[1]`.
  public func argsort() -> NDArray {
    sortingPositions(alongValidAxis: Swift.max(ndim, 1) - 1)
  }

  /// The positions that would sort the array along `axis` in ascending order. Equivalent to
  /// NumPy's `numpy.argsort(axis:)`.
  ///
  /// Equal elements keep their order, as with `kind="stable"` in NumPy, and `NaN` comes last.
  /// Without an axis NumPy sorts the flattened array: that is `a.flatten().argsort()`.
  ///
  /// - Parameter axis: Axis to sort along. Supports negative indexing.
  /// - Returns: An `.int64` array of the same shape, with positions along `axis`. A single
  ///   number gives shape `[1]`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func argsort(axis: Int) throws -> NDArray {
    // NumPy sorts a single number as if it were an array of one element.
    sortingPositions(alongValidAxis: try normalizeAxis(axis, ndim: Swift.max(ndim, 1)))
  }

  /// The positions that sort each slice along `axis`, which must exist and not be negative.
  private func sortingPositions(alongValidAxis axis: Int) -> NDArray {
    let shape = ndim == 0 ? [1] : self.shape
    guard size > 0 else { return NDArray(shape: shape, storage: .int64([])) }
    let slices = AxisSlices(ofElementsIn: shape, along: axis)

    @inline(__always)
    func sort<Element>(
      _ element: (Int) -> Element, _ isBefore: (Element, Element) -> Bool
    ) -> NDArray {
      var positions = [Int64](repeating: 0, count: size)
      // Each element takes its position along when it moves.
      slices.forEachSorted({ (element($0), $1) }, by: { isBefore($0.0, $1.0) }) { first, sorted in
        for i in 0..<slices.count {
          positions[slices.index(i, from: first)] = Int64(sorted[i].1)
        }
      }
      return NDArray(shape: shape, storage: .int64(positions))
    }
    switch storage {
    case .float64(let d), .date(let d): return sort({ d[$0] }, sortsBefore)
    case .int64(let d): return sort({ d[$0] }, <)
    case .bool(let d): return sort({ d[$0] }, <)
    case .complex128(let re, let im): return sort({ (re: re[$0], im: im[$0]) }, sortsBefore)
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
      let positions = (flatten().argsort().int64Data ?? []).map { Int($0) }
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
