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

  /// Turn each slice into one value, which `reduce` takes from its sorted elements.
  @inline(__always)
  fileprivate func mapSorted<Element, Value>(
    _ element: (_ index: Int) -> Element, by isBefore: (Element, Element) -> Bool,
    _ reduce: (_ sorted: [Element]) -> Value
  ) -> [Value] {
    var values = [Value]()
    values.reserveCapacity(size)
    forEachSorted({ index, _ in element(index) }, by: isBefore) { _, sorted in
      values.append(reduce(sorted))
    }
    return values
  }

  /// Turn each slice of `values` into one number, which `reduce` takes from its sorted
  /// elements, or into `NaN` if it is empty or contains `NaN`.
  @inline(__always)
  fileprivate func mapSorted(
    _ values: [Double], _ reduce: (_ sorted: [Double]) -> Double
  ) -> [Double] {
    // `<` leaves a slice with `NaN` in any order, but is a fifth faster than an order that
    // puts it last.
    mapSorted({ values[$0] }, by: <) { sorted in
      sorted.isEmpty || sorted.contains { $0.isNaN } ? .nan : reduce(sorted)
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

  // MARK: - Median

  // NumPy refuses axis 0 of a single number in the median and the percentiles, although
  // `min` and `argsort` accept it. `normalizeAxis` does the same.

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
    return median(of: AxisSlices(whole: self))
  }

  /// The medians along `axis`. Equivalent to NumPy's `numpy.median(axis:)`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An array without `axis`, with the dtype of ``median()``. A slice that is empty
  ///   or contains `NaN` gives `NaN`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.unsupportedDtype` if the array holds dates;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func median(axis: Int) throws -> NDArray {
    try refuse(.date, operation: "median")
    let axis = try normalizeAxis(axis)
    return median(of: try AxisSlices(of: self, along: axis, operation: "median(axis:)"))
  }

  /// The median of each slice.
  private func median(of slices: AxisSlices) -> NDArray {
    // One element, or two if their number is even.
    let middle = (slices.count - 1) / 2...slices.count / 2
    let middleCount = Double(middle.count)
    guard case .complex128(let re, let im) = storage else {
      let medians = slices.mapSorted(real) { $0[middle].reduce(0, +) / middleCount }
      return NDArray(shape: slices.shape, storage: .float64(medians))
    }
    typealias Complex = (re: Double, im: Double)
    let medians = slices.mapSorted(
      { (re: re[$0], im: im[$0]) }, by: sortsBefore
    ) { sorted -> Complex in
      guard let last = sorted.last else { return (.nan, .nan) }
      // One part of a number with NaN can be a number, and NumPy keeps it.
      if last.re.isNaN || last.im.isNaN { return last }
      let total = sorted[middle].reduce((re: 0, im: 0)) { ($0.re + $1.re, $0.im + $1.im) }
      return complexQuotient(total, (middleCount, 0))
    }
    return NDArray(
      shape: slices.shape,
      storage: .complex128(real: medians.map { $0.re }, imag: medians.map { $0.im }))
  }

  // MARK: - Percentiles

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
    try quantile(q, upTo: 100, axis: nil, operation: "percentile")
  }

  /// The values below which `q` percent of the elements along `axis` lie. Equivalent to
  /// NumPy's `numpy.percentile(axis:)` with its default method, linear interpolation.
  ///
  /// - Parameters:
  ///   - q: Percentile in the range `[0, 100]`.
  ///   - axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An array without `axis`, with the dtype of ``percentile(_:)``. A slice that
  ///   contains `NaN` gives `NaN`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.invalidArgument` if `q` is outside its range or `NaN`, or if the result
  ///   would be too large; `NDArrayError.insufficientSize` if `axis` has length 0;
  ///   `NDArrayError.unsupportedDtype` if the array is complex or `.bool`.
  public func percentile(_ q: Double, axis: Int) throws -> NDArray {
    try quantile(q, upTo: 100, axis: axis, operation: "percentile")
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
    try quantile(q, upTo: 1, axis: nil, operation: "quantile")
  }

  /// The values below which the fraction `q` of the elements along `axis` lies. Equivalent to
  /// NumPy's `numpy.quantile(axis:)`, which is ``percentile(_:axis:)`` on a scale from 0 to 1.
  ///
  /// - Parameters:
  ///   - q: Quantile in the range `[0, 1]`.
  ///   - axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An array without `axis`, as from ``percentile(_:axis:)``.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.invalidArgument` if `q` is outside its range or `NaN`, or if the result
  ///   would be too large; `NDArrayError.insufficientSize` if `axis` has length 0;
  ///   `NDArrayError.unsupportedDtype` if the array is complex or `.bool`.
  public func quantile(_ q: Double, axis: Int) throws -> NDArray {
    try quantile(q, upTo: 1, axis: axis, operation: "quantile")
  }

  /// The value at `q` on a scale that ends at `scale`, of the whole array or along an axis.
  private func quantile(
    _ q: Double, upTo scale: Double, axis: Int?, operation: String
  ) throws -> NDArray {
    try refuse(.complex128, .bool, operation: operation)
    guard q >= 0 && q <= scale else {
      throw NDArrayError.invalidArgument(
        operation: operation, reason: "\(q) is not between 0 and \(Int(scale))")
    }
    let slices = try axis.map {
      try AxisSlices(of: self, along: normalizeAxis($0), operation: "\(operation)(_:axis:)")
    } ?? AxisSlices(whole: self)
    try requireElements(slices.count, operation: operation)
    let position = q / scale * Double(slices.count - 1)
    let lower = Int(position)
    let upper = Swift.min(lower + 1, slices.count - 1)
    let weight = position - Double(lower)

    if case .int64(let values) = storage {
      let quantiles = slices.mapSorted({ values[$0] }, by: <) { sorted -> Double in
        let (a, b) = (sorted[lower], sorted[upper])
        return NDArray.interpolate(
          Double(a), Double(b), difference: Double(b &- a), weight: weight)
      }
      return NDArray(shape: slices.shape, storage: .float64(quantiles))
    }
    let quantiles = slices.mapSorted(real) { sorted in
      let (a, b) = (sorted[lower], sorted[upper])
      return NDArray.interpolate(a, b, difference: b - a, weight: weight)
    }
    return NDArray(
      shape: slices.shape, storage: dtype == .date ? .date(quantiles) : .float64(quantiles))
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
