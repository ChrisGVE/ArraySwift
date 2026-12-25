//
//  NDArrayOrder.swift
//  ArraySwift
//
//  Functions that depend on the order of the elements: the smallest and the largest one,
//  their positions, sorting, the median and percentiles.
//

import Accelerate
import Foundation

extension NDArray {

  // MARK: - Min and Max

  /// Check that there is something to choose the smallest or largest of.
  private func requireElements(_ count: Int, operation: String) throws {
    guard count > 0 else {
      throw NDArrayError.insufficientSize(
        operation: operation, size: count, requirement: "size > 0")
    }
  }

  /// Minimum value across all elements. Equivalent to NumPy's `numpy.min`.
  ///
  /// - Returns: The smallest real element value, or `NaN` if the array contains `NaN`.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func min() throws -> Double {
    try requireElements(size, operation: "min")
    let values = real
    if containsNaN(values) { return .nan }  // vDSP skips NaN.
    var result: Double = 0
    vDSP_minvD(values, 1, &result, vDSP_Length(size))
    return result
  }

  /// Minimum along `axis`. Equivalent to NumPy's `numpy.min(axis:)`.
  ///
  /// A slice that contains `NaN` gives `NaN`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An `NDArray` with the specified axis removed.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.insufficientSize` if it has length 0.
  public func min(axis: Int) throws -> NDArray {
    try requireElements(shape[normalizeAxis(axis)], operation: "min")
    let real = self.real
    return try reduceAlongAxis(axis: axis) { base, axisStride, count in
      var result = real[base]
      for i in 1..<count {
        let v = real[base + i * axisStride]
        if v < result || v.isNaN { result = v }
      }
      return result
    }
  }

  /// Maximum value across all elements. Equivalent to NumPy's `numpy.max`.
  ///
  /// - Returns: The largest real element value, or `NaN` if the array contains `NaN`.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func max() throws -> Double {
    try requireElements(size, operation: "max")
    let values = real
    if containsNaN(values) { return .nan }  // vDSP skips NaN.
    var result: Double = 0
    vDSP_maxvD(values, 1, &result, vDSP_Length(size))
    return result
  }

  /// Maximum along `axis`. Equivalent to NumPy's `numpy.max(axis:)`.
  ///
  /// A slice that contains `NaN` gives `NaN`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An `NDArray` with the specified axis removed.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.insufficientSize` if it has length 0.
  public func max(axis: Int) throws -> NDArray {
    try requireElements(shape[normalizeAxis(axis)], operation: "max")
    let real = self.real
    return try reduceAlongAxis(axis: axis) { base, axisStride, count in
      var result = real[base]
      for i in 1..<count {
        let v = real[base + i * axisStride]
        if v > result || v.isNaN { result = v }
      }
      return result
    }
  }

  /// Flat index of the minimum value. Equivalent to NumPy's `numpy.argmin`.
  ///
  /// - Returns: The zero-based flat index of the smallest element, or of the first `NaN`.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func argmin() throws -> Int {
    try requireElements(size, operation: "argmin")
    let values = real
    // vDSP skips NaN.
    if containsNaN(values), let first = values.firstIndex(where: { $0.isNaN }) { return first }
    var result: Double = 0
    var idx: vDSP_Length = 0
    vDSP_minviD(values, 1, &result, &idx, vDSP_Length(size))
    return Int(idx)
  }

  /// Flat index of the maximum value. Equivalent to NumPy's `numpy.argmax`.
  ///
  /// - Returns: The zero-based flat index of the largest element, or of the first `NaN`.
  /// - Throws: `NDArrayError.insufficientSize` if the array is empty.
  public func argmax() throws -> Int {
    try requireElements(size, operation: "argmax")
    let values = real
    // vDSP skips NaN.
    if containsNaN(values), let first = values.firstIndex(where: { $0.isNaN }) { return first }
    var result: Double = 0
    var idx: vDSP_Length = 0
    vDSP_maxviD(values, 1, &result, &idx, vDSP_Length(size))
    return Int(idx)
  }

  /// Peak-to-peak range (`max - min`) of all elements. Equivalent to NumPy's `numpy.ptp`.
  /// - Returns: The difference between the largest and smallest real element values.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array is `.bool`;
  ///   `NDArrayError.insufficientSize` if the array is empty.
  public func ptp() throws -> Double {
    try refuse(.bool, operation: "ptp")
    try requireElements(size, operation: "ptp")
    return try max() - min()
  }

  /// Peak-to-peak (max - min) along an axis.
  ///
  /// For real arrays, computes `max - min` of each slice along `axis`.
  /// For complex arrays, ordering is determined by magnitude (`|z|`), matching NumPy
  /// behaviour: the element with the greatest magnitude minus the element with the
  /// smallest magnitude is returned as a complex value.
  ///
  /// - Parameter axis: Axis along which to compute the range (supports negative indexing).
  /// - Returns: Array with `axis` dimension removed, containing the peak-to-peak values.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.insufficientSize` if it has length 0; `NDArrayError.unsupportedDtype` if
  ///   the array is `.bool`.
  public func ptp(axis: Int) throws -> NDArray {
    try refuse(.bool, operation: "ptp")
    let ax = try normalizeAxis(axis)
    try requireElements(shape[ax], operation: "ptp")
    let real = self.real
    if isComplex {
      let imagPart = imag!
      return try reduceAlongAxisComplex(axis: ax) { base, axisStride, count in
        var maxMag = -Double.infinity
        var minMag = Double.infinity
        var maxReal = 0.0
        var maxImag = 0.0
        var minReal = 0.0
        var minImag = 0.0
        for i in 0..<count {
          let idx = base + i * axisStride
          let r = real[idx]
          let im = imagPart[idx]
          let mag = r * r + im * im
          if mag > maxMag {
            maxMag = mag
            maxReal = r
            maxImag = im
          }
          if mag < minMag {
            minMag = mag
            minReal = r
            minImag = im
          }
        }
        return (maxReal - minReal, maxImag - minImag)
      }
    }
    return try reduceAlongAxis(axis: ax) { base, axisStride, count in
      var maxVal = real[base]
      var minVal = real[base]
      for i in 1..<count {
        let v = real[base + i * axisStride]
        if v > maxVal || v.isNaN { maxVal = v }
        if v < minVal || v.isNaN { minVal = v }
      }
      return maxVal - minVal
    }
  }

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

  // MARK: - Sorting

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

  // MARK: - Statistics

  /// Median value of the real elements. Equivalent to NumPy's `numpy.median`.
  ///
  /// Sorts a copy of the real buffer; does not operate in-place. Uses linear
  /// interpolation for even-sized arrays.
  ///
  /// - Returns: The median real value, or `NaN` if the array is empty or contains `NaN`.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func median() throws -> Double {
    try refuse(.date, operation: "median")
    let values = real
    // NaN has no place in an order, so sorting data that contains it means nothing.
    if containsNaN(values) { return .nan }
    let sorted = values.sorted()
    let n = sorted.count
    if n == 0 { return .nan }
    if n % 2 == 0 {
      return (sorted[n / 2 - 1] + sorted[n / 2]) / 2
    } else {
      return sorted[n / 2]
    }
  }

  /// Value at the given percentile using linear interpolation.
  ///
  /// Equivalent to NumPy's `numpy.percentile` with the default linear interpolation method.
  ///
  /// - Parameter q: Percentile in the range `[0, 100]`.
  /// - Returns: The interpolated value at the `q`-th percentile, or `NaN` if the array
  ///   contains `NaN`.
  /// - Throws: `NDArrayError.invalidArgument` if `q` is outside its range or `NaN`;
  ///   `NDArrayError.insufficientSize` if the array is empty;
  ///   `NDArrayError.unsupportedDtype` if it is complex or `.bool`.
  public func percentile(_ q: Double) throws -> Double {
    try percentile(q, upTo: 100, operation: "percentile")
  }

  /// Value at the given quantile using linear interpolation.
  ///
  /// Equivalent to NumPy's `numpy.quantile`, which is ``percentile(_:)`` on a scale from 0
  /// to 1.
  ///
  /// - Parameter q: Quantile in the range `[0, 1]`.
  /// - Returns: The interpolated value at the `q`-th quantile, or `NaN` if the array
  ///   contains `NaN`.
  /// - Throws: `NDArrayError.invalidArgument` if `q` is outside its range or `NaN`;
  ///   `NDArrayError.insufficientSize` if the array is empty;
  ///   `NDArrayError.unsupportedDtype` if it is complex or `.bool`.
  public func quantile(_ q: Double) throws -> Double {
    try percentile(q, upTo: 1, operation: "quantile")
  }

  /// The value at `q` on a scale that ends at `scale`.
  private func percentile(_ q: Double, upTo scale: Double, operation: String) throws -> Double {
    try refuse(.complex128, .bool, operation: operation)
    guard q >= 0 && q <= scale else {
      throw NDArrayError.invalidArgument(
        operation: operation, reason: "\(q) is not between 0 and \(Int(scale))")
    }
    try requireElements(size, operation: operation)
    let values = real
    let sorted = values.sorted()
    let percent = q * (100 / scale)
    let idx = (percent / 100) * Double(size - 1)
    let lower = Int(idx)
    let upper = Swift.min(lower + 1, size - 1)
    let frac = idx - Double(lower)
    let result = sorted[lower] * (1 - frac) + sorted[upper] * frac
    // NaN has no place in an order, so sorting data that contains it means nothing.
    return containsNaN(values) ? .nan : result
  }

  /// Whether any value is `NaN`.
  private func containsNaN(_ values: [Double]) -> Bool {
    // A NaN makes the sum NaN, so an ordinary sum, which vDSP computes quickly, rules
    // it out. Opposite infinities do the same, so a NaN sum needs a closer look.
    var sum = 0.0
    vDSP_sveD(values, 1, &sum, vDSP_Length(values.count))
    return sum.isNaN && values.contains { $0.isNaN }
  }
}
