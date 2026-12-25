//
//  NDArrayAxisSlices.swift
//  ArraySwift
//
//  How a reduction walks an array: in slices along one axis, each of which becomes one
//  element of the result. An array reduced as a whole is a single slice, so both forms of a
//  reduction share one kernel. Used by NDArrayReduction.swift, NDArrayOrder.swift and
//  NDArraySorting.swift.
//

import Accelerate

/// The slices of an array along one axis.
internal struct AxisSlices {

  /// Shape of the result, which has one element per slice.
  let shape: [Int]

  /// Number of slices.
  let size: Int

  /// Number of elements in each slice.
  let count: Int

  /// How far apart in storage two neighbours in a slice are.
  let step: Int

  /// All elements of `array` as one slice.
  init(whole array: NDArray) {
    shape = []
    size = 1
    count = array.size
    step = 1
  }

  /// The slices of `array` along `axis`, which may be negative.
  ///
  /// A single number has no axis, but NumPy accepts 0 and -1 for it.
  ///
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.invalidArgument` from `operation` if the result would be too large.
  init(of array: NDArray, along axis: Int, operation: String) throws {
    let isNumber = array.ndim == 0 && (axis == 0 || axis == -1)
    let shape = isNumber ? [1] : array.shape
    let axis = try array.normalizeAxis(axis, ndim: shape.count)
    var remaining = shape
    remaining.remove(at: axis)
    // Without its axis of length 0, an empty array can have a result of any size.
    try NDArray.checkedElementCount(of: remaining, operation: operation)
    self.init(ofElementsIn: shape, along: axis)
  }

  /// The slices of an array of the given shape along `axis`, which must exist and not be
  /// negative.
  ///
  /// Nothing checks that there is room for one element per slice. There always is if the
  /// array has any elements.
  init(ofElementsIn shape: [Int], along axis: Int) {
    var remaining = shape
    count = remaining.remove(at: axis)
    size = remaining.reduce(1, *)
    step = shape[(axis + 1)...].reduce(1, *)
    self.shape = remaining
  }

  /// Whether there is only one slice, and its elements lie side by side in storage.
  var isSingleRun: Bool { size == 1 && step == 1 }

  /// The flat index of element number `i` of the slice whose first element is at `first`.
  ///
  /// It lies in the array, so it cannot overflow. Without a check for that, the loops over a
  /// slice take about a fifth less time.
  @inline(__always)
  func index(_ i: Int, from first: Int) -> Int { first &+ i &* step }

  /// Visit the slices in the order of the elements of the result.
  ///
  /// - Parameter body: Receives the flat index of the first element of a slice. The others
  ///   follow at a distance of `step`: see ``index(_:from:)``.
  @inline(__always)
  func forEach(_ body: (_ first: Int) -> Void) {
    // The slices of a block start side by side, and the next block starts after their ends.
    var visited = 0
    while visited < size {
      let block = visited * count
      for first in block..<(block + step) { body(first) }
      visited += step
    }
  }

  /// Turn each slice into one value.
  ///
  /// - Parameter reduce: Receives the flat index of the first element of a slice, as in
  ///   ``forEach(_:)``.
  @inline(__always)
  func map<Value>(_ reduce: (_ first: Int) -> Value) -> [Value] {
    [Value](unsafeUninitializedCapacity: size) { values, initialized in
      forEach { first in
        values.initializeElement(at: initialized, to: reduce(first))
        initialized += 1
      }
    }
  }

  /// Fold each slice into one value, from its first element to its last.
  ///
  /// - Parameters:
  ///   - initial: What `combine` starts with, and the value of an empty slice.
  ///   - combine: Receives the value so far and the flat index of the next element.
  @inline(__always)
  func fold<Value>(from initial: Value, _ combine: (Value, Int) -> Value) -> [Value] {
    map { first in
      var value = initial
      for i in 0..<count { value = combine(value, index(i, from: first)) }
      return value
    }
  }

  /// The sum of each slice of `values`.
  func sums(of values: [Double]) -> [Double] {
    map { sum(of: values, from: $0) }
  }

  /// The sum of the slice of `values` that starts at the flat index `first`.
  @inline(__always)
  private func sum(of values: [Double], from first: Int) -> Double {
    if isSingleRun { return vectorSum(values) }
    var total = 0.0
    for i in 0..<count { total += values[index(i, from: first)] }
    return total
  }

  /// The sum of the squared distances of the elements of each slice from their mean.
  ///
  /// Two passes, first for the mean, because the usual one-pass formula subtracts large
  /// numbers that are nearly equal.
  func squaredDeviations(of values: [Double]) -> [Double] {
    map { first in
      let mean = sum(of: values, from: first) / Double(count)
      // The buffer saves the bounds checks, a tenth of the time.
      return values.withUnsafeBufferPointer { values in
        var total = 0.0
        for i in 0..<count {
          let deviation = values[index(i, from: first)] - mean
          total += deviation * deviation
        }
        return total
      }
    }
  }
}

/// The sum of all values, computed by vDSP.
internal func vectorSum(_ values: [Double]) -> Double {
  var result = 0.0
  vDSP_sveD(values, 1, &result, vDSP_Length(values.count))
  return result
}
