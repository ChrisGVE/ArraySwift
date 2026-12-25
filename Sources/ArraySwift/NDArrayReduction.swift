//
//  NDArrayReduction.swift
//  ArraySwift
//
//  Sums, products, means and other reductions of a whole array or along one axis. The ones
//  that depend on the order of the elements are in NDArrayOrder.swift.
//

import Accelerate
import Foundation

// MARK: - Reduction Operations

extension NDArray {

  // MARK: - Sum and Product

  /// The sum of all elements. Equivalent to NumPy's `numpy.sum`.
  ///
  /// ```swift
  /// let total = try a.sum().item()  // as a Double
  /// ```
  ///
  /// ``int64Item(_:)`` and ``complexItem(_:)`` read the sum of an `.int64` and of a complex
  /// array without a loss.
  ///
  /// - Returns: An array without dimensions: `.int64` for `.int64` and `.bool` arrays, where a
  ///   sum that does not fit wraps, and of the dtype of this array otherwise. The sum of
  ///   nothing is 0.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func sum() throws -> NDArray {
    try refuse(.date, operation: "sum")
    return sum(of: AxisSlices(whole: self))
  }

  /// The sum of all elements as a `(real:, imag:)` tuple.
  ///
  /// For real arrays the imaginary component is always `0`.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func complexSum() throws -> (real: Double, imag: Double) {
    try refuse(.date, operation: "complexSum")
    return (vectorSum(real), imag.map(vectorSum) ?? 0)
  }

  /// The sums along `axis`. Equivalent to NumPy's `numpy.sum(axis:)`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An array without `axis`, with the dtype of ``sum()``.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.unsupportedDtype` if the array holds dates;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func sum(axis: Int) throws -> NDArray {
    try refuse(.date, operation: "sum")
    return sum(of: try AxisSlices(of: self, along: axis, operation: "sum(axis:)"))
  }

  /// The sum of each slice.
  private func sum(of slices: AxisSlices) -> NDArray {
    switch storage {
    case .float64(let d), .date(let d):
      return NDArray(shape: slices.shape, storage: .float64(slices.sums(of: d)))
    case .int64, .bool:
      let values = wholeNumbers
      return NDArray(
        shape: slices.shape, storage: .int64(slices.fold(from: 0) { $0 &+ values[$1] }))
    case .complex128(let re, let im):
      return NDArray(
        shape: slices.shape,
        storage: .complex128(real: slices.sums(of: re), imag: slices.sums(of: im)))
    }
  }

  /// The product of all elements. Equivalent to NumPy's `numpy.prod`.
  ///
  /// ```swift
  /// let product = try a.prod().item()  // as a Double
  /// ```
  ///
  /// - Returns: An array without dimensions: `.int64` for `.int64` and `.bool` arrays, where a
  ///   product that does not fit wraps, and of the dtype of this array otherwise. The product
  ///   of nothing is 1.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func prod() throws -> NDArray {
    try refuse(.date, operation: "prod")
    return product(of: AxisSlices(whole: self))
  }

  /// The product of all elements as a `(real:, imag:)` tuple.
  ///
  /// For real arrays the imaginary component is always `0`. The product of nothing is
  /// `(1, 0)`.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func complexProd() throws -> (real: Double, imag: Double) {
    try refuse(.date, operation: "complexProd")
    return try isComplex ? prod().complexItem() : toFloat64().prod().complexItem()
  }

  /// The products along `axis`. Equivalent to NumPy's `numpy.prod(axis:)`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An array without `axis`, with the dtype of ``prod()``.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.unsupportedDtype` if the array holds dates;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func prod(axis: Int) throws -> NDArray {
    try refuse(.date, operation: "prod")
    return product(of: try AxisSlices(of: self, along: axis, operation: "prod(axis:)"))
  }

  /// The product of each slice.
  private func product(of slices: AxisSlices) -> NDArray {
    switch storage {
    case .float64(let d), .date(let d):
      return NDArray(
        shape: slices.shape, storage: .float64(slices.fold(from: 1) { $0 * d[$1] }))
    case .int64, .bool:
      let values = wholeNumbers
      return NDArray(
        shape: slices.shape, storage: .int64(slices.fold(from: 1) { $0 &* values[$1] }))
    case .complex128(let re, let im):
      let products = slices.fold(from: (1.0, 0.0)) { complexProduct($0, (re[$1], im[$1])) }
      return NDArray(
        shape: slices.shape,
        storage: .complex128(real: products.map { $0.0 }, imag: products.map { $0.1 }))
    }
  }

  // MARK: - Mean and Variance

  // NumPy refuses axis 0 of a single number in these three, although `sum` accepts it.
  // `normalizeAxis` does the same.

  /// Arithmetic mean of all elements. Equivalent to NumPy's `numpy.mean`.
  ///
  /// ```swift
  /// let average = try a.mean().item()  // as a Double
  /// ```
  ///
  /// - Returns: An array without dimensions: a `.complex128` one if this array is complex, and
  ///   a `.float64` one otherwise. The mean of nothing is `NaN`.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func mean() throws -> NDArray {
    try refuse(.date, operation: "mean")
    return mean(of: AxisSlices(whole: self))
  }

  /// Arithmetic mean of all elements as a `(real:, imag:)` tuple.
  ///
  /// For real arrays the imaginary component is `0`.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func complexMean() throws -> (real: Double, imag: Double) {
    try refuse(.date, operation: "complexMean")
    return try mean().complexItem()
  }

  /// Arithmetic means along `axis`. Equivalent to NumPy's `numpy.mean(axis:)`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: An array without `axis`, with the dtype of ``mean()``.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.unsupportedDtype` if the array holds dates;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func mean(axis: Int) throws -> NDArray {
    try refuse(.date, operation: "mean")
    let axis = try normalizeAxis(axis)
    return mean(of: try AxisSlices(of: self, along: axis, operation: "mean(axis:)"))
  }

  /// The mean of each slice.
  private func mean(of slices: AxisSlices) -> NDArray {
    let count = Double(slices.count)
    guard case .complex128(let re, let im) = storage else {
      return NDArray(
        shape: slices.shape, storage: .float64(slices.sums(of: real).map { $0 / count }))
    }
    let means = zip(slices.sums(of: re), slices.sums(of: im)).map {
      complexQuotient(($0, $1), (count, 0))
    }
    return NDArray(
      shape: slices.shape,
      storage: .complex128(real: means.map { $0.0 }, imag: means.map { $0.1 }))
  }

  /// Variance of all elements. Equivalent to NumPy's `numpy.var`.
  ///
  /// For complex arrays this is the mean of `|z - mean|^2`, which is real.
  ///
  /// - Parameter ddof: Delta degrees of freedom (default 0 for population variance).
  ///   The divisor is the number of elements minus `ddof`, but never less than 0, so a
  ///   `ddof` that is too large gives infinity, or `NaN` if all elements are equal.
  /// - Returns: The variance, or `NaN` if the array is empty.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func variance(ddof: Int = 0) throws -> Double {
    try refuse(.date, operation: "variance")
    return variances(of: AxisSlices(whole: self), ddof: ddof)[0]
  }

  /// Variances along an axis. Equivalent to NumPy's `numpy.var(axis:ddof:)`.
  ///
  /// For complex arrays these are means of `|z - mean|^2`, which are real.
  ///
  /// - Parameters:
  ///   - axis: Axis to reduce. Supports negative indexing.
  ///   - ddof: Delta degrees of freedom (default 0 for population variance).
  ///     The divisor is the length of `axis` minus `ddof`, but never less than 0.
  /// - Returns: A `.float64` array without `axis`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.unsupportedDtype` if the array holds dates;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func variance(axis: Int, ddof: Int = 0) throws -> NDArray {
    try refuse(.date, operation: "variance")
    let axis = try normalizeAxis(axis)
    let slices = try AxisSlices(of: self, along: axis, operation: "variance(axis:ddof:)")
    return NDArray(shape: slices.shape, storage: .float64(variances(of: slices, ddof: ddof)))
  }

  /// The variance of each slice.
  private func variances(of slices: AxisSlices, ddof: Int) -> [Double] {
    // As in NumPy the divisor stops at 0, where the quotient is infinity or NaN.
    let divisor = Swift.max(Double(slices.count) - Double(ddof), 0)
    var squares = slices.squaredDeviations(of: real)
    if let imag {
      // The squared modulus of a complex number is the sum of the squares of its parts.
      squares = zip(squares, slices.squaredDeviations(of: imag)).map(+)
    }
    return squares.map { $0 / divisor }
  }

  /// Standard deviation of all elements, the square root of ``variance(ddof:)``. Equivalent to
  /// NumPy's `numpy.std`.
  ///
  /// - Parameter ddof: Delta degrees of freedom (default 0 for population std). See
  ///   ``variance(ddof:)`` for values that are too large.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func std(ddof: Int = 0) throws -> Double {
    try refuse(.date, operation: "std")
    return Darwin.sqrt(try variance(ddof: ddof))
  }

  /// Standard deviations along `axis`. Equivalent to NumPy's `numpy.std(axis:ddof:)`.
  ///
  /// - Parameters:
  ///   - axis: Axis to reduce. Supports negative indexing.
  ///   - ddof: Delta degrees of freedom (default `0` for population std).
  /// - Returns: A `.float64` array without `axis`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.unsupportedDtype` if the array holds dates;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func std(axis: Int, ddof: Int = 0) throws -> NDArray {
    try refuse(.date, operation: "std")
    let v = try variance(axis: axis, ddof: ddof)
    return try v.sqrt()
  }

  // MARK: - Boolean Reductions

  /// Whether every element is true, which is any value but zero. Equivalent to NumPy's
  /// `numpy.all`.
  ///
  /// A complex number is true if either part is not zero.
  ///
  /// - Returns: `false` if an element is zero, and `true` for an empty array.
  public func all() -> Bool { !contains(truth: false) }

  /// Whether every element along `axis` is true. Equivalent to NumPy's `numpy.all(axis:)`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: A `.bool` array with the specified axis removed.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func all(axis: Int) throws -> NDArray {
    try contains(truth: false, axis: axis, operation: "all(axis:)")
  }

  /// Whether at least one element is true, which is any value but zero. Equivalent to
  /// NumPy's `numpy.any`.
  ///
  /// A complex number is true if either part is not zero.
  ///
  /// - Returns: `true` if an element is not zero, and `false` for an empty array.
  public func any() -> Bool { contains(truth: true) }

  /// Whether at least one element along `axis` is true. Equivalent to NumPy's
  /// `numpy.any(axis:)`.
  ///
  /// - Parameter axis: Axis to reduce. Supports negative indexing.
  /// - Returns: A `.bool` array with the specified axis removed.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func any(axis: Int) throws -> NDArray {
    try contains(truth: true, axis: axis, operation: "any(axis:)")
  }

  /// Whether an element has the given truth value. The search ends at the first one.
  private func contains(truth: Bool) -> Bool {
    func search<T: Numeric>(_ values: [T]) -> Bool {
      truth ? values.contains { $0 != 0 } : values.contains(0)
    }
    switch storage {
    case .float64(let d), .date(let d): return search(d)
    case .int64(let d): return search(d)
    case .bool(let d): return search(d)
    case .complex128(let re, let im):
      return zip(re, im).contains { ($0 != 0 || $1 != 0) == truth }
    }
  }

  /// Search each slice along `axis` for an element with the given truth value.
  ///
  /// - Returns: A `.bool` array with that truth value for each slice that has one, and the
  ///   opposite for the others.
  private func contains(truth: Bool, axis: Int, operation: String) throws -> NDArray {
    let slices = try AxisSlices(of: self, along: axis, operation: operation)

    @inline(__always)
    func search(_ isTrue: (Int) -> Bool) -> NDArray {
      let found: UInt8 = truth ? 1 : 0
      let result = slices.map { first in
        for i in 0..<slices.count where isTrue(first + i * slices.step) == truth { return found }
        return 1 - found
      }
      return NDArray(shape: slices.shape, storage: .bool(result))
    }
    switch storage {
    case .float64(let d), .date(let d): return search { d[$0] != 0 }
    case .int64(let d): return search { d[$0] != 0 }
    case .bool(let d): return search { d[$0] != 0 }
    case .complex128(let re, let im): return search { re[$0] != 0 || im[$0] != 0 }
    }
  }

  // MARK: - Tolerance Comparison

  /// Returns true if two arrays are element-wise equal within given tolerances.
  ///
  /// Equivalent to NumPy's `numpy.allclose`. Two elements are close when they are equal,
  /// or when `b` is finite and `|a - b| <= atol + rtol * |b|`. For complex elements `| |`
  /// is the modulus. `NaN` is close to nothing, and an infinity only to itself.
  ///
  /// Unlike NumPy, this function does not broadcast: arrays of different shapes are never
  /// close, also where NumPy would repeat one of them.
  ///
  /// - Parameters:
  ///   - a: First array.
  ///   - b: Second array.
  ///   - rtol: Relative tolerance (default `1e-5`).
  ///   - atol: Absolute tolerance (default `1e-8`).
  /// - Returns: `true` when all element-wise differences are within tolerance.
  /// - Throws: `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.unsupportedDtype` if either array holds dates.
  public static func allclose(
    _ a: NDArray,
    _ b: NDArray,
    rtol: Double = 1e-5,
    atol: Double = 1e-8
  ) throws -> Bool {
    try a.refuse(.date, operation: "allclose")
    try b.refuse(.date, operation: "allclose")
    guard BroadcastPlan.commonShape(a.shape, b.shape) != nil else {
      throw NDArrayError.broadcastFailure(shapes: [a.shape, b.shape])
    }
    guard a.shape == b.shape else { return false }
    let (aReal, aImag) = (a.real, a.imag)
    let (bReal, bImag) = (b.real, b.imag)

    for i in 0..<a.size {
      let (x, xi) = (aReal[i], aImag?[i] ?? 0)
      let (y, yi) = (bReal[i], bImag?[i] ?? 0)
      // Equal infinities are close, although their difference is NaN.
      if x == y && xi == yi { continue }
      // An infinite b would make the tolerance infinite and accept everything.
      guard y.isFinite && yi.isFinite else { return false }
      guard hypot(x - y, xi - yi) <= atol + rtol * hypot(y, yi) else { return false }
    }
    return true
  }

  // MARK: - Axis Reduction Helpers

  /// Compute the flat base index into the source array for a given linear result index.
  ///
  /// Translates a linear index into the result array back to a flat index in the
  /// source array pointing to the first element of the slice along the reduced axis.
  ///
  /// - Parameters:
  ///   - resultIdx: Linear index into the result array.
  ///   - normalizedAxis: The axis being reduced (already validated and non-negative).
  ///   - resultShape: Shape of the result array (reduced axis removed).
  ///   - srcStrides: Row-major strides of the source array.
  /// - Returns: Flat index into the source array at the start of the axis slice.
  private func baseIndex(
    resultIdx: Int,
    normalizedAxis: Int,
    resultShape: [Int],
    srcStrides: [Int]
  ) -> Int {
    var baseIdx = 0
    var remaining = resultIdx
    var resultDim = 0
    for d in 0..<ndim {
      guard d != normalizedAxis else { continue }
      var resultStride = 1
      for rd in (resultDim + 1)..<resultShape.count {
        resultStride *= resultShape[rd]
      }
      let coord = remaining / resultStride
      remaining = remaining % resultStride
      baseIdx += coord * srcStrides[d]
      resultDim += 1
    }
    return baseIdx
  }

  /// Apply a reduction function along an axis for complex arrays.
  ///
  /// The closure receives `(base, axisStride, count)` and reads the elements of each
  /// slice itself — no intermediate slice is allocated. It must not use `self.real` or
  /// `self.imag`: read those once beforehand, because `real` converts the whole buffer
  /// of an int64 or bool array on every access.
  internal func reduceAlongAxisComplex(
    axis: Int,
    operation: String = #function,
    reducer: (_ base: Int, _ axisStride: Int, _ count: Int) -> (Double, Double)
  ) throws -> NDArray {
    let normalizedAxis = try normalizeAxis(axis)

    var resultShape = shape
    resultShape.remove(at: normalizedAxis)
    if resultShape.isEmpty { resultShape = [1] }

    // Without its axis of length 0, an empty array can have a result of any size.
    let resultSize = try NDArray.checkedElementCount(of: resultShape, operation: operation)
    var resultReal = [Double](repeating: 0, count: resultSize)
    var resultImag = [Double](repeating: 0, count: resultSize)

    var srcStrides = [Int](repeating: 1, count: ndim)
    for i in stride(from: ndim - 2, through: 0, by: -1) {
      srcStrides[i] = srcStrides[i + 1] * shape[i + 1]
    }

    let axisSize = shape[normalizedAxis]
    let axisStride = srcStrides[normalizedAxis]

    for resultIdx in 0..<resultSize {
      let base = baseIndex(
        resultIdx: resultIdx,
        normalizedAxis: normalizedAxis,
        resultShape: resultShape,
        srcStrides: srcStrides)
      let (r, im) = reducer(base, axisStride, axisSize)
      resultReal[resultIdx] = r
      resultImag[resultIdx] = im
    }

    return NDArray(shape: resultShape, storage: .complex128(real: resultReal, imag: resultImag))
  }

  /// Apply a reduction function along an axis.
  ///
  /// The closure receives `(base, axisStride, count)` and reads the elements of each
  /// slice itself — no intermediate slice is allocated. It must not use `self.real`:
  /// read that once beforehand, because it converts the whole buffer of an int64 or
  /// bool array on every access.
  internal func reduceAlongAxis(
    axis: Int,
    operation: String = #function,
    reducer: (_ base: Int, _ axisStride: Int, _ count: Int) -> Double
  ) throws -> NDArray {
    let normalizedAxis = try normalizeAxis(axis)

    var resultShape = shape
    resultShape.remove(at: normalizedAxis)
    if resultShape.isEmpty { resultShape = [1] }

    // Without its axis of length 0, an empty array can have a result of any size.
    let resultSize = try NDArray.checkedElementCount(of: resultShape, operation: operation)
    var resultData = [Double](repeating: 0, count: resultSize)

    var srcStrides = [Int](repeating: 1, count: ndim)
    for i in stride(from: ndim - 2, through: 0, by: -1) {
      srcStrides[i] = srcStrides[i + 1] * shape[i + 1]
    }

    let axisSize = shape[normalizedAxis]
    let axisStride = srcStrides[normalizedAxis]

    for resultIdx in 0..<resultSize {
      let base = baseIndex(
        resultIdx: resultIdx,
        normalizedAxis: normalizedAxis,
        resultShape: resultShape,
        srcStrides: srcStrides)
      resultData[resultIdx] = reducer(base, axisStride, axisSize)
    }

    return NDArray(shape: resultShape, storage: .float64(resultData))
  }
}

// MARK: - Free Functions (NumPy-style API)

/// Sum of array elements.
///
/// - Throws: The errors of ``NDArray/sum()``.
public func sum(_ array: NDArray) throws -> NDArray { try array.sum() }

/// Sum along axis.
///
/// - Throws: The errors of ``NDArray/sum(axis:)``.
public func sum(_ array: NDArray, axis: Int) throws -> NDArray { try array.sum(axis: axis) }

/// Product of array elements.
///
/// - Throws: The errors of ``NDArray/prod()``.
public func prod(_ array: NDArray) throws -> NDArray { try array.prod() }

/// Product along axis.
///
/// - Throws: The errors of ``NDArray/prod(axis:)``.
public func prod(_ array: NDArray, axis: Int) throws -> NDArray { try array.prod(axis: axis) }

/// Mean of array elements.
///
/// - Throws: The errors of ``NDArray/mean()``.
public func mean(_ array: NDArray) throws -> NDArray { try array.mean() }

/// Mean along axis.
///
/// - Throws: The errors of ``NDArray/mean(axis:)``.
public func mean(_ array: NDArray, axis: Int) throws -> NDArray { try array.mean(axis: axis) }

/// Variance of array elements.
///
/// - Throws: The errors of ``NDArray/variance(ddof:)``.
public func variance(_ array: NDArray, ddof: Int = 0) throws -> Double {
  try array.variance(ddof: ddof)
}

/// Standard deviation of array elements.
///
/// - Throws: The errors of ``NDArray/std(ddof:)``.
public func std(_ array: NDArray, ddof: Int = 0) throws -> Double { try array.std(ddof: ddof) }

/// Minimum of array elements.
///
/// - Throws: The errors of ``NDArray/min()``.
public func min(_ array: NDArray) throws -> Double { try array.min() }

/// Maximum of array elements.
///
/// - Throws: The errors of ``NDArray/max()``.
public func max(_ array: NDArray) throws -> Double { try array.max() }

/// Index of minimum.
///
/// - Throws: The errors of ``NDArray/argmin()``.
public func argmin(_ array: NDArray) throws -> Int { try array.argmin() }

/// Index of maximum.
///
/// - Throws: The errors of ``NDArray/argmax()``.
public func argmax(_ array: NDArray) throws -> Int { try array.argmax() }

/// Peak-to-peak (max - min) along an axis.
///
/// - Throws: The errors of ``NDArray/ptp(axis:)``.
public func ptp(_ array: NDArray, axis: Int) throws -> NDArray { try array.ptp(axis: axis) }

/// Cumulative sum.
///
/// - Throws: The errors of ``NDArray/cumsum()``.
public func cumsum(_ array: NDArray) throws -> NDArray { try array.cumsum() }

/// Cumulative sum along an axis.
///
/// - Throws: The errors of ``NDArray/cumsum(axis:)``.
public func cumsum(_ array: NDArray, axis: Int) throws -> NDArray { try array.cumsum(axis: axis) }

/// Cumulative product.
///
/// - Throws: The errors of ``NDArray/cumprod()``.
public func cumprod(_ array: NDArray) throws -> NDArray { try array.cumprod() }

/// Cumulative product along an axis.
///
/// - Throws: The errors of ``NDArray/cumprod(axis:)``.
public func cumprod(_ array: NDArray, axis: Int) throws -> NDArray { try array.cumprod(axis: axis) }

/// Differences between consecutive elements.
///
/// - Throws: The errors of ``NDArray/diff(n:)``.
public func diff(_ array: NDArray, n: Int = 1) throws -> NDArray { try array.diff(n: n) }

/// Differences along an axis.
///
/// - Throws: The errors of ``NDArray/diff(n:axis:)``.
public func diff(_ array: NDArray, n: Int = 1, axis: Int) throws -> NDArray {
  try array.diff(n: n, axis: axis)
}

/// True if all elements are non-zero.
public func all(_ array: NDArray) -> Bool { array.all() }

/// True if any element is non-zero.
public func any(_ array: NDArray) -> Bool { array.any() }

/// Median value.
///
/// - Throws: The errors of ``NDArray/median()``.
public func median(_ array: NDArray) throws -> Double { try array.median() }

/// Percentile value.
///
/// - Throws: The errors of ``NDArray/percentile(_:)``.
public func percentile(_ array: NDArray, _ q: Double) throws -> Double { try array.percentile(q) }

/// Quantile value.
///
/// - Throws: The errors of ``NDArray/quantile(_:)``.
public func quantile(_ array: NDArray, _ q: Double) throws -> Double { try array.quantile(q) }

/// Returns true if two arrays are element-wise equal within given tolerances.
///
/// Equivalent to NumPy's `numpy.allclose`. Two elements are close when they are equal,
/// or when `b` is finite and `|a - b| <= atol + rtol * |b|`. For complex elements `| |`
/// is the modulus. `NaN` is close to nothing, and an infinity only to itself.
///
/// Unlike NumPy, this function does not broadcast: arrays of different shapes are never
/// close, also where NumPy would repeat one of them.
///
/// - Parameters:
///   - a: First array.
///   - b: Second array.
///   - rtol: Relative tolerance (default `1e-5`).
///   - atol: Absolute tolerance (default `1e-8`).
/// - Returns: `true` when all element-wise differences are within tolerance.
/// - Throws: The errors of ``NDArray/allclose(_:_:rtol:atol:)``.
public func allclose(
  _ a: NDArray,
  _ b: NDArray,
  rtol: Double = 1e-5,
  atol: Double = 1e-8
) throws -> Bool {
  try NDArray.allclose(a, b, rtol: rtol, atol: atol)
}

// MARK: - Keepdims Support

extension NDArray {

  /// Give the result of a reduction along `axis` the shape it has in this array, with
  /// that axis kept at length 1. A single number has no axis to keep.
  private func withKeepdims(_ result: NDArray, axis: Int) throws -> NDArray {
    guard ndim > 0 else { return result }
    var newShape = shape
    newShape[try normalizeAxis(axis)] = 1
    return NDArray(shape: newShape, storage: result.storage)
  }

  /// ``sum(axis:)`` with the choice to keep the reduced axis.
  ///
  /// - Parameters:
  ///   - axis: Axis to reduce. Supports negative indexing.
  ///   - keepdims: Whether the reduced axis stays, with length 1. The result then
  ///     broadcasts against this array.
  /// - Throws: The errors of ``sum(axis:)``.
  public func sum(axis: Int, keepdims: Bool) throws -> NDArray {
    let result = try sum(axis: axis)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  /// ``prod(axis:)`` with the choice to keep the reduced axis.
  ///
  /// - Parameters:
  ///   - axis: Axis to reduce. Supports negative indexing.
  ///   - keepdims: Whether the reduced axis stays, with length 1. The result then
  ///     broadcasts against this array.
  /// - Throws: The errors of ``prod(axis:)``.
  public func prod(axis: Int, keepdims: Bool) throws -> NDArray {
    let result = try prod(axis: axis)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  /// ``mean(axis:)`` with the choice to keep the reduced axis.
  ///
  /// - Parameters:
  ///   - axis: Axis to reduce. Supports negative indexing.
  ///   - keepdims: Whether the reduced axis stays, with length 1. The result then
  ///     broadcasts against this array.
  /// - Throws: The errors of ``mean(axis:)``.
  public func mean(axis: Int, keepdims: Bool) throws -> NDArray {
    let result = try mean(axis: axis)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  /// ``variance(axis:ddof:)`` with the choice to keep the reduced axis.
  ///
  /// - Parameters:
  ///   - axis: Axis to reduce. Supports negative indexing.
  ///   - ddof: Delta degrees of freedom.
  ///   - keepdims: Whether the reduced axis stays, with length 1. The result then
  ///     broadcasts against this array.
  /// - Throws: The errors of ``variance(axis:ddof:)``.
  public func variance(axis: Int, ddof: Int = 0, keepdims: Bool) throws -> NDArray {
    let result = try variance(axis: axis, ddof: ddof)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  /// ``std(axis:ddof:)`` with the choice to keep the reduced axis.
  ///
  /// - Parameters:
  ///   - axis: Axis to reduce. Supports negative indexing.
  ///   - ddof: Delta degrees of freedom.
  ///   - keepdims: Whether the reduced axis stays, with length 1. The result then
  ///     broadcasts against this array.
  /// - Throws: The errors of ``std(axis:ddof:)``.
  public func std(axis: Int, ddof: Int = 0, keepdims: Bool) throws -> NDArray {
    let result = try std(axis: axis, ddof: ddof)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  /// ``min(axis:)`` with the choice to keep the reduced axis.
  ///
  /// - Parameters:
  ///   - axis: Axis to reduce. Supports negative indexing.
  ///   - keepdims: Whether the reduced axis stays, with length 1. The result then
  ///     broadcasts against this array.
  /// - Throws: The errors of ``min(axis:)``.
  public func min(axis: Int, keepdims: Bool) throws -> NDArray {
    let result = try min(axis: axis)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  /// ``max(axis:)`` with the choice to keep the reduced axis.
  ///
  /// - Parameters:
  ///   - axis: Axis to reduce. Supports negative indexing.
  ///   - keepdims: Whether the reduced axis stays, with length 1. The result then
  ///     broadcasts against this array.
  /// - Throws: The errors of ``max(axis:)``.
  public func max(axis: Int, keepdims: Bool) throws -> NDArray {
    let result = try max(axis: axis)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }
}
