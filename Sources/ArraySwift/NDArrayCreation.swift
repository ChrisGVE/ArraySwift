//
//  NDArrayCreation.swift
//  ArraySwift
//
//  Factory functions for creating NDArrays
//

import Accelerate
import Foundation

// MARK: - Factory Functions

extension NDArray {

  // MARK: - Basic Creation

  /// Create an array filled with zeros. Equivalent to NumPy's `numpy.zeros`.
  /// - Parameters:
  ///   - shape: Shape of the output array.
  ///   - dtype: Element type (default `.float64`).
  /// - Returns: A new zero-filled `NDArray`.
  /// - Throws: `NDArrayError.invalidArgument` if `shape` has a negative length or is too large.
  public static func zeros(_ shape: [Int], dtype: ArrayDType = .float64) throws -> NDArray {
    try checkedElementCount(of: shape, operation: "zeros")
    return constant(shape, value: 0, dtype: dtype)
  }

  /// Create an array filled with ones. Equivalent to NumPy's `numpy.ones`.
  /// - Parameters:
  ///   - shape: Shape of the output array.
  ///   - dtype: Element type (default `.float64`).
  /// - Returns: A new one-filled `NDArray`.
  /// - Throws: `NDArrayError.invalidArgument` if `shape` has a negative length or is too large.
  public static func ones(_ shape: [Int], dtype: ArrayDType = .float64) throws -> NDArray {
    try checkedElementCount(of: shape, operation: "ones")
    return constant(shape, value: 1, dtype: dtype)
  }

  /// Create an array filled with a constant real value. Equivalent to NumPy's `numpy.full`.
  ///
  /// An `.int64` array truncates the value toward zero. As in NumPy, a value that does not
  /// fit, or `NaN`, is not refused here: it gives `Int64.min`.
  ///
  /// - Parameters:
  ///   - shape: Shape of the output array.
  ///   - value: Fill value.
  ///   - dtype: Element type (default `.float64`).
  /// - Returns: A new constant-filled `NDArray`.
  /// - Throws: `NDArrayError.invalidArgument` if `shape` has a negative length or is too large.
  public static func full(
    _ shape: [Int], value: Double, dtype: ArrayDType = .float64
  ) throws -> NDArray {
    try checkedElementCount(of: shape, operation: "full")
    return constant(shape, value: value, dtype: dtype)
  }

  /// Fill an array of a shape that is known to be valid.
  ///
  /// Inlined, so that the compiler sees a value of 0 and clears the memory in one call.
  @inline(__always)
  internal static func constant(_ shape: [Int], value: Double, dtype: ArrayDType) -> NDArray {
    let count = shape.reduce(1, *)
    let storage: ArrayStorage
    switch dtype {
    case .float64: storage = .float64([Double](repeating: value, count: count))
    case .int64: storage = .int64([Int64](repeating: Int64(casting: value), count: count))
    case .bool: storage = .bool([UInt8](repeating: value != 0 ? 1 : 0, count: count))
    case .complex128:
      storage = .complex128(
        real: [Double](repeating: value, count: count), imag: [Double](repeating: 0, count: count))
    case .date: storage = .date([Double](repeating: value, count: count))
    }
    return NDArray(shape: shape, storage: storage)
  }

  /// Create a `.complex128` array filled with a constant complex value.
  /// - Parameters:
  ///   - shape: Shape of the output array.
  ///   - real: Real part of the fill value.
  ///   - imag: Imaginary part of the fill value.
  /// - Returns: A new constant complex `NDArray`.
  /// - Throws: `NDArrayError.invalidArgument` if `shape` has a negative length or is too large.
  public static func full(_ shape: [Int], real: Double, imag: Double) throws -> NDArray {
    let size = try checkedElementCount(of: shape, operation: "full")
    let realData = [Double](repeating: real, count: size)
    let imagData = [Double](repeating: imag, count: size)
    return NDArray(shape: shape, storage: .complex128(real: realData, imag: imagData))
  }

  /// Create an "uninitialized" array of the given shape. Equivalent to NumPy's `numpy.empty`.
  ///
  /// In practice the storage is zero-filled. Callers should not rely on any particular initial
  /// value, matching NumPy's contract that empty arrays contain arbitrary data.
  ///
  /// - Parameters:
  ///   - shape: Shape of the output array.
  ///   - dtype: Element type (default `.float64`).
  /// - Returns: A new `NDArray` with unspecified element values.
  /// - Throws: `NDArrayError.invalidArgument` if `shape` has a negative length or is too large.
  public static func empty(_ shape: [Int], dtype: ArrayDType = .float64) throws -> NDArray {
    try checkedElementCount(of: shape, operation: "empty")
    return constant(shape, value: 0, dtype: dtype)
  }

  // MARK: - Range Creation

  /// Create a 1-D array of evenly spaced values within a half-open interval.
  ///
  /// Equivalent to NumPy's `numpy.arange`. Values are computed as
  /// `start + i * step` for `i = 0, 1, 2, …` while the result is strictly within
  /// `[start, stop)` (or `(stop, start]` when `step < 0`). Index-based generation
  /// avoids floating-point accumulation errors.
  ///
  /// With a fractional step NumPy can include `stop` because of rounding:
  /// `numpy.arange(1, 1.3, 0.1)` ends with `1.3`. This function never does.
  ///
  /// - Parameters:
  ///   - start: Start of the interval, inclusive (default `0`).
  ///   - stop: End of the interval, exclusive.
  ///   - step: Spacing between consecutive values (default `1`). Must be non-zero.
  /// - Returns: A 1-D `NDArray` of real values.
  /// - Throws: `NDArrayError.invalidArgument` if `step` is 0, or if the bounds and the step
  ///   do not give a number of values that fits in memory, as with `NaN` or an infinite bound.
  public static func arange(start: Double = 0, stop: Double, step: Double = 1) throws -> NDArray {
    guard step != 0 else {
      throw NDArrayError.invalidArgument(operation: "arange", reason: "step must not be 0")
    }
    // Calculate count to avoid floating-point accumulation errors
    let steps = (stop - start) / step
    guard !steps.isNaN else {
      throw NDArrayError.invalidArgument(
        operation: "arange", reason: "no length between \(start) and \(stop) by \(step)")
    }
    // An endless step still leaves the start, as in NumPy.
    if steps == 0 && steps.sign == .plus && start != stop { return NDArray([start]) }
    guard let count = Int(exactly: steps.rounded(.up)) else {
      throw NDArrayError.invalidArgument(
        operation: "arange", reason: "too many values from \(start) to \(stop) by \(step)")
    }
    guard count > 0 else { return NDArray([Double]()) }
    try checkedElementCount(of: [count], operation: "arange")

    // Use index-based calculation to avoid accumulation errors
    var values: [Double] = []
    values.reserveCapacity(count)
    for i in 0..<count {
      let value = start + Double(i) * step
      // The division above can round up to one value too many.
      if step > 0 ? value >= stop : value <= stop { break }
      values.append(value)
    }

    return NDArray(values)
  }

  /// Create a 1-D array of `num` evenly spaced values over a closed (or half-open) interval.
  ///
  /// Equivalent to NumPy's `numpy.linspace`. When `endpoint` is `true`, both `start`
  /// and `stop` are included and the spacing is `(stop - start) / (num - 1)`.
  /// When `endpoint` is `false`, `stop` is excluded and the spacing is
  /// `(stop - start) / num`.
  ///
  /// - Parameters:
  ///   - start: Starting value of the interval.
  ///   - stop: End value of the interval.
  ///   - num: Number of samples (default `50`). Must not be negative.
  ///   - endpoint: Whether to include `stop` as the last sample (default `true`).
  /// - Returns: A 1-D `NDArray` of `num` real values.
  /// - Throws: `NDArrayError.invalidArgument` if `num` is negative or too large.
  public static func linspace(
    start: Double, stop: Double, num: Int = 50, endpoint: Bool = true
  ) throws -> NDArray {
    try checkSampleCount(num, operation: "linspace")
    return NDArray(evenlySpaced(from: start, to: stop, num: num, endpoint: endpoint))
  }

  /// Check a number of samples that comes from the caller.
  private static func checkSampleCount(_ num: Int, operation: String) throws {
    guard num >= 0 else {
      throw NDArrayError.invalidArgument(
        operation: operation, reason: "the number of samples must not be negative, but is \(num)")
    }
    try checkedElementCount(of: [num], operation: operation)
  }

  /// The values of ``linspace(start:stop:num:endpoint:)`` for a valid number of samples.
  private static func evenlySpaced(
    from start: Double, to stop: Double, num: Int, endpoint: Bool = true
  ) -> [Double] {
    guard num > 1 else { return num == 1 ? [start] : [] }

    var data = [Double](repeating: 0, count: num)
    let divisor = endpoint ? Double(num - 1) : Double(num)

    for i in 0..<num {
      data[i] = start + (stop - start) * Double(i) / divisor
    }

    return data
  }

  /// Create a 1-D array of `num` values evenly spaced on a logarithmic scale.
  ///
  /// Equivalent to NumPy's `numpy.logspace`. Values are `base^linspace(start, stop, num)`.
  ///
  /// - Parameters:
  ///   - start: Exponent of the first value (`base^start`).
  ///   - stop: Exponent of the last value (`base^stop`).
  ///   - num: Number of samples (default `50`).
  ///   - base: Base of the logarithm (default `10`).
  /// - Returns: A 1-D `NDArray` of `num` real values.
  /// - Throws: `NDArrayError.invalidArgument` if `num` is negative or too large.
  public static func logspace(
    start: Double, stop: Double, num: Int = 50, base: Double = 10
  ) throws -> NDArray {
    try checkSampleCount(num, operation: "logspace")
    return NDArray(evenlySpaced(from: start, to: stop, num: num).map { pow(base, $0) })
  }

  /// Create a 1-D array of `num` values with geometric spacing between `start` and `stop`.
  ///
  /// Equivalent to NumPy's `numpy.geomspace`. The ratio between consecutive values is
  /// constant: `(stop / start)^(1 / (num - 1))`. The first and last values are exactly
  /// `start` and `stop`.
  ///
  /// Between bounds of opposite sign there is no real geometric sequence, so the values
  /// between them are `NaN`, as in NumPy.
  ///
  /// - Parameters:
  ///   - start: First value (must not be zero).
  ///   - stop: Last value (must not be zero).
  ///   - num: Number of samples (default `50`).
  /// - Returns: A 1-D `NDArray` of `num` geometrically spaced real values.
  /// - Throws: `NDArrayError.invalidArgument` if a bound is 0, or if `num` is negative or
  ///   too large.
  public static func geomspace(start: Double, stop: Double, num: Int = 50) throws -> NDArray {
    guard start != 0 && stop != 0 else {
      throw NDArrayError.invalidArgument(
        operation: "geomspace", reason: "a geometric sequence cannot include 0")
    }
    try checkSampleCount(num, operation: "geomspace")

    // The logarithm of a negative ratio is NaN, which is what belongs between bounds of
    // opposite sign.
    let sign = start.sign == .minus ? -1.0 : 1.0
    let exponents = evenlySpaced(
      from: Darwin.log10(sign * start), to: Darwin.log10(sign * stop), num: num)
    var values = exponents.map { sign * pow(10, $0) }

    // The exponents are rounded, so the powers can miss the bounds by a few digits.
    if num > 0 { values[0] = start }
    if num > 1 && !start.isNaN { values[num - 1] = stop }
    return NDArray(values)
  }

  // MARK: - Identity and Diagonal

  /// Create an `n × n` identity matrix. Equivalent to NumPy's `numpy.eye`.
  /// - Parameters:
  ///   - n: Number of rows (and columns).
  ///   - dtype: Element type (default `.float64`).
  /// - Returns: A 2-D `NDArray` with ones on the main diagonal and zeros elsewhere.
  /// - Throws: `NDArrayError.invalidArgument` if `n` is negative or too large.
  public static func eye(_ n: Int, dtype: ArrayDType = .float64) throws -> NDArray {
    try checkedElementCount(of: [n, n], operation: "eye")
    return try diag(constant([n], value: 1, dtype: dtype))
  }

  /// Create an `n × n` identity matrix. Alias for ``eye(_:dtype:)``.
  ///
  /// Equivalent to NumPy's `numpy.identity`.
  ///
  /// - Parameters:
  ///   - n: Number of rows (and columns).
  ///   - dtype: Element type (default `.float64`).
  /// - Returns: A 2-D `NDArray` identity matrix.
  /// - Throws: `NDArrayError.invalidArgument` if `n` is negative or too large.
  public static func identity(_ n: Int, dtype: ArrayDType = .float64) throws -> NDArray {
    try eye(n, dtype: dtype)
  }

  /// Create a diagonal matrix from a 1-D array, or extract a diagonal from a 2-D array.
  ///
  /// Equivalent to NumPy's `numpy.diag`. Preserves the dtype.
  ///
  /// - When `values` is 1-D: returns a square matrix with `values` placed on diagonal `k`.
  /// - When `values` is 2-D: returns the 1-D array of elements on diagonal `k`.
  ///
  /// - Parameters:
  ///   - values: Source array (must be 1-D or 2-D).
  ///   - k: Diagonal offset — `0` for the main diagonal, positive for super-diagonals,
  ///     negative for sub-diagonals (default `0`).
  /// - Returns: A diagonal matrix or the extracted diagonal values. A diagonal outside a
  ///   2-D array is empty.
  /// - Throws: `NDArrayError.invalidArgument` if `values` is neither 1-D nor 2-D, or if the
  ///   matrix would be too large.
  public static func diag(_ values: NDArray, k: Int = 0) throws -> NDArray {
    switch values.ndim {
    case 1:
      let (n, overflow) = k.magnitude.addingReportingOverflow(UInt(values.size))
      guard !overflow, let n = Int(exactly: n) else {
        throw NDArrayError.invalidArgument(
          operation: "diag", reason: "a matrix with a diagonal at \(k) is too large")
      }
      try checkedElementCount(of: [n, n], operation: "diag")
      // Neighbours on a diagonal of an n × n matrix are n + 1 elements apart.
      let copy = StridedCopy(
        shape: values.shape, sourceStrides: [1],
        targetStart: k >= 0 ? k : -k * n, targetStrides: [n + 1])
      return assembled(shape: [n, n], dtype: values.dtype, blocks: [(source: values, copy: copy)])
    case 2:
      let rows = values.shape[0]
      let cols = values.shape[1]
      guard k < cols && k > -rows else { return values.gathered(shape: [0], strides: [1]) }
      let startRow = Swift.max(0, -k)
      let startCol = Swift.max(0, k)
      return values.gathered(
        shape: [Swift.min(rows - startRow, cols - startCol)],
        start: startRow * cols + startCol, strides: [cols + 1])
    default:
      throw NDArrayError.invalidArgument(
        operation: "diag",
        reason: "needs a 1-D or 2-D array, not one of shape \(values.shape)")
    }
  }

  // MARK: - Random Arrays

  /// Create an array of random values drawn from a uniform distribution on `[0, 1)`.
  ///
  /// Equivalent to NumPy's `numpy.random.random`.
  ///
  /// - Parameter shape: Shape of the output array.
  /// - Returns: A real `NDArray` with values in `[0, 1)`.
  /// - Throws: `NDArrayError.invalidArgument` if `shape` has a negative length or is too large.
  public static func random(_ shape: [Int]) throws -> NDArray {
    let size = try checkedElementCount(of: shape, operation: "random")
    var data = [Double](repeating: 0, count: size)
    for i in 0..<size {
      data[i] = Double.random(in: 0..<1)
    }
    return NDArray(shape: shape, storage: .float64(data))
  }

  /// Create an array of random values drawn from the standard normal distribution (μ=0, σ=1).
  ///
  /// Uses the Box-Muller transform. Equivalent to NumPy's `numpy.random.randn`.
  ///
  /// - Parameter shape: Shape of the output array.
  /// - Returns: A real `NDArray` with normally distributed values.
  /// - Throws: `NDArrayError.invalidArgument` if `shape` has a negative length or is too large.
  public static func randn(_ shape: [Int]) throws -> NDArray {
    let size = try checkedElementCount(of: shape, operation: "randn")
    var data = [Double](repeating: 0, count: size)

    // Box-Muller transform for normal distribution
    for i in Swift.stride(from: 0, to: size - 1, by: 2) {
      let u1 = Double.random(in: Double.leastNonzeroMagnitude..<1)
      let u2 = Double.random(in: 0..<1)
      let r = Darwin.sqrt(-2 * Darwin.log(u1))
      let theta = 2 * .pi * u2
      data[i] = r * Darwin.cos(theta)
      data[i + 1] = r * Darwin.sin(theta)
    }

    // Handle odd size
    if size % 2 == 1 {
      let u1 = Double.random(in: Double.leastNonzeroMagnitude..<1)
      let u2 = Double.random(in: 0..<1)
      let r = Darwin.sqrt(-2 * Darwin.log(u1))
      let theta = 2 * .pi * u2
      data[size - 1] = r * Darwin.cos(theta)
    }

    return NDArray(shape: shape, storage: .float64(data))
  }

  /// Create an array of random integers drawn uniformly from `[low, high)`.
  ///
  /// Equivalent to NumPy's `numpy.random.randint`. Values are stored as `Double`.
  ///
  /// - Parameters:
  ///   - low: Lower bound (inclusive).
  ///   - high: Upper bound (exclusive).
  ///   - shape: Shape of the output array.
  /// - Returns: A real `NDArray` with random integer values cast to `Double`.
  /// - Throws: `NDArrayError.invalidArgument` if `low` is not less than `high` and there are
  ///   values to draw, or if `shape` has a negative length or is too large.
  public static func randint(low: Int, high: Int, shape: [Int]) throws -> NDArray {
    let size = try checkedElementCount(of: shape, operation: "randint")
    guard low < high || size == 0 else {
      throw NDArrayError.invalidArgument(
        operation: "randint", reason: "no integers from \(low) up to, but not including, \(high)")
    }
    var data = [Double](repeating: 0, count: size)
    for i in 0..<size {
      data[i] = Double(Int.random(in: low..<high))
    }
    return NDArray(shape: shape, storage: .float64(data))
  }

  // MARK: - Like Functions

  /// Create a zero-filled array with the same shape and dtype as `other`.
  /// Equivalent to NumPy's `numpy.zeros_like`.
  /// - Parameter other: Array whose shape and dtype are used.
  /// - Returns: A new zero-filled `NDArray`.
  public static func zerosLike(_ other: NDArray) -> NDArray {
    constant(other.shape, value: 0, dtype: other.dtype)
  }

  /// Create a one-filled array with the same shape and dtype as `other`.
  /// Equivalent to NumPy's `numpy.ones_like`.
  /// - Parameter other: Array whose shape and dtype are used.
  /// - Returns: A new one-filled `NDArray`.
  public static func onesLike(_ other: NDArray) -> NDArray {
    constant(other.shape, value: 1, dtype: other.dtype)
  }

  /// Create an "uninitialized" array with the same shape and dtype as `other`.
  /// Equivalent to NumPy's `numpy.empty_like`.
  /// - Parameter other: Array whose shape and dtype are used.
  /// - Returns: A new `NDArray` with unspecified element values.
  public static func emptyLike(_ other: NDArray) -> NDArray {
    constant(other.shape, value: 0, dtype: other.dtype)
  }

  /// Create a constant-filled array with the same shape and dtype as `other`.
  /// Equivalent to NumPy's `numpy.full_like`. The value is converted as in
  /// ``full(_:value:dtype:)``.
  /// - Parameters:
  ///   - other: Array whose shape and dtype are used.
  ///   - value: Fill value.
  /// - Returns: A new constant-filled `NDArray`.
  public static func fullLike(_ other: NDArray, value: Double) -> NDArray {
    constant(other.shape, value: value, dtype: other.dtype)
  }

  // MARK: - Complex Array Creation

  /// Create a `.complex128` array from two real arrays representing real and imaginary parts.
  ///
  /// Equivalent to NumPy's `real + 1j * imag`. Both arrays must have identical shapes.
  ///
  /// - Parameters:
  ///   - real: Array of real components.
  ///   - imag: Array of imaginary components.
  /// - Returns: A new `.complex128` `NDArray`.
  /// - Throws: `NDArrayError.unsupportedDtype` if either array holds dates;
  ///   `NDArrayError.shapeMismatch` if the shapes differ.
  public static func complexArray(real: NDArray, imag: NDArray) throws -> NDArray {
    try requireComplexParts(real, imag, operation: "complexArray")
    return NDArray(shape: real.shape, storage: .complex128(real: real.real, imag: imag.real))
  }

  /// Create a `.complex128` array from polar coordinates (magnitude and phase angle).
  ///
  /// Each element is computed as `magnitude * (cos(phase) + i * sin(phase))`.
  /// Both arrays must have identical shapes.
  ///
  /// - Parameters:
  ///   - magnitude: Array of magnitudes (radii). Non-negative values expected.
  ///   - phase: Array of phase angles in radians.
  /// - Returns: A new `.complex128` `NDArray`.
  /// - Throws: `NDArrayError.unsupportedDtype` if either array holds dates;
  ///   `NDArrayError.shapeMismatch` if the shapes differ.
  public static func fromPolar(magnitude: NDArray, phase: NDArray) throws -> NDArray {
    try requireComplexParts(magnitude, phase, operation: "fromPolar")

    var realData = [Double](repeating: 0, count: magnitude.size)
    var imagData = [Double](repeating: 0, count: magnitude.size)

    let (radii, angles) = (magnitude.real, phase.real)
    for i in 0..<magnitude.size {
      let r = radii[i]
      let theta = angles[i]
      realData[i] = r * Darwin.cos(theta)
      imagData[i] = r * Darwin.sin(theta)
    }

    return NDArray(shape: magnitude.shape, storage: .complex128(real: realData, imag: imagData))
  }

  /// Check two arrays that together give the elements of a complex one.
  private static func requireComplexParts(
    _ a: NDArray, _ b: NDArray, operation: String
  ) throws {
    for array in [a, b] where array.dtype == .date {
      throw NDArrayError.unsupportedDtype(operation: operation, dtype: .date)
    }
    guard a.shape == b.shape else {
      throw NDArrayError.shapeMismatch(operation: operation, shapes: [a.shape, b.shape])
    }
  }

  // MARK: - Meshgrid

  /// Create coordinate matrices from coordinate vectors.
  ///
  /// Mirrors NumPy's `meshgrid` with support for both Cartesian (`"xy"`) and
  /// matrix (`"ij"`) index conventions.
  ///
  /// - Parameters:
  ///   - x: 1D array of x (or first) coordinates.
  ///   - y: 1D array of y (or second) coordinates.
  ///   - indexing: Index convention. `"xy"` (default) produces Cartesian output
  ///     where X varies along columns and Y along rows, matching standard plot
  ///     axes. `"ij"` produces matrix output where the first input varies along
  ///     rows and the second along columns.
  /// - Returns: Tuple of (X, Y) coordinate arrays with shape `[ny, nx]` for
  ///   `"xy"` indexing or `[nx, ny]` for `"ij"` indexing.
  /// - Throws: `NDArrayError.invalidArgument` if `indexing` is neither `"xy"` nor `"ij"`, or
  ///   if the results would be too large.
  public static func meshgrid(
    x: NDArray,
    y: NDArray,
    indexing: String = "xy"
  ) throws -> (NDArray, NDArray) {
    guard indexing == "xy" || indexing == "ij" else {
      throw NDArrayError.invalidArgument(
        operation: "meshgrid", reason: "indexing must be \"xy\" or \"ij\", not \"\(indexing)\"")
    }
    let nx = x.size
    let ny = y.size
    try checkedElementCount(of: [nx, ny], operation: "meshgrid")
    let (xValues, yValues) = (x.real, y.real)

    if indexing == "ij" {
      // Matrix indexing: first input (x) along rows, second (y) along columns.
      // Output shape: [nx, ny]
      var xData = [Double](repeating: 0, count: nx * ny)
      var yData = [Double](repeating: 0, count: nx * ny)

      for i in 0..<nx {
        for j in 0..<ny {
          xData[i * ny + j] = xValues[i]
          yData[i * ny + j] = yValues[j]
        }
      }

      return (
        NDArray(shape: [nx, ny], storage: .float64(xData)),
        NDArray(shape: [nx, ny], storage: .float64(yData))
      )
    }

    // Cartesian indexing (default "xy"): X varies along columns, Y along rows.
    // Output shape: [ny, nx]
    var xData = [Double](repeating: 0, count: ny * nx)
    var yData = [Double](repeating: 0, count: ny * nx)

    for j in 0..<ny {
      for i in 0..<nx {
        xData[j * nx + i] = xValues[i]
        yData[j * nx + i] = yValues[j]
      }
    }

    return (
        NDArray(shape: [ny, nx], storage: .float64(xData)),
        NDArray(shape: [ny, nx], storage: .float64(yData))
      )
  }
}

// MARK: - Convenience Initializers

extension NDArray {

  /// Create a 1-D `NDArray` directly from a Swift `[Double]`.
  /// - Parameter data: Elements in order.
  public init(_ data: [Double]) {
    self.init(shape: [data.count], storage: .float64(data))
  }

  /// Create a 2-D `NDArray` from a row-major nested Swift array.
  ///
  /// - Parameter data: 2-D nested array where `data[row][col]` gives the element value.
  /// - Throws: `NDArrayError.invalidArgument` if the rows do not all have the same length.
  public init(_ data: [[Double]]) throws {
    let rows = data.count
    let cols = data.first?.count ?? 0
    for (i, row) in data.enumerated() {
      guard row.count == cols else {
        throw NDArrayError.invalidArgument(
          operation: "NDArray", reason: "row \(i) has \(row.count) elements, row 0 has \(cols)")
      }
    }
    var flat: [Double] = []
    flat.reserveCapacity(rows * cols)
    for row in data {
      flat.append(contentsOf: row)
    }
    self.init(shape: [rows, cols], storage: .float64(flat))
  }

  /// Create a 3-D `NDArray` from a depth-major nested Swift array.
  ///
  /// - Parameter data: 3-D nested array where `data[plane][row][col]` gives the element value.
  /// - Throws: `NDArrayError.invalidArgument` if the planes do not all have the same number
  ///   of rows, or the rows not all the same length.
  public init(_ data: [[[Double]]]) throws {
    let d0 = data.count
    let d1 = data.first?.count ?? 0
    let d2 = data.first?.first?.count ?? 0
    for (i, plane) in data.enumerated() {
      guard plane.count == d1 else {
        throw NDArrayError.invalidArgument(
          operation: "NDArray", reason: "plane \(i) has \(plane.count) rows, plane 0 has \(d1)")
      }
      for (j, row) in plane.enumerated() {
        guard row.count == d2 else {
          throw NDArrayError.invalidArgument(
            operation: "NDArray",
            reason: "row \(j) of plane \(i) has \(row.count) elements, not \(d2)")
        }
      }
    }
    var flat: [Double] = []
    flat.reserveCapacity(d0 * d1 * d2)
    for plane in data {
      for row in plane {
        flat.append(contentsOf: row)
      }
    }
    self.init(shape: [d0, d1, d2], storage: .float64(flat))
  }
}
