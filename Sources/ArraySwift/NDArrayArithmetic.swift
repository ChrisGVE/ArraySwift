//
//  NDArrayArithmetic.swift
//  ArraySwift
//
//  Arithmetic operations for NDArray using vDSP
//

import Accelerate
import Foundation

// MARK: - Arithmetic Operations

extension NDArray {

  // MARK: - Negation

  /// Negate all elements.
  public func negated() -> NDArray {
    switch storage {
    case .int64(let d):
      return NDArray(shape: shape, storage: .int64(d.map { 0 &- $0 }))
    case .bool(let d):
      // Negating bool treats false(0) as 0 and true(1) as -1 after int promotion
      return NDArray(shape: shape, storage: .int64(d.map { Int64(0) &- Int64($0) }))
    case .complex128(let r, let im):
      var negR = [Double](repeating: 0, count: size)
      var negI = [Double](repeating: 0, count: size)
      vDSP_vnegD(r, 1, &negR, 1, vDSP_Length(size))
      vDSP_vnegD(im, 1, &negI, 1, vDSP_Length(size))
      return NDArray(shape: shape, storage: .complex128(real: negR, imag: negI))
    default:
      var result = [Double](repeating: 0, count: size)
      vDSP_vnegD(real, 1, &result, 1, vDSP_Length(size))
      return NDArray(shape: shape, storage: .float64(result))
    }
  }

  // MARK: - Element-wise Binary Operations

  /// Add two arrays element-wise.
  ///
  /// Promotes operands to their common dtype before operating. Supports
  /// broadcasting, complex, int64, and bool arrays.
  public func add(_ other: NDArray) -> NDArray {
    arithmetic(.add, other)
  }

  /// Subtract two arrays element-wise.
  ///
  /// Promotes operands to their common dtype before operating. Supports
  /// broadcasting, complex, int64, and bool arrays.
  public func subtract(_ other: NDArray) -> NDArray {
    arithmetic(.subtract, other)
  }

  /// Multiply two arrays element-wise.
  ///
  /// Promotes operands to their common dtype before operating. Supports
  /// broadcasting, complex, int64, and bool arrays.
  public func multiply(_ other: NDArray) -> NDArray {
    arithmetic(.multiply, other)
  }

  /// Divide two arrays element-wise. Equivalent to NumPy's `numpy.divide`.
  ///
  /// The result is complex if either operand is, and `.float64` otherwise: two `.int64`
  /// arrays keep the fraction, and a zero divisor gives an infinity or `NaN`. For whole
  /// quotients use ``floorDivide(_:)``. Supports broadcasting.
  public func divide(_ other: NDArray) -> NDArray {
    arithmetic(.divide, other)
  }

  /// Promote both operands to their common dtype and apply that dtype's kernel.
  private func arithmetic(_ operation: ArithmeticOperation, _ other: NDArray) -> NDArray {
    switch ArrayDType.promote(dtype, other.dtype) {
    case .complex128:
      return broadcastComplexArithmetic(operation, promoteToComplex(), other.promoteToComplex())
    case .int64:
      return NDArray.int64Arithmetic(
        operation, promoted(to: .int64), other.promoted(to: .int64))
    default:
      return broadcastArithmetic(
        operation, promoted(to: .float64), other.promoted(to: .float64))
    }
  }

  /// Raise every element to a scalar power. Equivalent to NumPy's `numpy.power`.
  ///
  /// Complex arrays use the principal branch and return a complex result. For real
  /// arrays a negative base with a fractional exponent gives `NaN`, as in NumPy;
  /// convert with ``promoteToComplex()`` first to get the complex root.
  ///
  /// - Parameter exponent: Scalar exponent applied to each element.
  /// - Returns: An `NDArray` of powered values, complex if `self` is complex.
  public func power(_ exponent: Double) -> NDArray {
    let result = power(NDArray(shape: [1], storage: .float64([exponent])))
    return NDArray(shape: shape, storage: result.storage)
  }

  /// Element-wise power with broadcasting. Equivalent to NumPy's `numpy.power`.
  ///
  /// If either operand is complex the result is complex, on the principal branch.
  ///
  /// - Parameter other: Exponent array (broadcast-compatible).
  /// - Returns: An `NDArray` where each element is `self[i] ** other[i]`.
  public func power(_ other: NDArray) -> NDArray {
    guard isComplex || other.isComplex else { return broadcastPower(self, other) }
    return broadcastComplexMap(promoteToComplex(), other.promoteToComplex(), complexPow)
  }

  // MARK: - Scalar Operations

  /// Add a scalar to every element. Uses vDSP for vectorised execution.
  /// - Parameter scalar: Value to add.
  /// - Returns: A new `NDArray` with the scalar added to each element.
  public func add(_ scalar: Double) -> NDArray {
    var result = [Double](repeating: 0, count: size)
    var s = scalar
    vDSP_vsaddD(real, 1, &s, &result, 1, vDSP_Length(size))
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Subtract a scalar from every element.
  /// - Parameter scalar: Value to subtract.
  /// - Returns: A new `NDArray` with the scalar subtracted from each element.
  public func subtract(_ scalar: Double) -> NDArray {
    add(-scalar)
  }

  /// Multiply every element by a scalar. Uses vDSP for vectorised execution.
  /// - Parameter scalar: Scaling factor.
  /// - Returns: A new `NDArray` with each element multiplied by the scalar.
  public func multiply(_ scalar: Double) -> NDArray {
    var result = [Double](repeating: 0, count: size)
    var s = scalar
    vDSP_vsmulD(real, 1, &s, &result, 1, vDSP_Length(size))
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Divide every element by a scalar. Uses vDSP for vectorised execution.
  /// - Parameter scalar: Divisor.
  /// - Returns: A new `NDArray` with each element divided by the scalar.
  public func divide(_ scalar: Double) -> NDArray {
    var result = [Double](repeating: 0, count: size)
    var s = scalar
    // vDSP_vsdivD multiplies by the reciprocal, which rounds differently.
    vDSP_vdivD(&s, 0, real, 1, &result, 1, vDSP_Length(size))
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Compute `scalar / x` for every element `x`. Uses vDSP for vectorised execution.
  /// - Parameter scalar: Dividend.
  /// - Returns: A new `NDArray` where each element is `scalar / element`.
  public func scalarDivide(_ scalar: Double) -> NDArray {
    var result = [Double](repeating: 0, count: size)
    var s = scalar
    vDSP_svdivD(&s, real, 1, &result, 1, vDSP_Length(size))
    return NDArray(shape: shape, storage: .float64(result))
  }

  // MARK: - Floor Division and Modulo Operations

  /// Element-wise quotient rounded toward negative infinity. Equivalent to NumPy's
  /// `numpy.floor_divide` and Python's `//`, which starts a comment in Swift.
  ///
  /// Two `.int64` or `.bool` arrays give `.int64`, where a zero divisor gives 0 and the
  /// one quotient that does not fit, `Int64.min` by -1, wraps. Any other pair gives
  /// `.float64`, where a zero divisor gives an infinity or `NaN`.
  ///
  /// ```swift
  /// let a = NDArray(shape: [2], int64Data: [7, -7])
  /// let b = NDArray(shape: [1], int64Data: [2])
  /// try a.floorDivide(b)  // [3, -4]
  /// ```
  ///
  /// - Parameter other: Divisor array (broadcast-compatible).
  /// - Returns: An `NDArray` of whole quotients.
  /// - Throws: `NDArrayError.unsupportedDtype` if either array is complex or holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible.
  public func floorDivide(_ other: NDArray) throws -> NDArray {
    for dtype in [dtype, other.dtype] where dtype == .complex128 || dtype == .date {
      throw NDArrayError.unsupportedDtype(operation: "floorDivide", dtype: dtype)
    }
    guard BroadcastPlan.commonShape(shape, other.shape) != nil else {
      throw NDArrayError.broadcastFailure(shapes: [shape, other.shape])
    }
    if dtype == .float64 || other.dtype == .float64 {
      return broadcastMap(self, other, floorQuotient)
    }
    return NDArray.int64FloorDivide(promoted(to: .int64), other.promoted(to: .int64))
  }

  /// Element-wise truncating remainder (C-style `%`). Equivalent to NumPy's `numpy.fmod`.
  ///
  /// The result has the same sign as the dividend. For Python-style (floor) modulo use
  /// ``floorMod(_:)``.
  ///
  /// - Parameter other: Divisor array (broadcast-compatible).
  /// - Returns: A real `NDArray` of remainders.
  public func mod(_ other: NDArray) -> NDArray {
    broadcastMap(self, other) { $0.truncatingRemainder(dividingBy: $1) }
  }

  /// Element-wise floor modulo (Python-style `%`). Equivalent to NumPy's `numpy.mod`.
  ///
  /// The result has the same sign as the divisor, matching Python's `%` semantics.
  ///
  /// - Parameter other: Divisor array (broadcast-compatible).
  /// - Returns: A real `NDArray` of floor remainders.
  public func floorMod(_ other: NDArray) -> NDArray {
    broadcastMap(self, other) { dividend, divisor in
      let remainder = dividend.truncatingRemainder(dividingBy: divisor)
      // Adjust for Python-style modulo
      return remainder != 0 && (remainder < 0) != (divisor < 0) ? remainder + divisor : remainder
    }
  }

  // MARK: - Dot Product

  /// Compute the dot product of two arrays.
  /// - For 1-D arrays: inner product of vectors (complex-aware)
  /// - For 2-D arrays: matrix multiplication (complex-aware)
  /// - For N-D arrays: sum product over last axis of a and second-to-last of b
  public func dot(_ other: NDArray) -> NDArray {
    let useComplex = isComplex || other.isComplex
    let a = useComplex ? promoteToComplex() : self
    let b = useComplex ? other.promoteToComplex() : other

    // 1D x 1D: inner product
    if a.ndim == 1 && b.ndim == 1 {
      precondition(a.size == b.size, "Vectors must have same length for dot product")
      if useComplex {
        return complexDot1D(a, b)
      }
      var result: Double = 0
      vDSP_dotprD(a.real, 1, b.real, 1, &result, vDSP_Length(a.size))
      return NDArray(shape: [1], storage: .float64([result]))
    }

    // 2D x 2D: matrix multiplication
    if a.ndim == 2 && b.ndim == 2 {
      return a.matmul(b)
    }

    // 2D x 1D: matrix-vector multiplication
    if a.ndim == 2 && b.ndim == 1 {
      precondition(a.shape[1] == b.size, "Inner dimensions must match")
      return a.matvec(b)
    }

    // 1D x 2D: vector-matrix multiplication
    if a.ndim == 1 && b.ndim == 2 {
      precondition(a.size == b.shape[0], "Inner dimensions must match")
      return a.vecmat(b)
    }

    // General N-D case
    return a.generalDot(b)
  }

  /// Matrix multiplication (2D x 2D). Supports complex arrays.
  public func matmul(_ other: NDArray) -> NDArray {
    precondition(ndim == 2 && other.ndim == 2, "Both arrays must be 2D for matmul")
    precondition(
      shape[1] == other.shape[0], "Inner dimensions must match: \(shape[1]) != \(other.shape[0])")

    let m = shape[0]
    let k = shape[1]
    let n = other.shape[1]

    // vDSP stops the program for an empty matrix. A sum over nothing is zero.
    guard m > 0 && k > 0 && n > 0 else {
      return NDArray.constant(
        [m, n], value: 0, dtype: isComplex || other.isComplex ? .complex128 : .float64)
    }

    if isComplex || other.isComplex {
      let a = promoteToComplex()
      let b = other.promoteToComplex()
      return complexMatmul(a, b, m: m, k: k, n: n)
    }

    var result = [Double](repeating: 0, count: m * n)
    vDSP_mmulD(
      real, 1, other.real, 1, &result, 1,
      vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
    return NDArray(shape: [m, n], storage: .float64(result))
  }

  /// Matrix-vector multiplication (2D x 1D). Supports complex arrays.
  private func matvec(_ vec: NDArray) -> NDArray {
    let m = shape[0]
    let n = shape[1]
    let (matReal, vecReal) = (real, vec.real)

    if isComplex || vec.isComplex {
      let matImag = imag ?? [Double](repeating: 0, count: size)
      let vecImag = vec.imag ?? [Double](repeating: 0, count: vec.size)
      var resultReal = [Double](repeating: 0, count: m)
      var resultImag = [Double](repeating: 0, count: m)
      for i in 0..<m {
        for j in 0..<n {
          let ar = matReal[i * n + j]
          let ai = matImag[i * n + j]
          let br = vecReal[j]
          let bi = vecImag[j]
          resultReal[i] += ar * br - ai * bi
          resultImag[i] += ar * bi + ai * br
        }
      }
      return NDArray(shape: [m], storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = [Double](repeating: 0, count: m)
    for i in 0..<m {
      for j in 0..<n {
        result[i] += matReal[i * n + j] * vecReal[j]
      }
    }
    return NDArray(shape: [m], storage: .float64(result))
  }

  /// Vector-matrix multiplication (1D x 2D). Supports complex arrays.
  private func vecmat(_ mat: NDArray) -> NDArray {
    let m = mat.shape[0]
    let n = mat.shape[1]
    let (vecReal, matReal) = (real, mat.real)

    if isComplex || mat.isComplex {
      let vecImag = imag ?? [Double](repeating: 0, count: size)
      let matImag = mat.imag ?? [Double](repeating: 0, count: mat.size)
      var resultReal = [Double](repeating: 0, count: n)
      var resultImag = [Double](repeating: 0, count: n)
      for j in 0..<n {
        for i in 0..<m {
          let ar = vecReal[i]
          let ai = vecImag[i]
          let br = matReal[i * n + j]
          let bi = matImag[i * n + j]
          resultReal[j] += ar * br - ai * bi
          resultImag[j] += ar * bi + ai * br
        }
      }
      return NDArray(shape: [n], storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = [Double](repeating: 0, count: n)
    for j in 0..<n {
      for i in 0..<m {
        result[j] += vecReal[i] * matReal[i * n + j]
      }
    }
    return NDArray(shape: [n], storage: .float64(result))
  }

  /// General N-D dot product: sum over last axis of a and second-to-last of b.
  private func generalDot(_ other: NDArray) -> NDArray {
    // Sum over last axis of self and second-to-last axis of other
    // For now, implement a simplified version for common cases
    let aLastAxis = ndim - 1
    let bSecondLastAxis = other.ndim >= 2 ? other.ndim - 2 : 0

    precondition(
      shape[aLastAxis] == other.shape[bSecondLastAxis],
      "Contracting dimensions must match")

    // Build result shape: a.shape[:-1] + b.shape[:-2] + b.shape[-1:]
    var resultShape: [Int] = []
    for i in 0..<(ndim - 1) {
      resultShape.append(shape[i])
    }
    if other.ndim >= 2 {
      for i in 0..<(other.ndim - 2) {
        resultShape.append(other.shape[i])
      }
      resultShape.append(other.shape[other.ndim - 1])
    }
    if resultShape.isEmpty { resultShape = [1] }

    let k = shape[aLastAxis]  // contracting dimension

    // Compute the product
    let aOuterSize = shape.dropLast().reduce(1, *)
    let bOuterSize =
      other.ndim >= 2 ? other.shape.dropLast(2).reduce(1, *) * other.shape[other.ndim - 1] : 1

    var resultData = [Double](repeating: 0, count: resultShape.reduce(1, *))

    // Simple nested loop implementation
    let aStride = k
    let bColStride = other.ndim >= 2 ? other.shape[other.ndim - 1] : 1
    let bRowStride = other.ndim >= 2 ? k * bColStride : k
    let (aReal, bReal) = (real, other.real)

    for i in 0..<aOuterSize {
      for j in 0..<bOuterSize {
        var sum: Double = 0
        for m in 0..<k {
          let aIdx = i * aStride + m
          let bIdx: Int
          if other.ndim == 1 {
            bIdx = m
          } else {
            let bOuter = j / bColStride
            let bInner = j % bColStride
            bIdx = bOuter * bRowStride + m * bColStride + bInner
          }
          if aIdx < aReal.count && bIdx < bReal.count {
            sum += aReal[aIdx] * bReal[bIdx]
          }
        }
        let resultIdx = i * bOuterSize + j
        if resultIdx < resultData.count {
          resultData[resultIdx] = sum
        }
      }
    }

    return NDArray(shape: resultShape, storage: .float64(resultData))
  }

  // MARK: - Cross Product

  /// Compute the cross product of two 3D vectors.
  /// Returns a vector perpendicular to both inputs.
  public func cross(_ other: NDArray) -> NDArray {
    precondition(size == 3 && other.size == 3, "Cross product requires 3-element vectors")

    let a = real
    let b = other.real

    // a × b = [a2*b3 - a3*b2, a3*b1 - a1*b3, a1*b2 - a2*b1]
    let result = [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ]

    return NDArray(shape: [3], storage: .float64(result))
  }

  // MARK: - Inner Product

  /// Compute the inner product of two arrays. Equivalent to NumPy's `numpy.inner`.
  ///
  /// - For 1-D inputs: same as ``dot(_:)``.
  /// - For N-D inputs: contracts the last axis of both arrays, producing a result
  ///   with shape `self.shape[:-1] + other.shape[:-1]`.
  ///
  /// - Parameter other: Second operand. Last dimensions must match.
  /// - Returns: A new `NDArray` inner product.
  public func inner(_ other: NDArray) -> NDArray {
    if ndim == 1 && other.ndim == 1 {
      return dot(other)
    }

    // Sum over last axis of both arrays
    precondition(
      shape[ndim - 1] == other.shape[other.ndim - 1],
      "Last dimensions must match for inner product")

    // Build result shape
    var resultShape: [Int] = []
    for i in 0..<(ndim - 1) {
      resultShape.append(shape[i])
    }
    for i in 0..<(other.ndim - 1) {
      resultShape.append(other.shape[i])
    }
    if resultShape.isEmpty { resultShape = [1] }

    let k = shape[ndim - 1]  // contracting dimension
    let aOuterSize = shape.dropLast().reduce(1, *)
    let bOuterSize = other.shape.dropLast().reduce(1, *)
    let (aReal, bReal) = (real, other.real)

    var resultData = [Double](repeating: 0, count: resultShape.reduce(1, *))

    for i in 0..<aOuterSize {
      for j in 0..<bOuterSize {
        var sum: Double = 0
        for m in 0..<k {
          sum += aReal[i * k + m] * bReal[j * k + m]
        }
        resultData[i * bOuterSize + j] = sum
      }
    }

    return NDArray(shape: resultShape, storage: .float64(resultData))
  }

  // MARK: - Outer Product

  /// Compute the outer product of two vectors. Equivalent to NumPy's `numpy.outer`.
  ///
  /// Both inputs are first flattened to 1-D. Returns a 2-D matrix `C` where
  /// `C[i, j] = self[i] * other[j]`.
  ///
  /// - Parameter other: Second vector.
  /// - Returns: A 2-D `NDArray` of shape `[self.size, other.size]`.
  public func outer(_ other: NDArray) -> NDArray {
    // Row-major storage is already the flattened order.
    let (a, b) = (real, other.real)

    var result = [Double](repeating: 0, count: a.count * b.count)

    for i in 0..<a.count {
      for j in 0..<b.count {
        result[i * b.count + j] = a[i] * b[j]
      }
    }

    return NDArray(shape: [a.count, b.count], storage: .float64(result))
  }
}

// MARK: - Complex Dot / Matmul Helpers

/// 1-D complex inner product: sum(a_r*b_r - a_i*b_i) + i*sum(a_r*b_i + a_i*b_r).
private func complexDot1D(_ a: NDArray, _ b: NDArray) -> NDArray {
  let n = a.size
  let (aReal, aImag) = (a.real, a.imag!)
  let (bReal, bImag) = (b.real, b.imag!)
  var sumR = 0.0
  var sumI = 0.0
  for idx in 0..<n {
    sumR += aReal[idx] * bReal[idx] - aImag[idx] * bImag[idx]
    sumI += aReal[idx] * bImag[idx] + aImag[idx] * bReal[idx]
  }
  return NDArray(shape: [1], storage: .complex128(real: [sumR], imag: [sumI]))
}

/// 2-D complex matrix multiply using vDSP_zmmulD.
/// A is m×k, B is k×n, result C is m×n.
private func complexMatmul(_ a: NDArray, _ b: NDArray, m: Int, k: Int, n: Int) -> NDArray {
  makeComplexArray(shape: [m, n]) { result in
    withSplitComplex(a) { splitA in
      withSplitComplex(b) { splitB in
        var (splitA, splitB, result) = (splitA, splitB, result)
        vDSP_zmmulD(
          &splitA, 1, &splitB, 1, &result, 1,
          vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
      }
    }
  }
}

// MARK: - Complex Power

/// `base ** exponent` for one complex number, on the principal branch.
private func complexPow(
  _ base: (re: Double, im: Double), _ exponent: (re: Double, im: Double)
) -> (Double, Double) {
  if exponent.re == 0 && exponent.im == 0 { return (1, 0) }
  if base.re == 0 && base.im == 0 {
    // 0 ** w tends to 0 when Re(w) > 0 and is undefined otherwise.
    return exponent.re > 0 ? (0, 0) : (.nan, .nan)
  }

  // Repeated multiplication is exact for small integer results such as (1+2i)²,
  // which the exponential form below would only approximate.
  let largestMultipliedExponent = 100.0
  if exponent.im == 0, exponent.re == exponent.re.rounded(),
    abs(exponent.re) <= largestMultipliedExponent
  {
    var result = (re: 1.0, im: 0.0)
    var square = base
    var remaining = Int(abs(exponent.re))
    while remaining > 0 {
      if remaining & 1 == 1 { result = complexProduct(result, square) }
      remaining >>= 1
      if remaining > 0 { square = complexProduct(square, square) }
    }
    if exponent.re > 0 { return result }
    let modulus = hypot(result.re, result.im)
    return (result.re / modulus / modulus, -result.im / modulus / modulus)
  }

  // z ** w = exp(w · log z), with log z = log|z| + i·arg z
  let logModulus = Foundation.log(hypot(base.re, base.im))
  let argument = atan2(base.im, base.re)
  let modulus = Foundation.exp(exponent.re * logModulus - exponent.im * argument)
  let angle = exponent.im * logModulus + exponent.re * argument
  return (modulus * Foundation.cos(angle), modulus * Foundation.sin(angle))
}

/// Product of two complex numbers.
private func complexProduct(
  _ a: (re: Double, im: Double), _ b: (re: Double, im: Double)
) -> (re: Double, im: Double) {
  (a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

// MARK: - Comparison Operations

extension NDArray {

  /// Element-wise equality comparison.
  /// Returns NDArray with 1.0 where equal, 0.0 where not equal.
  public func equal(_ other: NDArray) -> NDArray {
    guard isComplex || other.isComplex else {
      return broadcastMap(self, other) { $0 == $1 ? 1.0 : 0.0 }
    }
    return broadcastComplexCompare(promoteToComplex(), other.promoteToComplex()) {
      $0.re == $1.re && $0.im == $1.im
    }
  }

  /// Element-wise inequality comparison.
  /// Returns NDArray with 1.0 where not equal, 0.0 where equal.
  /// For complex arrays, checks both real and imaginary parts.
  public func notEqual(_ other: NDArray) -> NDArray {
    guard isComplex || other.isComplex else {
      return broadcastMap(self, other) { $0 != $1 ? 1.0 : 0.0 }
    }
    return broadcastComplexCompare(promoteToComplex(), other.promoteToComplex()) {
      $0.re != $1.re || $0.im != $1.im
    }
  }

  /// Element-wise less than comparison.
  /// Returns NDArray with 1.0 where a < b, 0.0 otherwise.
  public func less(_ other: NDArray) -> NDArray {
    broadcastMap(self, other) { $0 < $1 ? 1.0 : 0.0 }
  }

  /// Element-wise less than or equal comparison.
  /// Returns NDArray with 1.0 where a <= b, 0.0 otherwise.
  public func lessEqual(_ other: NDArray) -> NDArray {
    broadcastMap(self, other) { $0 <= $1 ? 1.0 : 0.0 }
  }

  /// Element-wise greater than comparison.
  /// Returns NDArray with 1.0 where a > b, 0.0 otherwise.
  public func greater(_ other: NDArray) -> NDArray {
    broadcastMap(self, other) { $0 > $1 ? 1.0 : 0.0 }
  }

  /// Element-wise greater than or equal comparison.
  /// Returns NDArray with 1.0 where a >= b, 0.0 otherwise.
  public func greaterEqual(_ other: NDArray) -> NDArray {
    broadcastMap(self, other) { $0 >= $1 ? 1.0 : 0.0 }
  }

  /// Element-wise equality with scalar.
  public func equal(_ scalar: Double) -> NDArray {
    NDArray(shape: shape, storage: .float64(real.map { $0 == scalar ? 1.0 : 0.0 }))
  }

  /// Element-wise inequality with scalar.
  public func notEqual(_ scalar: Double) -> NDArray {
    NDArray(shape: shape, storage: .float64(real.map { $0 != scalar ? 1.0 : 0.0 }))
  }

  /// Element-wise less than with scalar.
  public func less(_ scalar: Double) -> NDArray {
    NDArray(shape: shape, storage: .float64(real.map { $0 < scalar ? 1.0 : 0.0 }))
  }

  /// Element-wise less than or equal with scalar.
  public func lessEqual(_ scalar: Double) -> NDArray {
    NDArray(shape: shape, storage: .float64(real.map { $0 <= scalar ? 1.0 : 0.0 }))
  }

  /// Element-wise greater than with scalar.
  public func greater(_ scalar: Double) -> NDArray {
    NDArray(shape: shape, storage: .float64(real.map { $0 > scalar ? 1.0 : 0.0 }))
  }

  /// Element-wise greater than or equal with scalar.
  public func greaterEqual(_ scalar: Double) -> NDArray {
    NDArray(shape: shape, storage: .float64(real.map { $0 >= scalar ? 1.0 : 0.0 }))
  }

  // MARK: - Where (conditional selection)

  /// Select elements from one of two arrays based on condition.
  /// Where condition is non-zero, return x, else return y.
  /// For complex conditions, an element is non-zero if either part is non-zero.
  /// Preserves complex dtype if either x or y is complex.
  public static func `where`(_ condition: NDArray, _ x: NDArray, _ y: NDArray) -> NDArray {
    broadcastSelect(condition, x, y)
  }
}

// MARK: - Free Functions for Comparisons

/// Element-wise equality.
public func equal(_ a: NDArray, _ b: NDArray) -> NDArray { a.equal(b) }

/// Element-wise inequality.
public func notEqual(_ a: NDArray, _ b: NDArray) -> NDArray { a.notEqual(b) }

/// Element-wise less than.
public func less(_ a: NDArray, _ b: NDArray) -> NDArray { a.less(b) }

/// Element-wise less than or equal.
public func lessEqual(_ a: NDArray, _ b: NDArray) -> NDArray { a.lessEqual(b) }

/// Element-wise greater than.
public func greater(_ a: NDArray, _ b: NDArray) -> NDArray { a.greater(b) }

/// Element-wise greater than or equal.
public func greaterEqual(_ a: NDArray, _ b: NDArray) -> NDArray { a.greaterEqual(b) }

/// Element-wise NaN check.
public func isnan(_ array: NDArray) -> NDArray { array.isnan() }

/// Element-wise infinity check.
public func isinf(_ array: NDArray) -> NDArray { array.isinf() }

/// Element-wise finite check.
public func isfinite(_ array: NDArray) -> NDArray { array.isfinite() }

/// Element-wise logical AND.
public func logicalAnd(_ a: NDArray, _ b: NDArray) -> NDArray { a.logicalAnd(b) }

/// Element-wise logical OR.
public func logicalOr(_ a: NDArray, _ b: NDArray) -> NDArray { a.logicalOr(b) }

/// Element-wise logical XOR.
public func logicalXor(_ a: NDArray, _ b: NDArray) -> NDArray { a.logicalXor(b) }

/// Element-wise logical NOT.
public func logicalNot(_ array: NDArray) -> NDArray { array.logicalNot() }

// MARK: - Free Functions for Linear Algebra

/// Dot product of two arrays.
public func dot(_ a: NDArray, _ b: NDArray) -> NDArray { a.dot(b) }

/// Matrix multiplication.
public func matmul(_ a: NDArray, _ b: NDArray) -> NDArray { a.matmul(b) }

/// Cross product of two 3D vectors.
public func cross(_ a: NDArray, _ b: NDArray) -> NDArray { a.cross(b) }

/// Inner product of two arrays.
public func inner(_ a: NDArray, _ b: NDArray) -> NDArray { a.inner(b) }

/// Outer product of two arrays.
public func outer(_ a: NDArray, _ b: NDArray) -> NDArray { a.outer(b) }

// MARK: - Operators

extension NDArray {
  /// Element-wise addition with broadcasting. Equivalent to NumPy's `+` operator.
  public static func + (lhs: NDArray, rhs: NDArray) -> NDArray {
    lhs.add(rhs)
  }

  /// Element-wise subtraction with broadcasting. Equivalent to NumPy's `-` operator.
  public static func - (lhs: NDArray, rhs: NDArray) -> NDArray {
    lhs.subtract(rhs)
  }

  /// Element-wise multiplication with broadcasting. Equivalent to NumPy's `*` operator.
  public static func * (lhs: NDArray, rhs: NDArray) -> NDArray {
    lhs.multiply(rhs)
  }

  /// Element-wise division with broadcasting. Equivalent to NumPy's `/` operator.
  public static func / (lhs: NDArray, rhs: NDArray) -> NDArray {
    lhs.divide(rhs)
  }

  /// Unary negation of all elements.
  public static prefix func - (array: NDArray) -> NDArray {
    array.negated()
  }

  /// Add a scalar to every element.
  public static func + (lhs: NDArray, rhs: Double) -> NDArray {
    lhs.add(rhs)
  }

  /// Add a scalar to every element (scalar on the left).
  public static func + (lhs: Double, rhs: NDArray) -> NDArray {
    rhs.add(lhs)
  }

  /// Subtract a scalar from every element.
  public static func - (lhs: NDArray, rhs: Double) -> NDArray {
    lhs.subtract(rhs)
  }

  /// Subtract every element from a scalar (scalar on the left).
  public static func - (lhs: Double, rhs: NDArray) -> NDArray {
    rhs.negated().add(lhs)
  }

  /// Multiply every element by a scalar.
  public static func * (lhs: NDArray, rhs: Double) -> NDArray {
    lhs.multiply(rhs)
  }

  /// Multiply every element by a scalar (scalar on the left).
  public static func * (lhs: Double, rhs: NDArray) -> NDArray {
    rhs.multiply(lhs)
  }

  /// Divide every element by a scalar.
  public static func / (lhs: NDArray, rhs: Double) -> NDArray {
    lhs.divide(rhs)
  }

  /// Divide a scalar by every element (scalar on the left).
  public static func / (lhs: Double, rhs: NDArray) -> NDArray {
    rhs.scalarDivide(lhs)
  }

  // MARK: - Compound Assignment Operators

  /// Add `rhs` to `lhs` in place, with broadcasting.
  public static func += (lhs: inout NDArray, rhs: NDArray) {
    lhs = lhs.add(rhs)
  }

  /// Subtract `rhs` from `lhs` in place, with broadcasting.
  public static func -= (lhs: inout NDArray, rhs: NDArray) {
    lhs = lhs.subtract(rhs)
  }

  /// Multiply `lhs` by `rhs` in place, with broadcasting.
  public static func *= (lhs: inout NDArray, rhs: NDArray) {
    lhs = lhs.multiply(rhs)
  }

  /// Divide `lhs` by `rhs` in place, with broadcasting.
  public static func /= (lhs: inout NDArray, rhs: NDArray) {
    lhs = lhs.divide(rhs)
  }

  /// Add scalar `rhs` to every element of `lhs` in place.
  public static func += (lhs: inout NDArray, rhs: Double) {
    lhs = lhs.add(rhs)
  }

  /// Subtract scalar `rhs` from every element of `lhs` in place.
  public static func -= (lhs: inout NDArray, rhs: Double) {
    lhs = lhs.subtract(rhs)
  }

  /// Multiply every element of `lhs` by scalar `rhs` in place.
  public static func *= (lhs: inout NDArray, rhs: Double) {
    lhs = lhs.multiply(rhs)
  }

  /// Divide every element of `lhs` by scalar `rhs` in place.
  public static func /= (lhs: inout NDArray, rhs: Double) {
    lhs = lhs.divide(rhs)
  }
}
