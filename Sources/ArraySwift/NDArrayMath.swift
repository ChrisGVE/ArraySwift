//
//  NDArrayMath.swift
//  ArraySwift
//
//  Mathematical functions for NDArray using vDSP
//

import Accelerate
import Foundation

// MARK: - Mathematical Functions

extension NDArray {

  // MARK: - Basic Math

  /// Element-wise absolute value. Equivalent to NumPy's `numpy.abs`.
  ///
  /// For complex arrays computes the modulus `|z| = sqrt(re² + im²)` via vDSP,
  /// returning a real (`float64`) array.
  ///
  /// - Returns: An `NDArray` of absolute values (always real).
  public func abs() -> NDArray {
    if isComplex, let imagPart = imag {
      var result = [Double](repeating: 0, count: size)
      real.withUnsafeBufferPointer { realBuf in
        imagPart.withUnsafeBufferPointer { imagBuf in
          result.withUnsafeMutableBufferPointer { resBuf in
            var split = DSPDoubleSplitComplex(
              realp: UnsafeMutablePointer(mutating: realBuf.baseAddress!),
              imagp: UnsafeMutablePointer(mutating: imagBuf.baseAddress!)
            )
            vDSP_zvabsD(&split, 1, resBuf.baseAddress!, 1, vDSP_Length(size))
          }
        }
      }
      return NDArray(shape: shape, storage: .float64(result))
    }

    var result = [Double](repeating: 0, count: size)
    vDSP_vabsD(real, 1, &result, 1, vDSP_Length(size))
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise square root. Equivalent to NumPy's `numpy.sqrt`.
  ///
  /// For complex arrays delegates to ``csqrt()`` and returns a complex result.
  /// For real arrays negative values produce `NaN`; call ``csqrt()`` directly
  /// when a complex result is needed for a real input.
  ///
  /// - Returns: An `NDArray` of square root values.
  public func sqrt() -> NDArray {
    if isComplex {
      return csqrt()
    }

    var result = real
    var count = Int32(size)
    vvsqrt(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise square (x²). Equivalent to NumPy's `numpy.square`.
  ///
  /// For complex arrays uses the identity `(a + bi)² = (a² - b²) + 2abi`.
  ///
  /// - Returns: An `NDArray` of squared values (preserves complex dtype).
  public func square() -> NDArray {
    if isComplex, let imagPart = imag {
      let real = self.real
      // (a + bi)² = a² - b² + 2abi
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)

      for i in 0..<size {
        let a = real[i]
        let b = imagPart[i]
        resultReal[i] = a * a - b * b
        resultImag[i] = 2 * a * b
      }

      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = [Double](repeating: 0, count: size)
    vDSP_vsqD(real, 1, &result, 1, vDSP_Length(size))
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise sign. Equivalent to NumPy's `numpy.sign`.
  ///
  /// - For real arrays: returns `-1`, `0`, or `1`, and `NaN` for `NaN`.
  /// - For complex arrays: returns `z / |z|` (unit vector in the complex plane), or `0`
  ///   when `z == 0`. When exactly one part is infinite, the result is the unit on that
  ///   axis (`-inf + 2i` gives `-1`). Two infinite parts have no single direction and
  ///   give `NaN` in both parts, as does a `NaN` beside a finite part.
  ///
  /// - Returns: An `NDArray` of sign values (preserves complex dtype).
  public func sign() -> NDArray {
    if isComplex, let imagPart = imag {
      // sign(z) = z / |z| (normalized to unit circle, 0 if z = 0)
      let real = self.real
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)

      for i in 0..<size {
        let (re, im) = (real[i], imagPart[i])
        if re.isInfinite != im.isInfinite {
          // The infinite part outweighs the other one, whatever that is.
          resultReal[i] = re.isInfinite ? (re > 0 ? 1 : -1) : 0
          resultImag[i] = im.isInfinite ? (im > 0 ? 1 : -1) : 0
        } else {
          // Dividing inf by inf, or by NaN, gives the NaN that is wanted here.
          let r = hypot(re, im)
          if r != 0 {
            resultReal[i] = re / r
            resultImag[i] = im / r
          }
        }
      }

      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
    }

    let result = real.map { x -> Double in
      if x > 0 { return 1 }
      if x < 0 { return -1 }
      return x == 0 ? 0 : x  // What is left is NaN.
    }
    return NDArray(shape: shape, storage: .float64(result))
  }

  // MARK: - Exponential and Logarithmic

  /// Element-wise natural exponential (eˣ). Equivalent to NumPy's `numpy.exp`.
  ///
  /// For complex arrays uses Euler's formula: `exp(a + bi) = exp(a) * (cos(b) + i*sin(b))`.
  ///
  /// - Returns: An `NDArray` of exponential values (preserves complex dtype).
  public func exp() -> NDArray {
    if isComplex, let imagPart = imag {
      let real = self.real
      // exp(a + bi) = exp(a) * (cos(b) + i*sin(b))
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)

      for i in 0..<size {
        let expA = Darwin.exp(real[i])
        resultReal[i] = expA * Darwin.cos(imagPart[i])
        resultImag[i] = expA * Darwin.sin(imagPart[i])
      }

      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = real
    var count = Int32(size)
    vvexp(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise natural logarithm. Equivalent to NumPy's `numpy.log`.
  ///
  /// For complex arrays uses `log(z) = log|z| + i * arg(z)`.
  ///
  /// - Returns: An `NDArray` of logarithm values (preserves complex dtype).
  public func log() -> NDArray {
    if isComplex, let imagPart = imag {
      let real = self.real
      // log(a + bi) = log(|z|) + i*arg(z)
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)

      for i in 0..<size {
        let r = hypot(real[i], imagPart[i])
        resultReal[i] = Darwin.log(r)
        resultImag[i] = atan2(imagPart[i], real[i])
      }

      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = real
    var count = Int32(size)
    vvlog(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Base-2 logarithm of each element.
  /// For complex arrays, computes log(z) / log(2).
  public func log2() -> NDArray {
    if isComplex {
      let logZ = self.clog()
      let (logReal, logImag) = (logZ.real, logZ.imag!)
      let ln2 = Darwin.log(2.0)
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)
      for i in 0..<size {
        resultReal[i] = logReal[i] / ln2
        resultImag[i] = logImag[i] / ln2
      }
      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = real
    var count = Int32(size)
    vvlog2(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Base-10 logarithm of each element.
  /// For complex arrays, computes log(z) / log(10).
  public func log10() -> NDArray {
    if isComplex {
      let logZ = self.clog()
      let (logReal, logImag) = (logZ.real, logZ.imag!)
      let ln10 = Darwin.log(10.0)
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)
      for i in 0..<size {
        resultReal[i] = logReal[i] / ln10
        resultImag[i] = logImag[i] / ln10
      }
      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = real
    var count = Int32(size)
    vvlog10(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Natural logarithm of (1 + x) for each element.
  /// For complex arrays, computes log(1 + z).
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func log1p() throws -> NDArray {
    try refuse(.date, operation: "log1p")
    if isComplex {
      let one = NDArray.constant(shape, value: 1, dtype: .complex128)
      return try add(one).clog()
    }

    var result = real
    var count = Int32(size)
    vvlog1p(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// exp(x) - 1 for each element.
  /// For complex arrays, computes exp(z) - 1.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func expm1() throws -> NDArray {
    try refuse(.date, operation: "expm1")
    if isComplex {
      let expZ = self.exp()
      let one = NDArray.constant(shape, value: 1, dtype: .complex128)
      return try expZ.subtract(one)
    }

    var result = real
    var count = Int32(size)
    vvexpm1(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  // MARK: - Trigonometric Functions

  /// Element-wise sine (in radians). Equivalent to NumPy's `numpy.sin`.
  ///
  /// For complex arrays uses `sin(a + bi) = sin(a)cosh(b) + i*cos(a)sinh(b)`.
  ///
  /// - Returns: An `NDArray` of sine values (preserves complex dtype).
  public func sin() -> NDArray {
    if isComplex, let imagPart = imag {
      let real = self.real
      // sin(a + bi) = sin(a)cosh(b) + i*cos(a)sinh(b)
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)

      for i in 0..<size {
        resultReal[i] = Darwin.sin(real[i]) * Darwin.cosh(imagPart[i])
        resultImag[i] = Darwin.cos(real[i]) * Darwin.sinh(imagPart[i])
      }

      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = real
    var count = Int32(size)
    vvsin(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise cosine (in radians). Equivalent to NumPy's `numpy.cos`.
  ///
  /// For complex arrays uses `cos(a + bi) = cos(a)cosh(b) - i*sin(a)sinh(b)`.
  ///
  /// - Returns: An `NDArray` of cosine values (preserves complex dtype).
  public func cos() -> NDArray {
    if isComplex, let imagPart = imag {
      let real = self.real
      // cos(a + bi) = cos(a)cosh(b) - i*sin(a)sinh(b)
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)

      for i in 0..<size {
        resultReal[i] = Darwin.cos(real[i]) * Darwin.cosh(imagPart[i])
        resultImag[i] = -Darwin.sin(real[i]) * Darwin.sinh(imagPart[i])
      }

      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = real
    var count = Int32(size)
    vvcos(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise tangent (in radians). Equivalent to NumPy's `numpy.tan`.
  ///
  /// For complex arrays computed as `sin(z) / cos(z)`.
  ///
  /// - Returns: An `NDArray` of tangent values (preserves complex dtype).
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func tan() throws -> NDArray {
    try refuse(.date, operation: "tan")
    if isComplex {
      // tan(z) = sin(z) / cos(z)
      let s = self.sin()
      let c = self.cos()
      return try s.divide(c)
    }

    var result = real
    var count = Int32(size)
    vvtan(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise inverse sine. Equivalent to NumPy's `numpy.arcsin`.
  ///
  /// For real arrays values outside `[-1, 1]` give `NaN`. Complex arrays give the
  /// principal value.
  ///
  /// - Returns: Angles in radians (preserves complex dtype).
  public func arcsin() -> NDArray {
    if isComplex { return mapComplex(complexArcsin) }

    var result = real
    var count = Int32(size)
    vvasin(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise inverse cosine. Equivalent to NumPy's `numpy.arccos`.
  ///
  /// For real arrays values outside `[-1, 1]` give `NaN`. Complex arrays give the
  /// principal value.
  ///
  /// - Returns: Angles in radians (preserves complex dtype).
  public func arccos() -> NDArray {
    if isComplex { return mapComplex(complexArccos) }

    var result = real
    var count = Int32(size)
    vvacos(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise inverse tangent. Equivalent to NumPy's `numpy.arctan`.
  ///
  /// Complex arrays give the principal value.
  ///
  /// - Returns: Angles in radians (preserves complex dtype).
  public func arctan() -> NDArray {
    if isComplex { return mapComplex(complexArctan) }

    var result = real
    var count = Int32(size)
    vvatan(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise four-quadrant arctangent of `self / other` (y/x).
  ///
  /// Equivalent to NumPy's `numpy.arctan2`. Only supported for real arrays.
  ///
  /// - Parameter other: The x (denominator) array (broadcast-compatible).
  /// - Returns: Angles in radians in the range `[-π, π]`.
  /// - Throws: `NDArrayError.unsupportedDtype` if either array is complex or holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible.
  public func arctan2(_ other: NDArray) throws -> NDArray {
    try refuse(.complex128, .date, operation: "arctan2")
    try other.refuse(.complex128, .date, operation: "arctan2")
    return try broadcastArctan2(self, other)
  }

  // MARK: - Hyperbolic Functions

  /// Element-wise hyperbolic sine. Equivalent to NumPy's `numpy.sinh`.
  ///
  /// For complex arrays uses `sinh(a + bi) = sinh(a)cos(b) + i*cosh(a)sin(b)`.
  ///
  /// - Returns: An `NDArray` of hyperbolic sine values (preserves complex dtype).
  public func sinh() -> NDArray {
    if isComplex, let imagPart = imag {
      let real = self.real
      // sinh(a + bi) = sinh(a)cos(b) + i*cosh(a)sin(b)
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)

      for i in 0..<size {
        resultReal[i] = Darwin.sinh(real[i]) * Darwin.cos(imagPart[i])
        resultImag[i] = Darwin.cosh(real[i]) * Darwin.sin(imagPart[i])
      }

      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = real
    var count = Int32(size)
    vvsinh(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise hyperbolic cosine. Equivalent to NumPy's `numpy.cosh`.
  ///
  /// For complex arrays uses `cosh(a + bi) = cosh(a)cos(b) + i*sinh(a)sin(b)`.
  ///
  /// - Returns: An `NDArray` of hyperbolic cosine values (preserves complex dtype).
  public func cosh() -> NDArray {
    if isComplex, let imagPart = imag {
      let real = self.real
      // cosh(a + bi) = cosh(a)cos(b) + i*sinh(a)sin(b)
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)

      for i in 0..<size {
        resultReal[i] = Darwin.cosh(real[i]) * Darwin.cos(imagPart[i])
        resultImag[i] = Darwin.sinh(real[i]) * Darwin.sin(imagPart[i])
      }

      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = real
    var count = Int32(size)
    vvcosh(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise hyperbolic tangent. Equivalent to NumPy's `numpy.tanh`.
  ///
  /// For complex arrays computed as `sinh(z) / cosh(z)`.
  ///
  /// - Returns: An `NDArray` of hyperbolic tangent values (preserves complex dtype).
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func tanh() throws -> NDArray {
    try refuse(.date, operation: "tanh")
    if isComplex {
      // tanh(z) = sinh(z) / cosh(z)
      let s = self.sinh()
      let c = self.cosh()
      return try s.divide(c)
    }

    var result = real
    var count = Int32(size)
    vvtanh(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise inverse hyperbolic sine. Equivalent to NumPy's `numpy.arcsinh`.
  ///
  /// Complex arrays give the principal value.
  ///
  /// - Returns: An `NDArray` of the inverse values (preserves complex dtype).
  public func arcsinh() -> NDArray {
    if isComplex { return mapComplex(complexArcsinh) }

    var result = real
    var count = Int32(size)
    vvasinh(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise inverse hyperbolic cosine. Equivalent to NumPy's `numpy.arccosh`.
  ///
  /// For real arrays values below `1` give `NaN`. Complex arrays give the principal
  /// value, whose real part is never negative.
  ///
  /// - Returns: An `NDArray` of the inverse values (preserves complex dtype).
  public func arccosh() -> NDArray {
    if isComplex { return mapComplex(complexArccosh) }

    var result = real
    var count = Int32(size)
    vvacosh(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise inverse hyperbolic tangent. Equivalent to NumPy's `numpy.arctanh`.
  ///
  /// For real arrays `-1` and `1` give `-infinity` and `infinity`, and values beyond
  /// them give `NaN`. Complex arrays give the principal value.
  ///
  /// - Returns: An `NDArray` of the inverse values (preserves complex dtype).
  public func arctanh() -> NDArray {
    if isComplex { return mapComplex(complexArctanh) }

    var result = real
    var count = Int32(size)
    vvatanh(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  // MARK: - Rounding Functions

  /// Element-wise floor (round toward negative infinity). Equivalent to NumPy's `numpy.floor`.
  /// - Returns: A real `NDArray` of floor values.
  public func floor() -> NDArray {
    var result = real
    var count = Int32(size)
    vvfloor(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise ceiling (round toward positive infinity). Equivalent to NumPy's `numpy.ceil`.
  /// - Returns: A real `NDArray` of ceiling values.
  public func ceil() -> NDArray {
    var result = real
    var count = Int32(size)
    vvceil(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise rounding to the nearest integer (ties to even). Equivalent to NumPy's `numpy.round`.
  /// - Returns: A real `NDArray` of rounded values.
  public func round() -> NDArray {
    var result = real
    var count = Int32(size)
    vvnint(&result, real, &count)
    return NDArray(shape: shape, storage: .float64(result))
  }

  /// Element-wise truncation toward zero. Equivalent to NumPy's `numpy.trunc`.
  /// - Returns: A real `NDArray` of truncated values.
  public func trunc() -> NDArray {
    NDArray(shape: shape, storage: .float64(real.map { Darwin.trunc($0) }))
  }

  // MARK: - Clipping

  /// Clip values to the closed interval `[min, max]`. Equivalent to NumPy's `numpy.clip`.
  ///
  /// Only supported for real arrays. Uses `vDSP_vclipD` for vectorised execution.
  ///
  /// - Parameters:
  ///   - min: Lower bound; values below this are set to `min`.
  ///   - max: Upper bound; values above this are set to `max`.
  /// - Returns: A real `NDArray` with values clamped to `[min, max]`.
  public func clip(min: Double, max: Double) -> NDArray {
    var result = [Double](repeating: 0, count: size)
    var low = min
    var high = max
    vDSP_vclipD(real, 1, &low, &high, &result, 1, vDSP_Length(size))
    return NDArray(shape: shape, storage: .float64(result))
  }

  // MARK: - Complex-Specific Functions

  /// Element-wise phase angle (argument) of complex values.
  ///
  /// Equivalent to NumPy's `numpy.angle`. For real arrays returns `0` for positive
  /// values, `π` for negative values, `-0.0` included, and `NaN` for `NaN`.
  ///
  /// - Returns: A real `NDArray` of phase angles in radians, in the range `(-π, π]`.
  public func angle() -> NDArray {
    if isComplex, let imagPart = imag {
      var result = [Double](repeating: 0, count: size)
      real.withUnsafeBufferPointer { realBuf in
        imagPart.withUnsafeBufferPointer { imagBuf in
          result.withUnsafeMutableBufferPointer { resBuf in
            var split = DSPDoubleSplitComplex(
              realp: UnsafeMutablePointer(mutating: realBuf.baseAddress!),
              imagp: UnsafeMutablePointer(mutating: imagBuf.baseAddress!)
            )
            vDSP_zvphasD(&split, 1, resBuf.baseAddress!, 1, vDSP_Length(size))
          }
        }
      }
      return NDArray(shape: shape, storage: .float64(result))
    }

    return NDArray(shape: shape, storage: .float64(real.map { atan2(0, $0) }))
  }

  /// Returns the complex conjugate by negating the imaginary part.
  ///
  /// For real arrays, returns a copy unchanged.
  /// Uses vDSP for vectorized negation.
  ///
  /// - Returns: A complex128 array with the conjugated values, or a copy for real arrays.
  public func conjugate() -> NDArray {
    guard isComplex, let imagPart = imag else { return self }

    var resultImag = [Double](repeating: 0, count: size)
    vDSP_vnegD(imagPart, 1, &resultImag, 1, vDSP_Length(size))

    return NDArray(shape: shape, storage: .complex128(real: real, imag: resultImag))
  }

  /// Returns a float64 array containing only the real parts.
  ///
  /// For complex arrays, extracts the real components. For real arrays, returns a copy.
  ///
  /// - Returns: A float64 array with the same shape, containing the real part of each element.
  public func realPart() -> NDArray {
    NDArray(shape: shape, storage: .float64(real))
  }

  /// Returns a float64 array containing only the imaginary parts.
  ///
  /// For complex arrays, extracts the imaginary components.
  /// For real arrays, returns a zero-filled array with the same shape.
  ///
  /// - Returns: A float64 array with the same shape, containing the imaginary part of each element.
  public func imagPart() -> NDArray {
    let imagData = imag ?? [Double](repeating: 0, count: size)
    return NDArray(shape: shape, storage: .float64(imagData))
  }

  // MARK: - Complex Square Root and Log

  /// Element-wise complex square root, handling negative real inputs correctly.
  ///
  /// Works on both real and complex arrays by treating inputs as complex numbers.
  /// Computed as `sqrt(r) * (cos(θ/2) + i*sin(θ/2))` where `r = |z|` and `θ = arg(z)`.
  ///
  /// - Returns: A `.complex128` `NDArray` of complex square roots.
  public func csqrt() -> NDArray {
    mapComplex(complexSquareRoot)
  }

  /// Element-wise complex natural logarithm.
  ///
  /// Works on both real and complex arrays by treating inputs as complex numbers.
  /// Computed as `log(r) + i*arg(z)` where `r = |z|` and `arg(z)` is the phase angle.
  ///
  /// - Returns: A `.complex128` `NDArray` of complex logarithm values.
  public func clog() -> NDArray {
    var resultReal = [Double](repeating: 0, count: size)
    var resultImag = [Double](repeating: 0, count: size)

    let realPart = self.real
    let imagPart = self.imag ?? [Double](repeating: 0, count: size)

    for i in 0..<size {
      let r = hypot(realPart[i], imagPart[i])
      resultReal[i] = Darwin.log(r)
      resultImag[i] = atan2(imagPart[i], realPart[i])
    }

    return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
  }
}

// MARK: - Complex Elements

extension NDArray {

  /// Apply a function of one complex number to every element. Real arrays count as
  /// complex ones with a zero imaginary part.
  private func mapComplex(
    _ function: (_ re: Double, _ im: Double) -> (re: Double, im: Double)
  ) -> NDArray {
    let real = self.real
    let imag = self.imag ?? [Double](repeating: 0, count: size)
    var resultReal = [Double](repeating: 0, count: size)
    var resultImag = [Double](repeating: 0, count: size)
    for i in 0..<size { (resultReal[i], resultImag[i]) = function(real[i], imag[i]) }
    return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: resultImag))
  }
}

// The inverse functions below have branch cuts: lines across which the principal value
// jumps. The textbook form with one logarithm, such as log(z + sqrt(z² - 1)), leaves
// the principal branch in part of the plane, and squaring z loses the sign of a zero
// imaginary part, which tells the two sides of a cut apart. These are the formulas of
// W. Kahan, "Branch Cuts for Complex Elementary Functions" (1987), which avoid both by
// using the roots of 1 - z and 1 + z.

/// The principal square root of `re + im·i`.
private func complexSquareRoot(_ re: Double, _ im: Double) -> (re: Double, im: Double) {
  let root = sqrt(hypot(re, im))
  let halfAngle = atan2(im, re) / 2
  return (root * cos(halfAngle), root * sin(halfAngle))
}

private func complexArcsin(_ re: Double, _ im: Double) -> (re: Double, im: Double) {
  let minus = complexSquareRoot(1 - re, -im)  // sqrt(1 - z)
  let plus = complexSquareRoot(1 + re, im)  // sqrt(1 + z)
  return (
    atan2(re, minus.re * plus.re - minus.im * plus.im),
    asinh(minus.re * plus.im - minus.im * plus.re)
  )
}

private func complexArccos(_ re: Double, _ im: Double) -> (re: Double, im: Double) {
  let minus = complexSquareRoot(1 - re, -im)  // sqrt(1 - z)
  let plus = complexSquareRoot(1 + re, im)  // sqrt(1 + z)
  return (2 * atan2(minus.re, plus.re), asinh(plus.re * minus.im - plus.im * minus.re))
}

private func complexArccosh(_ re: Double, _ im: Double) -> (re: Double, im: Double) {
  let minus = complexSquareRoot(re - 1, im)  // sqrt(z - 1)
  let plus = complexSquareRoot(re + 1, im)  // sqrt(z + 1)
  return (asinh(minus.re * plus.re + minus.im * plus.im), 2 * atan2(minus.im, plus.re))
}

/// arcsinh(z) = -i · arcsin(iz)
private func complexArcsinh(_ re: Double, _ im: Double) -> (re: Double, im: Double) {
  let rotated = complexArcsin(-im, re)
  return (rotated.im, -rotated.re)
}

/// Half the logarithm of (1 + z) / (1 - z), whose modulus and angle are written out.
private func complexArctanh(_ re: Double, _ im: Double) -> (re: Double, im: Double) {
  let squaredDistanceToOne = (1 - re) * (1 - re) + im * im
  return (
    log1p(4 * re / squaredDistanceToOne) / 4,
    atan2(2 * im, (1 - re) * (1 + re) - im * im) / 2
  )
}

/// arctan(z) = -i · arctanh(iz)
private func complexArctan(_ re: Double, _ im: Double) -> (re: Double, im: Double) {
  let rotated = complexArctanh(-im, re)
  return (rotated.im, -rotated.re)
}

// MARK: - Free Functions (NumPy-style API)

/// Absolute value of array elements.
public func abs(_ array: NDArray) -> NDArray { array.abs() }

/// Square root of array elements.
public func sqrt(_ array: NDArray) -> NDArray { array.sqrt() }

/// Square of array elements.
public func square(_ array: NDArray) -> NDArray { array.square() }

/// Sign of array elements.
public func sign(_ array: NDArray) -> NDArray { array.sign() }

/// Exponential of array elements.
public func exp(_ array: NDArray) -> NDArray { array.exp() }

/// Natural logarithm of array elements.
public func log(_ array: NDArray) -> NDArray { array.log() }

/// Base-2 logarithm of array elements.
public func log2(_ array: NDArray) -> NDArray { array.log2() }

/// Base-10 logarithm of array elements.
public func log10(_ array: NDArray) -> NDArray { array.log10() }

/// log(1 + x) of array elements.
///
/// - Throws: The errors of ``NDArray/log1p()``.
public func log1p(_ array: NDArray) throws -> NDArray { try array.log1p() }

/// exp(x) - 1 of array elements.
///
/// - Throws: The errors of ``NDArray/expm1()``.
public func expm1(_ array: NDArray) throws -> NDArray { try array.expm1() }

/// Sine of array elements.
public func sin(_ array: NDArray) -> NDArray { array.sin() }

/// Cosine of array elements.
public func cos(_ array: NDArray) -> NDArray { array.cos() }

/// Tangent of array elements.
///
/// - Throws: The errors of ``NDArray/tan()``.
public func tan(_ array: NDArray) throws -> NDArray { try array.tan() }

/// Arcsine of array elements.
public func arcsin(_ array: NDArray) -> NDArray { array.arcsin() }

/// Arccosine of array elements.
public func arccos(_ array: NDArray) -> NDArray { array.arccos() }

/// Arctangent of array elements.
public func arctan(_ array: NDArray) -> NDArray { array.arctan() }

/// Arctangent of y/x.
///
/// - Throws: The errors of ``NDArray/arctan2(_:)``.
public func arctan2(_ y: NDArray, _ x: NDArray) throws -> NDArray { try y.arctan2(x) }

/// Hyperbolic sine of array elements.
public func sinh(_ array: NDArray) -> NDArray { array.sinh() }

/// Hyperbolic cosine of array elements.
public func cosh(_ array: NDArray) -> NDArray { array.cosh() }

/// Hyperbolic tangent of array elements.
///
/// - Throws: The errors of ``NDArray/tanh()``.
public func tanh(_ array: NDArray) throws -> NDArray { try array.tanh() }

/// Inverse hyperbolic sine of array elements.
public func arcsinh(_ array: NDArray) -> NDArray { array.arcsinh() }

/// Inverse hyperbolic cosine of array elements.
public func arccosh(_ array: NDArray) -> NDArray { array.arccosh() }

/// Inverse hyperbolic tangent of array elements.
public func arctanh(_ array: NDArray) -> NDArray { array.arctanh() }

/// Floor of array elements.
public func floor(_ array: NDArray) -> NDArray { array.floor() }

/// Ceiling of array elements.
public func ceil(_ array: NDArray) -> NDArray { array.ceil() }

/// Round array elements.
public func round(_ array: NDArray) -> NDArray { array.round() }

/// Truncate array elements.
public func trunc(_ array: NDArray) -> NDArray { array.trunc() }

/// Clip array values to range.
public func clip(_ array: NDArray, min: Double, max: Double) -> NDArray {
  array.clip(min: min, max: max)
}

/// Phase angle of complex array.
public func angle(_ array: NDArray) -> NDArray { array.angle() }

/// Complex conjugate.
public func conj(_ array: NDArray) -> NDArray { array.conjugate() }
