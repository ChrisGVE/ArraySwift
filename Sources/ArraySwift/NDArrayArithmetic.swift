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
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array is `.bool` or holds dates. For
  ///   the opposite of truth values use ``logicalNot()``.
  public func negated() throws -> NDArray {
    try refuse(.bool, .date, operation: "negated")
    switch storage {
    case .int64(let d):
      return NDArray(shape: shape, storage: .int64(d.map { 0 &- $0 }))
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

  /// Add two arrays element-wise. Equivalent to NumPy's `numpy.add`.
  ///
  /// The result has the common dtype of the operands, so the sum of two `.bool` arrays is
  /// `.bool`: true where either is. Whole numbers move dates by as many seconds, which gives
  /// dates. Supports broadcasting.
  ///
  /// - Throws: `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.unsupportedDtype` if both arrays hold dates; `NDArrayError.dtypeMismatch`
  ///   if one does and the other is neither `.int64` nor `.bool`;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func add(_ other: NDArray) throws -> NDArray {
    try arithmetic(.add, other)
  }

  /// Subtract two arrays element-wise. Equivalent to NumPy's `numpy.subtract`.
  ///
  /// The result has the common dtype of the operands. Whole numbers subtracted from dates
  /// are seconds and give dates, while dates minus dates give the seconds between them as
  /// `.float64`. Supports broadcasting.
  ///
  /// - Throws: `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.unsupportedDtype` if both arrays are `.bool`; `NDArrayError.dtypeMismatch`
  ///   for dates and anything but dates, or integers on the right;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func subtract(_ other: NDArray) throws -> NDArray {
    try arithmetic(.subtract, other)
  }

  /// Multiply two arrays element-wise. Equivalent to NumPy's `numpy.multiply`.
  ///
  /// The result has the common dtype of the operands, so the product of two `.bool` arrays
  /// is `.bool`: true where both are. Supports broadcasting.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if either array holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func multiply(_ other: NDArray) throws -> NDArray {
    try arithmetic(.multiply, other)
  }

  /// Divide two arrays element-wise. Equivalent to NumPy's `numpy.divide`.
  ///
  /// The result is complex if either operand is, and `.float64` otherwise: two `.int64`
  /// arrays keep the fraction, and a zero divisor gives an infinity or `NaN`. For whole
  /// quotients use ``floorDivide(_:)``. Supports broadcasting.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if either array holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func divide(_ other: NDArray) throws -> NDArray {
    try arithmetic(.divide, other)
  }

  /// Promote both operands to their common dtype and apply that dtype's kernel.
  private func arithmetic(
    _ operation: ArithmeticOperation, _ other: NDArray
  ) throws -> NDArray {
    if dtype == .date || other.dtype == .date {
      return try dateArithmetic(operation, other)
    }
    switch ArrayDType.higher(dtype, other.dtype) {
    case .complex128:
      return try broadcastComplexArithmetic(
        operation, promoteToComplex(), other.promoteToComplex())
    case .int64:
      return try NDArray.int64Arithmetic(operation, self, other)
    case .bool:
      return try NDArray.boolArithmetic(operation, self, other)
    case .float64, .date:
      return try broadcastArithmetic(operation, self, other)
    }
  }

  /// Apply an operation to two arrays of which at least one holds dates.
  ///
  /// The difference of two dates is a number of seconds, and a moved date is a date.
  private func dateArithmetic(
    _ operation: ArithmeticOperation, _ other: NDArray
  ) throws -> NDArray {
    try requireDateArithmetic(operation, other)
    let seconds = try broadcastArithmetic(operation, self, other)
    if dtype == other.dtype { return seconds }
    return NDArray(shape: seconds.shape, storage: .date(seconds.real))
  }

  /// Check an operation on two arrays of which at least one holds dates.
  ///
  /// Two dates can be subtracted, and a date can be moved by whole seconds. Everything
  /// else has no meaning.
  private func requireDateArithmetic(
    _ operation: ArithmeticOperation, _ other: NDArray
  ) throws {
    switch (operation, dtype, other.dtype) {
    case (.subtract, .date, .date), (.add, .date, .int64), (.add, .date, .bool),
      (.subtract, .date, .int64), (.subtract, .date, .bool), (.add, .int64, .date),
      (.add, .bool, .date):
      return
    case (.multiply, _, _), (.divide, _, _), (.add, .date, .date):
      throw NDArrayError.unsupportedDtype(operation: operation.rawValue, dtype: .date)
    default:
      throw NDArrayError.dtypeMismatch(
        operation: operation.rawValue, lhs: dtype, rhs: other.dtype)
    }
  }

  /// Raise every element to a scalar power. Equivalent to NumPy's `numpy.power`.
  ///
  /// Complex arrays use the principal branch and return a complex result. For real
  /// arrays a negative base with a fractional exponent gives `NaN`, as in NumPy;
  /// convert with ``promoteToComplex()`` first to get the complex root.
  ///
  /// - Parameter exponent: Scalar exponent applied to each element.
  /// - Returns: A `.complex128` array if this one is, and a `.float64` array otherwise.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func power(_ exponent: Double) throws -> NDArray {
    try power(NDArray.scalar(exponent))
  }

  /// Raise every element to a whole power. Equivalent to NumPy's `numpy.power`.
  ///
  /// - Parameter exponent: Scalar exponent applied to each element.
  /// - Returns: An array of the same dtype, or an `.int64` array if this one is `.bool`. A
  ///   power that does not fit in an `Int64` wraps.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates;
  ///   `NDArrayError.invalidArgument` for a negative exponent if the array is `.int64` or
  ///   `.bool`, because the result would not be whole. Use a `Double` such as `-1.0` then.
  public func power(_ exponent: Int) throws -> NDArray {
    try power(NDArray.scalar(exponent))
  }

  /// Element-wise power with broadcasting. Equivalent to NumPy's `numpy.power`.
  ///
  /// If either operand is complex the result is complex, on the principal branch. Two
  /// `.int64` or `.bool` arrays give `.int64`, and a power that does not fit wraps. Anything
  /// else gives `.float64`.
  ///
  /// - Parameter other: Exponent array (broadcast-compatible).
  /// - Returns: An `NDArray` where each element is `self[i] ** other[i]`.
  /// - Throws: `NDArrayError.unsupportedDtype` if either array holds dates;
  ///   `NDArrayError.invalidArgument` for a negative exponent if both arrays are integers,
  ///   because the result would not be, or if the result would be too large;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible.
  public func power(_ other: NDArray) throws -> NDArray {
    try refuse(.date, operation: "power")
    try other.refuse(.date, operation: "power")
    if dtype.isInteger, case .int64(let exponents) = other.storage, size > 0,
      let negative = exponents.first(where: { $0 < 0 })
    {
      throw NDArrayError.invalidArgument(
        operation: "power", reason: "an integer to the power \(negative) is not an integer")
    }
    switch ArrayDType.higher(dtype, other.dtype) {
    case .complex128:
      return try broadcastComplexMap(promoteToComplex(), other.promoteToComplex(), complexPow)
    case .int64, .bool:
      return try broadcastWholeNumbers(self, other, wrappingPower)
    case .float64, .date:
      return try broadcastPower(self, other)
    }
  }

  // MARK: - Scalar Operations

  /// One number as an array without dimensions, which leaves any shape it is broadcast
  /// with as it is.
  private static func scalar(_ value: Double) -> NDArray {
    NDArray(shape: [], storage: .float64([value]))
  }

  /// One whole number as an array without dimensions.
  private static func scalar(_ value: Int) -> NDArray {
    NDArray(shape: [], storage: .int64([Int64(value)]))
  }

  // One `Double` turns `.int64` and `.bool` arrays into `.float64`. One `Int` leaves
  // `.int64` arrays as they are, turns `.bool` arrays into `.int64`, and moves dates by whole
  // seconds. The other dtypes stay what they are with both.

  /// Add one number to every element. Equivalent to NumPy's `array + 1.5`.
  ///
  /// - Parameter scalar: Value to add.
  /// - Returns: A `.complex128` array if this one is, and a `.float64` array otherwise.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func add(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "add")
    return try add(NDArray.scalar(scalar))
  }

  /// Add one whole number to every element. Equivalent to NumPy's `array + 1`.
  ///
  /// - Parameter scalar: Value to add. Dates move by as many seconds.
  /// - Returns: An array of the same dtype, or an `.int64` array if this one is `.bool`. A sum
  ///   that does not fit in an `Int64` wraps.
  public func add(_ scalar: Int) throws -> NDArray {
    try add(NDArray.scalar(scalar))
  }

  /// Subtract one number from every element. Equivalent to NumPy's `array - 1.5`.
  ///
  /// - Parameter scalar: Value to subtract.
  /// - Returns: A `.complex128` array if this one is, and a `.float64` array otherwise.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func subtract(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "subtract")
    return try subtract(NDArray.scalar(scalar))
  }

  /// Subtract one whole number from every element. Equivalent to NumPy's `array - 1`.
  ///
  /// - Parameter scalar: Value to subtract. Dates move back by as many seconds.
  /// - Returns: An array of the same dtype, or an `.int64` array if this one is `.bool`. A
  ///   difference that does not fit in an `Int64` wraps.
  public func subtract(_ scalar: Int) throws -> NDArray {
    try subtract(NDArray.scalar(scalar))
  }

  /// `scalar - x` for every element `x`, where `scalar` has no dimensions.
  private func subtracted(from scalar: NDArray) throws -> NDArray {
    try refuse(.date, operation: "subtract")
    return try scalar.subtract(self)
  }

  /// Multiply every element by one number. Equivalent to NumPy's `array * 1.5`.
  ///
  /// - Parameter scalar: Scaling factor.
  /// - Returns: A `.complex128` array if this one is, and a `.float64` array otherwise.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func multiply(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "multiply")
    return try multiply(NDArray.scalar(scalar))
  }

  /// Multiply every element by one whole number. Equivalent to NumPy's `array * 2`.
  ///
  /// - Parameter scalar: Scaling factor.
  /// - Returns: An array of the same dtype, or an `.int64` array if this one is `.bool`. A
  ///   product that does not fit in an `Int64` wraps.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func multiply(_ scalar: Int) throws -> NDArray {
    try multiply(NDArray.scalar(scalar))
  }

  /// Divide every element by one number. Equivalent to NumPy's `array / 1.5`.
  ///
  /// - Parameter scalar: Divisor.
  /// - Returns: A `.complex128` array if this one is, and a `.float64` array otherwise.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func divide(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "divide")
    return try divide(NDArray.scalar(scalar))
  }

  /// Divide every element by one whole number. Equivalent to NumPy's `array / 2`.
  ///
  /// - Parameter scalar: Divisor.
  /// - Returns: A `.complex128` array if this one is, and a `.float64` array otherwise, also
  ///   for whole numbers. Use ``floorDivide(_:)`` for whole quotients.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func divide(_ scalar: Int) throws -> NDArray {
    try divide(NDArray.scalar(scalar))
  }

  /// Compute `scalar / x` for every element `x`. Equivalent to NumPy's `1.5 / array`.
  ///
  /// - Parameter scalar: Dividend.
  /// - Returns: A `.complex128` array if this one is, and a `.float64` array otherwise.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func scalarDivide(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "scalarDivide")
    return try NDArray.scalar(scalar).divide(self)
  }

  /// Compute `scalar / x` for every element `x`. Equivalent to NumPy's `2 / array`.
  ///
  /// - Parameter scalar: Dividend.
  /// - Returns: A `.complex128` array if this one is, and a `.float64` array otherwise.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func scalarDivide(_ scalar: Int) throws -> NDArray {
    try refuse(.date, operation: "scalarDivide")
    return try NDArray.scalar(scalar).divide(self)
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
  /// let a = try NDArray(shape: [2], int64Data: [7, -7])
  /// let b = try NDArray(shape: [1], int64Data: [2])
  /// try a.floorDivide(b)  // [3, -4]
  /// ```
  ///
  /// - Parameter other: Divisor array (broadcast-compatible).
  /// - Returns: An `NDArray` of whole quotients.
  /// - Throws: `NDArrayError.unsupportedDtype` if either array is complex or holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func floorDivide(_ other: NDArray) throws -> NDArray {
    try refuse(.complex128, .date, operation: "floorDivide")
    try other.refuse(.complex128, .date, operation: "floorDivide")
    if dtype.isInteger && other.dtype.isInteger {
      return try broadcastWholeNumbers(self, other, floorQuotient)
    }
    return try broadcastMap(self, other, floorQuotient)
  }

  /// Element-wise truncating remainder (C-style `%`). Equivalent to NumPy's `numpy.fmod`.
  ///
  /// The result has the same sign as the dividend. For Python-style (floor) modulo use
  /// ``floorMod(_:)``.
  ///
  /// Two `.int64` or `.bool` arrays give `.int64`, where the remainder by 0 is 0. Any other
  /// pair gives `.float64`, where it is `NaN`.
  ///
  /// - Parameter other: Divisor array (broadcast-compatible).
  /// - Returns: An `NDArray` of remainders.
  /// - Throws: `NDArrayError.unsupportedDtype` if either array is complex or holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func mod(_ other: NDArray) throws -> NDArray {
    try refuse(.complex128, .date, operation: "mod")
    try other.refuse(.complex128, .date, operation: "mod")
    if dtype.isInteger && other.dtype.isInteger {
      return try broadcastWholeNumbers(self, other, truncatedRemainder)
    }
    return try broadcastMap(self, other) { $0.truncatingRemainder(dividingBy: $1) }
  }

  /// Element-wise floor modulo (Python-style `%`). Equivalent to NumPy's `numpy.mod`.
  ///
  /// The result has the same sign as the divisor, matching Python's `%` semantics.
  ///
  /// Two `.int64` or `.bool` arrays give `.int64`, where the remainder by 0 is 0. Any other
  /// pair gives `.float64`, where it is `NaN`.
  ///
  /// - Parameter other: Divisor array (broadcast-compatible).
  /// - Returns: An `NDArray` of floor remainders.
  /// - Throws: `NDArrayError.unsupportedDtype` if either array is complex or holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func floorMod(_ other: NDArray) throws -> NDArray {
    try refuse(.complex128, .date, operation: "floorMod")
    try other.refuse(.complex128, .date, operation: "floorMod")
    if dtype.isInteger && other.dtype.isInteger {
      return try broadcastWholeNumbers(self, other, floorRemainder)
    }
    return try broadcastMap(self, other, floorRemainder)
  }

  // MARK: - Dot Product

  /// Compute the dot product of two arrays.
  /// - For 1-D arrays: inner product of vectors (complex-aware)
  /// - For 2-D arrays: matrix multiplication (complex-aware)
  /// - For N-D arrays: sum product over last axis of a and second-to-last of b
  /// - If either has no dimensions: every element times that single value
  /// - Throws: `NDArrayError.unsupportedDtype` if either array holds dates;
  ///   `NDArrayError.shapeMismatch` if the lengths of the contracted dimensions differ;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func dot(_ other: NDArray) throws -> NDArray {
    try refuse(.date, operation: "dot")
    try other.refuse(.date, operation: "dot")
    if ndim == 0 || other.ndim == 0 { return try multiply(other) }
    let useComplex = isComplex || other.isComplex
    let a = useComplex ? promoteToComplex() : self
    let b = useComplex ? other.promoteToComplex() : other

    // 1D x 1D: inner product
    if a.ndim == 1 && b.ndim == 1 {
      try requireEqual(a.size, b.size, other, operation: "dot")
      if useComplex {
        return complexDot1D(a, b)
      }
      var result: Double = 0
      vDSP_dotprD(a.real, 1, b.real, 1, &result, vDSP_Length(a.size))
      return NDArray(shape: [1], storage: .float64([result]))
    }

    // 2D x 2D: matrix multiplication
    if a.ndim == 2 && b.ndim == 2 {
      return try a.matmul(b)
    }

    // 2D x 1D: matrix-vector multiplication
    if a.ndim == 2 && b.ndim == 1 {
      try requireEqual(a.shape[1], b.size, other, operation: "dot")
      return a.matvec(b)
    }

    // 1D x 2D: vector-matrix multiplication
    if a.ndim == 1 && b.ndim == 2 {
      try requireEqual(a.size, b.shape[0], other, operation: "dot")
      return a.vecmat(b)
    }

    // General N-D case
    return try a.generalDot(b)
  }

  /// Check that two dimensions that are summed over together have the same length.
  private func requireEqual(
    _ length: Int, _ otherLength: Int, _ other: NDArray, operation: String
  ) throws {
    guard length == otherLength else {
      throw NDArrayError.shapeMismatch(operation: operation, shapes: [shape, other.shape])
    }
  }

  /// Matrix multiplication (2D x 2D). Supports complex arrays.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if either array holds dates;
  ///   `NDArrayError.invalidArgument` if either is not 2-D or the result would be too large;
  ///   `NDArrayError.shapeMismatch` if the first has another number of columns than the
  ///   second has rows.
  public func matmul(_ other: NDArray) throws -> NDArray {
    try refuse(.date, operation: "matmul")
    try other.refuse(.date, operation: "matmul")
    try requireDimensions(2, operation: "matmul")
    try other.requireDimensions(2, operation: "matmul")
    try requireEqual(shape[1], other.shape[0], other, operation: "matmul")

    let m = shape[0]
    let k = shape[1]
    let n = other.shape[1]
    try NDArray.checkedElementCount(of: [m, n], operation: "matmul")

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
  private func generalDot(_ other: NDArray) throws -> NDArray {
    // Sum over last axis of self and second-to-last axis of other
    // For now, implement a simplified version for common cases
    let aLastAxis = ndim - 1
    let bSecondLastAxis = other.ndim >= 2 ? other.ndim - 2 : 0

    try requireEqual(shape[aLastAxis], other.shape[bSecondLastAxis], other, operation: "dot")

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
    let resultSize = try NDArray.checkedElementCount(of: resultShape, operation: "dot")
    guard resultSize > 0 else { return NDArray(shape: resultShape, storage: .float64([])) }

    let k = shape[aLastAxis]  // contracting dimension

    // Compute the product
    let aOuterSize = shape.dropLast().reduce(1, *)
    let bOuterSize =
      other.ndim >= 2 ? other.shape.dropLast(2).reduce(1, *) * other.shape[other.ndim - 1] : 1

    var resultData = [Double](repeating: 0, count: resultSize)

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
  ///
  /// - Parameter other: Second vector. Like the first one, it has 3 elements, which lie
  ///   along its last axis.
  /// - Throws: `NDArrayError.unsupportedDtype` if either array holds dates or both are `.bool`;
  ///   `NDArrayError.shapeMismatch` if they are not two vectors of 3 elements.
  public func cross(_ other: NDArray) throws -> NDArray {
    try refuse(.date, operation: "cross")
    try other.refuse(.date, operation: "cross")
    if dtype == .bool && other.dtype == .bool {
      throw NDArrayError.unsupportedDtype(operation: "cross", dtype: .bool)
    }
    guard size == 3 && other.size == 3 && shape.last == 3 && other.shape.last == 3 else {
      throw NDArrayError.shapeMismatch(operation: "cross", shapes: [shape, other.shape])
    }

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
  /// - If either has no dimensions: every element times that single value.
  ///
  /// - Parameter other: Second operand. Last dimensions must match.
  /// - Returns: A new `NDArray` inner product.
  /// - Throws: `NDArrayError.unsupportedDtype` if either array holds dates;
  ///   `NDArrayError.shapeMismatch` if the last dimensions differ in length;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func inner(_ other: NDArray) throws -> NDArray {
    try refuse(.date, operation: "inner")
    try other.refuse(.date, operation: "inner")
    if ndim == 0 || other.ndim == 0 { return try multiply(other) }

    // Sum over last axis of both arrays
    try requireEqual(shape[ndim - 1], other.shape[other.ndim - 1], other, operation: "inner")
    if ndim == 1 && other.ndim == 1 { return try dot(other) }

    // Build result shape
    var resultShape: [Int] = []
    for i in 0..<(ndim - 1) {
      resultShape.append(shape[i])
    }
    for i in 0..<(other.ndim - 1) {
      resultShape.append(other.shape[i])
    }
    if resultShape.isEmpty { resultShape = [1] }
    let resultSize = try NDArray.checkedElementCount(of: resultShape, operation: "inner")
    guard resultSize > 0 else { return NDArray(shape: resultShape, storage: .float64([])) }

    let k = shape[ndim - 1]  // contracting dimension
    let aOuterSize = shape.dropLast().reduce(1, *)
    let bOuterSize = other.shape.dropLast().reduce(1, *)
    let (aReal, bReal) = (real, other.real)

    var resultData = [Double](repeating: 0, count: resultSize)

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
  /// - Throws: `NDArrayError.unsupportedDtype` if either array holds dates;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func outer(_ other: NDArray) throws -> NDArray {
    try refuse(.date, operation: "outer")
    try other.refuse(.date, operation: "outer")
    let resultSize = try NDArray.checkedElementCount(
      of: [size, other.size], operation: "outer")

    // Row-major storage is already the flattened order.
    let (a, b) = (real, other.real)

    var result = [Double](repeating: 0, count: resultSize)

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
internal func complexProduct(
  _ a: (re: Double, im: Double), _ b: (re: Double, im: Double)
) -> (re: Double, im: Double) {
  (a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

// MARK: - Comparison Operations

extension NDArray {

  // Whole numbers compare exactly, and only become `Double` values next to one. Complex
  // numbers are ordered by their real parts, and by their imaginary parts if those are
  // equal. Nothing is less than, equal to or greater than `NaN`.

  /// Whether each element is equal to the one in `other`.
  /// Equivalent to NumPy's `numpy.equal`.
  ///
  /// - Returns: A `.bool` array of the broadcast shape.
  /// - Throws: `NDArrayError.dtypeMismatch` if only one of the arrays holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func equal(_ other: NDArray) throws -> NDArray {
    try compare(
      other, operation: "equal", integers: ==, reals: ==, complexes: { $0 == $1 })
  }

  /// Whether each element is different from the one in `other`.
  /// Equivalent to NumPy's `numpy.not_equal`.
  ///
  /// - Returns: A `.bool` array of the broadcast shape.
  /// - Throws: `NDArrayError.dtypeMismatch` if only one of the arrays holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func notEqual(_ other: NDArray) throws -> NDArray {
    try compare(
      other, operation: "notEqual", integers: !=, reals: !=, complexes: { $0 != $1 })
  }

  /// Whether each element is less than the one in `other`.
  /// Equivalent to NumPy's `numpy.less`.
  ///
  /// Complex numbers are ordered by their real parts, and by their imaginary parts if those
  /// are equal.
  ///
  /// - Returns: A `.bool` array of the broadcast shape.
  /// - Throws: `NDArrayError.dtypeMismatch` if only one of the arrays holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func less(_ other: NDArray) throws -> NDArray {
    try compare(
      other, operation: "less", integers: <, reals: <, complexes: precedes)
  }

  /// Whether each element is less than or equal to the one in `other`.
  /// Equivalent to NumPy's `numpy.less_equal`.
  ///
  /// Complex numbers are ordered by their real parts, and by their imaginary parts if those
  /// are equal.
  ///
  /// - Returns: A `.bool` array of the broadcast shape.
  /// - Throws: `NDArrayError.dtypeMismatch` if only one of the arrays holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func lessEqual(_ other: NDArray) throws -> NDArray {
    try compare(
      other, operation: "lessEqual", integers: <=, reals: <=, complexes: precedesOrEquals)
  }

  /// Whether each element is greater than the one in `other`.
  /// Equivalent to NumPy's `numpy.greater`.
  ///
  /// Complex numbers are ordered by their real parts, and by their imaginary parts if those
  /// are equal.
  ///
  /// - Returns: A `.bool` array of the broadcast shape.
  /// - Throws: `NDArrayError.dtypeMismatch` if only one of the arrays holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func greater(_ other: NDArray) throws -> NDArray {
    try compare(
      other, operation: "greater", integers: >, reals: >, complexes: { precedes($1, $0) })
  }

  /// Whether each element is greater than or equal to the one in `other`.
  /// Equivalent to NumPy's `numpy.greater_equal`.
  ///
  /// Complex numbers are ordered by their real parts, and by their imaginary parts if those
  /// are equal.
  ///
  /// - Returns: A `.bool` array of the broadcast shape.
  /// - Throws: `NDArrayError.dtypeMismatch` if only one of the arrays holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public func greaterEqual(_ other: NDArray) throws -> NDArray {
    try compare(
      other, operation: "greaterEqual", integers: >=, reals: >=,
      complexes: { precedesOrEquals($1, $0) })
  }

  /// Compare with the rule for the dtype that both operands are promoted to.
  @inline(__always)
  private func compare(
    _ other: NDArray, operation: String,
    integers: (Int64, Int64) -> Bool, reals: (Double, Double) -> Bool,
    complexes: ((re: Double, im: Double), (re: Double, im: Double)) -> Bool
  ) throws -> NDArray {
    try requireDatesOnlyWithDates(other, operation: operation)
    let plan = try BroadcastPlan(shape, other.shape)
    switch ArrayDType.higher(dtype, other.dtype) {
    case .complex128:
      return combineComplexIntoTruth(
        promoteToComplex(), other.promoteToComplex(), plan, complexes)
    case .int64, .bool:
      return combineIntoTruth(wholeNumbers, other.wholeNumbers, plan, integers)
    case .float64, .date:
      return combineIntoTruth(real, other.real, plan, reals)
    }
  }

  /// ``equal(_:)-(NDArray)`` with one number for every element.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func equal(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "equal")
    return try equal(NDArray.scalar(scalar))
  }

  /// ``equal(_:)-(NDArray)`` with one whole number for every element, which is exact for
  /// `.int64` arrays.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func equal(_ scalar: Int) throws -> NDArray {
    try refuse(.date, operation: "equal")
    return try equal(NDArray.scalar(scalar))
  }

  /// ``notEqual(_:)-(NDArray)`` with one number for every element.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func notEqual(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "notEqual")
    return try notEqual(NDArray.scalar(scalar))
  }

  /// ``notEqual(_:)-(NDArray)`` with one whole number for every element, which is exact for
  /// `.int64` arrays.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func notEqual(_ scalar: Int) throws -> NDArray {
    try refuse(.date, operation: "notEqual")
    return try notEqual(NDArray.scalar(scalar))
  }

  /// ``less(_:)-(NDArray)`` with one number for every element.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func less(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "less")
    return try less(NDArray.scalar(scalar))
  }

  /// ``less(_:)-(NDArray)`` with one whole number for every element, which is exact for
  /// `.int64` arrays.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func less(_ scalar: Int) throws -> NDArray {
    try refuse(.date, operation: "less")
    return try less(NDArray.scalar(scalar))
  }

  /// ``lessEqual(_:)-(NDArray)`` with one number for every element.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func lessEqual(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "lessEqual")
    return try lessEqual(NDArray.scalar(scalar))
  }

  /// ``lessEqual(_:)-(NDArray)`` with one whole number for every element, which is exact for
  /// `.int64` arrays.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func lessEqual(_ scalar: Int) throws -> NDArray {
    try refuse(.date, operation: "lessEqual")
    return try lessEqual(NDArray.scalar(scalar))
  }

  /// ``greater(_:)-(NDArray)`` with one number for every element.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func greater(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "greater")
    return try greater(NDArray.scalar(scalar))
  }

  /// ``greater(_:)-(NDArray)`` with one whole number for every element, which is exact for
  /// `.int64` arrays.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func greater(_ scalar: Int) throws -> NDArray {
    try refuse(.date, operation: "greater")
    return try greater(NDArray.scalar(scalar))
  }

  /// ``greaterEqual(_:)-(NDArray)`` with one number for every element.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func greaterEqual(_ scalar: Double) throws -> NDArray {
    try refuse(.date, operation: "greaterEqual")
    return try greaterEqual(NDArray.scalar(scalar))
  }

  /// ``greaterEqual(_:)-(NDArray)`` with one whole number for every element, which is exact for
  /// `.int64` arrays.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func greaterEqual(_ scalar: Int) throws -> NDArray {
    try refuse(.date, operation: "greaterEqual")
    return try greaterEqual(NDArray.scalar(scalar))
  }

  // MARK: - Where (conditional selection)

  /// Select elements from one of two arrays based on condition.
  /// Where condition is non-zero, return x, else return y.
  /// For complex conditions, an element is non-zero if either part is non-zero.
  /// Preserves complex dtype if either x or y is complex.
  ///
  /// - Throws: `NDArrayError.dtypeMismatch` if only one of `x` and `y` holds dates;
  ///   `NDArrayError.broadcastFailure` if the shapes are incompatible;
  ///   `NDArrayError.invalidArgument` if the result would be too large.
  public static func `where`(_ condition: NDArray, _ x: NDArray, _ y: NDArray) throws -> NDArray {
    try x.requireDatesOnlyWithDates(y, operation: "where")
    return try broadcastSelect(condition, x, y)
  }
}

// MARK: - Free Functions for Comparisons

/// Element-wise equality.
///
/// - Throws: The errors of ``NDArray/equal(_:)-(NDArray)``.
public func equal(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.equal(b) }

/// Element-wise inequality.
///
/// - Throws: The errors of ``NDArray/notEqual(_:)-(NDArray)``.
public func notEqual(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.notEqual(b) }

/// Element-wise less than.
///
/// - Throws: The errors of ``NDArray/less(_:)-(NDArray)``.
public func less(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.less(b) }

/// Element-wise less than or equal.
///
/// - Throws: The errors of ``NDArray/lessEqual(_:)-(NDArray)``.
public func lessEqual(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.lessEqual(b) }

/// Element-wise greater than.
///
/// - Throws: The errors of ``NDArray/greater(_:)-(NDArray)``.
public func greater(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.greater(b) }

/// Element-wise greater than or equal.
///
/// - Throws: The errors of ``NDArray/greaterEqual(_:)-(NDArray)``.
public func greaterEqual(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.greaterEqual(b) }

/// Element-wise NaN check.
public func isnan(_ array: NDArray) -> NDArray { array.isnan() }

/// Element-wise infinity check.
public func isinf(_ array: NDArray) -> NDArray { array.isinf() }

/// Element-wise finite check.
public func isfinite(_ array: NDArray) -> NDArray { array.isfinite() }

/// Element-wise logical AND.
///
/// - Throws: The errors of ``NDArray/logicalAnd(_:)``.
public func logicalAnd(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.logicalAnd(b) }

/// Element-wise logical OR.
///
/// - Throws: The errors of ``NDArray/logicalOr(_:)``.
public func logicalOr(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.logicalOr(b) }

/// Element-wise logical XOR.
///
/// - Throws: The errors of ``NDArray/logicalXor(_:)``.
public func logicalXor(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.logicalXor(b) }

/// Element-wise logical NOT.
///
/// - Throws: The errors of ``NDArray/logicalNot()``.
public func logicalNot(_ array: NDArray) throws -> NDArray { try array.logicalNot() }

// MARK: - Free Functions for Linear Algebra

/// Dot product of two arrays.
///
/// - Throws: The errors of ``NDArray/dot(_:)``.
public func dot(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.dot(b) }

/// Matrix multiplication.
///
/// - Throws: The errors of ``NDArray/matmul(_:)``.
public func matmul(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.matmul(b) }

/// Cross product of two 3D vectors.
///
/// - Throws: The errors of ``NDArray/cross(_:)``.
public func cross(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.cross(b) }

/// Inner product of two arrays.
///
/// - Throws: The errors of ``NDArray/inner(_:)``.
public func inner(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.inner(b) }

/// Outer product of two arrays.
///
/// - Throws: The errors of ``NDArray/outer(_:)``.
public func outer(_ a: NDArray, _ b: NDArray) throws -> NDArray { try a.outer(b) }

// MARK: - Operators

extension NDArray {
  /// Element-wise addition with broadcasting. Equivalent to NumPy's `+` operator.
  ///
  /// - Throws: The errors of ``add(_:)-(NDArray)``.
  public static func + (lhs: NDArray, rhs: NDArray) throws -> NDArray {
    try lhs.add(rhs)
  }

  /// Element-wise subtraction with broadcasting. Equivalent to NumPy's `-` operator.
  ///
  /// - Throws: The errors of ``subtract(_:)-(NDArray)``.
  public static func - (lhs: NDArray, rhs: NDArray) throws -> NDArray {
    try lhs.subtract(rhs)
  }

  /// Element-wise multiplication with broadcasting. Equivalent to NumPy's `*` operator.
  ///
  /// - Throws: The errors of ``multiply(_:)-(NDArray)``.
  public static func * (lhs: NDArray, rhs: NDArray) throws -> NDArray {
    try lhs.multiply(rhs)
  }

  /// Element-wise division with broadcasting. Equivalent to NumPy's `/` operator.
  ///
  /// - Throws: The errors of ``divide(_:)-(NDArray)``.
  public static func / (lhs: NDArray, rhs: NDArray) throws -> NDArray {
    try lhs.divide(rhs)
  }

  /// Unary negation of all elements.
  ///
  /// - Throws: The errors of ``negated()``.
  public static prefix func - (array: NDArray) throws -> NDArray {
    try array.negated()
  }

  /// Add a scalar to every element.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func + (lhs: NDArray, rhs: Double) throws -> NDArray {
    try lhs.add(rhs)
  }

  /// Add a whole number to every element, or move dates by as many seconds.
  public static func + (lhs: NDArray, rhs: Int) throws -> NDArray {
    try lhs.add(rhs)
  }

  /// Add a scalar to every element (scalar on the left).
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func + (lhs: Double, rhs: NDArray) throws -> NDArray {
    try rhs.add(lhs)
  }

  /// Add a whole number to every element, or move dates by as many seconds (scalar on the
  /// left).
  public static func + (lhs: Int, rhs: NDArray) throws -> NDArray {
    try rhs.add(lhs)
  }

  /// Subtract a scalar from every element.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func - (lhs: NDArray, rhs: Double) throws -> NDArray {
    try lhs.subtract(rhs)
  }

  /// Subtract a whole number from every element, or move dates back by as many seconds.
  public static func - (lhs: NDArray, rhs: Int) throws -> NDArray {
    try lhs.subtract(rhs)
  }

  /// Subtract every element from a scalar (scalar on the left).
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func - (lhs: Double, rhs: NDArray) throws -> NDArray {
    try rhs.subtracted(from: .scalar(lhs))
  }

  /// Subtract every element from a whole number (scalar on the left).
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func - (lhs: Int, rhs: NDArray) throws -> NDArray {
    try rhs.subtracted(from: .scalar(lhs))
  }

  /// Multiply every element by a scalar.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func * (lhs: NDArray, rhs: Double) throws -> NDArray {
    try lhs.multiply(rhs)
  }

  /// Multiply every element by a whole number.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func * (lhs: NDArray, rhs: Int) throws -> NDArray {
    try lhs.multiply(rhs)
  }

  /// Multiply every element by a scalar (scalar on the left).
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func * (lhs: Double, rhs: NDArray) throws -> NDArray {
    try rhs.multiply(lhs)
  }

  /// Multiply every element by a whole number (scalar on the left).
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func * (lhs: Int, rhs: NDArray) throws -> NDArray {
    try rhs.multiply(lhs)
  }

  /// Divide every element by a scalar.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func / (lhs: NDArray, rhs: Double) throws -> NDArray {
    try lhs.divide(rhs)
  }

  /// Divide every element by a whole number, which gives decimals.
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func / (lhs: NDArray, rhs: Int) throws -> NDArray {
    try lhs.divide(rhs)
  }

  /// Divide a scalar by every element (scalar on the left).
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func / (lhs: Double, rhs: NDArray) throws -> NDArray {
    try rhs.scalarDivide(lhs)
  }

  /// Divide a whole number by every element, which gives decimals (scalar on the left).
  ///
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public static func / (lhs: Int, rhs: NDArray) throws -> NDArray {
    try rhs.scalarDivide(lhs)
  }

  // MARK: - Compound Assignment Operators
  //
  // What is on the right must leave the array on the left its shape and dtype, because the
  // variable is declared as what it holds. Use `a = try a + b` for anything else.

  /// Add `rhs` to `lhs` in place, with broadcasting of `rhs`.
  ///
  /// - Throws: The errors of ``add(_:)-(NDArray)``; `NDArrayError.shapeMismatch` or
  ///   `NDArrayError.dtypeMismatch` if the result has another shape or dtype than `lhs`,
  ///   which is then unchanged.
  public static func += (lhs: inout NDArray, rhs: NDArray) throws {
    try lhs.replace(with: lhs + rhs, operation: "+=")
  }

  /// Subtract `rhs` from `lhs` in place, with broadcasting of `rhs`.
  ///
  /// - Throws: The errors of ``subtract(_:)-(NDArray)``; `NDArrayError.shapeMismatch` or
  ///   `NDArrayError.dtypeMismatch` if the result has another shape or dtype than `lhs`,
  ///   which is then unchanged.
  public static func -= (lhs: inout NDArray, rhs: NDArray) throws {
    try lhs.replace(with: lhs - rhs, operation: "-=")
  }

  /// Multiply `lhs` by `rhs` in place, with broadcasting of `rhs`.
  ///
  /// - Throws: The errors of ``multiply(_:)-(NDArray)``; `NDArrayError.shapeMismatch` or
  ///   `NDArrayError.dtypeMismatch` if the result has another shape or dtype than `lhs`,
  ///   which is then unchanged.
  public static func *= (lhs: inout NDArray, rhs: NDArray) throws {
    try lhs.replace(with: lhs * rhs, operation: "*=")
  }

  /// Divide `lhs` by `rhs` in place, with broadcasting of `rhs`.
  ///
  /// - Throws: The errors of ``divide(_:)-(NDArray)``; `NDArrayError.shapeMismatch` or
  ///   `NDArrayError.dtypeMismatch` if the result has another shape or dtype than `lhs`,
  ///   which is then unchanged.
  public static func /= (lhs: inout NDArray, rhs: NDArray) throws {
    try lhs.replace(with: lhs / rhs, operation: "/=")
  }

  /// Add scalar `rhs` to every element of `lhs` in place.
  ///
  /// - Throws: `NDArrayError.dtypeMismatch` if `lhs` is `.int64` or `.bool`, because the
  ///   result is `.float64`; `NDArrayError.unsupportedDtype` if it holds dates. `lhs` is then
  ///   unchanged.
  public static func += (lhs: inout NDArray, rhs: Double) throws {
    try lhs.replace(with: lhs + rhs, operation: "+=")
  }

  /// Add whole number `rhs` to every element of `lhs` in place.
  ///
  /// - Throws: `NDArrayError.dtypeMismatch` if `lhs` is `.bool`, because the
  ///   result is `.int64`. `lhs` is then unchanged.
  public static func += (lhs: inout NDArray, rhs: Int) throws {
    try lhs.replace(with: lhs + rhs, operation: "+=")
  }

  /// Subtract scalar `rhs` from every element of `lhs` in place.
  ///
  /// - Throws: `NDArrayError.dtypeMismatch` if `lhs` is `.int64` or `.bool`, because the
  ///   result is `.float64`; `NDArrayError.unsupportedDtype` if it holds dates. `lhs` is then
  ///   unchanged.
  public static func -= (lhs: inout NDArray, rhs: Double) throws {
    try lhs.replace(with: lhs - rhs, operation: "-=")
  }

  /// Subtract whole number `rhs` from every element of `lhs` in place.
  ///
  /// - Throws: `NDArrayError.dtypeMismatch` if `lhs` is `.bool`, because the
  ///   result is `.int64`. `lhs` is then unchanged.
  public static func -= (lhs: inout NDArray, rhs: Int) throws {
    try lhs.replace(with: lhs - rhs, operation: "-=")
  }

  /// Multiply every element of `lhs` by scalar `rhs` in place.
  ///
  /// - Throws: `NDArrayError.dtypeMismatch` if `lhs` is `.int64` or `.bool`, because the
  ///   result is `.float64`; `NDArrayError.unsupportedDtype` if it holds dates. `lhs` is then
  ///   unchanged.
  public static func *= (lhs: inout NDArray, rhs: Double) throws {
    try lhs.replace(with: lhs * rhs, operation: "*=")
  }

  /// Multiply every element of `lhs` by whole number `rhs` in place.
  ///
  /// - Throws: `NDArrayError.dtypeMismatch` if `lhs` is `.bool`, because the
  ///   result is `.int64`; `NDArrayError.unsupportedDtype` if it holds dates. `lhs` is then
  ///   unchanged.
  public static func *= (lhs: inout NDArray, rhs: Int) throws {
    try lhs.replace(with: lhs * rhs, operation: "*=")
  }

  /// Divide every element of `lhs` by scalar `rhs` in place.
  ///
  /// - Throws: `NDArrayError.dtypeMismatch` if `lhs` is `.int64` or `.bool`, because the
  ///   result is `.float64`; `NDArrayError.unsupportedDtype` if it holds dates. `lhs` is then
  ///   unchanged.
  public static func /= (lhs: inout NDArray, rhs: Double) throws {
    try lhs.replace(with: lhs / rhs, operation: "/=")
  }

  /// Divide every element of `lhs` by whole number `rhs` in place.
  ///
  /// - Throws: `NDArrayError.dtypeMismatch` if `lhs` is `.int64` or `.bool`, because the
  ///   result is `.float64`; `NDArrayError.unsupportedDtype` if it holds dates. `lhs` is then
  ///   unchanged.
  public static func /= (lhs: inout NDArray, rhs: Int) throws {
    try lhs.replace(with: lhs / rhs, operation: "/=")
  }

  /// Store the result of an in-place operation that must not change the shape or dtype.
  private mutating func replace(with result: NDArray, operation: String) throws {
    guard result.shape == shape else {
      throw NDArrayError.shapeMismatch(operation: operation, shapes: [shape, result.shape])
    }
    guard result.dtype == dtype else {
      throw NDArrayError.dtypeMismatch(operation: operation, lhs: dtype, rhs: result.dtype)
    }
    self = result
  }
}
