//
//  NDArrayCumulative.swift
//  ArraySwift
//
//  Functions that keep a running total along an axis, and their opposite, the differences
//  between neighbours.
//

import Foundation

extension NDArray {

  // MARK: - Cumulative Operations

  /// Cumulative sum of the flattened array. Equivalent to NumPy's `numpy.cumsum`.
  ///
  /// Supports complex arrays. Use ``cumsum(axis:)`` to preserve the original shape.
  ///
  /// - Returns: A 1-D `NDArray` of running sums.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func cumsum() throws -> NDArray {
    try refuse(.date, operation: "cumsum")
    let real = self.real
    if isComplex, let imagPart = imag {
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)
      var sumReal: Double = 0
      var sumImag: Double = 0
      for i in 0..<size {
        sumReal += real[i]
        sumImag += imagPart[i]
        resultReal[i] = sumReal
        resultImag[i] = sumImag
      }
      return NDArray(shape: [size], storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = [Double](repeating: 0, count: size)
    var sum: Double = 0
    for i in 0..<size {
      sum += real[i]
      result[i] = sum
    }
    return NDArray(shape: [size], storage: .float64(result))
  }

  /// Cumulative product of the flattened array. Equivalent to NumPy's `numpy.cumprod`.
  ///
  /// Supports complex arrays. Use ``cumprod(axis:)`` to preserve the original shape.
  ///
  /// - Returns: A 1-D `NDArray` of running products.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array holds dates.
  public func cumprod() throws -> NDArray {
    try refuse(.date, operation: "cumprod")
    let real = self.real
    if isComplex, let imagPart = imag {
      var resultReal = [Double](repeating: 0, count: size)
      var resultImag = [Double](repeating: 0, count: size)
      var prodReal: Double = 1
      var prodImag: Double = 0
      for i in 0..<size {
        // (a + bi)(c + di) = (ac - bd) + (ad + bc)i
        let a = prodReal
        let b = prodImag
        let c = real[i]
        let d = imagPart[i]
        prodReal = a * c - b * d
        prodImag = a * d + b * c
        resultReal[i] = prodReal
        resultImag[i] = prodImag
      }
      return NDArray(shape: [size], storage: .complex128(real: resultReal, imag: resultImag))
    }

    var result = [Double](repeating: 0, count: size)
    var prod: Double = 1
    for i in 0..<size {
      prod *= real[i]
      result[i] = prod
    }
    return NDArray(shape: [size], storage: .float64(result))
  }

  /// Cumulative sum along an axis, preserving the input shape.
  ///
  /// Each element along `axis` is replaced by the running sum up to that position.
  /// For complex arrays both real and imaginary parts are accumulated independently.
  ///
  /// - Parameter axis: Axis along which to accumulate (supports negative indexing).
  /// - Returns: Array with the same shape as `self`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.unsupportedDtype` if the array holds dates.
  public func cumsum(axis: Int) throws -> NDArray {
    try refuse(.date, operation: "cumsum")
    var resultReal = real
    var resultImag = imag
    forEachAccumulationStep(axis: try normalizeAxis(axis)) { i, previous in
      resultReal[i] += resultReal[previous]
      if resultImag != nil { resultImag![i] += resultImag![previous] }
    }

    if isComplex, let ri = resultImag {
      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: ri))
    }
    return NDArray(shape: shape, storage: .float64(resultReal))
  }

  /// Cumulative product along an axis, preserving the input shape.
  ///
  /// Each element along `axis` is replaced by the running product up to that position.
  /// For complex arrays the full complex multiplication rule is applied at each step.
  ///
  /// - Parameter axis: Axis along which to accumulate (supports negative indexing).
  /// - Returns: Array with the same shape as `self`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.unsupportedDtype` if the array holds dates.
  public func cumprod(axis: Int) throws -> NDArray {
    try refuse(.date, operation: "cumprod")
    var resultReal = real
    var resultImag = imag
    forEachAccumulationStep(axis: try normalizeAxis(axis)) { i, previous in
      if resultImag != nil {
        // (a + bi)(c + di) = (ac - bd) + (ad + bc)i
        let a = resultReal[previous]
        let b = resultImag![previous]
        let c = resultReal[i]
        let d = resultImag![i]
        resultReal[i] = a * c - b * d
        resultImag![i] = a * d + b * c
      } else {
        resultReal[i] *= resultReal[previous]
      }
    }

    if isComplex, let ri = resultImag {
      return NDArray(shape: shape, storage: .complex128(real: resultReal, imag: ri))
    }
    return NDArray(shape: shape, storage: .float64(resultReal))
  }

  /// Visit every element that has a predecessor along `axis`, in memory order.
  ///
  /// The predecessor is always visited first, so a body that folds it into the
  /// element computes a running total in a single pass over the array.
  ///
  /// - Parameters:
  ///   - axis: Axis to walk along (already normalised).
  ///   - body: Receives the flat index of the element and of its predecessor.
  @inline(__always)
  private func forEachAccumulationStep(axis: Int, _ body: (Int, Int) -> Void) {
    guard size > 0 else { return }
    let step = strides[axis]
    let block = step * shape[axis]
    for start in stride(from: 0, to: size, by: block) {
      for i in (start + step)..<(start + block) { body(i, i - step) }
    }
  }

  /// Differences along an axis.
  ///
  /// Computes `n`-th order differences along `axis`. The output shape is the same as
  /// the input except the `axis` dimension is reduced by `n`.
  ///
  /// - Parameters:
  ///   - n: Order of differences (default 1).
  ///   - axis: Axis along which to compute differences (supports negative indexing).
  /// - Returns: Array whose `axis` dimension is `shape[axis] - n`, or 0 if that is negative.
  ///   For `n = 0` this is the array itself.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.invalidArgument` if `n` is negative.
  public func diff(n: Int = 1, axis: Int) throws -> NDArray {
    try NDArray.requireOrder(n)
    if n == 0 { return self }
    let ax = try normalizeAxis(axis)
    guard size > 0, shape[ax] > n else {
      var zeroShape = shape
      zeroShape[ax] = Swift.max(0, shape[ax] - n)
      if isComplex {
        return NDArray(shape: zeroShape, storage: .complex128(real: [], imag: []))
      }
      return NDArray(shape: zeroShape, storage: .float64([]))
    }

    var currentShape = shape
    var currentReal = real
    var currentImag = imag

    for _ in 0..<n {
      let curAxisLen = currentShape[ax]
      var newShape = currentShape
      newShape[ax] = curAxisLen - 1
      let newSize = newShape.reduce(1, *)

      var curStrides = [Int](repeating: 1, count: currentShape.count)
      for d in stride(from: currentShape.count - 2, through: 0, by: -1) {
        curStrides[d] = curStrides[d + 1] * currentShape[d + 1]
      }
      var newStrides = [Int](repeating: 1, count: newShape.count)
      for d in stride(from: newShape.count - 2, through: 0, by: -1) {
        newStrides[d] = newStrides[d + 1] * newShape[d + 1]
      }

      var newReal = [Double](repeating: 0, count: newSize)
      var newImag: [Double]? = currentImag != nil ? [Double](repeating: 0, count: newSize) : nil

      for outIdx in 0..<newSize {
        // Decode multi-dim coordinates of the output index.
        var coords = [Int](repeating: 0, count: newShape.count)
        var rem = outIdx
        for d in 0..<newShape.count {
          coords[d] = rem / newStrides[d]
          rem %= newStrides[d]
        }
        // Map to two consecutive source flat indices along ax.
        var srcIdx0 = 0
        var srcIdx1 = 0
        for d in 0..<currentShape.count {
          srcIdx0 += coords[d] * curStrides[d]
          srcIdx1 += (d == ax ? coords[d] + 1 : coords[d]) * curStrides[d]
        }
        newReal[outIdx] = currentReal[srcIdx1] - currentReal[srcIdx0]
        if newImag != nil, let ci = currentImag {
          newImag![outIdx] = ci[srcIdx1] - ci[srcIdx0]
        }
      }

      currentShape = newShape
      currentReal = newReal
      currentImag = newImag
    }

    if isComplex, let ri = currentImag {
      return NDArray(shape: currentShape, storage: .complex128(real: currentReal, imag: ri))
    }
    return NDArray(shape: currentShape, storage: .float64(currentReal))
  }

  /// N-th order differences between consecutive elements of the flattened array.
  ///
  /// Equivalent to NumPy's `numpy.diff` without an axis argument. For `n = 1` this
  /// computes `a[1:] - a[:-1]`; for `n = 2` the operation is applied twice, etc.
  ///
  /// - Parameter n: Order of differences (default `1`).
  /// - Returns: A 1-D `NDArray` of length `max(0, size - n)`. For `n = 0` this is the
  ///   flattened array.
  /// - Throws: `NDArrayError.invalidArgument` if `n` is negative, or if the array has no
  ///   dimensions.
  public func diff(n: Int = 1) throws -> NDArray {
    try NDArray.requireOrder(n)
    if n == 0 { return flatten() }
    guard ndim > 0 else {
      throw NDArrayError.invalidArgument(
        operation: "diff", reason: "a single number has no neighbours")
    }
    guard size > n else {
      if isComplex {
        return NDArray(shape: [0], storage: .complex128(real: [], imag: []))
      }
      return NDArray(shape: [0], storage: .float64([]))
    }

    if isComplex, let imagPart = imag {
      var currentReal = real
      var currentImag = imagPart
      for _ in 0..<n {
        var newReal = [Double](repeating: 0, count: currentReal.count - 1)
        var newImag = [Double](repeating: 0, count: currentImag.count - 1)
        for i in 0..<newReal.count {
          newReal[i] = currentReal[i + 1] - currentReal[i]
          newImag[i] = currentImag[i + 1] - currentImag[i]
        }
        currentReal = newReal
        currentImag = newImag
      }
      return NDArray(
        shape: [currentReal.count], storage: .complex128(real: currentReal, imag: currentImag))
    }

    var current = real
    for _ in 0..<n {
      var newData = [Double](repeating: 0, count: current.count - 1)
      for i in 0..<newData.count {
        newData[i] = current[i + 1] - current[i]
      }
      current = newData
    }

    return NDArray(shape: [current.count], storage: .float64(current))
  }

  /// Check the order of a difference.
  private static func requireOrder(_ n: Int) throws {
    guard n >= 0 else {
      throw NDArrayError.invalidArgument(
        operation: "diff", reason: "the order must not be negative, but is \(n)")
    }
  }
}
