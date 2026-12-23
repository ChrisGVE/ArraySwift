//
//  NDArrayReduction.swift
//  ArraySwift
//
//  Reduction operations for NDArray using vDSP
//

import Accelerate
import Foundation

// MARK: - Reduction Operations

extension NDArray {

  // MARK: - Sum and Product

  /// Sum all elements and return the result as a `Double`.
  ///
  /// For complex arrays only the real part is summed. Use ``complexSum()`` to include
  /// the imaginary part. Equivalent to NumPy's `numpy.sum`.
  ///
  /// - Returns: The scalar sum of all real elements.
  public func sum() -> Double {
    var result: Double = 0
    vDSP_sveD(real, 1, &result, vDSP_Length(size))
    return result
  }

  /// Sum all elements, returning a `(real:, imag:)` tuple that includes the imaginary part.
  ///
  /// For real arrays the imaginary component is always `0`.
  ///
  /// - Returns: A tuple `(real:, imag:)` of summed components.
  public func complexSum() -> (real: Double, imag: Double) {
    var realSum: Double = 0
    vDSP_sveD(real, 1, &realSum, vDSP_Length(size))

    if isComplex, let imagPart = imag {
      var imagSum: Double = 0
      vDSP_sveD(imagPart, 1, &imagSum, vDSP_Length(size))
      return (realSum, imagSum)
    }
    return (realSum, 0)
  }

  /// Sum elements along `axis`, collapsing that dimension. Equivalent to NumPy's `numpy.sum(axis:)`.
  ///
  /// Supports complex arrays and negative axis indexing.
  ///
  /// - Parameter axis: Axis to reduce. The result has one fewer dimension.
  /// - Returns: An `NDArray` with the specified axis reduced.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func sum(axis: Int) throws -> NDArray {
    let real = self.real
    if isComplex {
      let imagPart = imag!
      return try reduceAlongAxisComplex(axis: axis) { base, axisStride, count in
        var realSum = 0.0
        var imagSum = 0.0
        for i in 0..<count {
          realSum += real[base + i * axisStride]
          imagSum += imagPart[base + i * axisStride]
        }
        return (realSum, imagSum)
      }
    }
    return try reduceAlongAxis(axis: axis) { base, axisStride, count in
      var result = 0.0
      for i in 0..<count { result += real[base + i * axisStride] }
      return result
    }
  }

  /// Multiply all elements and return the result as a `Double`.
  ///
  /// For complex arrays only the real part is multiplied. Use ``complexProd()`` to include
  /// the imaginary part. Equivalent to NumPy's `numpy.prod`. Returns `1` for empty arrays.
  ///
  /// - Returns: The scalar product of all real elements.
  public func prod() -> Double {
    guard size > 0 else { return 1 }
    let real = self.real
    var result = real[0]
    for i in 1..<size {
      result *= real[i]
    }
    return result
  }

  /// Multiply all elements using full complex arithmetic.
  ///
  /// Returns `(1, 0)` for empty arrays. For real arrays the imaginary component is `0`.
  ///
  /// - Returns: A tuple `(real:, imag:)` of the complex product.
  public func complexProd() -> (real: Double, imag: Double) {
    guard size > 0 else { return (1, 0) }

    if isComplex, let imagPart = imag {
      let real = self.real
      var resultReal = real[0]
      var resultImag = imagPart[0]
      for i in 1..<size {
        // (a + bi)(c + di) = (ac - bd) + (ad + bc)i
        let a = resultReal
        let b = resultImag
        let c = real[i]
        let d = imagPart[i]
        resultReal = a * c - b * d
        resultImag = a * d + b * c
      }
      return (resultReal, resultImag)
    }
    return (prod(), 0)
  }

  /// Multiply elements along `axis`, collapsing that dimension.
  /// Equivalent to NumPy's `numpy.prod(axis:)`. Supports complex arrays and negative indexing.
  /// - Parameter axis: Axis to reduce.
  /// - Returns: An `NDArray` with the specified axis reduced.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func prod(axis: Int) throws -> NDArray {
    let real = self.real
    if isComplex {
      let imagPart = imag!
      return try reduceAlongAxisComplex(axis: axis) { base, axisStride, count in
        guard count > 0 else { return (1, 0) }
        var resultReal = real[base]
        var resultImag = imagPart[base]
        for i in 1..<count {
          let idx = base + i * axisStride
          let a = resultReal
          let b = resultImag
          let c = real[idx]
          let d = imagPart[idx]
          resultReal = a * c - b * d
          resultImag = a * d + b * c
        }
        return (resultReal, resultImag)
      }
    }
    return try reduceAlongAxis(axis: axis) { base, axisStride, count in
      var result = 1.0
      for i in 0..<count { result *= real[base + i * axisStride] }
      return result
    }
  }

  // MARK: - Mean and Variance

  /// Arithmetic mean of all elements. Equivalent to NumPy's `numpy.mean`.
  ///
  /// For complex arrays only the real part is averaged. Use ``complexMean()`` to include
  /// the imaginary part.
  ///
  /// - Returns: The scalar mean of all real elements, or `NaN` if the array is empty.
  public func mean() -> Double {
    guard size > 0 else { return .nan }
    var result: Double = 0
    vDSP_meanvD(real, 1, &result, vDSP_Length(size))
    return result
  }

  /// Arithmetic mean of all elements, returning a `(real:, imag:)` tuple.
  ///
  /// For real arrays the imaginary component is `0`.
  ///
  /// - Returns: A tuple `(real:, imag:)` of mean components.
  public func complexMean() -> (real: Double, imag: Double) {
    let s = complexSum()
    return (s.real / Double(size), s.imag / Double(size))
  }

  /// Arithmetic mean along `axis`, collapsing that dimension.
  /// Equivalent to NumPy's `numpy.mean(axis:)`. Supports complex arrays and negative indexing.
  /// - Parameter axis: Axis to reduce.
  /// - Returns: An `NDArray` with the specified axis reduced.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func mean(axis: Int) throws -> NDArray {
    let real = self.real
    if isComplex {
      let imagPart = imag!
      return try reduceAlongAxisComplex(axis: axis) { base, axisStride, count in
        var realSum = 0.0
        var imagSum = 0.0
        for i in 0..<count {
          realSum += real[base + i * axisStride]
          imagSum += imagPart[base + i * axisStride]
        }
        let n = Double(count)
        return (realSum / n, imagSum / n)
      }
    }
    return try reduceAlongAxis(axis: axis) { base, axisStride, count in
      var result = 0.0
      for i in 0..<count { result += real[base + i * axisStride] }
      return result / Double(count)
    }
  }

  /// Variance of all elements.
  /// For complex arrays, computes mean of |z - mean|^2 (returns real).
  ///
  /// Uses a two-pass algorithm for numerical stability: the mean is computed
  /// first (via vDSP where applicable), then squared deviations are accumulated.
  ///
  /// - Parameter ddof: Delta degrees of freedom (default 0 for population variance).
  ///   Must be non-negative and strictly less than the number of elements.
  /// - Returns: The variance, or `NaN` if the array is empty.
  public func variance(ddof: Int = 0) -> Double {
    precondition(ddof >= 0, "ddof must be non-negative")
    guard size > 0 else { return .nan }
    precondition(ddof < size, "ddof (\(ddof)) must be less than array size (\(size))")

    let real = self.real
    if isComplex, let imagPart = imag {
      // Pass 1: compute complex mean via vDSP
      let meanVal = complexMean()
      // Pass 2: accumulate squared deviations from mean
      var sumSq: Double = 0
      for i in 0..<size {
        let diffReal = real[i] - meanVal.real
        let diffImag = imagPart[i] - meanVal.imag
        sumSq += diffReal * diffReal + diffImag * diffImag
      }
      return sumSq / Double(size - ddof)
    }

    // Pass 1: compute mean via vDSP
    let m = mean()
    // Pass 2: accumulate squared deviations from mean
    var sumSq: Double = 0
    for i in 0..<size {
      let diff = real[i] - m
      sumSq += diff * diff
    }
    return sumSq / Double(size - ddof)
  }

  /// Variance along an axis.
  /// For complex arrays, computes mean of |z - mean|^2 (returns real).
  ///
  /// Uses a two-pass algorithm for numerical stability: the slice mean is computed
  /// first, then squared deviations are accumulated.
  ///
  /// - Parameters:
  ///   - axis: Axis along which to compute variance.
  ///   - ddof: Delta degrees of freedom (default 0 for population variance).
  ///     Must be non-negative and strictly less than the slice length along `axis`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func variance(axis: Int, ddof: Int = 0) throws -> NDArray {
    precondition(ddof >= 0, "ddof must be non-negative")
    let normalizedAxis = try normalizeAxis(axis)
    let axisLen = shape[normalizedAxis]
    precondition(
      ddof < axisLen,
      "ddof (\(ddof)) must be less than axis length (\(axisLen))")

    let real = self.real
    if isComplex {
      let imagPart = imag!
      return try reduceAlongAxisComplexToReal(axis: axis) { base, axisStride, count in
        // Pass 1: compute complex mean
        var realSum = 0.0
        var imagSum = 0.0
        for i in 0..<count {
          realSum += real[base + i * axisStride]
          imagSum += imagPart[base + i * axisStride]
        }
        let n = Double(count)
        let meanReal = realSum / n
        let meanImag = imagSum / n
        // Pass 2: accumulate squared deviations from mean
        var sumSq = 0.0
        for i in 0..<count {
          let idx = base + i * axisStride
          let diffReal = real[idx] - meanReal
          let diffImag = imagPart[idx] - meanImag
          sumSq += diffReal * diffReal + diffImag * diffImag
        }
        return sumSq / Double(count - ddof)
      }
    }
    return try reduceAlongAxis(axis: axis) { base, axisStride, count in
      // Pass 1: compute mean
      var sum = 0.0
      for i in 0..<count { sum += real[base + i * axisStride] }
      let m = sum / Double(count)
      // Pass 2: accumulate squared deviations from mean
      var sumSq = 0.0
      for i in 0..<count {
        let diff = real[base + i * axisStride] - m
        sumSq += diff * diff
      }
      return sumSq / Double(count - ddof)
    }
  }

  /// Standard deviation of all elements.
  /// For complex arrays, returns sqrt of variance (real result).
  /// - Parameter ddof: Delta degrees of freedom (default 0 for population std)
  public func std(ddof: Int = 0) -> Double {
    Darwin.sqrt(variance(ddof: ddof))
  }

  /// Standard deviation along `axis`. Equivalent to NumPy's `numpy.std(axis:ddof:)`.
  ///
  /// - Parameters:
  ///   - axis: Axis to reduce.
  ///   - ddof: Delta degrees of freedom (default `0` for population std).
  /// - Returns: An `NDArray` of standard deviations with the specified axis removed.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func std(axis: Int, ddof: Int = 0) throws -> NDArray {
    let v = try variance(axis: axis, ddof: ddof)
    return try v.sqrt()
  }

  // MARK: - Min and Max

  /// Minimum value across all elements. Equivalent to NumPy's `numpy.min`.
  ///
  /// The array must not be empty.
  ///
  /// - Returns: The smallest real element value, or `NaN` if the array contains `NaN`.
  public func min() -> Double {
    precondition(size > 0, "min() requires a non-empty array")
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
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func min(axis: Int) throws -> NDArray {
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
  /// The array must not be empty.
  ///
  /// - Returns: The largest real element value, or `NaN` if the array contains `NaN`.
  public func max() -> Double {
    precondition(size > 0, "max() requires a non-empty array")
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
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func max(axis: Int) throws -> NDArray {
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
  /// The array must not be empty.
  ///
  /// - Returns: The zero-based flat index of the smallest element, or of the first `NaN`.
  public func argmin() -> Int {
    precondition(size > 0, "argmin() requires a non-empty array")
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
  /// The array must not be empty.
  ///
  /// - Returns: The zero-based flat index of the largest element, or of the first `NaN`.
  public func argmax() -> Int {
    precondition(size > 0, "argmax() requires a non-empty array")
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
  public func ptp() -> Double {
    max() - min()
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
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func ptp(axis: Int) throws -> NDArray {
    let ax = try normalizeAxis(axis)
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

  // MARK: - Cumulative Operations

  /// Cumulative sum of the flattened array. Equivalent to NumPy's `numpy.cumsum`.
  ///
  /// Supports complex arrays. Use ``cumsum(axis:)`` to preserve the original shape.
  ///
  /// - Returns: A 1-D `NDArray` of running sums.
  public func cumsum() -> NDArray {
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
  public func cumprod() -> NDArray {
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
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func cumsum(axis: Int) throws -> NDArray {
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
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func cumprod(axis: Int) throws -> NDArray {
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
  /// - Returns: Array whose `axis` dimension is `shape[axis] - n`.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func diff(n: Int = 1, axis: Int) throws -> NDArray {
    let ax = try normalizeAxis(axis)
    guard shape[ax] > n else {
      var zeroShape = shape
      zeroShape[ax] = 0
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
  /// - Returns: A 1-D `NDArray` of length `max(0, size - n)`.
  public func diff(n: Int = 1) -> NDArray {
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

  // MARK: - Boolean Reductions

  /// Test whether all elements are non-zero. Equivalent to NumPy's `numpy.all`.
  /// - Returns: `true` if every element's real (and imaginary, for complex) part is non-zero.
  public func all() -> Bool {
    let real = self.real
    for i in 0..<size {
      if real[i] == 0 { return false }
    }
    return true
  }

  /// Test whether all elements along `axis` are non-zero. Equivalent to NumPy's `numpy.all(axis:)`.
  ///
  /// Returns `1.0` where true and `0.0` where false.
  ///
  /// - Parameter axis: Axis to reduce.
  /// - Returns: A real `NDArray` with the specified axis removed.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func all(axis: Int) throws -> NDArray {
    let real = self.real
    return try reduceAlongAxis(axis: axis) { base, axisStride, count in
      for i in 0..<count {
        if real[base + i * axisStride] == 0 { return 0 }
      }
      return 1
    }
  }

  /// Test whether any element is non-zero. Equivalent to NumPy's `numpy.any`.
  /// - Returns: `true` if at least one element's real part is non-zero.
  public func any() -> Bool {
    let real = self.real
    for i in 0..<size {
      if real[i] != 0 { return true }
    }
    return false
  }

  /// Test whether any element along `axis` is non-zero. Equivalent to NumPy's `numpy.any(axis:)`.
  ///
  /// Returns `1.0` where true and `0.0` where false.
  ///
  /// - Parameter axis: Axis to reduce.
  /// - Returns: A real `NDArray` with the specified axis removed.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func any(axis: Int) throws -> NDArray {
    let real = self.real
    return try reduceAlongAxis(axis: axis) { base, axisStride, count in
      for i in 0..<count {
        if real[base + i * axisStride] != 0 { return 1 }
      }
      return 0
    }
  }

  // MARK: - Tolerance Comparison

  /// Returns true if two arrays are element-wise equal within given tolerances.
  ///
  /// Equivalent to NumPy's `numpy.allclose`. Two elements are close when they are equal,
  /// or when `b` is finite and `|a - b| <= atol + rtol * |b|`. For complex elements `| |`
  /// is the modulus. `NaN` is close to nothing, and an infinity only to itself.
  ///
  /// Unlike NumPy, this function does not broadcast: arrays of different shapes are
  /// never close.
  ///
  /// - Parameters:
  ///   - a: First array.
  ///   - b: Second array.
  ///   - rtol: Relative tolerance (default `1e-5`).
  ///   - atol: Absolute tolerance (default `1e-8`).
  /// - Returns: `true` when all element-wise differences are within tolerance.
  public static func allclose(
    _ a: NDArray,
    _ b: NDArray,
    rtol: Double = 1e-5,
    atol: Double = 1e-8
  ) -> Bool {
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

  // MARK: - Statistics

  /// Median value of the real elements. Equivalent to NumPy's `numpy.median`.
  ///
  /// Sorts a copy of the real buffer; does not operate in-place. Uses linear
  /// interpolation for even-sized arrays.
  ///
  /// - Returns: The median real value, or `NaN` if the array is empty or contains `NaN`.
  public func median() -> Double {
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
  /// - Returns: The interpolated value at the `q`-th percentile, or `NaN` if the array is
  ///   empty or contains `NaN`.
  public func percentile(_ q: Double) -> Double {
    guard size > 0 else { return .nan }
    let values = real
    let sorted = values.sorted()
    let idx = (q / 100) * Double(size - 1)
    let lower = Int(idx)
    let upper = Swift.min(lower + 1, size - 1)
    let frac = idx - Double(lower)
    let result = sorted[lower] * (1 - frac) + sorted[upper] * frac
    // NaN has no place in an order, so sorting data that contains it means nothing.
    return containsNaN(values) ? .nan : result
  }

  /// Value at the given quantile using linear interpolation.
  ///
  /// Equivalent to NumPy's `numpy.quantile`. Delegates to ``percentile(_:)`` after
  /// scaling `q` from `[0, 1]` to `[0, 100]`.
  ///
  /// - Parameter q: Quantile in the range `[0, 1]`.
  /// - Returns: The interpolated value at the `q`-th quantile, or `NaN` if the array is
  ///   empty or contains `NaN`.
  public func quantile(_ q: Double) -> Double {
    percentile(q * 100)
  }

  /// Whether any value is `NaN`.
  private func containsNaN(_ values: [Double]) -> Bool {
    // A NaN makes the sum NaN, so an ordinary sum, which vDSP computes quickly, rules
    // it out. Opposite infinities do the same, so a NaN sum needs a closer look.
    var sum = 0.0
    vDSP_sveD(values, 1, &sum, vDSP_Length(values.count))
    return sum.isNaN && values.contains { $0.isNaN }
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
  private func reduceAlongAxisComplex(
    axis: Int,
    reducer: (_ base: Int, _ axisStride: Int, _ count: Int) -> (Double, Double)
  ) throws -> NDArray {
    let normalizedAxis = try normalizeAxis(axis)

    var resultShape = shape
    resultShape.remove(at: normalizedAxis)
    if resultShape.isEmpty { resultShape = [1] }

    let resultSize = resultShape.reduce(1, *)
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

  /// Apply a reduction function along an axis for complex arrays, returning a real result.
  ///
  /// The closure receives `(base, axisStride, count)` and reads the elements of each
  /// slice itself — no intermediate slice is allocated. It must not use `self.real` or
  /// `self.imag`: read those once beforehand, because `real` converts the whole buffer
  /// of an int64 or bool array on every access.
  private func reduceAlongAxisComplexToReal(
    axis: Int,
    reducer: (_ base: Int, _ axisStride: Int, _ count: Int) -> Double
  ) throws -> NDArray {
    let normalizedAxis = try normalizeAxis(axis)

    var resultShape = shape
    resultShape.remove(at: normalizedAxis)
    if resultShape.isEmpty { resultShape = [1] }

    let resultSize = resultShape.reduce(1, *)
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

  /// Apply a reduction function along an axis.
  ///
  /// The closure receives `(base, axisStride, count)` and reads the elements of each
  /// slice itself — no intermediate slice is allocated. It must not use `self.real`:
  /// read that once beforehand, because it converts the whole buffer of an int64 or
  /// bool array on every access.
  private func reduceAlongAxis(
    axis: Int,
    reducer: (_ base: Int, _ axisStride: Int, _ count: Int) -> Double
  ) throws -> NDArray {
    let normalizedAxis = try normalizeAxis(axis)

    var resultShape = shape
    resultShape.remove(at: normalizedAxis)
    if resultShape.isEmpty { resultShape = [1] }

    let resultSize = resultShape.reduce(1, *)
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
public func sum(_ array: NDArray) -> Double { array.sum() }

/// Sum along axis.
///
/// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
public func sum(_ array: NDArray, axis: Int) throws -> NDArray { try array.sum(axis: axis) }

/// Product of array elements.
public func prod(_ array: NDArray) -> Double { array.prod() }

/// Product along axis.
///
/// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
public func prod(_ array: NDArray, axis: Int) throws -> NDArray { try array.prod(axis: axis) }

/// Mean of array elements.
public func mean(_ array: NDArray) -> Double { array.mean() }

/// Mean along axis.
///
/// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
public func mean(_ array: NDArray, axis: Int) throws -> NDArray { try array.mean(axis: axis) }

/// Variance of array elements.
public func variance(_ array: NDArray, ddof: Int = 0) -> Double { array.variance(ddof: ddof) }

/// Standard deviation of array elements.
public func std(_ array: NDArray, ddof: Int = 0) -> Double { array.std(ddof: ddof) }

/// Minimum of array elements.
public func min(_ array: NDArray) -> Double { array.min() }

/// Maximum of array elements.
public func max(_ array: NDArray) -> Double { array.max() }

/// Index of minimum.
public func argmin(_ array: NDArray) -> Int { array.argmin() }

/// Index of maximum.
public func argmax(_ array: NDArray) -> Int { array.argmax() }

/// Peak-to-peak (max - min) along an axis.
///
/// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
public func ptp(_ array: NDArray, axis: Int) throws -> NDArray { try array.ptp(axis: axis) }

/// Cumulative sum.
public func cumsum(_ array: NDArray) -> NDArray { array.cumsum() }

/// Cumulative sum along an axis.
///
/// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
public func cumsum(_ array: NDArray, axis: Int) throws -> NDArray { try array.cumsum(axis: axis) }

/// Cumulative product.
public func cumprod(_ array: NDArray) -> NDArray { array.cumprod() }

/// Cumulative product along an axis.
///
/// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
public func cumprod(_ array: NDArray, axis: Int) throws -> NDArray { try array.cumprod(axis: axis) }

/// Differences between consecutive elements.
public func diff(_ array: NDArray, n: Int = 1) -> NDArray { array.diff(n: n) }

/// Differences along an axis.
///
/// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
public func diff(_ array: NDArray, n: Int = 1, axis: Int) throws -> NDArray {
  try array.diff(n: n, axis: axis)
}

/// True if all elements are non-zero.
public func all(_ array: NDArray) -> Bool { array.all() }

/// True if any element is non-zero.
public func any(_ array: NDArray) -> Bool { array.any() }

/// Median value.
public func median(_ array: NDArray) -> Double { array.median() }

/// Percentile value.
public func percentile(_ array: NDArray, _ q: Double) -> Double { array.percentile(q) }

/// Quantile value.
public func quantile(_ array: NDArray, _ q: Double) -> Double { array.quantile(q) }

/// Returns true if two arrays are element-wise equal within given tolerances.
///
/// Equivalent to NumPy's `numpy.allclose`. Two elements are close when they are equal,
/// or when `b` is finite and `|a - b| <= atol + rtol * |b|`. For complex elements `| |`
/// is the modulus. `NaN` is close to nothing, and an infinity only to itself.
///
/// Unlike NumPy, this function does not broadcast: arrays of different shapes are
/// never close.
///
/// - Parameters:
///   - a: First array.
///   - b: Second array.
///   - rtol: Relative tolerance (default `1e-5`).
///   - atol: Absolute tolerance (default `1e-8`).
/// - Returns: `true` when all element-wise differences are within tolerance.
public func allclose(
  _ a: NDArray,
  _ b: NDArray,
  rtol: Double = 1e-5,
  atol: Double = 1e-8
) -> Bool {
  NDArray.allclose(a, b, rtol: rtol, atol: atol)
}

// MARK: - Keepdims Support

extension NDArray {

  /// Give the result of a reduction along `axis` the shape it has in this array, with
  /// that axis kept at length 1.
  private func withKeepdims(_ result: NDArray, axis: Int) throws -> NDArray {
    var newShape = shape
    newShape[try normalizeAxis(axis)] = 1
    return result.reshape(newShape)
  }

  public func sum(axis: Int, keepdims: Bool) throws -> NDArray {
    let result = try sum(axis: axis)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  public func prod(axis: Int, keepdims: Bool) throws -> NDArray {
    let result = try prod(axis: axis)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  public func mean(axis: Int, keepdims: Bool) throws -> NDArray {
    let result = try mean(axis: axis)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  public func variance(axis: Int, ddof: Int = 0, keepdims: Bool) throws -> NDArray {
    let result = try variance(axis: axis, ddof: ddof)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  public func std(axis: Int, ddof: Int = 0, keepdims: Bool) throws -> NDArray {
    let result = try std(axis: axis, ddof: ddof)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  public func min(axis: Int, keepdims: Bool) throws -> NDArray {
    let result = try min(axis: axis)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }

  public func max(axis: Int, keepdims: Bool) throws -> NDArray {
    let result = try max(axis: axis)
    return keepdims ? try withKeepdims(result, axis: axis) : result
  }
}
