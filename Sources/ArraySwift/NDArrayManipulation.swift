//
//  NDArrayManipulation.swift
//  ArraySwift
//
//  Shape manipulation and array operations for NDArray
//

import Accelerate
import Foundation

// MARK: - Shape Manipulation

extension NDArray {

  // MARK: - Reshape

  /// Reshape the array to a new shape. Equivalent to NumPy's `numpy.reshape`.
  ///
  /// One dimension may be -1, or any other negative number, in which case it is inferred
  /// from the total size.
  ///
  /// - Parameter newShape: New shape (total size must match, at most one dimension inferred)
  /// - Returns: An `NDArray` with the same elements in the new shape.
  /// - Throws: `NDArrayError.invalidShape` if `newShape` has another number of elements;
  ///   `NDArrayError.invalidArgument` if more than one dimension is to be inferred, or the
  ///   one cannot be, because the elements do not fill whole slices of the others.
  public func reshape(_ newShape: [Int]) throws -> NDArray {
    let inferred = newShape.indices.filter { newShape[$0] < 0 }
    guard let axis = inferred.first else {
      try NDArray.requireShape(newShape, holds: size)
      return NDArray(shape: newShape, storage: storage)
    }
    guard inferred.count == 1 else {
      throw NDArrayError.invalidArgument(
        operation: "reshape", reason: "only one dimension of \(newShape) can be inferred")
    }

    var resolvedShape = newShape
    resolvedShape[axis] = 1
    guard let sliceSize = NDArray.elementCount(of: resolvedShape), sliceSize > 0,
      size % sliceSize == 0
    else {
      throw NDArrayError.invalidArgument(
        operation: "reshape", reason: "\(size) elements do not fill shape \(newShape)")
    }
    resolvedShape[axis] = size / sliceSize
    return NDArray(shape: resolvedShape, storage: storage)
  }

  /// Return a 1-D copy of the array. Equivalent to NumPy's `ndarray.flatten`.
  /// - Returns: A 1-D `NDArray` with elements in row-major (C) order.
  public func flatten() -> NDArray {
    return NDArray(shape: [size], storage: storage)
  }

  /// Return a 1-D view (or copy) of the array. Alias for ``flatten()``.
  /// Equivalent to NumPy's `numpy.ravel`.
  /// - Returns: A 1-D `NDArray` with elements in row-major order.
  public func ravel() -> NDArray {
    flatten()
  }

  /// Remove all length-1 dimensions from the shape.
  ///
  /// Equivalent to NumPy's `numpy.squeeze`. If all dimensions are 1, a shape of `[1]`
  /// is returned rather than a scalar.
  ///
  /// - Returns: An `NDArray` with the same data but no size-1 axes.
  public func squeeze() -> NDArray {
    let newShape = shape.filter { $0 != 1 }
    return NDArray(shape: newShape.isEmpty ? [1] : newShape, storage: storage)
  }

  /// Remove a specific axis of length 1.
  ///
  /// - Parameter axis: Axis to remove. Must refer to a dimension of size 1. Supports
  ///   negative indexing.
  /// - Returns: An `NDArray` with the specified axis removed.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.invalidArgument` if its length is not 1.
  public func squeeze(axis: Int) throws -> NDArray {
    let normalizedAxis = try normalizeAxis(axis)
    guard shape[normalizedAxis] == 1 else {
      throw NDArrayError.invalidArgument(
        operation: "squeeze", reason: "axis \(axis) of shape \(shape) does not have length 1")
    }

    var newShape = shape
    newShape.remove(at: normalizedAxis)
    return NDArray(shape: newShape.isEmpty ? [1] : newShape, storage: storage)
  }

  /// Insert a new length-1 axis at the specified position.
  ///
  /// Equivalent to NumPy's `numpy.expand_dims`. Supports negative axis indexing
  /// (e.g. `-1` appends a trailing axis).
  ///
  /// - Parameter axis: Position at which to insert the new axis.
  /// - Returns: An `NDArray` with one additional dimension of size 1.
  /// - Throws: `NDArrayError.invalidAxis` if `axis` is not a position in the result.
  public func expandDims(axis: Int) throws -> NDArray {
    let normalizedAxis = try normalizeAxis(axis, ndim: ndim + 1)

    var newShape = shape
    newShape.insert(1, at: normalizedAxis)
    return NDArray(shape: newShape, storage: storage)
  }

  // MARK: - Transpose

  /// Return the array with all axes reversed. Equivalent to NumPy's `ndarray.transpose()`.
  ///
  /// For a 2-D array this is the standard matrix transpose. Preserves the dtype.
  ///
  /// - Returns: A new `NDArray` with reversed axis order.
  public func transpose() -> NDArray {
    permuted(Array((0..<ndim).reversed()))
  }

  /// Return the array transposed according to an explicit axis permutation.
  ///
  /// Equivalent to NumPy's `numpy.transpose(a, axes)`. Preserves the dtype.
  ///
  /// - Parameter axes: A permutation of `0..<ndim` specifying the new axis order. Supports
  ///   negative indexing.
  /// - Returns: A new `NDArray` with axes permuted as specified.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.invalidArgument` if an axis is missing or repeated.
  public func transpose(axes: [Int]) throws -> NDArray {
    let normalized = try axes.map { try normalizeAxis($0) }
    guard normalized.count == ndim && Set(normalized).count == ndim else {
      throw NDArrayError.invalidArgument(
        operation: "transpose", reason: "\(axes) does not name each axis of \(shape) once")
    }
    return permuted(normalized)
  }

  /// Reorder the axes by a permutation of `0..<ndim`.
  private func permuted(_ axes: [Int]) -> NDArray {
    let strides = self.strides
    return gathered(shape: axes.map { shape[$0] }, strides: axes.map { strides[$0] })
  }

  /// Transpose shorthand (equivalent to `transpose()`).
  public var T: NDArray { transpose() }

  /// Interchange two axes. Equivalent to NumPy's `numpy.swapaxes`.
  /// - Parameters:
  ///   - axis1: First axis index (supports negative indexing).
  ///   - axis2: Second axis index (supports negative indexing).
  /// - Returns: A new `NDArray` with the two axes swapped.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func swapaxes(_ axis1: Int, _ axis2: Int) throws -> NDArray {
    var axes = Array(0..<ndim)
    axes.swapAt(try normalizeAxis(axis1), try normalizeAxis(axis2))
    return permuted(axes)
  }

  /// Move an axis from `source` to `destination`, shifting other axes accordingly.
  ///
  /// Equivalent to NumPy's `numpy.moveaxis`. Supports negative axis indexing.
  ///
  /// - Parameters:
  ///   - source: Original axis position.
  ///   - destination: Target axis position.
  /// - Returns: A new `NDArray` with the axis moved.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func moveaxis(source: Int, destination: Int) throws -> NDArray {
    var axes = Array(0..<ndim)
    let src = try normalizeAxis(source)
    let dst = try normalizeAxis(destination)

    let axis = axes.remove(at: src)
    axes.insert(axis, at: dst)
    return permuted(axes)
  }

  // MARK: - Concatenation and Stacking

  /// Join a sequence of arrays along an existing axis.
  ///
  /// Equivalent to NumPy's `numpy.concatenate`. All arrays must have the same number
  /// of dimensions and identical shapes except along `axis`.
  ///
  /// Arrays of one dtype keep it. If any input is complex, the output is `.complex128`;
  /// bool joined with int64 gives `.int64`; any other mix of numbers gives `.float64`.
  ///
  /// - Parameters:
  ///   - arrays: Arrays to concatenate. Must be non-empty.
  ///   - axis: Axis along which to concatenate (default `0`). Supports negative indexing.
  /// - Returns: A new `NDArray` whose `axis` dimension is the sum of the input dimensions.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.invalidArgument` if `arrays` is empty, if its arrays have no dimensions or
  ///   if the result would be too large;
  ///   `NDArrayError.shapeMismatch` if the shapes do not match; `NDArrayError.dtypeMismatch` if
  ///   only some of the arrays hold dates.
  public static func concatenate(_ arrays: [NDArray], axis: Int = 0) throws -> NDArray {
    guard let first = arrays.first else {
      throw NDArrayError.invalidArgument(
        operation: "concatenate", reason: "needs at least one array")
    }
    guard first.ndim > 0 else {
      throw NDArrayError.invalidArgument(
        operation: "concatenate", reason: "arrays without dimensions have no axis to join")
    }
    let normalizedAxis = try normalizeAxis(axis, ndim: first.ndim)
    // Every array must have the shape of the first one except along the axis.
    let matches = arrays.allSatisfy { array in
      array.ndim == first.ndim
        && first.shape.indices.allSatisfy {
          $0 == normalizedAxis || array.shape[$0] == first.shape[$0]
        }
    }
    guard matches else {
      throw NDArrayError.shapeMismatch(
        operation: "concatenate", shapes: arrays.map { $0.shape })
    }
    return try joined(arrays, axis: normalizedAxis, operation: "concatenate")
  }

  /// Join arrays whose shapes are known to match, except along the valid `axis`.
  private static func joined(
    _ arrays: [NDArray], axis: Int, operation: String
  ) throws -> NDArray {
    let dtype = try joinedDtype(of: arrays, operation: operation)
    guard arrays.count > 1 else { return arrays[0] }

    var axisLength = 0
    for array in arrays {
      let (sum, overflow) = axisLength.addingReportingOverflow(array.shape[axis])
      axisLength = overflow ? .max : sum
    }
    var resultShape = arrays[0].shape
    resultShape[axis] = axisLength
    try checkedElementCount(of: resultShape, operation: operation)
    let resultStrides = rowMajorStrides(resultShape)

    // Each array fills one block of the result, after the blocks before it.
    var axisOffset = 0
    var blocks: [(source: NDArray, copy: StridedCopy)] = []
    for arr in arrays {
      blocks.append(
        (
          source: arr,
          copy: StridedCopy(
            shape: arr.shape,
            sourceStrides: arr.strides,
            targetStart: axisOffset * resultStrides[axis],
            targetStrides: resultStrides)
        ))
      axisOffset += arr.shape[axis]
    }
    return assembled(shape: resultShape, dtype: dtype, blocks: blocks)
  }

  /// The dtype that holds the elements of every array in `arrays`, which is not empty.
  private static func joinedDtype(
    of arrays: [NDArray], operation: String
  ) throws -> ArrayDType {
    for array in arrays { try arrays[0].requireDatesOnlyWithDates(array, operation: operation) }
    return arrays.reduce(arrays[0].dtype) { ArrayDType.higher($0, $1.dtype) }
  }

  /// Join a sequence of arrays along a **new** axis.
  ///
  /// Equivalent to NumPy's `numpy.stack`. All arrays must have identical shapes. The
  /// dtype of the result follows ``concatenate(_:axis:)``.
  ///
  /// - Parameters:
  ///   - arrays: Arrays to stack. Must be non-empty and all share the same shape.
  ///   - axis: Position of the new axis in the result (default `0`). Supports negative
  ///     indexing.
  /// - Returns: A new `NDArray` with one additional dimension of size `arrays.count`.
  /// - Throws: `NDArrayError.invalidAxis` if `axis` is not a position in the result;
  ///   `NDArrayError.invalidArgument` if `arrays` is empty or the result would be too large;
  ///   `NDArrayError.shapeMismatch` if the shapes do not match; `NDArrayError.dtypeMismatch` if only some of the arrays hold dates.
  public static func stack(_ arrays: [NDArray], axis: Int = 0) throws -> NDArray {
    guard let first = arrays.first else {
      throw NDArrayError.invalidArgument(operation: "stack", reason: "needs at least one array")
    }
    guard arrays.allSatisfy({ $0.shape == first.shape }) else {
      throw NDArrayError.shapeMismatch(operation: "stack", shapes: arrays.map { $0.shape })
    }

    // Expand each array and join them along the new axis
    let normalizedAxis = try normalizeAxis(axis, ndim: first.ndim + 1)
    let expanded = try arrays.map { try $0.expandDims(axis: normalizedAxis) }
    return try joined(expanded, axis: normalizedAxis, operation: "stack")
  }

  /// Split the array into multiple sub-arrays at the given indices along an axis.
  ///
  /// Equivalent to NumPy's `numpy.split` with a list of indices. The indices are the
  /// boundaries between pieces, so there is always one piece more than there are
  /// indices: `[2, 5]` gives the positions `0..<2`, `2..<5`, and `5` to the end.
  ///
  /// Each piece follows the rules of a Python slice. A negative index counts from the
  /// end, an index past the end stops there, and a piece that would end before it
  /// starts is empty.
  ///
  /// - Parameters:
  ///   - indices: Boundaries along `axis`, normally in increasing order.
  ///   - axis: Axis along which to split (default `0`). Supports negative indexing.
  /// - Returns: `indices.count + 1` sub-arrays of the same dtype.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func split(indices: [Int], axis: Int = 0) throws -> [NDArray] {
    let normalizedAxis = try normalizeAxis(axis)
    let axisSize = shape[normalizedAxis]
    let strides = self.strides

    let boundaries = indices.map { NDArray.sliceBound($0, count: axisSize) }
    return zip([0] + boundaries, boundaries + [axisSize]).map { start, end in
      var pieceShape = shape
      pieceShape[normalizedAxis] = Swift.max(0, end - start)
      return gathered(
        shape: pieceShape, start: start * strides[normalizedAxis], strides: strides)
    }
  }

  // MARK: - Tiling and Repeating

  /// Construct an array by repeating `self` the number of times given by `reps`.
  ///
  /// Equivalent to NumPy's `numpy.tile`. When `reps` is shorter than `ndim`, it is
  /// left-padded with ones. When it is longer, the array is expanded with leading
  /// size-1 dimensions first. A count of 0 gives an empty axis.
  ///
  /// - Parameter reps: Number of times to repeat along each axis.
  /// - Returns: A new tiled `NDArray`.
  /// - Throws: `NDArrayError.invalidArgument` if a count is negative, or if the result would be
  ///   too large.
  public func tile(_ reps: [Int]) throws -> NDArray {
    try requireCounts(reps, operation: "tile")
    let rank = Swift.max(ndim, reps.count)
    let paddedReps = [Int](repeating: 1, count: rank - reps.count) + reps
    let padded = NDArray(
      shape: [Int](repeating: 1, count: rank - ndim) + shape, storage: storage)
    let strides = padded.strides

    // Give every axis a second one in front of it that reads the same elements
    // again, once per repetition. Merging the two then gives the tiled shape.
    var walkShape: [Int] = []
    var walkStrides: [Int] = []
    for axis in 0..<rank {
      walkShape += [paddedReps[axis], padded.shape[axis]]
      walkStrides += [0, strides[axis]]
    }
    try NDArray.checkedElementCount(of: walkShape, operation: "tile")
    let resultShape = (0..<rank).map { paddedReps[$0] * padded.shape[$0] }
    let result = padded.gathered(shape: walkShape, strides: walkStrides)
    return NDArray(shape: resultShape, storage: result.storage)
  }

  /// Check how often elements are to be repeated.
  private func requireCounts(_ counts: [Int], operation: String) throws {
    if let negative = counts.first(where: { $0 < 0 }) {
      throw NDArrayError.invalidArgument(
        operation: operation, reason: "cannot repeat an array \(negative) times")
    }
  }

  /// Repeat each element a fixed number of times.
  ///
  /// Equivalent to NumPy's `numpy.repeat`.
  ///
  /// - When `axis` is `nil`: flattens the array first, then repeats every element.
  /// - When `axis` is given: repeats along that axis without flattening.
  ///
  /// - Parameters:
  ///   - repeats: Number of times to repeat each element.
  ///   - axis: Axis along which to repeat. Pass `nil` (default) to repeat on a
  ///     flattened view.
  /// - Returns: A new `NDArray` with repeated elements.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis;
  ///   `NDArrayError.invalidArgument` if `repeats` is negative, or if the result would be too
  ///   large.
  public func `repeat`(_ repeats: Int, axis: Int? = nil) throws -> NDArray {
    try requireCounts([repeats], operation: "repeat")
    guard let axis else { return try flatten().repeat(repeats, axis: 0) }
    let normalizedAxis = try normalizeAxis(axis)

    // A second axis after the repeated one reads each element `repeats` times.
    var walkShape = shape
    var walkStrides = strides
    walkShape.insert(repeats, at: normalizedAxis + 1)
    walkStrides.insert(0, at: normalizedAxis + 1)
    try NDArray.checkedElementCount(of: walkShape, operation: "repeat")

    var newShape = shape
    newShape[normalizedAxis] *= repeats
    let result = gathered(shape: walkShape, strides: walkStrides)
    return NDArray(shape: newShape, storage: result.storage)
  }

  // MARK: - Flip and Roll

  /// Reverse the order of elements along one or all axes.
  ///
  /// Equivalent to NumPy's `numpy.flip`.
  ///
  /// - Parameter axis: Axis to reverse. Pass `nil` (default) to reverse all elements.
  /// - Returns: A new `NDArray` with elements in reversed order.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func flip(axis: Int? = nil) throws -> NDArray {
    guard let axis else {
      return NDArray(shape: shape, storage: try flatten().flip(axis: 0).storage)
    }
    let normalizedAxis = try normalizeAxis(axis)

    // Start at the last position of the axis and read it backwards.
    var strides = self.strides
    let start = (shape[normalizedAxis] - 1) * strides[normalizedAxis]
    strides[normalizedAxis].negate()
    return gathered(shape: shape, start: start, strides: strides)
  }

  /// Cyclically shift elements by `shift` positions.
  ///
  /// Equivalent to NumPy's `numpy.roll`.
  ///
  /// - Parameters:
  ///   - shift: Number of positions to shift. Positive values shift toward higher indices.
  ///   - axis: Axis along which to shift. Pass `nil` (default) to roll the flattened array.
  /// - Returns: A new `NDArray` with elements cyclically shifted.
  /// - Throws: `NDArrayError.invalidAxis` if there is no such axis.
  public func roll(_ shift: Int, axis: Int? = nil) throws -> NDArray {
    guard let axis else {
      return NDArray(shape: shape, storage: try flatten().roll(shift, axis: 0).storage)
    }
    let normalizedAxis = try normalizeAxis(axis)
    let axisSize = shape[normalizedAxis]
    guard axisSize > 0 else { return self }
    let normalizedShift = ((shift % axisSize) + axisSize) % axisSize

    if normalizedShift == 0 { return self }

    // The last `normalizedShift` positions of the axis wrap round to its start.
    let strides = self.strides
    let step = strides[normalizedAxis]
    let kept = axisSize - normalizedShift
    var keptShape = shape
    keptShape[normalizedAxis] = kept
    var wrappedShape = shape
    wrappedShape[normalizedAxis] = normalizedShift
    return NDArray.assembled(
      shape: shape, dtype: dtype,
      blocks: [
        (
          source: self,
          copy: StridedCopy(
            shape: keptShape, sourceStrides: strides,
            targetStart: normalizedShift * step, targetStrides: strides)
        ),
        (
          source: self,
          copy: StridedCopy(
            shape: wrappedShape, sourceStart: kept * step, sourceStrides: strides,
            targetStrides: strides)
        ),
      ])
  }

  // MARK: - Copy

  /// Return an independent deep copy of the array.
  ///
  /// Equivalent to NumPy's `ndarray.copy`. Modifications to the copy do not
  /// affect the original.
  ///
  /// - Returns: A new `NDArray` with the same shape, dtype, and element values.
  public func copy() -> NDArray {
    // Storage is a value: the copy gets its own buffer on the first write to either.
    NDArray(shape: shape, storage: storage)
  }
}

// MARK: - Element Copying

/// One rectangular block of elements to copy between two buffers.
///
/// Every function that only moves elements is described by such blocks: transposing
/// permutes the strides, flipping makes one negative, and repeating sets one to 0,
/// so that the same element is read again.
internal struct StridedCopy {
  /// Number of elements along each axis of the block.
  var shape: [Int]
  /// Flat index of the first element to read.
  var sourceStart = 0
  /// Distance in the source between neighbours along each axis.
  var sourceStrides: [Int]
  /// Flat index of the first element to write.
  var targetStart = 0
  /// Distance in the target between neighbours along each axis.
  var targetStrides: [Int]

  /// Copy the block. Both pointers address the first element of their buffer.
  func run<Element>(
    from source: UnsafePointer<Element>, to target: UnsafeMutablePointer<Element>
  ) {
    guard !shape.contains(0) else { return }
    let axes = mergedAxes()
    guard let inner = axes.last else {
      target[targetStart] = source[sourceStart]
      return
    }

    var position = [Int](repeating: 0, count: axes.count - 1)
    var read = sourceStart
    var write = targetStart
    while true {
      if inner.write == 1 && inner.read == 1 {
        (target + write).update(from: source + read, count: inner.count)
      } else {
        for i in 0..<inner.count { target[write + i * inner.write] = source[read + i * inner.read] }
      }

      // Advance the outer axes like an odometer.
      var d = position.count - 1
      while d >= 0 {
        position[d] += 1
        read += axes[d].read
        write += axes[d].write
        if position[d] < axes[d].count { break }
        read -= axes[d].read * axes[d].count
        write -= axes[d].write * axes[d].count
        position[d] = 0
        d -= 1
      }
      if d < 0 { return }
    }
  }

  /// The axes, outermost first, without those of length 1. Neighbouring axes that
  /// continue each other on both sides become one, which makes the inner runs long.
  private func mergedAxes() -> [(count: Int, read: Int, write: Int)] {
    var axes: [(count: Int, read: Int, write: Int)] = []
    for d in shape.indices where shape[d] != 1 {
      let axis = (count: shape[d], read: sourceStrides[d], write: targetStrides[d])
      if let outer = axes.last,
        outer.read == axis.read * axis.count, outer.write == axis.write * axis.count
      {
        axes[axes.count - 1] = (outer.count * axis.count, axis.read, axis.write)
      } else {
        axes.append(axis)
      }
    }
    return axes
  }
}

extension NDArray {

  /// The distance between neighbours along each axis of a row-major array.
  private static func rowMajorStrides(_ shape: [Int]) -> [Int] {
    var strides = [Int](repeating: 1, count: shape.count)
    for d in shape.indices.dropLast().reversed() { strides[d] = strides[d + 1] * shape[d + 1] }
    return strides
  }

  /// Build an array of any dtype from blocks of other arrays.
  ///
  /// Elements that no block covers are zero.
  ///
  /// - Parameters:
  ///   - shape: Shape of the result.
  ///   - dtype: Element type of the result. Sources of another dtype are converted.
  ///   - blocks: What to copy, and from which array.
  internal static func assembled(
    shape: [Int], dtype: ArrayDType, blocks: [(source: NDArray, copy: StridedCopy)]
  ) -> NDArray {
    let sources = blocks.map { $0.source.promoted(to: dtype) }
    func fill<Element>(with zero: Element, from buffer: (NDArray) -> [Element]) -> [Element] {
      var result = [Element](repeating: zero, count: shape.reduce(1, *))
      result.withUnsafeMutableBufferPointer { target in
        guard let targetBase = target.baseAddress else { return }
        for (source, block) in zip(sources, blocks) {
          buffer(source).withUnsafeBufferPointer { elements in
            guard let sourceBase = elements.baseAddress else { return }
            block.copy.run(from: sourceBase, to: targetBase)
          }
        }
      }
      return result
    }

    let storage: ArrayStorage
    switch dtype {
    case .float64: storage = .float64(fill(with: 0) { $0.real })
    case .date: storage = .date(fill(with: 0) { $0.real })
    case .int64: storage = .int64(fill(with: 0) { $0.int64Data! })
    case .bool: storage = .bool(fill(with: 0) { $0.boolData! })
    case .complex128:
      storage = .complex128(real: fill(with: 0) { $0.real }, imag: fill(with: 0) { $0.imag! })
    }
    return NDArray(shape: shape, storage: storage)
  }

  /// Build an array of the same dtype by reading this one with other strides.
  ///
  /// - Parameters:
  ///   - shape: Shape of the result.
  ///   - start: Flat index of the element that comes first in the result.
  ///   - strides: Distance in this array between neighbours along each result axis.
  internal func gathered(shape: [Int], start: Int = 0, strides: [Int]) -> NDArray {
    let copy = StridedCopy(
      shape: shape, sourceStart: start, sourceStrides: strides,
      targetStrides: NDArray.rowMajorStrides(shape))
    return NDArray.assembled(shape: shape, dtype: dtype, blocks: [(source: self, copy: copy)])
  }
}

// MARK: - Free Functions (NumPy-style API)

/// Reshape `array` to a new shape. Equivalent to NumPy's `numpy.reshape`.
/// - Parameters:
///   - array: Source array.
///   - shape: Target shape. One dimension may be `-1` for automatic inference.
/// - Returns: A new `NDArray` with the given shape.
/// - Throws: The errors of ``NDArray/reshape(_:)``.
public func reshape(_ array: NDArray, _ shape: [Int]) throws -> NDArray { try array.reshape(shape) }

/// Return a 1-D copy of `array`. Equivalent to NumPy's `numpy.ndarray.flatten`.
/// - Parameter array: Source array.
/// - Returns: A 1-D `NDArray`.
public func flatten(_ array: NDArray) -> NDArray { array.flatten() }

/// Return a 1-D view or copy of `array`. Equivalent to NumPy's `numpy.ravel`.
/// - Parameter array: Source array.
/// - Returns: A 1-D `NDArray`.
public func ravel(_ array: NDArray) -> NDArray { array.ravel() }

/// Remove length-1 dimensions from `array`. Equivalent to NumPy's `numpy.squeeze`.
/// - Parameter array: Source array.
/// - Returns: An `NDArray` with size-1 axes removed.
public func squeeze(_ array: NDArray) -> NDArray { array.squeeze() }

/// Insert a new axis at `axis`. Equivalent to NumPy's `numpy.expand_dims`.
/// - Parameters:
///   - array: Source array.
///   - axis: Position for the new axis.
/// - Returns: An `NDArray` with one additional size-1 dimension.
/// - Throws: The errors of ``NDArray/expandDims(axis:)``.
public func expandDims(_ array: NDArray, axis: Int) throws -> NDArray {
  try array.expandDims(axis: axis)
}

/// Return `array` with all axes reversed. Equivalent to NumPy's `numpy.transpose`.
/// - Parameter array: Source array.
/// - Returns: A transposed `NDArray`.
public func transpose(_ array: NDArray) -> NDArray { array.transpose() }

/// Join arrays along an existing axis. Equivalent to NumPy's `numpy.concatenate`.
/// - Parameters:
///   - arrays: Arrays to join.
///   - axis: Axis along which to concatenate (default `0`).
/// - Returns: A concatenated `NDArray`.
/// - Throws: The errors of ``NDArray/concatenate(_:axis:)``.
public func concatenate(_ arrays: [NDArray], axis: Int = 0) throws -> NDArray {
  try NDArray.concatenate(arrays, axis: axis)
}

/// Join arrays along a new axis. Equivalent to NumPy's `numpy.stack`.
/// - Parameters:
///   - arrays: Arrays to stack (must share the same shape).
///   - axis: Position of the new axis (default `0`).
/// - Returns: A stacked `NDArray`.
/// - Throws: The errors of ``NDArray/stack(_:axis:)``.
public func stack(_ arrays: [NDArray], axis: Int = 0) throws -> NDArray {
  try NDArray.stack(arrays, axis: axis)
}

/// Construct an array by tiling `array`. Equivalent to NumPy's `numpy.tile`.
/// - Parameters:
///   - array: Source array.
///   - reps: Repetitions along each axis.
/// - Returns: A tiled `NDArray`.
/// - Throws: The errors of ``NDArray/tile(_:)``.
public func tile(_ array: NDArray, _ reps: [Int]) throws -> NDArray { try array.tile(reps) }

/// Reverse elements along an axis. Equivalent to NumPy's `numpy.flip`.
/// - Parameters:
///   - array: Source array.
///   - axis: Axis to flip, or `nil` to flip all elements.
/// - Returns: A flipped `NDArray`.
/// - Throws: The errors of ``NDArray/flip(axis:)``.
public func flip(_ array: NDArray, axis: Int? = nil) throws -> NDArray { try array.flip(axis: axis) }

/// Cyclically shift elements. Equivalent to NumPy's `numpy.roll`.
/// - Parameters:
///   - array: Source array.
///   - shift: Number of positions to shift.
///   - axis: Axis to roll along, or `nil` to roll the flattened array.
/// - Returns: A rolled `NDArray`.
/// - Throws: The errors of ``NDArray/roll(_:axis:)``.
public func roll(_ array: NDArray, _ shift: Int, axis: Int? = nil) throws -> NDArray {
  try array.roll(shift, axis: axis)
}
