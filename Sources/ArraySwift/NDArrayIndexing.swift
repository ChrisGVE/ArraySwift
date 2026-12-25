//
//  NDArrayIndexing.swift
//  ArraySwift
//
//  Negative-index normalisation, boolean masking, and fancy (gather) indexing.
//

import Foundation

// MARK: - Index Normalisation

extension NDArray {

  /// Normalise a flat index into the range `[0, size)`, supporting negative indices.
  ///
  /// A negative index counts backwards from the end of the buffer:
  /// `-1` → last element, `-size` → first element.
  ///
  /// - Parameters:
  ///   - index: The index to normalise (may be negative).
  ///   - size: The buffer length to normalise against.
  /// - Returns: A non-negative index in `[0, size)`.
  /// - Throws: `NDArrayError.indexOutOfBounds` if `index` is outside `-size..<size`.
  @inline(__always)
  public func normalizeIndex(_ index: Int, size: Int) throws -> Int {
    let n = index < 0 ? index &+ size : index
    guard n >= 0 && n < size else {
      throw NDArrayError.indexOutOfBounds(index: index, size: size)
    }
    return n
  }
}

// MARK: - Reading elements

extension NDArray {

  /// The real element at a flat (linear) index, supporting negative indices.
  ///
  /// Negative indices wrap from the end: `-1` is the last element. To write an element use
  /// ``set(_:at:)-(Double,Int...)``, because a subscript that can be assigned to cannot
  /// throw.
  ///
  /// - Parameter index: Zero-based or negative flat index.
  /// - Throws: `NDArrayError.indexOutOfBounds` if there is no element at `index`.
  public subscript(index: Int) -> Double {
    get throws { real(uncheckedAt: try normalizeIndex(index, size: size)) }
  }

  /// The real element of a 2-D array at a row and column, supporting negative indices.
  ///
  /// - Parameters:
  ///   - row: Zero-based or negative row index.
  ///   - col: Zero-based or negative column index.
  /// - Throws: `NDArrayError.invalidArgument` if the array is not 2-D;
  ///   `NDArrayError.indexOutOfBounds` if there is no such row or column.
  public subscript(row: Int, col: Int) -> Double {
    get throws { real(uncheckedAt: try position(row, col, operation: "[row, col]")) }
  }

  /// The real element of a 3-D array, supporting negative indices.
  ///
  /// - Parameters:
  ///   - d0: Index along the first dimension (may be negative).
  ///   - d1: Index along the second dimension (may be negative).
  ///   - d2: Index along the third dimension (may be negative).
  /// - Throws: `NDArrayError.invalidArgument` if the array is not 3-D;
  ///   `NDArrayError.indexOutOfBounds` if an index is outside its dimension.
  public subscript(d0: Int, d1: Int, d2: Int) -> Double {
    get throws { real(uncheckedAt: try position(d0, d1, d2, operation: "[d0, d1, d2]")) }
  }

  /// The real element at an array of N-dimensional indices, supporting negatives.
  ///
  /// - Parameter indices: One index per dimension; count must equal `ndim`.
  /// - Throws: `NDArrayError.invalidArgument` if there are more or fewer indices than
  ///   dimensions; `NDArrayError.indexOutOfBounds` if one is outside its dimension.
  public subscript(indices: [Int]) -> Double {
    get throws { real(uncheckedAt: try position(indices, operation: "[indices]")) }
  }

  /// One element as a Swift number. Equivalent to NumPy's `ndarray.item`.
  ///
  /// ```swift
  /// let total = try a.sum().item()  // the only element of an array with one
  /// let corner = try a.item(0, -1)  // one index per dimension
  /// let last = try a.item(-1)       // a flat index, for an array of any shape
  /// ```
  ///
  /// An `.int64` value above 2^53 loses its last digits as a `Double`; use ``int64Item(_:)``
  /// for these. A `.bool` value is 1 or 0, and a date a number of seconds.
  ///
  /// - Parameter indices: Zero-based or negative indices. Without any, the array must hold
  ///   exactly one element.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array is complex; use
  ///   ``complexItem(_:)`` then. `NDArrayError.invalidArgument` if there are no indices but
  ///   more or fewer elements than one, or if the number of indices fits neither form;
  ///   `NDArrayError.indexOutOfBounds` if there is no such element.
  public func item(_ indices: Int...) throws -> Double {
    try refuse(.complex128, operation: "item")
    return real(uncheckedAt: try itemPosition(indices, operation: "item"))
  }

  /// One element of an `.int64` or `.bool` array as an exact whole number. Equivalent to
  /// NumPy's `ndarray.item`.
  ///
  /// - Parameter indices: Zero-based or negative indices, as in ``item(_:)``.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array has another dtype;
  ///   `NDArrayError.invalidArgument` if there are no indices but more or fewer elements than
  ///   one, or if the number of indices fits neither form; `NDArrayError.indexOutOfBounds` if
  ///   there is no such element.
  public func int64Item(_ indices: Int...) throws -> Int64 {
    let position = try itemPosition(indices, operation: "int64Item")
    switch storage {
    case .int64(let d): return d[position]
    case .bool(let d): return Int64(d[position])
    case .float64, .complex128, .date:
      throw NDArrayError.unsupportedDtype(operation: "int64Item", dtype: dtype)
    }
  }

  /// One element as a pair of a real and an imaginary part, which is 0 unless the array is
  /// complex. Equivalent to NumPy's `ndarray.item`.
  ///
  /// - Parameter indices: Zero-based or negative indices, as in ``item(_:)``.
  /// - Throws: `NDArrayError.invalidArgument` if there are no indices but more or fewer
  ///   elements than one, or if the number of indices fits neither form;
  ///   `NDArrayError.indexOutOfBounds` if there is no such element.
  public func complexItem(_ indices: Int...) throws -> (real: Double, imag: Double) {
    let position = try itemPosition(indices, operation: "complexItem")
    if case .complex128(let re, let im) = storage { return (re[position], im[position]) }
    return (real(uncheckedAt: position), 0)
  }

  /// The flat index of the element at `indices`: one per dimension, a single flat one, or
  /// none for the only element.
  private func itemPosition(_ indices: [Int], operation: String) throws -> Int {
    switch indices.count {
    case 0:
      guard size == 1 else {
        throw NDArrayError.invalidArgument(
          operation: operation,
          reason: "an array of shape \(shape) does not hold exactly one element")
      }
      return 0
    case 1: return try normalizeIndex(indices[0], size: size)
    default: return try position(indices, operation: operation)
    }
  }
}

// MARK: - Writing elements

extension NDArray {

  /// Write one element, given by one index per dimension or by a single flat index.
  ///
  /// ```swift
  /// try a.set(5, at: 0, 1)  // row 0, column 1
  /// try a.set(5, at: -1)    // the last element of an array of any shape
  /// ```
  ///
  /// The array keeps its dtype, as in NumPy: an `.int64` array truncates the value toward
  /// zero, a `.bool` array stores whether it is non-zero, and a `.complex128` element
  /// becomes `value + 0i`. Use ``setReal(at:value:)`` to replace only the real component.
  ///
  /// - Parameters:
  ///   - value: The new value.
  ///   - indices: Zero-based or negative indices.
  /// - Throws: `NDArrayError.invalidArgument` if the number of indices fits neither form, or
  ///   if an `.int64` array cannot store `value`; `NDArrayError.indexOutOfBounds` if there is
  ///   no such element. The array is then unchanged.
  @inlinable
  public mutating func set(_ value: Double, at indices: Int...) throws {
    // Inlined, so that the compiler can drop the array of indices for up to three of them:
    // allocating it takes longer than the write.
    switch indices.count {
    case 1: try set(value, atFlat: indices[0])
    case 2: try set(value, atRow: indices[0], col: indices[1])
    case 3: try set(value, at: indices[0], and: indices[1], and: indices[2])
    default: try set(value, at: indices)
    }
  }

  @usableFromInline
  internal mutating func set(_ value: Double, atFlat index: Int) throws {
    let position = try normalizeIndex(index, size: size)
    try store(value, at: CollectionOfOne(position), operation: "set")
  }

  @usableFromInline
  internal mutating func set(_ value: Double, atRow row: Int, col: Int) throws {
    let position = try position(row, col, operation: "set")
    try store(value, at: CollectionOfOne(position), operation: "set")
  }

  @usableFromInline
  internal mutating func set(
    _ value: Double, at d0: Int, and d1: Int, and d2: Int
  ) throws {
    let position = try position(d0, d1, d2, operation: "set")
    try store(value, at: CollectionOfOne(position), operation: "set")
  }

  /// Write one element, given by an array with one index per dimension.
  ///
  /// Unlike in ``set(_:at:)-(Double,Int...)``, a single index is not a flat one here.
  ///
  /// - Parameters:
  ///   - value: The new value.
  ///   - indices: Zero-based or negative indices; count must equal `ndim`.
  /// - Throws: `NDArrayError.invalidArgument` if there are more or fewer indices than
  ///   dimensions, or if an `.int64` array cannot store `value`;
  ///   `NDArrayError.indexOutOfBounds` if there is no such element. The array is then
  ///   unchanged.
  public mutating func set(_ value: Double, at indices: [Int]) throws {
    let position = try position(indices, operation: "set")
    try store(value, at: CollectionOfOne(position), operation: "set")
  }

  /// Write a whole number to one element, given by one index per dimension or by a single
  /// flat index.
  ///
  /// The array keeps its dtype, as in NumPy: an `.int64` array stores the number exactly, a
  /// `.bool` array stores whether it is non-zero, and a `.complex128` element becomes
  /// `value + 0i`.
  ///
  /// - Parameters:
  ///   - value: The new value.
  ///   - indices: Zero-based or negative indices.
  /// - Throws: `NDArrayError.invalidArgument` if the number of indices fits neither form;
  ///   `NDArrayError.indexOutOfBounds` if there is no such element. The array is then
  ///   unchanged.
  @inlinable
  public mutating func set(_ value: Int, at indices: Int...) throws {
    // Inlined for the same reason as the form for a `Double`.
    switch indices.count {
    case 1: try set(value, atFlat: indices[0])
    case 2: try set(value, atFlat: position(indices[0], indices[1], operation: "set"))
    case 3:
      let position = try position(indices[0], indices[1], indices[2], operation: "set")
      try set(value, atFlat: position)
    default: try set(value, at: indices)
    }
  }

  @usableFromInline
  internal mutating func set(_ value: Int, atFlat index: Int) throws {
    let position = try normalizeIndex(index, size: size)
    store(value, at: CollectionOfOne(position))
  }

  /// Write a whole number to one element, given by an array with one index per dimension.
  ///
  /// Unlike in ``set(_:at:)-(Int,Int...)``, a single index is not a flat one here.
  ///
  /// - Parameters:
  ///   - value: The new value.
  ///   - indices: Zero-based or negative indices; count must equal `ndim`.
  /// - Throws: `NDArrayError.invalidArgument` if there are more or fewer indices than
  ///   dimensions; `NDArrayError.indexOutOfBounds` if there is no such element. The array is
  ///   then unchanged.
  public mutating func set(_ value: Int, at indices: [Int]) throws {
    let position = try position(indices, operation: "set")
    store(value, at: CollectionOfOne(position))
  }
}

// MARK: - Boolean (mask) indexing

extension NDArray {

  /// Gather elements where a boolean mask is `true`, returning a 1-D array.
  ///
  /// The result dtype matches `self`.
  ///
  /// - Parameter mask: A `.bool` NDArray of the same shape as `self`.
  /// - Returns: A 1-D `NDArray` containing the selected elements.
  /// - Throws: `NDArrayError.unsupportedDtype` if `mask` is not `.bool`;
  ///   `NDArrayError.shapeMismatch` if its shape is not the one of `self`.
  public func booleanIndex(_ mask: NDArray) throws -> NDArray {
    gatherElements(at: try positions(selectedBy: mask, operation: "booleanIndex"))
  }

  /// Set elements where a boolean mask is `true` to a `Double` scalar.
  ///
  /// The array keeps its dtype: an `.int64` array truncates the value toward zero.
  ///
  /// - Parameters:
  ///   - mask: A `.bool` NDArray of the same shape as `self`.
  ///   - value: Scalar to assign at each selected position.
  /// - Throws: `NDArrayError.unsupportedDtype` if `mask` is not `.bool`;
  ///   `NDArrayError.shapeMismatch` if its shape is not the one of `self`;
  ///   `NDArrayError.invalidArgument` if an `.int64` array cannot store `value`.
  public mutating func booleanSet(_ mask: NDArray, to value: Double) throws {
    let selected = try positions(selectedBy: mask, operation: "booleanSet")
    try store(value, at: selected, operation: "booleanSet")
  }

  /// Set elements where a boolean mask is `true` to an `Int64` scalar.
  ///
  /// Requires `self` to be an `.int64` array.
  ///
  /// - Parameters:
  ///   - mask: A `.bool` NDArray of the same shape as `self`.
  ///   - value: `Int64` scalar to assign at each selected position.
  /// - Throws: `NDArrayError.unsupportedDtype` if `self` is not `.int64` or `mask` is not
  ///   `.bool`; `NDArrayError.shapeMismatch` if the shapes differ.
  public mutating func booleanSetInt64(_ mask: NDArray, to value: Int64) throws {
    let selected = try positions(selectedBy: mask, operation: "booleanSetInt64")
    guard case .int64(var d) = storage else {
      throw NDArrayError.unsupportedDtype(operation: "booleanSetInt64", dtype: dtype)
    }
    for i in selected { d[i] = value }
    storage = .int64(d)
  }

  /// The flat indices where `mask` is `true`, after checking that it fits this array.
  private func positions(selectedBy mask: NDArray, operation: String) throws -> [Int] {
    guard case .bool(let flags) = mask.storage else {
      throw NDArrayError.unsupportedDtype(operation: "\(operation) mask", dtype: mask.dtype)
    }
    guard mask.shape == shape else {
      throw NDArrayError.shapeMismatch(operation: operation, shapes: [shape, mask.shape])
    }
    return flags.enumerated().compactMap { $0.element != 0 ? $0.offset : nil }
  }
}

// MARK: - Subscript convenience wrappers for boolean indexing

extension NDArray {

  /// Subscript form of ``booleanIndex(_:)``.
  ///
  /// Usage: `let selected = try a[mask: boolArray]`
  ///
  /// - Parameter mask: A `.bool` NDArray of the same shape.
  /// - Returns: 1-D `NDArray` of selected elements.
  /// - Throws: The errors of ``booleanIndex(_:)``.
  public subscript(mask mask: NDArray) -> NDArray {
    get throws { try booleanIndex(mask) }
  }

  /// Another name for ``booleanSet(_:to:)``.
  ///
  /// - Throws: The errors of ``booleanSet(_:to:)``.
  public mutating func maskSet(_ mask: NDArray, value: Double) throws {
    try booleanSet(mask, to: value)
  }
}

// MARK: - Fancy (gather) indexing

extension NDArray {

  /// Gather elements at the given flat indices, returning a 1-D array.
  ///
  /// Negative indices are supported (wrap from the end). The result dtype matches
  /// `self`. Indices may repeat or appear in any order.
  ///
  /// - Parameter indices: Flat indices of elements to gather.
  /// - Returns: A 1-D `NDArray` with `indices.count` elements.
  /// - Throws: `NDArrayError.indexOutOfBounds` if there is no element at one of them.
  public subscript(indices indices: [Int]) -> NDArray {
    get throws {
      gatherElements(at: try indices.map { try normalizeIndex($0, size: size) })
    }
  }

  /// Gather elements using a 1-D `.int64` NDArray as the index list.
  ///
  /// Equivalent to `try a[indices: idx.int64Data!.map(Int.init)]`, but avoids the
  /// conversion at the call site. Negative indices are supported.
  ///
  /// - Parameter ndIndices: A 1-D `.int64` NDArray of flat indices.
  /// - Returns: A 1-D `NDArray` with the gathered elements.
  /// - Throws: `NDArrayError.unsupportedDtype` if `ndIndices` is not `.int64`;
  ///   `NDArrayError.indexOutOfBounds` if there is no element at one of the indices.
  public subscript(ndIndices ndIndices: NDArray) -> NDArray {
    get throws {
      guard case .int64(let indices) = ndIndices.storage else {
        throw NDArrayError.unsupportedDtype(operation: "[ndIndices:]", dtype: ndIndices.dtype)
      }
      return gatherElements(at: try indices.map { try normalizeIndex(Int($0), size: size) })
    }
  }
}

// MARK: - Gather / scatter helpers

extension NDArray {

  /// Gather elements at the pre-validated (non-negative) flat indices.
  ///
  /// The result is 1-D unless a shape is given, which must hold as many elements.
  internal func gatherElements(at indices: [Int], shape: [Int]? = nil) -> NDArray {
    let gathered: ArrayStorage
    switch storage {
    case .float64(let d): gathered = .float64(indices.map { d[$0] })
    case .int64(let d): gathered = .int64(indices.map { d[$0] })
    case .bool(let d): gathered = .bool(indices.map { d[$0] })
    case .complex128(let re, let im):
      gathered = .complex128(real: indices.map { re[$0] }, imag: indices.map { im[$0] })
    case .date(let d): gathered = .date(indices.map { d[$0] })
    }
    return NDArray(shape: shape ?? [indices.count], storage: gathered)
  }

  /// Assign a `Double` scalar to the given valid flat indices, keeping the dtype.
  ///
  /// The write happens in place unless another array shares the buffers.
  ///
  /// - Throws: `NDArrayError.invalidArgument` if an `.int64` array cannot store `value`. The
  ///   array is then unchanged.
  internal mutating func store<Indices: Sequence>(
    _ value: Double, at indices: Indices, operation: String
  ) throws where Indices.Element == Int {
    var integer: Int64 = 0
    if case .int64 = storage {
      guard let truncated = Int64(exactly: value.rounded(.towardZero)) else {
        throw NDArrayError.invalidArgument(
          operation: operation, reason: "an .int64 array cannot store \(value)")
      }
      integer = truncated
    }
    write(value, orInteger: integer, at: indices)
  }

  /// Assign a whole number to the given valid flat indices, keeping the dtype and, in an
  /// `.int64` array, every digit.
  internal mutating func store<Indices: Sequence>(
    _ value: Int, at indices: Indices
  ) where Indices.Element == Int {
    write(Double(value), orInteger: Int64(value), at: indices)
  }

  /// Assign `integer` in an `.int64` array and `value` in any other, at valid flat indices.
  private mutating func write<Indices: Sequence>(
    _ value: Double, orInteger integer: Int64, at indices: Indices
  ) where Indices.Element == Int {
    switch takeStorage() {
    case .float64(var d):
      for i in indices { d[i] = value }
      storage = .float64(d)
    case .date(var d):
      for i in indices { d[i] = value }
      storage = .date(d)
    case .int64(var d):
      for i in indices { d[i] = integer }
      storage = .int64(d)
    case .bool(var d):
      for i in indices { d[i] = value != 0 ? 1 : 0 }
      storage = .bool(d)
    case .complex128(var re, var im):
      for i in indices {
        re[i] = value
        im[i] = 0
      }
      storage = .complex128(real: re, imag: im)
    }
  }
}
