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

// MARK: - Negative-index element subscripts

extension NDArray {

  /// Access a real element by flat (linear) index, supporting negative indices.
  ///
  /// Negative indices wrap from the end: `-1` is the last element.
  ///
  /// Writing keeps the array's dtype, as in NumPy: an `.int64` array truncates the
  /// value toward zero (and traps if it does not fit), a `.bool` array stores whether
  /// it is non-zero, and a `.complex128` element becomes `newValue + 0i`. Use
  /// ``setReal(at:value:)`` to replace only the real component.
  ///
  /// - Parameter index: Zero-based or negative flat index.
  public subscript(index: Int) -> Double {
    get {
      real(uncheckedAt: trapping { try normalizeIndex(index, size: size) })
    }
    set {
      trapping {
        let i = try normalizeIndex(index, size: size)
        try store(newValue, at: CollectionOfOne(i), operation: "[index]")
      }
    }
  }

  /// Access a real element in a 2-D array by row and column, supporting negative indices.
  ///
  /// - Parameters:
  ///   - row: Zero-based or negative row index.
  ///   - col: Zero-based or negative column index.
  public subscript(row: Int, col: Int) -> Double {
    get {
      real(uncheckedAt: trapping { try position(row, col) })
    }
    set {
      self[trapping { try position(row, col) }] = newValue
    }
  }

  /// Access a real element in a 3-D array, supporting negative indices.
  ///
  /// - Parameters:
  ///   - d0: Index along the first dimension (may be negative).
  ///   - d1: Index along the second dimension (may be negative).
  ///   - d2: Index along the third dimension (may be negative).
  public subscript(d0: Int, d1: Int, d2: Int) -> Double {
    get {
      real(uncheckedAt: trapping { try position(d0, d1, d2) })
    }
    set {
      self[trapping { try position(d0, d1, d2) }] = newValue
    }
  }

  /// Access a real element using an array of N-dimensional indices, supporting negatives.
  ///
  /// - Parameter indices: One index per dimension; count must equal `ndim`.
  public subscript(indices: [Int]) -> Double {
    get {
      real(uncheckedAt: trapping { try position(indices) })
    }
    set {
      self[trapping { try position(indices) }] = newValue
    }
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
  internal func gatherElements(at indices: [Int]) -> NDArray {
    let n = indices.count
    switch storage {
    case .float64(let d):
      return NDArray(shape: [n], storage: .float64(indices.map { d[$0] }))
    case .int64(let d):
      return NDArray(shape: [n], storage: .int64(indices.map { d[$0] }))
    case .bool(let d):
      return NDArray(shape: [n], storage: .bool(indices.map { d[$0] }))
    case .complex128(let r, let im):
      return NDArray(shape: [n], storage: .complex128(
        real: indices.map { r[$0] },
        imag: indices.map { im[$0] }))
    case .date(let d):
      return NDArray(shape: [n], storage: .date(indices.map { d[$0] }))
    }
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
