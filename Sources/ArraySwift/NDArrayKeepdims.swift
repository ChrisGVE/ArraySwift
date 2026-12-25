//
//  NDArrayKeepdims.swift
//  ArraySwift
//
//  The reductions along an axis with the choice to keep that axis with length 1, so that the
//  result broadcasts against the array: NumPy's `keepdims`.
//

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
