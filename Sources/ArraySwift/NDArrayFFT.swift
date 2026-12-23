//
//  NDArrayFFT.swift
//  ArraySwift
//
//  FFT family via Accelerate vDSP, mirroring NumPy's numpy.fft module.
//
//  Supported functions:
//    fft     — 1-D complex DFT  (forward, complex128 in/out)
//    ifft    — 1-D inverse DFT  (normalised by 1/n)
//    rfft    — 1-D real DFT     (float64 in → complex128 out, n/2+1 bins)
//    fft2    — 2-D complex DFT  (row then column passes)
//    ifft2   — 2-D inverse DFT
//    fftn    — N-D complex DFT  (repeated 1-D passes over each axis)
//    fftfreq — sample-frequency array for interpreting FFT output bins
//
//  Non-power-of-2 handling
//  -----------------------
//  vDSP_DFT_zop_CreateSetupD only accepts power-of-2 lengths. For power-of-2
//  sizes the implementation delegates to vDSP for SIMD-accelerated O(N log N)
//  performance. For other lengths a direct O(N²) DFT is used as a fallback;
//  this is exact, correct for round-trips (iFFT∘FFT = identity), and practical
//  for the sizes typically encountered in this library. A future enhancement
//  could replace the fallback with a Bluestein/Chirp-Z transform for O(N log N)
//  performance at arbitrary lengths.
//

import Accelerate
import Foundation

// MARK: - 1-D FFT / iFFT

extension NDArray {

  // MARK: - fft

  /// 1-D discrete Fourier transform (forward, unnormalised).
  ///
  /// Equivalent to NumPy's `numpy.fft.fft`. Input must be a 1-D `.complex128`
  /// array. Power-of-2 lengths use vDSP in O(n log n); every other length is
  /// computed exactly by a direct O(n²) transform, without padding.
  ///
  /// - Parameter x: 1-D `.complex128` input array of length `n`.
  /// - Returns: 1-D `.complex128` output of length `n`.
  /// - Throws: `NDArrayError.invalidArgument` if the array is not 1-D;
  ///   `NDArrayError.unsupportedDtype` if it is not `.complex128`;
  ///   `NDArrayError.insufficientSize` if it is empty.
  public static func fft(_ x: NDArray) throws -> NDArray {
    try x.requireDimensions(1, operation: "fft")
    try x.requireTransformable(as: .complex128, operation: "fft")
    let (yr, yi) = dft1D(real: x.real, imag: x.imag!, direction: .FORWARD)
    return NDArray(shape: x.shape, storage: .complex128(real: yr, imag: yi))
  }

  // MARK: - ifft

  /// 1-D inverse discrete Fourier transform (normalised by 1/n).
  ///
  /// Equivalent to NumPy's `numpy.fft.ifft`. Input must be a 1-D `.complex128`
  /// array. Non-power-of-2 lengths are handled identically to ``fft(_:)``.
  ///
  /// - Parameter x: 1-D `.complex128` input array of length `n`.
  /// - Returns: 1-D `.complex128` output of length `n`, normalised by `1/n`.
  /// - Throws: `NDArrayError.invalidArgument` if the array is not 1-D;
  ///   `NDArrayError.unsupportedDtype` if it is not `.complex128`;
  ///   `NDArrayError.insufficientSize` if it is empty.
  public static func ifft(_ x: NDArray) throws -> NDArray {
    try x.requireDimensions(1, operation: "ifft")
    try x.requireTransformable(as: .complex128, operation: "ifft")
    let (yr, yi) = dft1D(real: x.real, imag: x.imag!, direction: .INVERSE)
    let n = Double(x.size)
    return NDArray(shape: x.shape, storage: .complex128(
      real: yr.map { $0 / n },
      imag: yi.map { $0 / n }))
  }

  // MARK: - rfft

  /// 1-D real-input FFT, returning the non-redundant complex spectrum.
  ///
  /// Equivalent to NumPy's `numpy.fft.rfft`. Input must be a 1-D `.float64`
  /// array of length `n`. Returns `n/2 + 1` complex bins (the positive
  /// frequencies including DC and the Nyquist bin).
  ///
  /// - Parameter x: 1-D `.float64` input array of length `n`.
  /// - Returns: 1-D `.complex128` output of length `n/2 + 1`.
  /// - Throws: `NDArrayError.invalidArgument` if the array is not 1-D;
  ///   `NDArrayError.unsupportedDtype` if it is not `.float64`; `NDArrayError.insufficientSize`
  ///   if it is empty.
  public static func rfft(_ x: NDArray) throws -> NDArray {
    try x.requireDimensions(1, operation: "rfft")
    try x.requireTransformable(as: .float64, operation: "rfft")
    let n = x.size
    let outCount = n / 2 + 1
    // zero-imaginary input
    let xr = x.real
    let xi = [Double](repeating: 0, count: n)
    let (yr, yi) = dft1D(real: xr, imag: xi, direction: .FORWARD)
    // rfft output = first n/2+1 bins of full complex FFT
    return NDArray(shape: [outCount], storage: .complex128(
      real: Array(yr.prefix(outCount)),
      imag: Array(yi.prefix(outCount))))
  }

  // MARK: - fft2

  /// 2-D discrete Fourier transform (forward).
  ///
  /// Equivalent to NumPy's `numpy.fft.fft2`. Input must be a 2-D `.complex128`
  /// array. Applies 1-D FFT first over rows, then over columns.
  ///
  /// - Parameter x: 2-D `.complex128` input array.
  /// - Returns: 2-D `.complex128` output with the same shape as `x`.
  /// - Throws: `NDArrayError.invalidArgument` if the array is not 2-D;
  ///   `NDArrayError.unsupportedDtype` if it is not `.complex128`;
  ///   `NDArrayError.insufficientSize` if it is empty.
  public static func fft2(_ x: NDArray) throws -> NDArray {
    try x.requireDimensions(2, operation: "fft2")
    try x.requireTransformable(as: .complex128, operation: "fft2")
    return fftNDImpl(x, direction: .FORWARD)
  }

  // MARK: - ifft2

  /// 2-D inverse discrete Fourier transform (normalised by 1/m×n).
  ///
  /// Equivalent to NumPy's `numpy.fft.ifft2`. Input must be a 2-D `.complex128`
  /// array. Applies 1-D iFFT over columns then rows.
  ///
  /// - Parameter x: 2-D `.complex128` input array.
  /// - Returns: 2-D `.complex128` output with the same shape as `x`.
  /// - Throws: `NDArrayError.invalidArgument` if the array is not 2-D;
  ///   `NDArrayError.unsupportedDtype` if it is not `.complex128`;
  ///   `NDArrayError.insufficientSize` if it is empty.
  public static func ifft2(_ x: NDArray) throws -> NDArray {
    try x.requireDimensions(2, operation: "ifft2")
    try x.requireTransformable(as: .complex128, operation: "ifft2")
    return fftNDImpl(x, direction: .INVERSE)
  }

  // MARK: - fftn

  /// N-D discrete Fourier transform (forward), applying 1-D FFT along each axis.
  ///
  /// Equivalent to NumPy's `numpy.fft.fftn`. Input must be a `.complex128`
  /// array. The transform is applied sequentially over every axis from 0 to
  /// `ndim-1` (row-major order), matching NumPy's default behaviour.
  ///
  /// - Parameter x: N-D `.complex128` input array.
  /// - Returns: N-D `.complex128` output with the same shape as `x`.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array is not `.complex128`;
  ///   `NDArrayError.insufficientSize` if it is empty.
  public static func fftn(_ x: NDArray) throws -> NDArray {
    try x.requireTransformable(as: .complex128, operation: "fftn")
    return fftNDImpl(x, direction: .FORWARD)
  }

  /// N-D inverse discrete Fourier transform (normalised).
  ///
  /// - Parameter x: N-D `.complex128` input array.
  /// - Returns: N-D `.complex128` output with the same shape as `x`.
  /// - Throws: `NDArrayError.unsupportedDtype` if the array is not `.complex128`;
  ///   `NDArrayError.insufficientSize` if it is empty.
  public static func ifftn(_ x: NDArray) throws -> NDArray {
    try x.requireTransformable(as: .complex128, operation: "ifftn")
    return fftNDImpl(x, direction: .INVERSE)
  }

  // MARK: - fftfreq

  /// Return sample frequencies for an `n`-point DFT.
  ///
  /// Equivalent to NumPy's `numpy.fft.fftfreq`. The returned values represent
  /// the normalised frequency bins in cycles per sample:
  ///
  /// - Bin 0: DC (0 Hz)
  /// - Bins 1…⌊(n-1)/2⌋: positive frequencies
  /// - Bin ⌊n/2⌋: Nyquist (or just above for odd n)
  /// - Bins ⌊n/2⌋+1…n-1: negative frequencies (folded)
  ///
  /// Scale by `1/d` where `d` is the sample spacing (default 1.0) to get
  /// frequencies in physical units.
  ///
  /// - Parameters:
  ///   - n: Number of DFT points.
  ///   - d: Sample spacing (default `1.0`). Frequencies are returned in units
  ///     of cycles per `d`.
  /// - Returns: A 1-D `.float64` array of length `n`.
  /// - Throws: `NDArrayError.invalidArgument` if `n` is not positive or too large, or if `d` is
  ///   0.
  public static func fftfreq(_ n: Int, d: Double = 1.0) throws -> NDArray {
    guard n > 0 && d != 0 else {
      throw NDArrayError.invalidArgument(
        operation: "fftfreq", reason: "no frequencies for \(n) samples with spacing \(d)")
    }
    try checkedElementCount(of: [n], operation: "fftfreq")
    var freqs = [Double](repeating: 0, count: n)
    let half = (n + 1) / 2           // ceil(n/2)
    let nd = Double(n)
    for i in 0..<half {
      freqs[i] = Double(i) / (nd * d)
    }
    for i in half..<n {
      freqs[i] = Double(i - n) / (nd * d)
    }
    return NDArray(shape: [n], storage: .float64(freqs))
  }
}

// MARK: - N-D implementation

extension NDArray {

  /// Check the dtype of an array to transform, and that it has elements.
  private func requireTransformable(as required: ArrayDType, operation: String) throws {
    guard dtype == required else {
      throw NDArrayError.unsupportedDtype(operation: operation, dtype: dtype)
    }
    guard size > 0 else {
      throw NDArrayError.insufficientSize(operation: operation, size: 0, requirement: "size > 0")
    }
  }

  /// Apply 1-D DFT along every axis of an N-D complex array.
  ///
  /// For FORWARD direction all axes are transformed forward (unnormalised).
  /// For INVERSE direction all axes are transformed inverse (each normalised
  /// by the axis length), producing an overall normalisation of 1/size.
  private static func fftNDImpl(_ x: NDArray, direction: vDSP_DFT_Direction) -> NDArray {
    precondition(x.dtype == .complex128)
    var current = x
    for axis in 0..<x.ndim {
      current = applyFFTAlongAxis(current, axis: axis, direction: direction)
    }
    return current
  }

  /// Apply a 1-D DFT along a single axis of an N-D complex array.
  ///
  /// Extracts 1-D "pencils" along the given axis, transforms each, and
  /// reassembles the result. For INVERSE direction each 1-D transform is
  /// normalised by its length.
  private static func applyFFTAlongAxis(
    _ x: NDArray,
    axis: Int,
    direction: vDSP_DFT_Direction
  ) -> NDArray {
    precondition(x.dtype == .complex128)
    guard case .complex128(let xr, let xi) = x.storage else {
      preconditionFailure("applyFFTAlongAxis: expected complex128 storage")
    }

    let shape = x.shape
    let axisLen = shape[axis]
    // Neighbours along `axis` are `axisStride` elements apart, so the pencils of one
    // block of `axisLen * axisStride` elements start at its first `axisStride` elements.
    let axisStride = shape[(axis + 1)...].reduce(1, *)
    let blockCount = shape[..<axis].reduce(1, *)
    let normFactor = direction == .INVERSE ? Double(axisLen) : 1.0

    var outReal = [Double](repeating: 0, count: x.size)
    var outImag = [Double](repeating: 0, count: x.size)

    // Every pencil has the same length, so all of them share one setup and one set of buffers.
    let transform = DFT1D(length: axisLen, direction: direction)
    var pencilR = [Double](repeating: 0, count: axisLen)
    var pencilI = [Double](repeating: 0, count: axisLen)
    var spectrumR = [Double](repeating: 0, count: axisLen)
    var spectrumI = [Double](repeating: 0, count: axisLen)

    for block in 0..<blockCount {
      for inner in 0..<axisStride {
        let base = block * axisLen * axisStride + inner
        for k in 0..<axisLen {
          let idx = base + k * axisStride
          pencilR[k] = xr[idx]
          pencilI[k] = xi[idx]
        }
        transform.execute(real: pencilR, imag: pencilI, outReal: &spectrumR, outImag: &spectrumI)
        for k in 0..<axisLen {
          let idx = base + k * axisStride
          outReal[idx] = spectrumR[k] / normFactor
          outImag[idx] = spectrumI[k] / normFactor
        }
      }
    }

    return NDArray(shape: shape, storage: .complex128(real: outReal, imag: outImag))
  }
}

// MARK: - Core 1-D DFT worker

extension NDArray {

  /// Execute a single 1-D DFT.
  ///
  /// - Parameters:
  ///   - real: Real part of the input (length `n`).
  ///   - imag: Imaginary part of the input (length `n`).
  ///   - direction: `.FORWARD` or `.INVERSE` (both unnormalised).
  /// - Returns: A pair `(real, imag)` of output buffers of length `n`.
  internal static func dft1D(
    real: [Double],
    imag: [Double],
    direction: vDSP_DFT_Direction
  ) -> ([Double], [Double]) {
    precondition(imag.count == real.count, "dft1D: real and imag lengths must match")
    var outReal = [Double](repeating: 0, count: real.count)
    var outImag = [Double](repeating: 0, count: real.count)
    DFT1D(length: real.count, direction: direction)
      .execute(real: real, imag: imag, outReal: &outReal, outImag: &outImag)
    return (outReal, outImag)
  }

  /// Return the smallest power of 2 that is ≥ `n`.
  internal static func nextPow2(_ n: Int) -> Int {
    precondition(n > 0)
    if n == 1 { return 1 }
    var p = 1
    while p < n { p <<= 1 }
    return p
  }
}

/// A 1-D DFT of one length and direction, which can be executed any number of times.
///
/// Uses vDSP for power-of-2 lengths (SIMD-accelerated O(N log N)); falls back to a
/// direct O(N²) DFT for other lengths. For short lengths creating the vDSP setup costs
/// more than the transform, so many transforms of one length should share an instance.
private final class DFT1D {

  private let length: Int
  private let direction: vDSP_DFT_Direction

  /// The vDSP setup, or `nil` where the direct DFT is used.
  private let setup: vDSP_DFT_SetupD?

  init(length: Int, direction: vDSP_DFT_Direction) {
    precondition(length > 0, "dft1D: length must be > 0")
    self.length = length
    self.direction = direction
    // vDSP documents a minimum length and may refuse shorter ones, which also gives nil.
    setup =
      length == NDArray.nextPow2(length)
      ? vDSP_DFT_zop_CreateSetupD(nil, vDSP_Length(length), direction) : nil
  }

  deinit {
    if let setup { vDSP_DFT_DestroySetupD(setup) }
  }

  /// Transform one signal (unnormalised). All four buffers have the length of the DFT.
  func execute(
    real: [Double], imag: [Double], outReal: inout [Double], outImag: inout [Double]
  ) {
    if let setup {
      vDSP_DFT_ExecuteD(setup, real, imag, &outReal, &outImag)
    } else {
      executeDirectly(real: real, imag: imag, outReal: &outReal, outImag: &outImag)
    }
  }

  /// Direct O(N²) DFT for lengths that vDSP does not handle.
  ///
  /// Forward:  X[k] = Σ x[j] · exp(−2πi jk/N)
  /// Inverse:  X[k] = Σ x[j] · exp(+2πi jk/N)  (caller normalises by N)
  private func executeDirectly(
    real: [Double], imag: [Double], outReal: inout [Double], outImag: inout [Double]
  ) {
    let sign: Double = direction == .FORWARD ? -1.0 : 1.0
    let twoPiOverN = 2.0 * Double.pi / Double(length)
    for k in 0..<length {
      var sumR = 0.0
      var sumI = 0.0
      for j in 0..<length {
        let angle = sign * twoPiOverN * Double(j * k)
        let c = Foundation.cos(angle)
        let s = Foundation.sin(angle)
        sumR += real[j] * c - imag[j] * s
        sumI += real[j] * s + imag[j] * c
      }
      outReal[k] = sumR
      outImag[k] = sumI
    }
  }
}
